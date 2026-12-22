#include "rfdetr_model.hpp"
#include "logger.h"
#include "utils.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <span>

namespace rfdetr {

RFDETRModel::RFDETRModel(std::string_view model_path, std::string_view device) {
  logger::info(this->_my_name) << "Initializing RF-DETR model...";

  this->_ort_session = std::make_unique<OnnxRuntimeSession>(model_path, device);

  auto input_shape = this->_ort_session->getInputShape();
  this->_input_height = static_cast<int>(input_shape.at(2));
  this->_input_width = static_cast<int>(input_shape.at(3));

  logger::info(this->_my_name) << "Model resolution: " << this->_input_width
                               << "x" << this->_input_height;

  this->warmup();
}

void RFDETRModel::warmup() { this->_ort_session->warmup(); }

void RFDETRModel::_preprocess(const cv::Mat &image, cv::Mat &output) {
  cv::Mat rgb;
  cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);

  cv::Mat resized;
  cv::resize(rgb, resized, cv::Size(this->_input_width, this->_input_height));

  const int plane_size = this->_input_height * this->_input_width;

  cv::Mat float_rgb;
  const float scale = 1.0F / 255.0F;
  resized.convertTo(float_rgb, CV_32FC3, scale);

  std::array<cv::Mat, 3> channels;
  cv::split(float_rgb, channels);

  // Normalize using ImageNet statistics (Mean/StdDev) to match training
  // distribution. Then transform memory layout from HWC (OpenCV style) to CHW
  // (ONNX style). memcpy copies each color plane (R, G, B) into a single,
  // contiguous memory row.
  //
  // Thread-safety: thread_local gives each thread its own buffer so concurrent
  // calls to predict() never race. resize() is a no-op after the first call on
  // a given thread (same model dimensions), so there is no per-frame alloc.
  thread_local std::vector<float> local_buffer;

  local_buffer.resize(static_cast<size_t>(3) * plane_size);
  float *buf_ptr = local_buffer.data();
  auto buf_span = std::span(buf_ptr, local_buffer.size());

  for (int channel = 0; channel < 3; ++channel) {

    channels.at(channel) =
        (channels.at(channel) - rfdetr::RFDETRModel::MEANS.at(channel)) /
        rfdetr::RFDETRModel::STDS.at(channel);

    int offset = channel * plane_size;
    std::memcpy(buf_span.subspan(static_cast<size_t>(offset)).data(),
                channels.at(channel).data, plane_size * sizeof(float));
  }

  // Wrap buffer as cv::Mat with 4 dimensions: [Batch, Channels, Height, Width].
  // .clone() copies the data into an owning Mat so that `output` remains valid
  // if the thread_local buffer is reused on the next predict() call.
  std::array<int, 4> dims = {1, 3, this->_input_height, this->_input_width};
  output =
      cv::Mat(dims.size(), dims.data(), CV_32F, local_buffer.data()).clone();
}

void RFDETRModel::_postProcess(
    const std::vector<cv::Mat> &outputs, int origin_height, int origin_width,
    std::vector<detectiondata::Detection> &detections,
    float confidence_threshold, int max_number_boxes) {
  detections.clear();

  cv::Mat boxes = outputs.at(0);
  cv::Mat logits = outputs.at(1);

  // NOLINTBEGIN
  boxes = boxes.reshape(1, {boxes.size[1], boxes.size[2]});
  logits = logits.reshape(1, {logits.size[1], logits.size[2]});
  // NOLINTEND

  int num_detections = boxes.rows;
  int num_classes = logits.cols;

  // Find the highest-scoring class per detection.
  // Optimization: since sigmoid is monotonic, the max logit equals the max
  // probability. We find the max logit with a single linear scan per row and
  // only apply sigmoid to that value, avoiding num_classes sigmoid calls.
  //
  // Thread-safety: thread_local scratch vectors avoid per-frame heap
  // allocations. Each thread has its own copies; resize() is O(1) when the
  // capacity is already sufficient (common case for a fixed model output size).
  thread_local std::vector<float> scores;
  thread_local std::vector<int> labels;
  thread_local std::vector<int> indices;
  scores.resize(num_detections);
  labels.resize(num_detections);
  indices.resize(num_detections);

  for (int i = 0; i < num_detections; ++i) {

    const float *row = logits.ptr<float>(i);

    auto row_span = std::span(row, num_classes);

    auto max_it = std::ranges::max_element(row_span);
    float max_logit = *max_it;
    size_t max_idx = max_it - row_span.begin();

    scores.at(i) = 1.0F / (1.0F + std::exp(-max_logit));
    labels.at(i) = static_cast<int>(max_idx);
    indices.at(i) = i;
  }

  // Partial sort: O(N log K) vs O(N log N) full sort — significant when
  // max_number_boxes (K) is much smaller than num_detections (N, typically
  // 300).
  int num_to_keep = std::min(max_number_boxes, num_detections);
  std::partial_sort(indices.begin(), indices.begin() + num_to_keep,
                    indices.begin() + num_detections,
                    [&](int idx_a, int idx_b) -> bool {
                      return scores.at(idx_a) > scores.at(idx_b);
                    });
  indices.resize(num_to_keep);

  for (int idx : indices) {
    float score = scores.at(idx);

    if (score <= confidence_threshold) {
      break; // All remaining scores are lower, no need to continue
    }

    detectiondata::Detection det;
    det.conf = score;
    det.class_id = labels.at(idx);

    // Convert from cxcywh to xywh
    // NOLINTBEGIN
    const float *box_row = boxes.ptr<float>(idx);
    float center_x = box_row[0];
    float center_y = box_row[1];
    float width = box_row[2];
    float height = box_row[3];
    // NOLINTEND

    const float DIVIDER = 2.0F;

    float x_left = center_x - (width / DIVIDER);
    float y_top = center_y - (height / DIVIDER);

    det.normalized_box =
        detectiondata::NormalizedBoundingBox(x_left, y_top, width, height);

    det.box = detectiondata::BoundingBox(
        static_cast<int>(x_left * static_cast<float>(origin_width)),
        static_cast<int>(y_top * static_cast<float>(origin_height)),
        static_cast<int>(width * static_cast<float>(origin_width)),
        static_cast<int>(height * static_cast<float>(origin_height)));

    detections.push_back(det);
  }
}

void RFDETRModel::predict(const cv::Mat &image,
                          std::vector<detectiondata::Detection> &detections,
                          Timings &timings, float confidence_threshold,
                          int max_number_boxes) {
  auto start_total = std::chrono::high_resolution_clock::now();

  int origin_height = image.rows;
  int origin_width = image.cols;

  // Preprocess
  auto start_pre = std::chrono::high_resolution_clock::now();
  cv::Mat input_tensor;
  this->_preprocess(image, input_tensor);
  auto end_pre = std::chrono::high_resolution_clock::now();
  timings.preprocess =
      std::chrono::duration<float, std::milli>(end_pre - start_pre).count();

  // Run model
  auto start_run = std::chrono::high_resolution_clock::now();
  std::vector<cv::Mat> outputs;
  this->_ort_session->run(input_tensor, outputs);
  auto end_run = std::chrono::high_resolution_clock::now();
  timings.ort_run =
      std::chrono::duration<float, std::milli>(end_run - start_run).count();

  // Post-process
  auto start_post = std::chrono::high_resolution_clock::now();
  rfdetr::RFDETRModel::_postProcess(outputs, origin_height, origin_width,
                                    detections, confidence_threshold,
                                    max_number_boxes);
  auto end_post = std::chrono::high_resolution_clock::now();
  timings.postprocess =
      std::chrono::duration<float, std::milli>(end_post - start_post).count();

  auto end_total = std::chrono::high_resolution_clock::now();
  timings.total =
      std::chrono::duration<float, std::milli>(end_total - start_total).count();
}

void RFDETRModel::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    const std::string &save_path) {
  cv::Mat result;
  drawDetections(image, detections, result);
  cv::imwrite(save_path, result);
}

} // namespace rfdetr
