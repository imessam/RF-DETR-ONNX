#include "rfdetr_model.hpp"
#include "logger.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace rfdetr {

namespace {

std::string to_lower_copy(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

} // namespace

RFDETRModel::RFDETRModel(const std::string &model_path,
                         const std::string &device) {
  LOG_INFO("Initializing RF-DETR model...");

  this->ort_session_ = std::make_unique<OnnxRuntimeSession>(model_path, device);

  auto input_shape = this->ort_session_->getInputShape();
  if (input_shape.size() != 4 || input_shape[2] <= 0 || input_shape[3] <= 0) {
    throw std::runtime_error(
        "Model input must have 4D NCHW shape with static positive spatial "
        "dimensions");
  }
  this->input_channels_ =
      (input_shape[1] > 0) ? static_cast<int>(input_shape[1]) : 3;
  this->input_height_ = static_cast<int>(input_shape[2]);
  this->input_width_ = static_cast<int>(input_shape[3]);

  LOG_INFO("Model resolution: " << this->input_width_ << "x"
                                << this->input_height_ << " (C="
                                << this->input_channels_ << ")");

  this->warmup();
}

void RFDETRModel::warmup() { this->ort_session_->warmup(); }

void RFDETRModel::preprocess(const cv::Mat &image, cv::Mat &output) {
  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  const int plane_size = this->input_height_ * this->input_width_;
  int dims[] = {1, this->input_channels_, this->input_height_,
                this->input_width_};
  output.create(4, dims, CV_32F);
  float *out_ptr = output.ptr<float>();

  if (this->input_channels_ == 1) {
    cv::Mat gray;
    if (image.channels() == 1) {
      gray = image;
    } else if (image.channels() == 4) {
      cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
      cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(this->input_width_, this->input_height_));

    cv::Mat plane(this->input_height_, this->input_width_, CV_32F, out_ptr);
    const double scale = 1.0 / (255.0 * this->STDS[0]);
    const double shift = -static_cast<double>(this->MEANS[0]) / this->STDS[0];
    resized.convertTo(plane, CV_32F, scale, shift);
    return;
  }

  cv::Mat rgb;
  if (image.channels() == 3) {
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  } else if (image.channels() == 4) {
    cv::cvtColor(image, rgb, cv::COLOR_BGRA2RGB);
  } else if (image.channels() == 1) {
    cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
  } else {
    throw std::invalid_argument("Unsupported input image channel count");
  }

  cv::Mat resized;
  cv::resize(rgb, resized, cv::Size(this->input_width_, this->input_height_));

  // Single-pass HWC uint8 RGB -> CHW ImageNet-normalized float32 directly into
  // `output` (avoids float_rgb + cv::split temporary allocations).
  float *r_dst = out_ptr;
  float *g_dst = out_ptr + plane_size;
  float *b_dst = out_ptr + 2 * plane_size;

  const float r_scale = 1.0f / (255.0f * this->STDS[0]);
  const float g_scale = 1.0f / (255.0f * this->STDS[1]);
  const float b_scale = 1.0f / (255.0f * this->STDS[2]);
  const float r_bias = -this->MEANS[0] / this->STDS[0];
  const float g_bias = -this->MEANS[1] / this->STDS[1];
  const float b_bias = -this->MEANS[2] / this->STDS[2];

  for (int y = 0; y < this->input_height_; ++y) {
    const uint8_t *row = resized.ptr<uint8_t>(y);
    const int row_offset = y * this->input_width_;
    for (int x = 0; x < this->input_width_; ++x) {
      const int dst_idx = row_offset + x;
      const int src_idx = 3 * x;
      r_dst[dst_idx] = static_cast<float>(row[src_idx + 0]) * r_scale + r_bias;
      g_dst[dst_idx] = static_cast<float>(row[src_idx + 1]) * g_scale + g_bias;
      b_dst[dst_idx] = static_cast<float>(row[src_idx + 2]) * b_scale + b_bias;
    }
  }
}

void RFDETRModel::postProcess(const std::vector<cv::Mat> &outputs,
                              int origin_height, int origin_width,
                              std::vector<Detection> &detections,
                              float confidence_threshold,
                              int max_number_boxes) {
  detections.clear();

  if (max_number_boxes <= 0) {
    return;
  }
  if (outputs.size() < 2) {
    throw std::runtime_error(
        "Expected at least 2 model outputs (boxes and logits)");
  }

  // Resolve boxes, logits, and optional 4D masks by output name with
  // positional fallback (supports standard, renamed, or multi-head models).
  const auto &output_names = this->ort_session_->getOutputNames();
  int boxes_idx = -1;
  int logits_idx = -1;
  int masks_idx = -1;

  for (size_t i = 0; i < output_names.size() && i < outputs.size(); ++i) {
    std::string lname = to_lower_copy(output_names[i]);
    if (boxes_idx < 0 &&
        (lname == "dets" || lname == "pred_boxes" || lname == "boxes")) {
      boxes_idx = static_cast<int>(i);
    } else if (logits_idx < 0 &&
               (lname == "labels" || lname == "pred_logits" ||
                lname == "logits")) {
      logits_idx = static_cast<int>(i);
    } else if (masks_idx < 0 &&
               (lname == "masks" || lname == "pred_masks")) {
      masks_idx = static_cast<int>(i);
    }
  }

  if (boxes_idx < 0)
    boxes_idx = 0;
  if (logits_idx < 0)
    logits_idx = (boxes_idx != 1) ? 1 : 0;

  cv::Mat boxes = outputs[boxes_idx];
  cv::Mat logits = outputs[logits_idx];
  cv::Mat masks;

  if (masks_idx >= 0 && outputs[masks_idx].dims == 4) {
    masks = outputs[masks_idx];
  } else if (masks_idx < 0 && outputs.size() >= 3 && outputs[2].dims == 4) {
    masks = outputs[2];
  }

  if (boxes.dims < 3 || logits.dims < 3) {
    throw std::runtime_error(
        "Expected 3D boxes and logits tensors [batch, num_queries, dim]");
  }

  boxes = boxes.reshape(1, {boxes.size[1], boxes.size[2]});
  logits = logits.reshape(1, {logits.size[1], logits.size[2]});

  int num_detections = std::min(boxes.rows, logits.rows);
  int num_classes = logits.cols;
  if (num_detections <= 0 || num_classes <= 0 || boxes.cols < 4) {
    return;
  }

  // Find the highest-scoring class per detection.
  // Optimization: since sigmoid is monotonic, the max logit equals the max
  // probability. We find the max logit with a single linear scan per row and
  // only apply sigmoid to that value, avoiding num_classes sigmoid calls.
  thread_local std::vector<float> scores;
  thread_local std::vector<int> labels;
  thread_local std::vector<int> indices;
  scores.resize(num_detections);
  labels.resize(num_detections);
  indices.resize(num_detections);

  for (int i = 0; i < num_detections; ++i) {
    const float *row = logits.ptr<float>(i);
    float max_logit = row[0];
    int max_idx = 0;
    for (int j = 1; j < num_classes; ++j) {
      if (row[j] > max_logit) {
        max_logit = row[j];
        max_idx = j;
      }
    }
    float clamped = std::clamp(max_logit, -88.0f, 88.0f);
    scores[i] = 1.0f / (1.0f + std::exp(-clamped));
    labels[i] = max_idx;
    indices[i] = i;
  }

  // Partial sort: O(N log K) vs O(N log N) full sort.
  int num_to_keep = std::min(max_number_boxes, num_detections);
  std::partial_sort(indices.begin(), indices.begin() + num_to_keep,
                    indices.begin() + num_detections,
                    [&](int a, int b) { return scores[a] > scores[b]; });
  indices.resize(num_to_keep);

  for (int idx : indices) {
    float score = scores[idx];

    if (score <= confidence_threshold) {
      break; // All remaining scores are lower, no need to continue
    }

    Detection det;
    det.score = score;
    det.label = labels[idx];

    // Convert from cxcywh to xywh
    const float *box_row = boxes.ptr<float>(idx);
    float cx = box_row[0];
    float cy = box_row[1];
    float w = box_row[2];
    float h = box_row[3];

    float x_left = cx - w * 0.5f;
    float y_top = cy - h * 0.5f;

    det.normalizedBox = {x_left, y_top, w, h};
    det.unnormalizedBox = {x_left * origin_width, y_top * origin_height,
                           w * origin_width, h * origin_height};

    // Process mask if available
    if (!masks.empty() && masks.dims == 4) {
      int maskHeight = masks.size[2];
      int maskWidth = masks.size[3];

      if (idx < masks.size[1] && maskHeight > 0 && maskWidth > 0) {
        int maskDims[] = {maskHeight, maskWidth};
        cv::Mat maskRaw(2, maskDims, CV_32F,
                        const_cast<float *>(masks.ptr<float>(0, idx)));

        cv::Mat resizedMask;
        cv::resize(maskRaw, resizedMask, cv::Size(origin_width, origin_height));

        cv::Mat binaryMask;
        cv::threshold(resizedMask, binaryMask, 0.0, 255.0, cv::THRESH_BINARY);
        binaryMask.convertTo(det.mask, CV_8U);
      }
    }

    detections.push_back(det);
  }
}

void RFDETRModel::predict(const cv::Mat &image,
                          std::vector<Detection> &detections, Timings &timings,
                          float confidence_threshold, int max_number_boxes) {
  auto start_total = std::chrono::high_resolution_clock::now();

  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  int origin_height = image.rows;
  int origin_width = image.cols;

  // Preprocess
  auto start_pre = std::chrono::high_resolution_clock::now();
  cv::Mat input_tensor;
  this->preprocess(image, input_tensor);
  auto end_pre = std::chrono::high_resolution_clock::now();
  timings.preprocess =
      std::chrono::duration<float, std::milli>(end_pre - start_pre).count();

  // Run model
  auto start_run = std::chrono::high_resolution_clock::now();
  std::vector<cv::Mat> outputs;
  this->ort_session_->run(input_tensor, outputs);
  auto end_run = std::chrono::high_resolution_clock::now();
  timings.ort_run =
      std::chrono::duration<float, std::milli>(end_run - start_run).count();

  // Post-process
  auto start_post = std::chrono::high_resolution_clock::now();
  this->postProcess(outputs, origin_height, origin_width, detections,
                    confidence_threshold, max_number_boxes);
  auto end_post = std::chrono::high_resolution_clock::now();
  timings.postprocess =
      std::chrono::duration<float, std::milli>(end_post - start_post).count();

  auto end_total = std::chrono::high_resolution_clock::now();
  timings.total =
      std::chrono::duration<float, std::milli>(end_total - start_total).count();
}

void RFDETRModel::saveDetections(const cv::Mat &image,
                                 const std::vector<Detection> &detections,
                                 const std::string &save_path) const {
  cv::Mat result;
  drawDetections(image, detections, result);

  std::filesystem::path p(save_path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace rfdetr
