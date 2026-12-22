#include "rfdetr_model.hpp"
#include "detection_cv.hpp"
#include "logger.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

namespace rfdetr {

namespace {

auto toLowerCopy(std::string s) -> std::string {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

} // namespace

RFDETRModel::RFDETRModel(std::string_view model_path, std::string_view device,
                         Provider provider, std::string_view trt_cache_path) {
  logger::info(my_name_) << "Initializing RF-DETR model...";

  ort_session_ = std::make_unique<OnnxRuntimeSession>(model_path, device,
                                                      provider, trt_cache_path);

  auto input_shape = ort_session_->getInputShape();
  if (input_shape.size() != 4 || input_shape[2] <= 0 || input_shape[3] <= 0) {
    throw std::runtime_error(
        "Model input must have 4D NCHW shape with static positive spatial "
        "dimensions");
  }
  input_channels_ = (input_shape[1] > 0) ? static_cast<int>(input_shape[1]) : 3;
  input_height_ = static_cast<int>(input_shape[2]);
  input_width_ = static_cast<int>(input_shape[3]);

  logger::info(my_name_) << "Model resolution: " << input_width_ << "x"
                         << input_height_ << " (C=" << input_channels_ << ")";

  warmup();
}

void RFDETRModel::warmup() { ort_session_->warmup(); }

auto RFDETRModel::getActiveProvider() const -> std::string {
  return ort_session_->getActiveProvider();
}

void RFDETRModel::preprocess(const cv::Mat &image, cv::Mat &output) const {
  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  const int plane_size = input_height_ * input_width_;
  int dims[] = {1, input_channels_, input_height_, input_width_};
  output.create(4, dims, CV_32F);
  float *out_ptr = output.ptr<float>();

  if (input_channels_ == 1) {
    cv::Mat gray;
    if (image.channels() == 1) {
      gray = image;
    } else if (image.channels() == 4) {
      cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    } else {
      cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }

    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(input_width_, input_height_));

    cv::Mat plane(input_height_, input_width_, CV_32F, out_ptr);
    const double scale = 1.0 / (255.0 * STDS[0]);
    const double shift = -static_cast<double>(MEANS[0]) / STDS[0];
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
  cv::resize(rgb, resized, cv::Size(input_width_, input_height_));

  // Single-pass HWC uint8 RGB -> CHW ImageNet-normalized float32 directly into
  // `output` (avoids float_rgb + cv::split temporary allocations).
  float *r_dst = out_ptr;
  float *g_dst = out_ptr + plane_size;
  float *b_dst = out_ptr + 2 * plane_size;

  const float r_scale = 1.0F / (255.0F * STDS[0]);
  const float g_scale = 1.0F / (255.0F * STDS[1]);
  const float b_scale = 1.0F / (255.0F * STDS[2]);
  const float r_bias = -MEANS[0] / STDS[0];
  const float g_bias = -MEANS[1] / STDS[1];
  const float b_bias = -MEANS[2] / STDS[2];

  for (int y = 0; y < input_height_; ++y) {
    const auto *row = resized.ptr<uint8_t>(y);
    const int row_offset = y * input_width_;
    for (int x = 0; x < input_width_; ++x) {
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
                              std::vector<detectiondata::Detection> &detections,
                              float confidence_threshold,
                              int max_number_boxes) const {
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
  const auto &output_names = ort_session_->getOutputNames();
  int boxes_idx = -1;
  int logits_idx = -1;
  int masks_idx = -1;

  for (size_t i = 0; i < output_names.size() && i < outputs.size(); ++i) {
    const std::string lname = toLowerCopy(output_names[i]);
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

  if (boxes_idx < 0) {
    boxes_idx = 0;
  }
  if (logits_idx < 0) {
    logits_idx = (boxes_idx != 1) ? 1 : 0;
  }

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

  const int num_detections = std::min(boxes.rows, logits.rows);
  const int num_classes = logits.cols;
  if (num_detections <= 0 || num_classes <= 0 || boxes.cols < 4) {
    return;
  }

  // Optimization: sigmoid is monotonic, so max logit corresponds to max
  // probability. Thread-local scratch vectors avoid per-frame allocations.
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
    const float clamped = std::clamp(max_logit, -88.0F, 88.0F);
    scores[i] = 1.0F / (1.0F + std::exp(-clamped));
    labels[i] = max_idx;
    indices[i] = i;
  }

  const int num_to_keep = std::min(max_number_boxes, num_detections);
  std::partial_sort(indices.begin(), indices.begin() + num_to_keep,
                    indices.begin() + num_detections,
                    [&](int a, int b) { return scores[a] > scores[b]; });
  indices.resize(num_to_keep);

  const auto orig_w_f = static_cast<float>(origin_width);
  const auto orig_h_f = static_cast<float>(origin_height);

  for (int idx : indices) {
    const float score = scores[idx];
    if (score <= confidence_threshold) {
      break;
    }

    detectiondata::Detection det;
    det.conf = score;
    det.class_id = labels[idx];

    const float *box_row = boxes.ptr<float>(idx);
    const float cx = box_row[0];
    const float cy = box_row[1];
    const float w = box_row[2];
    const float h = box_row[3];

    const float x_left = cx - (w * 0.5F);
    const float y_top = cy - (h * 0.5F);

    det.normalized_box =
        detectiondata::NormalizedBoundingBox(x_left, y_top, w, h);
    det.box = detectiondata::BoundingBox(
        static_cast<int>(std::round(x_left * orig_w_f)),
        static_cast<int>(std::round(y_top * orig_h_f)),
        static_cast<int>(std::round(w * orig_w_f)),
        static_cast<int>(std::round(h * orig_h_f)));

    // Convert optional segmentation mask into OpenCV-free detectiondata::Mask
    if (!masks.empty() && masks.dims == 4) {
      const int mask_height = masks.size[2];
      const int mask_width = masks.size[3];

      if (idx < masks.size[1] && mask_height > 0 && mask_width > 0) {
        int mask_dims[] = {mask_height, mask_width};
        cv::Mat mask_raw(2, mask_dims, CV_32F,
                         const_cast<float *>(masks.ptr<float>(0, idx)));

        cv::Mat resized_mask;
        cv::resize(mask_raw, resized_mask,
                   cv::Size(origin_width, origin_height));

        cv::Mat binary_mask;
        cv::threshold(resized_mask, binary_mask, 0.0, 255.0, cv::THRESH_BINARY);
        cv::Mat mask_u8;
        binary_mask.convertTo(mask_u8, CV_8U);
        det.mask = detectiondata::maskFromCvMat(mask_u8);
      }
    }

    detections.push_back(std::move(det));
  }
}

void RFDETRModel::predict(const cv::Mat &image,
                          std::vector<detectiondata::Detection> &detections,
                          Timings &timings, float confidence_threshold,
                          int max_number_boxes) {
  auto start_total = std::chrono::high_resolution_clock::now();

  if (image.empty()) {
    throw std::invalid_argument("Input image is empty");
  }

  const int origin_height = image.rows;
  const int origin_width = image.cols;

  auto start_pre = std::chrono::high_resolution_clock::now();
  cv::Mat input_tensor;
  preprocess(image, input_tensor);
  auto end_pre = std::chrono::high_resolution_clock::now();
  timings.preprocess =
      std::chrono::duration<float, std::milli>(end_pre - start_pre).count();

  auto start_run = std::chrono::high_resolution_clock::now();
  std::vector<cv::Mat> outputs;
  ort_session_->run(input_tensor, outputs);
  auto end_run = std::chrono::high_resolution_clock::now();
  timings.ort_run =
      std::chrono::duration<float, std::milli>(end_run - start_run).count();

  auto start_post = std::chrono::high_resolution_clock::now();
  postProcess(outputs, origin_height, origin_width, detections,
              confidence_threshold, max_number_boxes);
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
    const std::string &save_path, const std::vector<std::string> &class_names) {
  cv::Mat result;
  drawDetections(image, detections, result, -1.0, class_names);

  const std::filesystem::path p(save_path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace rfdetr
