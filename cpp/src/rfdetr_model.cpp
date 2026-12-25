#include "rfdetr_model.hpp"
#include "detection_cv.hpp"
#include "cv_core/logger.hpp"
#include "utils.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <utility>

namespace rfdetr {

namespace {

auto toLowerCopy(std::string str) -> std::string {
  std::ranges::transform(str, str.begin(), [](unsigned char chr) -> char {
    return static_cast<char>(std::tolower(chr));
  });
  return str;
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

  const auto plane_size =
      static_cast<size_t>(input_height_) * static_cast<size_t>(input_width_);
  std::array<int, TENSOR_DIMS_4D> dims = {1, input_channels_, input_height_,
                                          input_width_};
  output.create(static_cast<int>(dims.size()), dims.data(), CV_32F);
  auto *out_ptr = output.ptr<float>();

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
    const double scale = 1.0 / (PIXEL_MAX_DOUBLE * STDS[0]);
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
  const std::span<float> tensor_span(out_ptr, RGB_CHANNELS * plane_size);
  const auto r_dst = tensor_span.subspan(0U, plane_size);
  const auto g_dst = tensor_span.subspan(plane_size, plane_size);
  const auto b_dst = tensor_span.subspan(2U * plane_size, plane_size);

  const float r_scale = 1.0F / (PIXEL_MAX_FLOAT * STDS[0]);
  const float g_scale = 1.0F / (PIXEL_MAX_FLOAT * STDS[1]);
  const float b_scale = 1.0F / (PIXEL_MAX_FLOAT * STDS[2]);
  const float r_bias = -MEANS[0] / STDS[0];
  const float g_bias = -MEANS[1] / STDS[1];
  const float b_bias = -MEANS[2] / STDS[2];
  const auto width_sz = static_cast<size_t>(input_width_);

  for (int row = 0; row < input_height_; ++row) {
    const std::span<const uint8_t> src_row(resized.ptr<uint8_t>(row),
                                           width_sz * RGB_CHANNELS);
    const size_t row_offset = static_cast<size_t>(row) * width_sz;
    for (int col = 0; col < input_width_; ++col) {
      const size_t dst_idx = row_offset + static_cast<size_t>(col);
      const size_t src_idx = RGB_CHANNELS * static_cast<size_t>(col);
      r_dst[dst_idx] =
          (static_cast<float>(src_row[src_idx]) * r_scale) + r_bias;
      g_dst[dst_idx] =
          (static_cast<float>(src_row[src_idx + 1U]) * g_scale) + g_bias;
      b_dst[dst_idx] =
          (static_cast<float>(src_row[src_idx + 2U]) * b_scale) + b_bias;
    }
  }
}

auto RFDETRModel::resolveOutputs(const std::vector<cv::Mat> &outputs) const
    -> ResolvedOutputs {
  // Resolve boxes, logits, and optional 4D masks by output name with
  // positional fallback (supports standard, renamed, or multi-head models).
  const auto &output_names = ort_session_->getOutputNames();
  int boxes_idx = -1;
  int logits_idx = -1;
  int masks_idx = -1;

  for (size_t idx = 0; idx < output_names.size() && idx < outputs.size();
       ++idx) {
    const std::string lname = toLowerCopy(output_names[idx]);
    if (boxes_idx < 0 &&
        (lname == "dets" || lname == "pred_boxes" || lname == "boxes")) {
      boxes_idx = static_cast<int>(idx);
    } else if (logits_idx < 0 &&
               (lname == "labels" || lname == "pred_logits" ||
                lname == "logits")) {
      logits_idx = static_cast<int>(idx);
    } else if (masks_idx < 0 &&
               (lname == "masks" || lname == "pred_masks")) {
      masks_idx = static_cast<int>(idx);
    }
  }

  boxes_idx = std::max(boxes_idx, 0);
  if (logits_idx < 0) {
    logits_idx = (boxes_idx != 1) ? 1 : 0;
  }

  ResolvedOutputs resolved;
  resolved.boxes = outputs[boxes_idx];
  resolved.logits = outputs[logits_idx];
  if (masks_idx >= 0 && outputs[masks_idx].dims == 4) {
    resolved.masks = outputs[masks_idx];
  } else if (masks_idx < 0 && outputs.size() >= 3 && outputs[2].dims == 4) {
    resolved.masks = outputs[2];
  }
  return resolved;
}

auto RFDETRModel::extractMask(const cv::Mat &masks, int det_idx,
                              int origin_width, int origin_height)
    -> detectiondata::Mask {
  if (masks.empty() || masks.dims != 4) {
    return {};
  }
  const int mask_height = masks.size[2];
  const int mask_width = masks.size[3];
  if (det_idx >= masks.size[1] || mask_height <= 0 || mask_width <= 0) {
    return {};
  }

  std::array<int, MASK_DIMS_2D> mask_dims = {mask_height, mask_width};
  cv::Mat non_const_masks = masks;
  cv::Mat mask_raw(static_cast<int>(mask_dims.size()), mask_dims.data(), CV_32F,
                   non_const_masks.ptr<float>(0, det_idx));

  cv::Mat resized_mask;
  cv::resize(mask_raw, resized_mask, cv::Size(origin_width, origin_height));

  cv::Mat binary_mask;
  cv::threshold(resized_mask, binary_mask, 0.0, MASK_THRESHOLD_MAX,
                cv::THRESH_BINARY);
  cv::Mat mask_u8;
  binary_mask.convertTo(mask_u8, CV_8U);
  return detectiondata::maskFromCvMat(mask_u8);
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

  ResolvedOutputs resolved = resolveOutputs(outputs);
  if (resolved.boxes.dims < 3 || resolved.logits.dims < 3) {
    throw std::runtime_error(
        "Expected 3D boxes and logits tensors [batch, num_queries, dim]");
  }

  cv::Mat boxes = resolved.boxes.reshape(
      1, {resolved.boxes.size[1], resolved.boxes.size[2]});
  cv::Mat logits = resolved.logits.reshape(
      1, {resolved.logits.size[1], resolved.logits.size[2]});

  const int num_detections = std::min(boxes.rows, logits.rows);
  const int num_classes = logits.cols;
  if (num_detections <= 0 || num_classes <= 0 ||
      std::cmp_less(boxes.cols, BOX_COORDS)) {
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

  const auto class_count = static_cast<size_t>(num_classes);
  for (int det_idx = 0; det_idx < num_detections; ++det_idx) {
    const std::span<const float> row(logits.ptr<float>(det_idx), class_count);
    float max_logit = row[0];
    int max_idx = 0;
    for (int cls = 1; cls < num_classes; ++cls) {
      if (row[static_cast<size_t>(cls)] > max_logit) {
        max_logit = row[static_cast<size_t>(cls)];
        max_idx = cls;
      }
    }
    const float clamped =
        std::clamp(max_logit, -SIGMOID_CLAMP, SIGMOID_CLAMP);
    scores[det_idx] = 1.0F / (1.0F + std::exp(-clamped));
    labels[det_idx] = max_idx;
    indices[det_idx] = det_idx;
  }

  const int num_to_keep = std::min(max_number_boxes, num_detections);
  std::ranges::partial_sort(
      indices, indices.begin() + num_to_keep,
      [&](int lhs, int rhs) -> bool { return scores[lhs] > scores[rhs]; });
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

    const std::span<const float> box_row(boxes.ptr<float>(idx), BOX_COORDS);
    const float center_x = box_row[0];
    const float center_y = box_row[1];
    const float box_w = box_row[2];
    const float box_h = box_row[3];

    const float x_left = center_x - (box_w * HALF);
    const float y_top = center_y - (box_h * HALF);

    det.normalized_box =
        detectiondata::NormalizedBoundingBox(x_left, y_top, box_w, box_h);
    det.box = detectiondata::BoundingBox(
        static_cast<int>(std::round(x_left * orig_w_f)),
        static_cast<int>(std::round(y_top * orig_h_f)),
        static_cast<int>(std::round(box_w * orig_w_f)),
        static_cast<int>(std::round(box_h * orig_h_f)));
    det.mask = extractMask(resolved.masks, idx, origin_width, origin_height);

    detections.push_back(std::move(det));
  }
}

void RFDETRModel::predict(const cv::Mat &image,
                          std::vector<detectiondata::Detection> &detections,
                          Timings &timings, float confidence_threshold,
                          int max_number_boxes) const {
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

  const std::filesystem::path out_path(save_path);
  if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
    std::filesystem::create_directories(out_path.parent_path());
  }
  if (!cv::imwrite(save_path, result)) {
    throw std::runtime_error("Failed to save annotated image to: " + save_path);
  }
}

} // namespace rfdetr
