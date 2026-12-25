#include "utils.hpp"
#include "detection_cv.hpp"
#include <logger.h>

#include <exception>
#include <filesystem>
#include <iomanip>
#include <span>
#include <sstream>
#include <string>
#include <utility>

namespace rfdetr {

auto RfdetrUtils::classColor(int class_id) -> cv::Scalar {
  const auto hash = static_cast<uint32_t>(class_id) * KNUTH_HASH_PRIME;
  return {static_cast<double>(hash & BYTE_MASK),
          static_cast<double>((hash >> GREEN_SHIFT) & BYTE_MASK),
          static_cast<double>((hash >> RED_SHIFT) & BYTE_MASK)};
}

auto RfdetrUtils::drawDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections, double fps,
    const std::vector<std::string> &class_names)
    -> std::expected<cv::Mat, RfdetrError> {
  if (image.empty()) {
    logger::err("RfdetrUtils") << "drawDetections received empty image";
    return std::unexpected(RfdetrError::EmptyImage);
  }

  cv::Mat output = image.clone();

  cv::Mat overlay;
  bool has_masks = false;
  for (const auto &det : detections) {
    if (det.mask.empty()) {
      continue;
    }
    const auto mask_view_res =
        detectiondata::DetectionCv::maskToCvMatView(det.mask);
    if (mask_view_res && mask_view_res->size() == output.size()) {
      if (!has_masks) {
        overlay = output.clone();
        has_masks = true;
      }
      overlay.setTo(classColor(det.class_id), *mask_view_res);
    }
  }
  if (has_masks) {
    cv::addWeighted(overlay, MASK_BLEND_ALPHA, output, 1.0 - MASK_BLEND_ALPHA,
                    0.0, output);
  }

  for (const auto &det : detections) {
    const auto &box = det.box;
    const cv::Scalar color = classColor(det.class_id);

    cv::rectangle(output, cv::Rect(box.x_left, box.y_top, box.width, box.height),
                  color, BOX_THICKNESS);

    std::string text;
    if (det.class_id >= 0 &&
        static_cast<size_t>(det.class_id) < class_names.size()) {
      text = class_names[static_cast<size_t>(det.class_id)];
    } else {
      text = std::to_string(det.class_id);
    }

    int baseline = 0;
    const cv::Size text_size = cv::getTextSize(
        text, cv::FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, LABEL_THICKNESS,
        &baseline);
    const cv::Point text_org(box.x_left + LABEL_OFFSET_PX,
                             box.y_top + text_size.height + LABEL_OFFSET_PX);
    cv::putText(output, text, text_org, cv::FONT_HERSHEY_SIMPLEX,
                LABEL_FONT_SCALE, color, LABEL_THICKNESS);
  }

  if (fps >= 0.0) {
    std::ostringstream stream;
    stream << "FPS: " << std::fixed << std::setprecision(1) << fps;
    cv::putText(output, stream.str(), cv::Point(FPS_ORG_X, FPS_ORG_Y),
                cv::FONT_HERSHEY_SIMPLEX, FPS_FONT_SCALE,
                cv::Scalar(0, MAX_CHANNEL_VALUE, 0), FPS_THICKNESS);
  }

  return output;
}

auto RfdetrUtils::saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    std::string_view save_path, const std::vector<std::string> &class_names)
    -> std::expected<void, RfdetrError> {
  const auto drawn = drawDetections(image, detections, -1.0, class_names);
  if (!drawn) {
    return std::unexpected(drawn.error());
  }

  try {
    const std::filesystem::path out_path(save_path);
    if (out_path.has_parent_path() && !out_path.parent_path().empty()) {
      std::filesystem::create_directories(out_path.parent_path());
    }
    if (!cv::imwrite(std::string(save_path), *drawn)) {
      logger::err("RfdetrUtils")
          << "Failed to save annotated image to: " << save_path;
      return std::unexpected(RfdetrError::SaveFailed);
    }
    return {};
  } catch (const std::exception &exc) {
    logger::err("RfdetrUtils") << "Error saving annotated image to '"
                               << save_path << "': " << exc.what();
    return std::unexpected(RfdetrError::SaveFailed);
  }
}

auto RfdetrUtils::boxCxcywhToXyxyn(const cv::Mat &boxes)
    -> std::expected<cv::Mat, RfdetrError> {
  if (boxes.empty() || boxes.type() != CV_32F ||
      !std::cmp_equal(boxes.cols, BOX_COORDS)) {
    logger::err("RfdetrUtils")
        << "boxCxcywhToXyxyn expects non-empty CV_32F Nx4 matrix";
    return std::unexpected(RfdetrError::PostprocessFailed);
  }

  cv::Mat output(boxes.size(), boxes.type());
  const int num_boxes = boxes.rows;
  for (int row = 0; row < num_boxes; ++row) {
    const std::span<const float> src(boxes.ptr<float>(row), BOX_COORDS);
    const std::span<float> dst(output.ptr<float>(row), BOX_COORDS);

    const float center_x = src[0];
    const float center_y = src[1];
    const float half_w = src[2] * HALF;
    const float half_h = src[3] * HALF;

    dst[0] = center_x - half_w;
    dst[1] = center_y - half_h;
    dst[2] = center_x + half_w;
    dst[3] = center_y + half_h;
  }
  return output;
}

auto RfdetrUtils::boxCxcywhToXywh(const cv::Mat &boxes)
    -> std::expected<cv::Mat, RfdetrError> {
  if (boxes.empty() || boxes.type() != CV_32F ||
      !std::cmp_equal(boxes.cols, BOX_COORDS)) {
    logger::err("RfdetrUtils")
        << "boxCxcywhToXywh expects non-empty CV_32F Nx4 matrix";
    return std::unexpected(RfdetrError::PostprocessFailed);
  }

  cv::Mat output(boxes.size(), boxes.type());
  const int num_boxes = boxes.rows;
  for (int row = 0; row < num_boxes; ++row) {
    const std::span<const float> src(boxes.ptr<float>(row), BOX_COORDS);
    const std::span<float> dst(output.ptr<float>(row), BOX_COORDS);

    const float center_x = src[0];
    const float center_y = src[1];
    const float box_w = src[2];
    const float box_h = src[3];

    dst[0] = center_x - (box_w * HALF);
    dst[1] = center_y - (box_h * HALF);
    dst[2] = box_w;
    dst[3] = box_h;
  }
  return output;
}

} // namespace rfdetr
