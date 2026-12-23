#include "utils.hpp"
#include "detection_cv.hpp"
#include <cstdint>
#include <iomanip>
#include <span>
#include <sstream>
#include <string>

namespace rfdetr {

namespace {

class UtilsDetail {
public:
  static auto classColor(int class_id) -> cv::Scalar {
    const auto hash = static_cast<uint32_t>(class_id) * KNUTH_HASH_PRIME;
    return {static_cast<double>(hash & BYTE_MASK),
            static_cast<double>((hash >> GREEN_SHIFT) & BYTE_MASK),
            static_cast<double>((hash >> RED_SHIFT) & BYTE_MASK)};
  }

  static void drawDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections, cv::Mat &output,
      double fps, const std::vector<std::string> &class_names) {
    output = image.clone();

    // Alpha-blend segmentation masks using zero-copy cv::Mat views
    cv::Mat overlay;
    bool has_masks = false;
    for (const auto &det : detections) {
      if (!det.mask.empty()) {
        cv::Mat mask_view = detectiondata::maskToCvMatView(det.mask);
        if (mask_view.size() == output.size()) {
          if (!has_masks) {
            overlay = output.clone();
            has_masks = true;
          }
          overlay.setTo(classColor(det.class_id), mask_view);
        }
      }
    }
    if (has_masks) {
      cv::addWeighted(overlay, MASK_BLEND_ALPHA, output, 1.0 - MASK_BLEND_ALPHA,
                      0.0, output);
    }

    for (const auto &det : detections) {
      const auto &box = det.box;
      const cv::Scalar color = classColor(det.class_id);

      cv::rectangle(output,
                    cv::Rect(box.x_left, box.y_top, box.width, box.height),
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
  }

  static void convertCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output) {
    CV_Assert(boxes.type() == CV_32F &&
              boxes.cols == static_cast<int>(BOX_COORDS));
    output.create(boxes.size(), boxes.type());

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
  }

  static void convertCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
    CV_Assert(boxes.type() == CV_32F &&
              boxes.cols == static_cast<int>(BOX_COORDS));
    output.create(boxes.size(), boxes.type());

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
  }

private:
  static constexpr uint32_t KNUTH_HASH_PRIME = 2654435761U;
  static constexpr uint32_t BYTE_MASK = 0xFFU;
  static constexpr uint32_t GREEN_SHIFT = 8U;
  static constexpr uint32_t RED_SHIFT = 16U;
  static constexpr double MASK_BLEND_ALPHA = 0.5;
  static constexpr int BOX_THICKNESS = 4;
  static constexpr double LABEL_FONT_SCALE = 0.7;
  static constexpr int LABEL_THICKNESS = 2;
  static constexpr int LABEL_OFFSET_PX = 5;
  static constexpr int FPS_ORG_X = 20;
  static constexpr int FPS_ORG_Y = 40;
  static constexpr double FPS_FONT_SCALE = 1.2;
  static constexpr int FPS_THICKNESS = 2;
  static constexpr int MAX_CHANNEL_VALUE = 255;
  static constexpr size_t BOX_COORDS = 4U;
  static constexpr float HALF = 0.5F;
};

} // namespace

void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output, double fps,
                    const std::vector<std::string> &class_names) {
  UtilsDetail::drawDetections(image, detections, output, fps, class_names);
}

void boxCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output) {
  UtilsDetail::convertCxcywhToXyxyn(boxes, output);
}

void boxCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
  UtilsDetail::convertCxcywhToXywh(boxes, output);
}

} // namespace rfdetr
