#include "utils.hpp"
#include "detection_cv.hpp"
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace rfdetr {

void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output, double fps,
                    const std::vector<std::string> &class_names) {
  output = image.clone();

  auto class_color = [](int id) -> cv::Scalar {
    const auto h = static_cast<uint32_t>(id) * 2654435761U;
    return cv::Scalar((h & 0xFFU), ((h >> 8U) & 0xFFU), ((h >> 16U) & 0xFFU));
  };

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
        overlay.setTo(class_color(det.class_id), mask_view);
      }
    }
  }
  if (has_masks) {
    constexpr double alpha = 0.5;
    cv::addWeighted(overlay, alpha, output, 1.0 - alpha, 0.0, output);
  }

  for (const auto &det : detections) {
    const auto &box = det.box;
    const cv::Scalar color = class_color(det.class_id);

    cv::rectangle(output,
                  cv::Rect(box.x_left, box.y_top, box.width, box.height), color,
                  4);

    std::string text;
    if (det.class_id >= 0 &&
        static_cast<size_t>(det.class_id) < class_names.size()) {
      text = class_names[static_cast<size_t>(det.class_id)];
    } else {
      text = std::to_string(det.class_id);
    }

    int baseline = 0;
    const cv::Size text_size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
    const cv::Point text_org(box.x_left + 5, box.y_top + text_size.height + 5);
    cv::putText(output, text, text_org, cv::FONT_HERSHEY_SIMPLEX, 0.7, color,
                2);
  }

  if (fps >= 0.0) {
    std::ostringstream oss;
    oss << "FPS: " << std::fixed << std::setprecision(1) << fps;
    cv::putText(output, oss.str(), cv::Point(20, 40), cv::FONT_HERSHEY_SIMPLEX,
                1.2, cv::Scalar(0, 255, 0), 2);
  }
}

void boxCxcywhToXyxyn(const cv::Mat &boxes, cv::Mat &output) {
  CV_Assert(boxes.type() == CV_32F && boxes.cols == 4);
  output.create(boxes.size(), boxes.type());

  const int num_boxes = boxes.rows;
  for (int i = 0; i < num_boxes; ++i) {
    const float *src = boxes.ptr<float>(i);
    float *dst = output.ptr<float>(i);

    const float cx = src[0];
    const float cy = src[1];
    const float hw = src[2] * 0.5F;
    const float hh = src[3] * 0.5F;

    dst[0] = cx - hw;
    dst[1] = cy - hh;
    dst[2] = cx + hw;
    dst[3] = cy + hh;
  }
}

void boxCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
  CV_Assert(boxes.type() == CV_32F && boxes.cols == 4);
  output.create(boxes.size(), boxes.type());

  const int num_boxes = boxes.rows;
  for (int i = 0; i < num_boxes; ++i) {
    const float *src = boxes.ptr<float>(i);
    float *dst = output.ptr<float>(i);

    const float cx = src[0];
    const float cy = src[1];
    const float w = src[2];
    const float h = src[3];

    dst[0] = cx - (w * 0.5F);
    dst[1] = cy - (h * 0.5F);
    dst[2] = w;
    dst[3] = h;
  }
}

} // namespace rfdetr
