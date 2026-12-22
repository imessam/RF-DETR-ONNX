#include "utils.hpp"
#include <iomanip>
#include <sstream>
#include <string>

namespace rfdetr {

void drawDetections(const cv::Mat &image,
                    const std::vector<Detection> &detections, cv::Mat &output,
                    double fps) {
  output = image.clone();

  // Derive a stable, visually distinct color per class using an integer hash.
  // Knuth multiplicative hash — no RNG, no allocation, no color flickering.
  auto class_color = [](int id) -> cv::Scalar {
    uint32_t h = static_cast<uint32_t>(id) * 2654435761u;
    return cv::Scalar((h & 0xFF), ((h >> 8) & 0xFF), ((h >> 16) & 0xFF));
  };

  // Alpha-blend segmentation masks onto the image if any detection has a mask
  cv::Mat overlay;
  bool has_masks = false;
  for (const auto &det : detections) {
    if (!det.mask.empty() && det.mask.size() == output.size()) {
      if (!has_masks) {
        overlay = output.clone();
        has_masks = true;
      }
      overlay.setTo(class_color(det.label), det.mask);
    }
  }
  if (has_masks) {
    constexpr double alpha = 0.5;
    cv::addWeighted(overlay, alpha, output, 1.0 - alpha, 0.0, output);
  }

  for (const auto &det : detections) {
    const auto &box = det.unnormalizedBox;
    cv::Scalar color = class_color(det.label);

    cv::rectangle(output,
                  cv::Rect(static_cast<int>(box.x), static_cast<int>(box.y),
                           static_cast<int>(box.width),
                           static_cast<int>(box.height)),
                  color, 4);

    std::string text = std::to_string(det.label);
    int baseline = 0;
    cv::Size text_size =
        cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
    cv::Point text_org(static_cast<int>(box.x) + 5,
                       static_cast<int>(box.y) + text_size.height + 5);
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

  int num_boxes = boxes.rows;
  for (int i = 0; i < num_boxes; ++i) {
    const float *src = boxes.ptr<float>(i);
    float *dst = output.ptr<float>(i);

    float cx = src[0];
    float cy = src[1];
    float hw = src[2] * 0.5f;
    float hh = src[3] * 0.5f;

    dst[0] = cx - hw; // xmin
    dst[1] = cy - hh; // ymin
    dst[2] = cx + hw; // xmax
    dst[3] = cy + hh; // ymax
  }
}

void boxCxcywhToXywh(const cv::Mat &boxes, cv::Mat &output) {
  CV_Assert(boxes.type() == CV_32F && boxes.cols == 4);
  output.create(boxes.size(), boxes.type());

  int num_boxes = boxes.rows;
  for (int i = 0; i < num_boxes; ++i) {
    const float *src = boxes.ptr<float>(i);
    float *dst = output.ptr<float>(i);

    float cx = src[0];
    float cy = src[1];
    float w = src[2];
    float h = src[3];

    dst[0] = cx - w * 0.5f; // x_left
    dst[1] = cy - h * 0.5f; // y_top
    dst[2] = w;
    dst[3] = h;
  }
}

} // namespace rfdetr
