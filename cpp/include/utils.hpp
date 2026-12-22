#pragma once

#include "detection.h"
#include "onnxruntime_c_api.h"
#include <opencv2/opencv.hpp>
#include <vector>

namespace rfdetr {

/**
 * @brief Draw bounding boxes and class labels onto an image.
 * @param image     Source image in BGR format (not modified).
 * @param detections Detection results to visualize.
 * @param output    Destination image (will be a clone of image with overlays).
 * @param fps       Optional FPS overlay; pass a negative value to skip.
 */
void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output, double fps = -1.0);

auto tensor_type_to_string(ONNXTensorElementDataType type) -> const char *;

auto shape_to_string(const std::vector<int64_t> &shape) -> std::string;

} // namespace rfdetr
