#include "utils.hpp"
#include <string>

namespace rfdetr {

// Knuth multiplicative hash constant (32-bit golden ratio)
constexpr uint32_t KUTHEN_HASH_MULTIPLIER = 2654435761U;
constexpr uint32_t BYTE_MASK = 0xFF;
constexpr int BYTE_SHIFT_1 = 8;
constexpr int BYTE_SHIFT_2 = 16;

// Drawing constants
constexpr double FONT_SCALE = 0.7;
constexpr int PADDING = 5;
constexpr int FPS_X = 20;
constexpr int FPS_Y = 40;
constexpr double FPS_FONT_SCALE = 1.2;
constexpr double GREEN_CHANNEL = 255.0;
constexpr int LINE_THICKNESS = 2;
constexpr int FPS_TEXT_MAX_LEN = 5;

void drawDetections(const cv::Mat &image,
                    const std::vector<detectiondata::Detection> &detections,
                    cv::Mat &output, double fps) {
  output = image.clone();

  // Derive a stable, visually distinct color per class using an integer hash.
  // Knuth multiplicative hash — no RNG, no allocation, no color flickering.
  auto class_color = [](int class_id) -> cv::Scalar {
    uint32_t hash = static_cast<uint32_t>(class_id) * KUTHEN_HASH_MULTIPLIER;
    return cv::Scalar{static_cast<double>(hash & BYTE_MASK),
                      static_cast<double>((hash >> BYTE_SHIFT_1) & BYTE_MASK),
                      static_cast<double>((hash >> BYTE_SHIFT_2) & BYTE_MASK)};
  };

  for (const auto &det : detections) {
    const auto &box = det.box;
    cv::Scalar color = class_color(det.class_id);

    cv::rectangle(output,
                  cv::Rect(box.x_left, box.y_top, box.width, box.height), color,
                  LINE_THICKNESS);

    std::string text = std::to_string(det.class_id);
    int baseline = 0;
    cv::Size text_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX,
                                         FONT_SCALE, LINE_THICKNESS, &baseline);
    cv::Point text_org(box.x_left + PADDING,
                       box.y_top + text_size.height + PADDING);
    cv::putText(output, text, text_org, cv::FONT_HERSHEY_SIMPLEX, FONT_SCALE,
                color, LINE_THICKNESS);
  }

  if (fps >= 0.0) {
    std::string fps_text =
        "FPS: " + std::to_string(fps).substr(0, FPS_TEXT_MAX_LEN);
    cv::putText(output, fps_text, cv::Point(FPS_X, FPS_Y),
                cv::FONT_HERSHEY_SIMPLEX, FPS_FONT_SCALE,
                cv::Scalar(0, GREEN_CHANNEL, 0), LINE_THICKNESS);
  }
}

auto tensor_type_to_string(ONNXTensorElementDataType type) -> const char * {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return "float";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    return "uint8";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return "int8";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    return "uint16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    return "int16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return "int32";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return "int64";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
    return "string";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    return "bool";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    return "float16";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    return "double";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    return "uint32";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    return "uint64";
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    return "bfloat16";
  default:
    return "unknown";
  }
}

auto shape_to_string(const std::vector<int64_t> &shape) -> std::string {
  std::stringstream shape_stream;
  shape_stream << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      shape_stream << ", ";
    }
    shape_stream << shape.at(i);
  }
  shape_stream << "]";
  return shape_stream.str();
}

} // namespace rfdetr
