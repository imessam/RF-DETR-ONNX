#pragma once

#include "detection.h"
#include <cstdint>
#include <expected>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace rfdetr {

/**
 * @brief Error codes returned by RfdetrUtils and RFDETRModel.
 */
enum class RfdetrError : std::uint8_t {
  ModelInitFailed,
  InvalidModelMetadata,
  WarmupFailed,
  EmptyImage,
  PreprocessFailed,
  InferenceFailed,
  InvalidOutputs,
  PostprocessFailed,
  SaveFailed
};

/**
 * @brief Class wrapper for RF-DETR box geometry and visualization utilities.
 */
class RfdetrUtils {
public:
  [[nodiscard]] static constexpr auto errorToString(RfdetrError error) noexcept
      -> std::string_view {
    switch (error) {
    case RfdetrError::ModelInitFailed:
      return "Failed to initialize RF-DETR model";
    case RfdetrError::InvalidModelMetadata:
      return "Invalid RF-DETR model input metadata";
    case RfdetrError::WarmupFailed:
      return "RF-DETR warmup failed";
    case RfdetrError::EmptyImage:
      return "Input image is empty";
    case RfdetrError::PreprocessFailed:
      return "RF-DETR preprocessing failed";
    case RfdetrError::InferenceFailed:
      return "RF-DETR inference failed";
    case RfdetrError::InvalidOutputs:
      return "Invalid RF-DETR output tensors";
    case RfdetrError::PostprocessFailed:
      return "RF-DETR postprocessing failed";
    case RfdetrError::SaveFailed:
      return "Failed to save annotated image";
    }
    return "Unknown RF-DETR error";
  }

  /**
   * @brief Convert bounding boxes from cxcywh to normalized xyxy format.
   */
  [[nodiscard]] static auto boxCxcywhToXyxyn(const cv::Mat &boxes)
      -> std::expected<cv::Mat, RfdetrError>;

  /**
   * @brief Convert bounding boxes from cxcywh to xywh format.
   */
  [[nodiscard]] static auto boxCxcywhToXywh(const cv::Mat &boxes)
      -> std::expected<cv::Mat, RfdetrError>;

  /**
   * @brief Draw bounding boxes, optional masks, and class labels onto a copy
   * of @p image.
   */
  [[nodiscard]] static auto drawDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections,
      double fps = -1.0, const std::vector<std::string> &class_names = {})
      -> std::expected<cv::Mat, RfdetrError>;

  /**
   * @brief Draw detections onto @p image and save to @p save_path.
   */
  [[nodiscard]] static auto saveDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections,
      std::string_view save_path,
      const std::vector<std::string> &class_names = {})
      -> std::expected<void, RfdetrError>;

private:
  [[nodiscard]] static auto classColor(int class_id) -> cv::Scalar;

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

} // namespace rfdetr
