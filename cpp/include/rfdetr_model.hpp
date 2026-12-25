#pragma once

#include "detection.h"
#include "onnx_runtime.hpp"
#include "utils.hpp"
#include <array>
#include <expected>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace rfdetr {

/**
 * @brief Structure to hold per-stage latency measurements in milliseconds.
 */
struct Timings {
  float preprocess = 0.0F;
  float ort_run = 0.0F;
  float postprocess = 0.0F;
  float total = 0.0F;
};

/**
 * @brief Value returned by RFDETRModel::predict().
 */
struct PredictionResult {
  std::vector<detectiondata::Detection> detections;
  Timings timings;
};

/**
 * @brief High-level class for RF-DETR model inference.
 *
 * Uses C++23 std::expected with RfdetrError for all fallible operations, zero
 * exceptions in the public API, and zero mutable output parameters.
 */
class RFDETRModel {
private:
  struct PrivateTag {};

  struct ResolvedOutputs {
    cv::Mat boxes;
    cv::Mat logits;
    cv::Mat masks;
  };

public:
  static constexpr float DEFAULT_CONFIDENCE_THRESHOLD = 0.5F;
  static constexpr int DEFAULT_MAX_NUMBER_BOXES = 300;

  explicit RFDETRModel(PrivateTag /*tag*/);

  [[nodiscard]] static auto create(std::string_view model_path,
                                   std::string_view device = "gpu",
                                   Provider provider = Provider::AUTO,
                                   std::string_view trt_cache_path = "")
      -> std::expected<std::unique_ptr<RFDETRModel>, RfdetrError>;

  [[nodiscard]] auto warmup() -> std::expected<void, RfdetrError>;

  [[nodiscard]] auto predict(
      const cv::Mat &image,
      float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD,
      int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES) const
      -> std::expected<PredictionResult, RfdetrError>;

  [[nodiscard]] static auto saveDetections(
      const cv::Mat &image,
      const std::vector<detectiondata::Detection> &detections,
      std::string_view save_path,
      const std::vector<std::string> &class_names = {})
      -> std::expected<void, RfdetrError>;

  [[nodiscard]] auto getActiveProvider() const -> std::string;

private:
  [[nodiscard]] auto init(std::string_view model_path, std::string_view device,
                          Provider provider, std::string_view trt_cache_path)
      -> std::expected<void, RfdetrError>;

  [[nodiscard]] auto preprocess(const cv::Mat &image) const
      -> std::expected<cv::Mat, RfdetrError>;

  [[nodiscard]] auto postProcess(const std::vector<cv::Mat> &outputs,
                                 int origin_height, int origin_width,
                                 float confidence_threshold,
                                 int max_number_boxes) const
      -> std::expected<std::vector<detectiondata::Detection>, RfdetrError>;

  [[nodiscard]] auto resolveOutputs(const std::vector<cv::Mat> &outputs) const
      -> std::expected<ResolvedOutputs, RfdetrError>;

  [[nodiscard]] static auto extractMask(const cv::Mat &masks, int det_idx,
                                        int origin_width, int origin_height)
      -> detectiondata::Mask;

  [[nodiscard]] static auto toLowerAscii(std::string_view input) -> std::string;

  std::string my_name_ = "RFDETRModel";
  std::unique_ptr<OnnxRuntimeSession> ort_session_;
  int input_channels_{3};
  int input_height_{0};
  int input_width_{0};

  static constexpr std::array<float, 3> MEANS = {0.485F, 0.456F, 0.406F};
  static constexpr std::array<float, 3> STDS = {0.229F, 0.224F, 0.225F};
  static constexpr double PIXEL_MAX_DOUBLE = 255.0;
  static constexpr float PIXEL_MAX_FLOAT = 255.0F;
  static constexpr float SIGMOID_CLAMP = 88.0F;
  static constexpr float HALF = 0.5F;
  static constexpr double MASK_THRESHOLD_MAX = 255.0;
  static constexpr size_t RGB_CHANNELS = 3U;
  static constexpr size_t BOX_COORDS = 4U;
  static constexpr size_t TENSOR_DIMS_4D = 4U;
  static constexpr size_t MASK_DIMS_2D = 2U;
};

} // namespace rfdetr
