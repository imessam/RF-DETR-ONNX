#pragma once

#include "detection.h"
#include "onnx_runtime.hpp"
#include <array>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace rfdetr {

// Constants (300 preserves PyTorch parity across Nano..2XL and handles 200-query Femto/Pico)
constexpr float DEFAULT_CONFIDENCE_THRESHOLD = 0.5F;
constexpr int DEFAULT_MAX_NUMBER_BOXES = 300;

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
 * @brief High-level class for RF-DETR model inference.
 *
 * Handles preprocessing, ONNX Runtime execution, postprocessing (including
 * optional instance segmentation masks), and visualization.
 */
class RFDETRModel {
public:
  /**
   * @brief Initialize the RF-DETR model.
   * @param model_path     Path to the ONNX model file.
   * @param device         Device preference ("gpu" or "cpu").
   * @param provider       Preferred execution provider filter.
   * @param trt_cache_path Optional TensorRT engine cache directory.
   */
  explicit RFDETRModel(std::string_view model_path,
                       std::string_view device = "gpu",
                       Provider provider = Provider::AUTO,
                       std::string_view trt_cache_path = "");

  /**
   * @brief Perform a warmup run to initialize GPU/TensorRT resources.
   */
  void warmup();

  /**
   * @brief Run model inference and return detections.
   * @param image                Input image in BGR format (H, W, C).
   * @param detections           Output detection results (detectiondata::Detection).
   * @param timings              Output timing information (ms).
   * @param confidence_threshold Confidence threshold for filtering.
   * @param max_number_boxes     Maximum number of boxes to return.
   *
   * @note Thread-safety: safe for concurrent calls on the same instance.
   */
  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings,
               float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD,
               int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES) const;

  /**
   * @brief Draw bounding boxes, masks, and labels on an image and save it.
   * @param image       Original image in BGR format.
   * @param detections  Detection results to visualize.
   * @param save_path   Path to save the output image (parent dirs auto-created).
   * @param class_names Optional class name lookup indexed by class_id.
   */
  static void
  saveDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 const std::string &save_path,
                 const std::vector<std::string> &class_names = {});

  [[nodiscard]] auto getActiveProvider() const -> std::string;

private:
  struct ResolvedOutputs {
    cv::Mat boxes;
    cv::Mat logits;
    cv::Mat masks;
  };

  void preprocess(const cv::Mat &image, cv::Mat &output) const;

  void postProcess(const std::vector<cv::Mat> &outputs, int origin_height,
                   int origin_width,
                   std::vector<detectiondata::Detection> &detections,
                   float confidence_threshold, int max_number_boxes) const;

  [[nodiscard]] auto resolveOutputs(const std::vector<cv::Mat> &outputs) const
      -> ResolvedOutputs;

  [[nodiscard]] static auto extractMask(const cv::Mat &masks, int det_idx,
                                        int origin_width, int origin_height)
      -> detectiondata::Mask;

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
