#pragma once

#include "detection.h"
#include "onnx_runtime.hpp"
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace rfdetr {

// Constants
constexpr float DEFAULT_CONFIDENCE_THRESHOLD = 0.5F;
constexpr int DEFAULT_MAX_NUMBER_BOXES = 100;

/**
 * @brief Structure to hold timing information.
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
 * Handles the complete inference pipeline including preprocessing,
 * model execution, and postprocessing with visualization.
 */
class RFDETRModel {
public:
  /**
   * @brief Initialize the RF-DETR model.
   * @param model_path Path to the ONNX model file.
   * @param device     Device preference ("gpu" or "cpu").
   */
  explicit RFDETRModel(std::string_view model_path,
                       std::string_view device = "gpu");

  /**
   * @brief Perform a warmup run to initialize GPU/TensorRT resources.
   */
  void warmup();

  /**
   * @brief Run model inference and return detections.
   * @param image                Input image in BGR format (H, W, C).
   * @param detections           Output detection results.
   * @param timings              Output timing information.
   * @param confidence_threshold Confidence threshold for filtering.
   * @param max_number_boxes     Maximum number of boxes to return.
   *
   * @note Thread-safety: this method is safe to call concurrently from multiple
   * threads on the same RFDETRModel instance. Each call allocates its own
   * preprocessing buffer, and Ort::Session::Run() is documented as thread-safe.
   */
  void predict(const cv::Mat &image,
               std::vector<detectiondata::Detection> &detections,
               Timings &timings,
               float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD,
               int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES);

  /**
   * @brief Draw bounding boxes, masks and labels on image and save.
   * @param image     Original image in BGR format.
   * @param detections Detection results to visualize.
   * @param save_path Path to save the output image.
   */
  static void
  saveDetections(const cv::Mat &image,
                 const std::vector<detectiondata::Detection> &detections,
                 const std::string &save_path);

private:
  /**
   * @brief Preprocess the input image for inference.
   * @param image  Input image in BGR format (H, W, C).
   * @param output Preprocessed image batch (1, C, H, W).
   */
  void _preprocess(const cv::Mat &image, cv::Mat &output);

  /**
   * @brief Post-process model outputs to extract detections.
   * @param outputs              Raw model outputs.
   * @param origin_height        Original image height.
   * @param origin_width         Original image width.
   * @param detections           Output detection results.
   * @param confidence_threshold Confidence threshold for filtering.
   * @param max_number_boxes     Maximum number of boxes to return.
   */
  static void _postProcess(const std::vector<cv::Mat> &outputs,
                           int origin_height, int origin_width,
                           std::vector<detectiondata::Detection> &detections,
                           float confidence_threshold, int max_number_boxes);

  std::string _my_name = "RFDETRModel";

  std::unique_ptr<OnnxRuntimeSession> _ort_session;
  int _input_height;
  int _input_width;

  static constexpr std::array<float, 3> MEANS = {0.485F, 0.456F, 0.406F};
  static constexpr std::array<float, 3> STDS = {0.229F, 0.224F, 0.225F};
};

} // namespace rfdetr
