#pragma once

#include <cstdint>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace rfdetr {

/**
 * @brief Preferred ONNX Runtime execution provider filter.
 */
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };

/**
 * @brief Parse a provider string ("auto", "tensorrt", "cuda", "cpu").
 * @throws std::invalid_argument on unrecognized value.
 */
[[nodiscard]] auto providerFromString(std::string_view provider) -> Provider;

/**
 * @brief Convert a Provider enum value to its lowercase name.
 */
[[nodiscard]] auto providerToString(Provider provider) -> std::string_view;

/**
 * @brief Convert ONNX element type enum to a human-readable name.
 */
[[nodiscard]] auto tensor_type_to_string(ONNXTensorElementDataType type)
    -> const char *;

/**
 * @brief Format a tensor shape vector as "[d0, d1, ...]".
 */
[[nodiscard]] auto shape_to_string(const std::vector<int64_t> &shape)
    -> std::string;

/**
 * @brief Wrapper class for managing an ONNX Runtime inference session.
 *
 * Supports automatic execution provider selection (TensorRT, CUDA, CPU),
 * optional TensorRT FP16 engine caching, dynamic-batch safe warmup, and
 * memory-safe IEEE-754 FP16 input/output conversion.
 */
class OnnxRuntimeSession {
public:
  /**
   * @brief Initialize an ONNX Runtime session.
   * @param model_path     Path to the ONNX model file.
   * @param device         Device preference ("gpu" or "cpu").
   * @param try_provider   Preferred execution provider filter.
   * @param trt_cache_path Optional TensorRT engine cache directory.
   */
  explicit OnnxRuntimeSession(std::string_view model_path,
                              std::string_view device = "gpu",
                              Provider try_provider = Provider::AUTO,
                              std::string_view trt_cache_path = "");

  /**
   * @brief Perform a warmup run on GPU/TensorRT execution providers.
   */
  void warmup();

  /**
   * @brief Run inference and return owning CV_32F output matrices.
   * @param input_data 4D CV_32F NCHW input tensor.
   * @param outputs    Vector populated with owning CV_32F output mats.
   *
   * @note Thread-safe for concurrent calls on the same session instance.
   */
  void run(const cv::Mat &input_data, std::vector<cv::Mat> &outputs);

  [[nodiscard]] auto getInputShape() const -> std::vector<int64_t>;
  [[nodiscard]] auto getInputName() const -> std::string;
  [[nodiscard]] auto getOutputNames() const -> const std::vector<std::string> &;
  [[nodiscard]] auto getActiveProvider() const -> std::string;

private:
  [[nodiscard]] auto getBestProviders(std::string_view device) const
      -> std::vector<std::string>;

  void cacheModelMetadata();

  [[nodiscard]] auto createInputTensor(const float *data_f32,
                                       size_t element_count,
                                       const std::vector<int64_t> &shape,
                                       std::vector<uint16_t> &fp16_buf) const
      -> Ort::Value;

  std::string my_name_ = "OnnxRuntimeSession";
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_;

  Provider try_provider_{Provider::AUTO};
  std::string trt_cache_path_;
  std::string active_provider_;

  std::vector<int64_t> input_shape_;
  std::string input_name_;
  ONNXTensorElementDataType input_type_{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  // output_names_ owns the strings; output_name_ptrs_ holds non-owning
  // pointers into those strings for zero-alloc Session::Run().
  std::vector<std::string> output_names_;
  std::vector<const char *> output_name_ptrs_;
  size_t num_outputs_{0};
};

} // namespace rfdetr
