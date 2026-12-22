#pragma once

#include <cstdint>
#include <memory>
#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#define STRING(x) #x
#define XSTRING(x) STRING(x)

namespace rfdetr {

/**
 * @brief Enum for ONNX Runtime execution providers.
 */
enum class Provider : std::uint8_t {
  AUTO = 0,
  TensorRT = 1,
  CUDA = 2,
  CPU = 3,
};

/**
 * @brief Wrapper class for ONNX Runtime session management.
 *
 * Handles model loading, execution provider selection, and inference execution.
 * Uses RAII for automatic resource management.
 */
class OnnxRuntimeSession {
public:
  /**
   * @brief Initialize ONNX Runtime session with the best available provider.
   * @param model_path Path to the ONNX model file.
   * @param device     Device preference ("gpu" or "cpu").
   * @throws std::runtime_error if model loading fails.
   */
  explicit OnnxRuntimeSession(std::string_view model_path,
                              std::string_view device = "gpu",
                              Provider provider = Provider::AUTO);

  /**
   * @brief Run inference on input data.
   * @param input_data Input image tensor (1, C, H, W).
   * @param outputs    Output tensors from the model.
   */
  void run(const cv::Mat &input_data, std::vector<cv::Mat> &outputs);

  /**
   * @brief Get the expected input shape of the model.
   * @return Vector containing input dimensions [batch, channels, height,
   * width].
   */
  [[nodiscard]] auto getInputShape() const -> std::vector<int64_t>;

  /**
   * @brief Perform a warmup run to initialize GPU/TensorRT resources.
   *
   * Highly recommended for GPU providers to avoid latency spikes on the first
   * inference.
   */
  void warmup();

  /**
   * @brief Get the name of the input tensor.
   * @return Input tensor name.
   */
  [[nodiscard]] auto getInputName() const -> std::string;

private:
  /**
   * @brief Determine the best available execution providers.
   * @param device Device preference ("gpu" or "cpu").
   * @return List of provider names in priority order.
   */
  [[nodiscard]] auto _getBestProviders(std::string_view device)
      -> std::vector<std::string>;

  /**
   * @brief Read and cache model input/output metadata from the session.
   * @throws std::runtime_error on ONNX metadata extraction failure.
   */
  void _cacheModelMetadata();

  /**
   * @brief Create an input Ort::Value with the correct element type.
   *
   * Dispatches to CreateTensor<float> or CreateTensor<uint16_t> (fp16)
   * depending on what the model declared.
   *
   * @param data_f32  Source data always provided as float32.
   *                  For fp16 models the data is converted internally.
   * @param shape     Tensor shape.
   * @param fp16_buf  Buffer that owns the converted fp16 data (when needed).
   * @return Ort::Value ready for Session::Run().
   */
  [[nodiscard]] auto _createInputTensor(const float *data_f32,
                                        size_t element_count,
                                        const std::vector<int64_t> &shape,
                                        std::vector<uint16_t> &fp16_buf)
      -> Ort::Value;

  std::string _my_name = "OnnxRuntimeSession";

  Ort::Env _env;
  std::unique_ptr<Ort::Session> _session;
  Ort::MemoryInfo _memory_info;

  Provider _try_provider;
  std::string _active_provider;

  std::vector<int64_t> _input_shape;
  std::string _input_name;
  ONNXTensorElementDataType _input_type{ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT};

  // output_names_ owns the string data; output_name_ptrs_ holds non-owning
  // raw pointers into those strings for zero-alloc passing to Session::Run().
  std::vector<std::string> _output_names;
  std::vector<const char *> _output_name_ptrs;
  size_t _num_outputs{};

  std::string _source_root = XSTRING(SOURCE_ROOT_RFDETR);

  std::string _trt_cache_path = this->_source_root + "/models/trt_engines";
};

} // namespace rfdetr
