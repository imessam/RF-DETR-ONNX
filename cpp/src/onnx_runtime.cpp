#include "onnx_runtime.hpp"
#include "logger.h"
#include "utils.hpp"
#include <algorithm>
#include <opencv2/core/cvdef.h>
#include <thread>

namespace rfdetr {

OnnxRuntimeSession::OnnxRuntimeSession(std::string_view model_path,
                                       std::string_view device,
                                       Provider try_provider)
    : _env(ORT_LOGGING_LEVEL_WARNING, "RFDETRModel"),
      _memory_info(
          // Descriptor for memory location. Creates CPU RAM info with an Arena
          // allocator. Arena pre-allocates a large pool to speed up internal
          // model operations.
          Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      _try_provider(try_provider) {

  logger::info(this->_my_name) << "Initializing ONNX Runtime session...";
  logger::info(this->_my_name) << "Model path: " << model_path;
  logger::info(this->_my_name) << "Device preference: " << device;
  logger::info(this->_my_name)
      << "Provider: " << static_cast<int>(try_provider);

  logger::info(this->_my_name) << "ORT_API_VERSION: " << ORT_API_VERSION;

  auto providers = this->_getBestProviders(device);

  {
    std::stringstream string_stream;
    string_stream << "Available providers discovered: ";
    for (size_t i = 0; i < providers.size(); ++i) {
      string_stream << ((i != 0U) ? ", " : "") << providers.at(i);
    }
    logger::info(this->_my_name) << string_stream.str();
  }

  bool success = false;
  std::string last_error;

  const int min_threads = 6;

  for (const auto &provider : providers) {
    try {
      logger::info(this->_my_name) << "Attempting to use " << provider << "...";
      Ort::SessionOptions session_options;

      // Set number of intra-op threads for parallelism
      session_options.SetIntraOpNumThreads(std::min(
          min_threads, static_cast<int>(std::thread::hardware_concurrency())));
      session_options.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_ENABLE_ALL);

      if (provider == "TensorrtExecutionProvider") {

        OrtTensorRTProviderOptions trt_options{};

        trt_options.trt_engine_cache_enable = 1;
        trt_options.trt_engine_cache_path = (this->_trt_cache_path).c_str();
        trt_options.trt_fp16_enable = 1;

        session_options.AppendExecutionProvider_TensorRT(trt_options);

      } else if (provider == "CUDAExecutionProvider") {
        OrtCUDAProviderOptions cuda_options{};
        session_options.AppendExecutionProvider_CUDA(cuda_options);
      }

      this->_session = std::make_unique<Ort::Session>(
          this->_env, model_path.data(), session_options);

      this->_active_provider = provider;
      success = true;
      logger::info(this->_my_name)
          << "Successfully initialized with " << provider;
      break;
    } catch (const Ort::Exception &e) {
      last_error = e.what();
      logger::warn(this->_my_name)
          << "Provider " << provider << " failed: " << last_error
          << ". Trying next...";
    }
  }

  if (!success) {
    logger::warn(this->_my_name)
        << "Failed to load ONNX model even with CPU fallback: " << last_error;
    throw std::runtime_error(
        "Failed to load ONNX model even with CPU fallback: " + last_error);
  }

  this->_cacheModelMetadata();
}

void OnnxRuntimeSession::_cacheModelMetadata() {
  logger::info(this->_my_name) << "Extracting model metadata...";
  try {
    // Use an Allocator to coordinate memory ownership between C++ and the
    // ONNX library. Ort::AllocatorWithDefaultOptions ensures automatic RAII
    // cleanup for metadata strings.
    Ort::AllocatorWithDefaultOptions allocator;

#if ORT_API_VERSION <= 11
    this->_input_name = this->_session->GetInputName(0, allocator);
#else
    auto input_name_allocated =
        this->_session->GetInputNameAllocated(0, allocator);
    this->_input_name = input_name_allocated.get();
#endif

    auto input_type_info = this->_session->GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    this->_input_shape = input_tensor_info.GetShape();
    this->_input_type = input_tensor_info.GetElementType();
    auto input_type = this->_input_type;

    logger::info(this->_my_name) << "Input metadata:";
    logger::info(this->_my_name) << "  - Name:  " << this->_input_name;
    logger::info(this->_my_name)
        << "  - Shape: " << shape_to_string(this->_input_shape);
    logger::info(this->_my_name)
        << "  - Type:  " << tensor_type_to_string(input_type);

    // Output metadata
    this->_num_outputs = this->_session->GetOutputCount();
    this->_output_names.clear();
    this->_output_name_ptrs.clear();
    this->_output_names.reserve(this->_num_outputs);
    this->_output_name_ptrs.reserve(this->_num_outputs);

    logger::info(this->_my_name)
        << "Output metadata (" << this->_num_outputs << " outputs):";

    for (size_t i = 0; i < this->_num_outputs; ++i) {
#if ORT_API_VERSION <= 11
      std::string name = this->_session->GetOutputName(i, allocator);
#else
      auto output_name_allocated =
          this->_session->GetOutputNameAllocated(i, allocator);
      std::string name = output_name_allocated.get();
#endif
      this->_output_names.emplace_back(name);

      auto output_type_info = this->_session->GetOutputTypeInfo(i);
      auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
      auto shape = output_tensor_info.GetShape();
      auto type = output_tensor_info.GetElementType();

      logger::info(this->_my_name) << "  Output " << i << ":";
      logger::info(this->_my_name) << "    - Name:  " << name;
      logger::info(this->_my_name) << "    - Shape: " << shape_to_string(shape);
      logger::info(this->_my_name)
          << "    - Type:  " << tensor_type_to_string(type);
    }

    // Re-build pointers from the strings we now own in this->_output_names
    for (const auto &name : this->_output_names) {
      this->_output_name_ptrs.push_back(name.c_str());
    }

    logger::info(this->_my_name) << "ONNX Runtime session ready.";

  } catch (const Ort::Exception &e) {
    logger::err(this->_my_name)
        << "Error during model metadata extraction: " << e.what();
    throw std::runtime_error(
        std::string("Error during model metadata extraction: ") + e.what());
  }
}

void OnnxRuntimeSession::warmup() {
  if (this->_active_provider == "TensorrtExecutionProvider" ||
      this->_active_provider == "CUDAExecutionProvider") {
    logger::info(this->_my_name) << "Warming up GPU...";

    int64_t total_size = 1;
    for (auto dim : this->_input_shape) {
      total_size *= dim;
    }

    std::vector<float> dummy_f32(total_size, 0.0F);
    std::vector<uint16_t> fp16_buf; // populated by createInputTensor if needed
    Ort::Value dummy_tensor = this->_createInputTensor(
        dummy_f32.data(), dummy_f32.size(), this->_input_shape, fp16_buf);

    const std::array<const char *, 1> input_names = {this->_input_name.c_str()};
    this->_session->Run(Ort::RunOptions{nullptr}, input_names.data(),
                        &dummy_tensor, 1, this->_output_name_ptrs.data(),
                        this->_num_outputs);

    logger::info(this->_my_name) << "Warmup complete.";
  }
}

void OnnxRuntimeSession::run(const cv::Mat &input_data,
                             std::vector<cv::Mat> &outputs) {
  // Thread-safety: Ort::Session::Run() is documented as thread-safe for
  // concurrent calls on the same Session object. All variables below are
  // per-call locals; the only shared state (env_, session_, memory_info_,
  // input_name_, output_names_, output_name_ptrs_) is read-only after
  // construction.

  // Only clone if not continuous (avoid redundant copy)
  const cv::Mat &input =
      input_data.isContinuous() ? input_data : input_data.clone();

  // Create ONNX tensor from OpenCV Mat
  // NOLINTBEGIN
  std::vector<int64_t> input_tensor_shape = {
      1,             // batch size
      input.size[1], // channels
      input.size[2], // height
      input.size[3]  // width
  };
  // NOLINTEND

  // Build the input tensor, converting fp16 if the model requires it.
  // Wraps external memory (cv::Mat) as an ONNX tensor.
  // memory_info_ tells ORT that 'input.ptr' resides in CPU RAM, enabling
  // zero-copy.
  std::vector<uint16_t> fp16_buf;
  Ort::Value input_tensor = this->_createInputTensor(
      input.ptr<float>(), input.total(), input_tensor_shape, fp16_buf);

  // Prepare input names
  const std::array<const char *, 1> input_names = {this->_input_name.c_str()};

  // Run inference — output_name_ptrs_ is cached after construction; no
  // per-call alloc.
  auto output_tensors = this->_session->Run(
      Ort::RunOptions{nullptr}, input_names.data(), &input_tensor, 1,
      this->_output_name_ptrs.data(), this->_num_outputs);

  // Convert each output tensor to a cv::Mat that owns its data.
  outputs.clear();
  outputs.reserve(this->_num_outputs);

  for (auto &tensor : output_tensors) {
    auto tensor_info = tensor.GetTensorTypeAndShapeInfo();
    auto shape = tensor_info.GetShape();
    auto *tensor_data = tensor.GetTensorMutableData<float>();

    // ONNX shape is int64; cv::Mat dims require int
    std::vector<int> cv_shape;
    cv_shape.reserve(shape.size());
    for (auto dim : shape) {
      cv_shape.push_back(static_cast<int>(dim));
    }

    // Create a view and then clone it to take ownership and ensure thread
    // safety. Cloning ensures the cv::Mat owns its buffer, allowing the
    // model's internal output_tensors to be safely destroyed.
    outputs.push_back(cv::Mat(cv_shape, CV_32F, tensor_data).clone());
  }
}

auto OnnxRuntimeSession::_createInputTensor(const float *data_f32,
                                            size_t element_count,
                                            const std::vector<int64_t> &shape,
                                            std::vector<uint16_t> &fp16_buf)
    -> Ort::Value {

  if (this->_input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    // Convert float32 → float16 (IEEE 754 half-precision) using OpenCV
    // utility. cv::convertFp16 is typically SIMD-optimized and handles edge
    // cases correctly.
    // NOLINTBEGIN
    cv::Mat src(1, static_cast<int>(element_count), CV_32F,
                const_cast<float *>(data_f32));
    // NOLINTEND

    cv::Mat dst;
    // cv::convertFp16(src, dst);
    src.convertTo(dst, CV_16F);

    fp16_buf.assign(dst.ptr<uint16_t>(), std::next(dst.ptr<uint16_t>()));

    // Use the non-typed ORT overload that accepts a raw void* buffer and an
    // explicit element-type enum — the only correct way to create fp16
    // tensors.
    return Ort::Value::CreateTensor(
        this->_memory_info, static_cast<void *>(fp16_buf.data()),
        fp16_buf.size() * sizeof(uint16_t), shape.data(), shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  }

  // Default: float32 — wrap the caller's buffer directly (zero-copy).
  // NOLINTBEGIN
  return Ort::Value::CreateTensor<float>(
      this->_memory_info, const_cast<float *>(data_f32), element_count,
      shape.data(), shape.size());
  // NOLINTEND
}

auto OnnxRuntimeSession::getInputShape() const -> std::vector<int64_t> {
  return this->_input_shape;
}

auto OnnxRuntimeSession::getInputName() const -> std::string {
  return this->_input_name;
}

auto OnnxRuntimeSession::_getBestProviders(std::string_view device)
    -> std::vector<std::string> {
  auto available_providers = Ort::GetAvailableProviders();
  std::vector<std::string> providers;

  auto add_if_available = [&](const std::string &name) -> void {
    if (std::ranges::find(available_providers, name) !=
        available_providers.end()) {
      providers.push_back(name);
    }
  };

  if (device == "gpu") {
    if (this->_try_provider == Provider::TensorRT ||
        this->_try_provider == Provider::AUTO) {
      add_if_available("TensorrtExecutionProvider");
    }
    if (this->_try_provider == Provider::CUDA ||
        this->_try_provider == Provider::AUTO) {
      add_if_available("CUDAExecutionProvider");
    }
  }

  providers.emplace_back("CPUExecutionProvider");
  return providers;
}

} // namespace rfdetr
