#include "onnx_runtime.hpp"
#include "logger.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace rfdetr {

namespace {

// Process-wide Ort::Env singleton as recommended by ONNX Runtime documentation.
auto sharedOrtEnv() -> Ort::Env & {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "RFDETRModel");
  return env;
}

auto toLowerAscii(std::string_view text) -> std::string {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char chr) {
    return static_cast<char>(std::tolower(chr));
  });
  return out;
}

} // namespace

auto providerFromString(std::string_view provider) -> Provider {
  const std::string lower = toLowerAscii(provider);
  if (lower == "auto" || lower.empty()) {
    return Provider::AUTO;
  }
  if (lower == "tensorrt" || lower == "trt") {
    return Provider::TensorRT;
  }
  if (lower == "cuda") {
    return Provider::CUDA;
  }
  if (lower == "cpu") {
    return Provider::CPU;
  }
  throw std::invalid_argument("Unsupported provider '" + std::string(provider) +
                              "'. Expected 'auto', 'tensorrt', 'cuda', or 'cpu'.");
}

auto providerToString(Provider provider) -> std::string_view {
  switch (provider) {
  case Provider::AUTO:
    return "auto";
  case Provider::TensorRT:
    return "tensorrt";
  case Provider::CUDA:
    return "cuda";
  case Provider::CPU:
    return "cpu";
  }
  return "auto";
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
  std::ostringstream stream;
  stream << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      stream << ", ";
    }
    stream << shape[i];
  }
  stream << "]";
  return stream.str();
}

OnnxRuntimeSession::OnnxRuntimeSession(std::string_view model_path,
                                       std::string_view device,
                                       Provider try_provider,
                                       std::string_view trt_cache_path)
    : memory_info_(
          Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      try_provider_(try_provider), trt_cache_path_(trt_cache_path) {

  logger::info(my_name_) << "Initializing ONNX Runtime session...";
  logger::info(my_name_) << "Model path: " << model_path;
  logger::info(my_name_) << "Device preference: " << device;
  logger::info(my_name_) << "Provider filter: " << providerToString(try_provider_);
  logger::info(my_name_) << "ORT_API_VERSION: " << ORT_API_VERSION;

  const auto providers = getBestProviders(device);
  {
    std::ostringstream stream;
    stream << "Available providers discovered: ";
    for (size_t i = 0; i < providers.size(); ++i) {
      stream << (i != 0U ? ", " : "") << providers[i];
    }
    logger::info(my_name_) << stream.str();
  }

  const std::string model_path_str(model_path);
  bool success = false;
  std::string last_error;
  auto &env = sharedOrtEnv();
  const unsigned int hw_threads = std::thread::hardware_concurrency();

  for (const auto &provider : providers) {
    try {
      logger::info(my_name_) << "Attempting to use " << provider << "...";
      Ort::SessionOptions session_options;

      if (hw_threads > 0) {
        session_options.SetIntraOpNumThreads(static_cast<int>(hw_threads));
      }
      session_options.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_ENABLE_ALL);

      if (provider == "TensorrtExecutionProvider") {
        OrtTensorRTProviderOptions trt_options{};
        trt_options.trt_fp16_enable = 1;
        if (!trt_cache_path_.empty()) {
          std::filesystem::create_directories(trt_cache_path_);
          trt_options.trt_engine_cache_enable = 1;
          trt_options.trt_engine_cache_path = trt_cache_path_.c_str();
        }
        session_options.AppendExecutionProvider_TensorRT(trt_options);
      } else if (provider == "CUDAExecutionProvider") {
        OrtCUDAProviderOptions cuda_options{};
        session_options.AppendExecutionProvider_CUDA(cuda_options);
      }

      session_ = std::make_unique<Ort::Session>(env, model_path_str.c_str(),
                                                session_options);
      active_provider_ = provider;
      success = true;
      logger::info(my_name_) << "Successfully initialized with " << provider;
      break;
    } catch (const Ort::Exception &e) {
      last_error = e.what();
      logger::warn(my_name_)
          << "Provider " << provider << " failed: " << last_error
          << ". Trying next...";
    }
  }

  if (!success) {
    logger::err(my_name_)
        << "Failed to load ONNX model even with CPU fallback: " << last_error;
    throw std::runtime_error(
        "Failed to load ONNX model even with CPU fallback: " + last_error);
  }

  cacheModelMetadata();
}

void OnnxRuntimeSession::cacheModelMetadata() {
  logger::info(my_name_) << "Extracting model metadata...";
  try {
    Ort::AllocatorWithDefaultOptions allocator;

#if ORT_API_VERSION <= 11
    input_name_ = session_->GetInputName(0, allocator);
#else
    auto input_name_allocated = session_->GetInputNameAllocated(0, allocator);
    input_name_ = input_name_allocated.get();
#endif

    auto input_type_info = session_->GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    input_shape_ = input_tensor_info.GetShape();
    input_type_ = input_tensor_info.GetElementType();

    logger::info(my_name_) << "Input metadata:";
    logger::info(my_name_) << "  - Name:  " << input_name_;
    logger::info(my_name_) << "  - Shape: " << shape_to_string(input_shape_);
    logger::info(my_name_)
        << "  - Type:  " << tensor_type_to_string(input_type_);

    num_outputs_ = session_->GetOutputCount();
    output_names_.clear();
    output_name_ptrs_.clear();
    output_names_.reserve(num_outputs_);
    output_name_ptrs_.reserve(num_outputs_);

    logger::info(my_name_)
        << "Output metadata (" << num_outputs_ << " outputs):";

    for (size_t i = 0; i < num_outputs_; ++i) {
#if ORT_API_VERSION <= 11
      std::string name = session_->GetOutputName(i, allocator);
#else
      auto output_name_allocated =
          session_->GetOutputNameAllocated(i, allocator);
      std::string name = output_name_allocated.get();
#endif
      output_names_.emplace_back(name);

      auto output_type_info = session_->GetOutputTypeInfo(i);
      auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
      auto shape = output_tensor_info.GetShape();
      auto type = output_tensor_info.GetElementType();

      logger::info(my_name_) << "  Output " << i << ":";
      logger::info(my_name_) << "    - Name:  " << name;
      logger::info(my_name_) << "    - Shape: " << shape_to_string(shape);
      logger::info(my_name_) << "    - Type:  " << tensor_type_to_string(type);
    }

    for (const auto &name : output_names_) {
      output_name_ptrs_.push_back(name.c_str());
    }

    logger::info(my_name_) << "ONNX Runtime session ready.";
  } catch (const Ort::Exception &e) {
    logger::err(my_name_)
        << "Error during model metadata extraction: " << e.what();
    throw std::runtime_error(
        std::string("Error during model metadata extraction: ") + e.what());
  }
}

void OnnxRuntimeSession::warmup() {
  if (active_provider_ == "TensorrtExecutionProvider" ||
      active_provider_ == "CUDAExecutionProvider") {
    std::vector<int64_t> warmup_shape = input_shape_;
    for (auto &dim : warmup_shape) {
      if (dim <= 0) {
        dim = 1;
      }
    }
    if (warmup_shape.size() != 4 || warmup_shape[2] <= 1 ||
        warmup_shape[3] <= 1) {
      logger::warn(my_name_)
          << "Skipping GPU warmup for dynamic/unsupported shape: "
          << shape_to_string(input_shape_);
      return;
    }

    logger::info(my_name_) << "Warming up GPU...";

    size_t total_size = 1;
    for (auto dim : warmup_shape) {
      total_size *= static_cast<size_t>(dim);
    }

    std::vector<float> dummy_f32(total_size, 0.0F);
    std::vector<uint16_t> fp16_buf;
    Ort::Value dummy_tensor = createInputTensor(
        dummy_f32.data(), dummy_f32.size(), warmup_shape, fp16_buf);

    const std::array<const char *, 1> input_names = {input_name_.c_str()};
    session_->Run(Ort::RunOptions{nullptr}, input_names.data(), &dummy_tensor,
                  1, output_name_ptrs_.data(), num_outputs_);

    logger::info(my_name_) << "Warmup complete.";
  }
}

void OnnxRuntimeSession::run(const cv::Mat &input_data,
                             std::vector<cv::Mat> &outputs) {
  if (input_data.dims != 4 || input_data.type() != CV_32F) {
    throw std::invalid_argument(
        "OnnxRuntimeSession::run expects a 4D CV_32F NCHW input tensor");
  }

  cv::Mat input = input_data.isContinuous() ? input_data : input_data.clone();

  std::vector<int64_t> input_tensor_shape = {
      input.size[0], input.size[1], input.size[2], input.size[3]};

  std::vector<uint16_t> fp16_buf;
  Ort::Value input_tensor = createInputTensor(input.ptr<float>(), input.total(),
                                              input_tensor_shape, fp16_buf);

  const std::array<const char *, 1> input_names = {input_name_.c_str()};

  auto output_tensors = session_->Run(
      Ort::RunOptions{nullptr}, input_names.data(), &input_tensor, 1,
      output_name_ptrs_.data(), num_outputs_);

  // Convert each output tensor to an owning CV_32F cv::Mat, safely converting
  // IEEE-754 FLOAT16 outputs without buffer over-read.
  outputs.clear();
  outputs.reserve(num_outputs_);

  for (size_t i = 0; i < output_tensors.size(); ++i) {
    auto tensor_info = output_tensors[i].GetTensorTypeAndShapeInfo();
    auto shape = tensor_info.GetShape();
    auto elem_type = tensor_info.GetElementType();
    size_t elem_count = tensor_info.GetElementCount();

    std::vector<int> cv_shape;
    cv_shape.reserve(shape.size());
    for (auto dim : shape) {
      cv_shape.push_back(static_cast<int>(dim));
    }

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      auto *tensor_data = output_tensors[i].GetTensorMutableData<float>();
      outputs.push_back(cv::Mat(cv_shape, CV_32F, tensor_data).clone());
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      auto *fp16_data = output_tensors[i].GetTensorMutableData<uint16_t>();
      cv::Mat out_f32(cv_shape, CV_32F);
      if (elem_count > 0) {
        // OpenCV's cv::convertFp16 expects CV_16S storage for IEEE-754 fp16
        // bit patterns and outputs CV_32F.
        cv::Mat fp16_view(1, static_cast<int>(elem_count), CV_16S, fp16_data);
        cv::Mat f32_flat;
        cv::convertFp16(fp16_view, f32_flat);
        std::memcpy(out_f32.data, f32_flat.data, elem_count * sizeof(float));
      }
      outputs.push_back(std::move(out_f32));
    } else {
      throw std::runtime_error(
          std::string("Unsupported ONNX output tensor type '") +
          tensor_type_to_string(elem_type) + "' for output '" +
          (i < output_names_.size() ? output_names_[i] : std::to_string(i)) +
          "'");
    }
  }
}

auto OnnxRuntimeSession::createInputTensor(float *data_f32,
                                           size_t element_count,
                                           const std::vector<int64_t> &shape,
                                           std::vector<uint16_t> &fp16_buf)
    const -> Ort::Value {

  if (input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    cv::Mat src(1, static_cast<int>(element_count), CV_32F, data_f32);
    fp16_buf.resize(element_count);
    cv::Mat dst(1, static_cast<int>(element_count), CV_16S, fp16_buf.data());
    cv::convertFp16(src, dst);
    if (static_cast<const void *>(dst.data) !=
        static_cast<const void *>(fp16_buf.data())) {
      std::memcpy(fp16_buf.data(), dst.data, element_count * sizeof(uint16_t));
    }

    return Ort::Value::CreateTensor(
        memory_info_, static_cast<void *>(fp16_buf.data()),
        fp16_buf.size() * sizeof(uint16_t), shape.data(), shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  }

  return Ort::Value::CreateTensor<float>(memory_info_, data_f32, element_count,
                                         shape.data(), shape.size());
}

auto OnnxRuntimeSession::getInputShape() const -> std::vector<int64_t> {
  return input_shape_;
}

auto OnnxRuntimeSession::getInputName() const -> std::string {
  return input_name_;
}

auto OnnxRuntimeSession::getOutputNames() const
    -> const std::vector<std::string> & {
  return output_names_;
}

auto OnnxRuntimeSession::getActiveProvider() const -> std::string {
  return active_provider_;
}

auto OnnxRuntimeSession::getBestProviders(std::string_view device) const
    -> std::vector<std::string> {
  const std::string device_norm = toLowerAscii(device);
  if (device_norm != "gpu" && device_norm != "cpu") {
    throw std::invalid_argument("Unsupported device '" + std::string(device) +
                                "'. Expected 'gpu' or 'cpu'.");
  }

  const auto available_providers = Ort::GetAvailableProviders();
  std::vector<std::string> providers;

  auto add_if_available = [&](const std::string &name) {
    if (std::find(available_providers.begin(), available_providers.end(),
                  name) != available_providers.end()) {
      providers.push_back(name);
    }
  };

  if (device_norm == "gpu" && try_provider_ != Provider::CPU) {
    if (try_provider_ == Provider::TensorRT ||
        try_provider_ == Provider::AUTO) {
      add_if_available("TensorrtExecutionProvider");
    }
    if (try_provider_ == Provider::CUDA || try_provider_ == Provider::AUTO) {
      add_if_available("CUDAExecutionProvider");
    }
  }

  providers.emplace_back("CPUExecutionProvider");
  return providers;
}

} // namespace rfdetr
