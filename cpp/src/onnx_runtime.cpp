#include "onnx_runtime.hpp"
#include "logger.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace rfdetr {

namespace {

// Process-wide Ort::Env singleton as recommended by ONNX Runtime documentation.
Ort::Env &sharedOrtEnv() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "RFDETRModel");
  return env;
}

const char *tensor_type_to_string(ONNXTensorElementDataType type) {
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

std::string shape_to_string(const std::vector<int64_t> &shape) {
  std::stringstream ss;
  ss << "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0)
      ss << ", ";
    ss << shape[i];
  }
  ss << "]";
  return ss.str();
}

std::string to_lower_ascii(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

} // namespace

OnnxRuntimeSession::OnnxRuntimeSession(const std::string &model_path,
                                       const std::string &device)
    : memory_info_(
          // Descriptor for memory location. Creates CPU RAM info with an Arena
          // allocator. Arena pre-allocates a large pool to speed up internal
          // model operations.
          Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {

  LOG_INFO("Initializing ONNX Runtime session...");
  LOG_INFO("Model path: " << model_path);
  LOG_INFO("Device preference: " << device);

  auto providers = this->getBestProviders(device);

  {
    std::stringstream ss;
    ss << "Available providers discovered: ";
    for (size_t i = 0; i < providers.size(); ++i) {
      ss << (i ? ", " : "") << providers[i];
    }
    LOG_INFO(ss.str());
  }

  bool success = false;
  std::string last_error;
  auto &env = sharedOrtEnv();
  const unsigned int hw_threads = std::thread::hardware_concurrency();

  for (const auto &provider : providers) {
    try {
      LOG_INFO("Attempting to use " << provider << "...");
      Ort::SessionOptions session_options;

      // Use available hardware concurrency (0 lets ORT pick default)
      if (hw_threads > 0) {
        session_options.SetIntraOpNumThreads(static_cast<int>(hw_threads));
      }
      session_options.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_ENABLE_ALL);

      if (provider == "TensorrtExecutionProvider") {
        OrtTensorRTProviderOptions trt_options{};
        session_options.AppendExecutionProvider_TensorRT(trt_options);
      } else if (provider == "CUDAExecutionProvider") {
        OrtCUDAProviderOptions cuda_options{};
        session_options.AppendExecutionProvider_CUDA(cuda_options);
      }

      this->session_ = std::make_unique<Ort::Session>(
          env, model_path.c_str(), session_options);

      this->active_provider_ = provider;
      success = true;
      LOG_INFO("Successfully initialized with " << provider);
      break;
    } catch (const Ort::Exception &e) {
      last_error = e.what();
      LOG_WARN("Provider " << provider << " failed: " << last_error
                           << ". Trying next...");
    }
  }

  if (!success) {
    LOG_ERR("Failed to load ONNX model even with CPU fallback: " << last_error);
    throw std::runtime_error(
        "Failed to load ONNX model even with CPU fallback: " + last_error);
  }

  this->cacheModelMetadata();
}

void OnnxRuntimeSession::cacheModelMetadata() {
  LOG_INFO("Extracting model metadata...");
  try {
    Ort::AllocatorWithDefaultOptions allocator;

    // Input metadata
    auto input_name_allocated =
        this->session_->GetInputNameAllocated(0, allocator);
    this->input_name_ = input_name_allocated.get();

    auto input_type_info = this->session_->GetInputTypeInfo(0);
    auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();
    this->input_shape_ = input_tensor_info.GetShape();
    this->input_type_ = input_tensor_info.GetElementType();

    LOG_INFO("Input metadata:");
    LOG_INFO("  - Name:  " << this->input_name_);
    LOG_INFO("  - Shape: " << shape_to_string(this->input_shape_));
    LOG_INFO("  - Type:  " << tensor_type_to_string(this->input_type_));

    // Output metadata - store strings in output_names_ so output_name_ptrs_
    // stay valid for the lifetime of this session.
    this->num_outputs_ = this->session_->GetOutputCount();
    this->output_names_.clear();
    this->output_name_ptrs_.clear();
    this->output_names_.reserve(this->num_outputs_);
    this->output_name_ptrs_.reserve(this->num_outputs_);

    LOG_INFO("Output metadata (" << this->num_outputs_ << " outputs):");

    for (size_t i = 0; i < this->num_outputs_; ++i) {
      auto output_name_allocated =
          this->session_->GetOutputNameAllocated(i, allocator);
      std::string name = output_name_allocated.get();
      this->output_names_.emplace_back(name);

      auto output_type_info = this->session_->GetOutputTypeInfo(i);
      auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();
      auto shape = output_tensor_info.GetShape();
      auto type = output_tensor_info.GetElementType();

      LOG_INFO("  Output " << i << ":");
      LOG_INFO("    - Name:  " << name);
      LOG_INFO("    - Shape: " << shape_to_string(shape));
      LOG_INFO("    - Type:  " << tensor_type_to_string(type));
    }

    for (const auto &name : this->output_names_) {
      this->output_name_ptrs_.push_back(name.c_str());
    }

    LOG_INFO("ONNX Runtime session ready.");

  } catch (const Ort::Exception &e) {
    LOG_ERR("Error during model metadata extraction: " << e.what());
    throw std::runtime_error(
        std::string("Error during model metadata extraction: ") + e.what());
  }
}

void OnnxRuntimeSession::warmup() {
  if (this->active_provider_ == "TensorrtExecutionProvider" ||
      this->active_provider_ == "CUDAExecutionProvider") {
    std::vector<int64_t> warmup_shape = this->input_shape_;
    for (auto &dim : warmup_shape) {
      if (dim <= 0) {
        dim = 1;
      }
    }
    if (warmup_shape.size() != 4 || warmup_shape[2] <= 1 ||
        warmup_shape[3] <= 1) {
      LOG_WARN("Skipping GPU warmup for dynamic/unsupported shape: "
               << shape_to_string(this->input_shape_));
      return;
    }

    LOG_INFO("Warming up GPU...");

    size_t total_size = 1;
    for (auto dim : warmup_shape)
      total_size *= static_cast<size_t>(dim);

    std::vector<float> dummy_f32(total_size, 0.0f);
    std::vector<uint16_t> fp16_buf; // populated by createInputTensor if needed
    Ort::Value dummy_tensor = createInputTensor(
        dummy_f32.data(), dummy_f32.size(), warmup_shape, fp16_buf);

    const char *input_names[] = {this->input_name_.c_str()};
    this->session_->Run(Ort::RunOptions{nullptr}, input_names, &dummy_tensor, 1,
                        this->output_name_ptrs_.data(), this->num_outputs_);

    LOG_INFO("Warmup complete.");
  }
}

void OnnxRuntimeSession::run(const cv::Mat &input_data,
                             std::vector<cv::Mat> &outputs) {
  // Thread-safety: Ort::Session::Run() is documented as thread-safe for
  // concurrent calls on the same Session object. All variables below are
  // per-call locals; the only shared state (session_, memory_info_,
  // input_name_, output_names_, output_name_ptrs_) is read-only after
  // construction.

  if (input_data.dims != 4 || input_data.type() != CV_32F) {
    throw std::invalid_argument(
        "OnnxRuntimeSession::run expects a 4D CV_32F NCHW input tensor");
  }

  cv::Mat input = input_data.isContinuous() ? input_data : input_data.clone();

  // Create ONNX tensor from OpenCV Mat
  std::vector<int64_t> input_tensor_shape = {
      input.size[0], // batch size
      input.size[1], // channels
      input.size[2], // height
      input.size[3]  // width
  };

  // Build the input tensor, converting to fp16 if the model requires it.
  // For fp32 models, wraps external memory (cv::Mat) zero-copy.
  std::vector<uint16_t> fp16_buf;
  Ort::Value input_tensor = createInputTensor(input.ptr<float>(), input.total(),
                                              input_tensor_shape, fp16_buf);

  const char *input_names[] = {this->input_name_.c_str()};

  auto output_tensors = this->session_->Run(
      Ort::RunOptions{nullptr}, input_names, &input_tensor, 1,
      this->output_name_ptrs_.data(), this->num_outputs_);

  // Convert each output tensor to an owning CV_32F cv::Mat, handling both
  // float32 and float16 outputs safely (never over-reading fp16 buffers).
  outputs.clear();
  outputs.reserve(this->num_outputs_);

  for (size_t i = 0; i < output_tensors.size(); ++i) {
    auto tensor_info = output_tensors[i].GetTensorTypeAndShapeInfo();
    auto shape = tensor_info.GetShape();
    auto elem_type = tensor_info.GetElementType();
    size_t elem_count = tensor_info.GetElementCount();

    std::vector<int> cv_shape;
    cv_shape.reserve(shape.size());
    for (auto dim : shape)
      cv_shape.push_back(static_cast<int>(dim));

    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
      float *tensor_data = output_tensors[i].GetTensorMutableData<float>();
      outputs.push_back(cv::Mat(cv_shape, CV_32F, tensor_data).clone());
    } else if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
      const uint16_t *fp16_data =
          output_tensors[i].GetTensorData<uint16_t>();
      cv::Mat out_f32(cv_shape, CV_32F);
      if (elem_count > 0) {
        // OpenCV's cv::convertFp16 expects CV_16S storage for IEEE-754 fp16
        // bit patterns and outputs CV_32F.
        cv::Mat fp16_view(1, static_cast<int>(elem_count), CV_16S,
                          const_cast<uint16_t *>(fp16_data));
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

Ort::Value OnnxRuntimeSession::createInputTensor(
    const float *data_f32, size_t element_count,
    const std::vector<int64_t> &shape, std::vector<uint16_t> &fp16_buf) {

  if (input_type_ == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
    // Convert float32 -> float16 (IEEE 754 half-precision) via OpenCV SIMD helper
    cv::Mat src(1, static_cast<int>(element_count), CV_32F,
                const_cast<float *>(data_f32));
    fp16_buf.resize(element_count);
    cv::Mat dst(1, static_cast<int>(element_count), CV_16S, fp16_buf.data());
    cv::convertFp16(src, dst);
    // If OpenCV reallocated dst (e.g. stride mismatch), copy back into fp16_buf
    if (dst.data != reinterpret_cast<uchar *>(fp16_buf.data())) {
      std::memcpy(fp16_buf.data(), dst.data, element_count * sizeof(uint16_t));
    }

    return Ort::Value::CreateTensor(
        this->memory_info_, static_cast<void *>(fp16_buf.data()),
        fp16_buf.size() * sizeof(uint16_t), shape.data(), shape.size(),
        ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  }

  // Default: float32 — wrap the caller's buffer directly (zero-copy).
  return Ort::Value::CreateTensor<float>(
      this->memory_info_, const_cast<float *>(data_f32), element_count,
      shape.data(), shape.size());
}

std::vector<int64_t> OnnxRuntimeSession::getInputShape() const {
  return this->input_shape_;
}

std::string OnnxRuntimeSession::getInputName() const {
  return this->input_name_;
}

const std::vector<std::string> &OnnxRuntimeSession::getOutputNames() const {
  return this->output_names_;
}

std::string OnnxRuntimeSession::getActiveProvider() const {
  return this->active_provider_;
}

std::vector<std::string>
OnnxRuntimeSession::getBestProviders(const std::string &device) {
  std::string device_norm = to_lower_ascii(device);
  if (device_norm != "gpu" && device_norm != "cpu") {
    throw std::invalid_argument("Unsupported device '" + device +
                                "'. Expected 'gpu' or 'cpu'.");
  }

  auto available_providers = Ort::GetAvailableProviders();
  std::vector<std::string> providers;

  auto add_if_available = [&](const std::string &name) {
    if (std::find(available_providers.begin(), available_providers.end(),
                  name) != available_providers.end())
      providers.push_back(name);
  };

  if (device_norm == "gpu") {
    add_if_available("TensorrtExecutionProvider");
    add_if_available("CUDAExecutionProvider");
  }

  providers.push_back("CPUExecutionProvider");
  return providers;
}

} // namespace rfdetr
