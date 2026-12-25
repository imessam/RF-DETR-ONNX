# C++ API Reference

The C++ library lives in the `cpp/` directory and exposes the `rfdetr` namespace. Detection data structures come from the shared header-only `libs/DetectionData` library (`detectiondata` namespace), which is OpenCV-free by default with an optional `detection_cv.hpp` bridge.

---

## Namespace: `detectiondata` (`libs/DetectionData`)

```cpp
namespace detectiondata {

struct BoundingBox {
  int x_left{0};
  int y_top{0};
  int width{0};
  int height{0};
};

struct NormalizedBoundingBox {
  float x_left{0.0F};
  float y_top{0.0F};
  float width{0.0F};
  float height{0.0F};
};

struct Mask {
  int width{0};
  int height{0};
  std::vector<std::uint8_t> data; // Row-major H x W (0 or 255)
  [[nodiscard]] auto empty() const noexcept -> bool;
};

struct Detection {
  BoundingBox box;
  NormalizedBoundingBox normalized_box;
  float conf{0.0F};
  int class_id{-1};
  int track_id{-1};
  bool is_tracked{false};
  Mask mask; // Empty for detection-only models
};

} // namespace detectiondata
```

---

## Namespace: `rfdetr`

### `Provider`

```cpp
enum class Provider : std::uint8_t { AUTO, TensorRT, CUDA, CPU };
```

Helper methods: `OnnxUtils::providerFromString(std::string_view)` (returns `std::expected<Provider, OnnxError>`) and `OnnxUtils::providerToString(Provider)`.

### `Timings` & `PredictionResult`

```cpp
struct Timings {
  float preprocess = 0.0F;
  float ort_run = 0.0F;
  float postprocess = 0.0F;
  float total = 0.0F;
};

struct PredictionResult {
  std::vector<detectiondata::Detection> detections;
  Timings timings;
};
```

### Class: `RFDETRModel`

**Header:** `cpp/include/rfdetr_model.hpp`

```cpp
[[nodiscard]] static auto create(std::string_view model_path,
                                 std::string_view device = "gpu",
                                 Provider provider = Provider::AUTO,
                                 std::string_view trt_cache_path = "")
    -> std::expected<std::unique_ptr<RFDETRModel>, RfdetrError>;

[[nodiscard]] auto warmup() -> std::expected<void, RfdetrError>;

[[nodiscard]] auto predict(
    const cv::Mat &image,
    float confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD, // 0.5F
    int max_number_boxes = DEFAULT_MAX_NUMBER_BOXES) const     // 300
    -> std::expected<PredictionResult, RfdetrError>;

[[nodiscard]] static auto saveDetections(
    const cv::Mat &image,
    const std::vector<detectiondata::Detection> &detections,
    std::string_view save_path,
    const std::vector<std::string> &class_names = {})
    -> std::expected<void, RfdetrError>;
```

### Class: `OnnxRuntimeSession`

**Header:** `cpp/include/onnx_runtime.hpp`

```cpp
explicit OnnxRuntimeSession(std::string_view model_path,
                            std::string_view device = "gpu",
                            Provider try_provider = Provider::AUTO,
                            std::string_view trt_cache_path = "");
```

Supports shared process-wide `Ort::Env`, TensorRT FP16 engine caching (auto-creating `trt_cache_path`), dynamic-batch safe warmup, and memory-safe IEEE-754 FP16 input/output conversion via `cv::convertFp16`.

---

## Logging

The library automatically uses [`imessam/Logger`](https://github.com/imessam/Logger) when installed (`find_package(Logger QUIET)`) or fetched (`-DFETCH_EXTERNAL_LOGGER=ON`), and falls back seamlessly to a thread-safe header-only `logger.hpp` implementation with the same `logger::{debug,info,warn,err}(sender)` stream API.

---

## CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ENABLE_TESTS` | `OFF` | Build C++ GTest suites (`test_utils`, `test_model`) |
| `ENABLE_BENCHMARKS` | `ON` | Build benchmark executable |
| `ENABLE_EXAMPLES` | `ON` | Build image/video inference examples |
| `USE_EXTERNAL_LOGGER` | `ON` | Use installed `imessam/Logger` if found |
| `FETCH_EXTERNAL_LOGGER` | `OFF` | Fetch `imessam/Logger` via `FetchContent` if missing |
| `ENABLE_CLANG_TIDY` | `OFF` | Enable opt-in `clang-tidy` analysis (never runs `--fix`) |
| `ONNXRUNTIME_ROOT_DIR` | auto | Path to ONNX Runtime SDK |
