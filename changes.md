# Release Notes / Changes

## Unreleased (`feat/unified-dev-and-new-models`)

> Combines enhancements from `dev` with all PR #11 audit fixes, FP16 hardening, and 18 RF-DETR model variants.

### Architecture & Shared Libraries

- **feat:** adopt shared `libs/DetectionData` (`detectiondata::Detection`, `BoundingBox`, `NormalizedBoundingBox`, `Detections`) across both C++ and Python, extended with optional OpenCV-free `Mask` (`detection_cv.hpp` bridge for zero-copy `cv::Mat` views)
- **feat:** add unified `cpp/include/logger.hpp` adapter supporting external `imessam/Logger` (`find_package(Logger QUIET)` or `-DFETCH_EXTERNAL_LOGGER=ON`) with automatic thread-safe header-only fallback
- **feat:** add `Provider` enum (`AUTO`, `TensorRT`, `CUDA`, `CPU`) with `providerFromString()` / `providerToString()` and configurable TensorRT FP16 engine caching (`trt_cache_path`) in both C++ and Python
- **refactor:** modernize C++ public APIs with `std::string_view`, `[[nodiscard]]`, static `saveDetections()`, and optional class-name rendering
- **refactor:** upgrade to C++23 (`cxx_std_23`), restore `cpp/cmake/common.cmake`, introduce `enum class RfdetrError` and `RfdetrUtils`, switch `RFDETRModel` to `create()` / `std::expected` (zero exceptions, zero mutable out-parameters, zero anonymous namespaces), and bump `DetectionData` and `OnnxRuntime` submodules

### Bug Fixes & Hardening

- **fix:** preserve PR #11 full-length IEEE-754 FP16 input/output conversion via `cv::convertFp16` (avoiding `dev`'s 1-element copy regression and heap over-read on pure FP16 models)
- **fix:** share a process-wide `Ort::Env` singleton and add dynamic-batch/dynamic-shape safe GPU warmup
- **fix:** add numerically stable `float32` `sigmoid()` and `float32` cast before `cv2.resize` for Python FP16 segmentation masks
- **fix:** resolve `boxes`/`logits`/`masks` outputs by name with positional fallback to support 200-query Femto/Pico and multi-head models
- **fix:** remove committed TensorRT `.engine` binaries and ignore `models/{onnx,torch}/*` and `*.engine`

### New Model Sizes & Tooling

- **feat:** support all 18 RF-DETR variants (`atto`, `femto`, `pico`, `nano`–`2xlarge`, `seg-nano`–`seg-2xlarge`, `seg-preview`, `keypoint-preview`) and `rfdetr >= 1.9` compatibility
- **feat:** add C++ (`cpp/examples/demo.cpp` / `rfdetr_demo`) and Python (`python/demo.py`) demos with `demos/run_demo.sh`
- **feat:** add `-d <cpu|gpu|all>` and `-r <results_dir>` options to `benchmarks/run_benchmarks.sh`

### Build System & Tests

- **chore:** add `ONNXRUNTIME_POSSIBLE_PATHS` auto-discovery and make `clang-tidy` opt-in (`-DENABLE_CLANG_TIDY=OFF` by default, never runs `--fix`)
- **refactor:** resolve all `clang-tidy` warnings using `private: static constexpr` member constants, `std::span`, `std::array`, and private member helpers (zero warnings with `-DENABLE_CLANG_TIDY=ON`)
- **chore:** prefer system `GTest` with `FetchContent` fallback under `-DENABLE_TESTS=ON`
- **test:** add `Mask` round-trip, `Provider::CPU`, 200-query FP32, pure FP16 segmentation, and PyTorch equivalence tests
- **docs:** update `README.md`, `docs/cpp_api.md`, `docs/python_api.md`, `docs/quickstart.md`, `docs/installation.md`, `docs/benchmarks.md`, and add `changes.md`

### Shared Core Migration & CI

- **refactor:** consume standalone `libs/OnnxRuntime`, `libs/DetectionData`, and `libs/Logger` git submodules
- **refactor:** re-export `onnx_runtime_wrapper` and `detection_data` in Python (`python/modules/onnx_runtime.py`, `python/modules/model.py`, `pyproject.toml`)
- **refactor:** adopt `Template_cpp_python` CMake layout with no global `include_directories()`, no global `CMAKE_CXX_STANDARD`, and only `ENABLE_TESTS` as a top-level option (removing `cpp/cmake/common.cmake`)
- **chore:** add root `.clang-tidy` and update `.github/workflows/ci.yml` (`submodules: recursive`, C++ Release build, `ctest`, `clang-tidy --warnings-as-errors='*'`, `pytest`, and `mkdocs build --strict`) plus `.github/workflows/deploy-docs.yml` (`submodules: recursive`)

