include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

set(_cv_core_dir ${CMAKE_CURRENT_LIST_DIR}/ComputerVision-core)

include(${_cv_core_dir}/modules/detection_data/cpp/src/CMakeLists.txt)
include(${_cv_core_dir}/modules/logger/cpp/src/CMakeLists.txt)
include(${_cv_core_dir}/modules/onnx_runtime/cpp/src/CMakeLists.txt)

set(libs_targets_rfdetr_onnx
  cv_core::detection_data
  cv_core::logger
  cv_core::onnx_runtime
)
