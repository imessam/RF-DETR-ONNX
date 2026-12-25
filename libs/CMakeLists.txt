include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

if(NOT TARGET Logger::logger)
  find_package(Logger QUIET)
  if(NOT TARGET Logger::logger)
    find_package(Threads REQUIRED)
    if(EXISTS "${CMAKE_CURRENT_LIST_DIR}/Logger/cpp/src/logger.cpp")
      message(STATUS "${PROJECT_NAME}: building Logger submodule from libs/Logger")
      add_library(external_logger STATIC
        ${CMAKE_CURRENT_LIST_DIR}/Logger/cpp/src/logger.cpp
      )
      target_compile_features(external_logger PUBLIC cxx_std_17)
      target_include_directories(external_logger SYSTEM PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/Logger/cpp/include>
        $<INSTALL_INTERFACE:include>
      )
      target_link_libraries(external_logger PUBLIC Threads::Threads)
      add_library(Logger::logger ALIAS external_logger)
    else()
      message(FATAL_ERROR "Logger submodule missing at ${CMAKE_CURRENT_LIST_DIR}/Logger. Run `git submodule update --init --recursive`.")
    endif()
  endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/DetectionData/cpp/src/CMakeLists.txt)
include(${CMAKE_CURRENT_LIST_DIR}/OnnxRuntime/cpp/src/CMakeLists.txt)

set(libs_targets_rfdetr_onnx
  detection_data::detection_data
  Logger::logger
  onnx_runtime::onnx_runtime
)
