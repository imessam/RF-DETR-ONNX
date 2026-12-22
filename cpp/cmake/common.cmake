cmake_minimum_required(VERSION 3.15...3.31)

# OpenCV
find_package(OpenCV 4.0 REQUIRED)
if (OpenCV_FOUND)
    message(STATUS "OpenCV version: ${OpenCV_VERSION}")
    include_directories(${OpenCV_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "OpenCV 4.0 not found")
endif ()

# Logger
find_package(Logger REQUIRED)
if (Logger_FOUND)
    message(STATUS "Logger version: ${Logger_VERSION}")
    include_directories(${Logger_INCLUDE_DIRS})
else()
    message(FATAL_ERROR "Logger not found")
endif ()
# !Logger

# ONNX Runtime

set(ONNXRUNTIME_POSSIBLE_PATHS
  /opt/onnxruntime
  /usr/local/onnxruntime
  ${CMAKE_SOURCE_DIR}/third_party/onnxruntime
)

set(ONNXRUNTIME_ROOT_DIR "" CACHE PATH "Path to ONNX Runtime installation")
if(NOT ONNXRUNTIME_ROOT_DIR STREQUAL "")
    set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT_DIR}/include")
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS "${ONNXRUNTIME_ROOT_DIR}/lib"
        NO_DEFAULT_PATH
    )
    if(ONNXRUNTIME_LIBRARY)
        set(onnxruntime_FOUND TRUE)
        message(STATUS "Using manual ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
    else()
        message(FATAL_ERROR "ONNX Runtime library not found in ${ONNXRUNTIME_ROOT_DIR}/lib")
    endif()

else()
    foreach(ONNXRUNTIME_PATH IN LISTS ONNXRUNTIME_POSSIBLE_PATHS)
        if(EXISTS "${ONNXRUNTIME_PATH}/include/onnxruntime_c_api.h")
            set(ONNXRUNTIME_ROOT_DIR "${ONNXRUNTIME_PATH}" CACHE PATH "ONNX Runtime directory" FORCE)
            set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT_DIR}/include")
            find_library(ONNXRUNTIME_LIBRARY
                NAMES onnxruntime
                PATHS "${ONNXRUNTIME_ROOT_DIR}/lib"
                NO_DEFAULT_PATH
            )
            if(ONNXRUNTIME_LIBRARY)
                set(onnxruntime_FOUND TRUE)
                message(STATUS "Using manual ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
                break()
            else()
                message(FATAL_ERROR "ONNX Runtime library not found in ${ONNXRUNTIME_ROOT_DIR}/lib")
            endif()
        endif()
    endforeach()
endif()

if(onnxruntime_FOUND)
    include_directories(${ONNXRUNTIME_INCLUDE_DIR})
endif()
# !ONNX Runtime

# GoogleTest
find_package(GTest REQUIRED)
if (GTest_FOUND)
    message(STATUS "GTest version: ${GTest_VERSION}")
else()
    message(FATAL_ERROR "GTest not found")
endif ()
# !GTest