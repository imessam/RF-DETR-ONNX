include_guard(GLOBAL)
cmake_minimum_required(VERSION 3.15...3.31)

# Set C++20 standard portably
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_INCLUDE_CURRENT_DIR ON)

option(USE_EXTERNAL_LOGGER "Use external imessam/Logger if found" ON)
option(FETCH_EXTERNAL_LOGGER "Fetch imessam/Logger via FetchContent when not found locally" OFF)
option(ENABLE_CLANG_TIDY "Enable clang-tidy static analysis (never runs --fix)" OFF)

find_package(Threads REQUIRED)

# OpenCV
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# Optional external Logger (imessam/Logger) with built-in header-only fallback
set(HAS_EXTERNAL_LOGGER_FOUND FALSE)
if(USE_EXTERNAL_LOGGER)
    find_package(Logger QUIET)
    if(Logger_FOUND AND TARGET Logger::logger)
        message(STATUS "Using installed external Logger::logger")
        set(HAS_EXTERNAL_LOGGER_FOUND TRUE)
    elseif(FETCH_EXTERNAL_LOGGER)
        include(FetchContent)
        FetchContent_Declare(
            imessam_logger
            GIT_REPOSITORY https://github.com/imessam/Logger.git
            GIT_TAG main
            SOURCE_SUBDIR cpp
        )
        FetchContent_MakeAvailable(imessam_logger)
        if(TARGET Logger::logger)
            message(STATUS "Using fetched external Logger::logger")
            set(HAS_EXTERNAL_LOGGER_FOUND TRUE)
        elseif(TARGET logger)
            add_library(Logger::logger ALIAS logger)
            message(STATUS "Using fetched external logger target (aliased to Logger::logger)")
            set(HAS_EXTERNAL_LOGGER_FOUND TRUE)
        endif()
    else()
        message(STATUS "External Logger not found; using built-in header-only logger fallback")
    endif()
endif()

# ONNX Runtime
set(ONNXRUNTIME_POSSIBLE_PATHS
    /opt/onnxruntime
    /usr/local/onnxruntime
    ${CMAKE_SOURCE_DIR}/third_party/onnxruntime
    ${CMAKE_SOURCE_DIR}/../third_party/onnxruntime
    ${CMAKE_SOURCE_DIR}/../libs/onnx
)

set(ONNXRUNTIME_ROOT_DIR "" CACHE PATH "Path to ONNX Runtime installation")
set(onnxruntime_FOUND FALSE)

if(NOT ONNXRUNTIME_ROOT_DIR STREQUAL "" AND EXISTS "${ONNXRUNTIME_ROOT_DIR}/include/onnxruntime_c_api.h")
    set(ONNXRUNTIME_INCLUDE_DIR "${ONNXRUNTIME_ROOT_DIR}/include")
    find_library(ONNXRUNTIME_LIBRARY
        NAMES onnxruntime
        PATHS "${ONNXRUNTIME_ROOT_DIR}/lib"
        NO_DEFAULT_PATH
    )
    if(ONNXRUNTIME_LIBRARY)
        set(onnxruntime_FOUND TRUE)
        message(STATUS "Using ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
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
                message(STATUS "Using discovered ONNX Runtime: ${ONNXRUNTIME_LIBRARY}")
                break()
            endif()
        endif()
    endforeach()
endif()

if(NOT onnxruntime_FOUND)
    message(FATAL_ERROR
        "ONNX Runtime not found. Set -DONNXRUNTIME_ROOT_DIR=<path/to/onnxruntime> "
        "(expected include/onnxruntime_c_api.h and lib/libonnxruntime.*).")
endif()

include_directories(${ONNXRUNTIME_INCLUDE_DIR})

# Optional static analysis (opt-in only, never --fix)
set(RFDETR_CLANG_TIDY_CMD "")
if(ENABLE_CLANG_TIDY)
    find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
    if(CLANG_TIDY_EXE)
        set(RFDETR_CLANG_TIDY_CMD
            "${CLANG_TIDY_EXE}"
            "--checks=-*,modernize*,cppcoreguidelines*,bugprone*,clang-analyzer*,concurrency*,google*,readability*,performance*,-bugprone-easily-swappable-parameters,-cppcoreguidelines-non-private-member-variables-in-classes"
            "--header-filter=^(?!.*(onnxruntime|opencv)).*$"
            "--extra-arg=-std=c++20"
        )
    else()
        message(WARNING "ENABLE_CLANG_TIDY=ON but clang-tidy was not found.")
    endif()
endif()

# Only look up / fetch GoogleTest when C++ tests are enabled
if(ENABLE_TESTS)
    find_package(GTest QUIET)
    if(GTest_FOUND)
        message(STATUS "Using system GTest: ${GTest_VERSION}")
    else()
        message(STATUS "System GTest not found; fetching GoogleTest via FetchContent")
        include(FetchContent)
        FetchContent_Declare(
            googletest
            URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
        )
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(googletest)
    endif()
endif()
