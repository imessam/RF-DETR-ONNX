cmake_minimum_required(VERSION 3.15...3.31)

project(RFDETRLib VERSION 1.0
                  DESCRIPTION "RF-DETR-ONNX Library"
                  LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)


## Libraries setup

set(RFDETRLib_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/onnx_runtime.cpp
  ${CMAKE_CURRENT_LIST_DIR}/rfdetr_model.cpp
)

if (NOT TARGET rfdetr_onnx)

  include(${CMAKE_CURRENT_LIST_DIR}/../../libs/CMakeLists.txt)

  add_library(rfdetr_onnx STATIC ${RFDETRLib_SOURCES})

  target_compile_definitions(rfdetr_onnx PRIVATE "SOURCE_ROOT_DETECTION=${CMAKE_CURRENT_LIST_DIR}/../../")

  target_compile_definitions(rfdetr_onnx PUBLIC "SOURCE_ROOT_RFDETR=${CMAKE_CURRENT_LIST_DIR}/../../")

  target_include_directories(rfdetr_onnx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>
  )

  foreach(_lib_include_dir
  ${libs_include_rfdetr_onnx})
  target_include_directories(rfdetr_onnx PUBLIC
        ${_lib_include_dir}
      )
  endforeach()

  set(DEPS 
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBRARY}

    Logger::logger
  )

  target_include_directories(rfdetr_onnx PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})

  target_link_libraries(rfdetr_onnx PUBLIC ${DEPS})

  target_compile_features(rfdetr_onnx PUBLIC cxx_std_20)

  # if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
  #     # Enable Warnings as Errors (Modern CMake 3.24+)
  #     set_target_properties(rfdetr_onnx PROPERTIES 
  #         INTERFACE_COMPILE_WARNING_AS_ERROR ON
  #     )
  # else()
  #     # Enable warnings as errors
  #     target_compile_options(rfdetr_onnx PRIVATE -Wall -Wextra -Werror)
  # endif()

   # Optional: Link Static Analysis (Clang-Tidy)
  find_program(CLANG_TIDY_EXE NAMES "clang-tidy")
  if(CLANG_TIDY_EXE)
      set(CLANG_TIDY_ARGS
          "${CLANG_TIDY_EXE}"
          "--fix"
          "--checks=-*,modernize*,cppcoreguidelines*,bugprone*,clang-analyzer*,concurrency*,google*,readability*,performance*,-bugprone-easily-swappable-parameters,-cppcoreguidelines-non-private-member-variables-in-classes"
          "--header-filter=^(?!.*(onnxruntime|opencv)).*$"
          "--extra-arg-before=--driver-mode=g++"
          "--extra-arg=-std=c++20"
      )
      set_target_properties(rfdetr_onnx PROPERTIES
          CXX_CLANG_TIDY "${CLANG_TIDY_ARGS}"
      )
    endif()
  install(TARGETS rfdetr_onnx
    EXPORT rfdetr_onnxTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
  )

  install(DIRECTORY ${CMAKE_CURRENT_LIST_DIR}/../include/
    DESTINATION include
  )


endif()
