cmake_minimum_required(VERSION 3.15...3.31)

project(RFDETRONNXTest VERSION 1.0
                  DESCRIPTION "RF-DETR-ONNX Test"
                  LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)

add_executable(
  generate_onnx
  ${CMAKE_CURRENT_LIST_DIR}/generate_onnx.cpp
)

target_include_directories(generate_onnx PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../include)

target_link_libraries(
  generate_onnx
  PRIVATE
  rfdetr_onnx
)



add_executable(
  test_model
  ${CMAKE_CURRENT_LIST_DIR}/test_model.cpp
)

target_include_directories(test_model PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../include)

target_compile_definitions(test_model PRIVATE
  "SOURCE_ROOT_DETECTION=${CMAKE_CURRENT_LIST_DIR}/../../"
)

target_link_libraries(
  test_model
  PRIVATE
  rfdetr_onnx
  GTest::gtest
  GTest::gtest_main
)

set(TARGETS test_model generate_onnx)

foreach(_target ${TARGETS})
  target_compile_features(${_target} PUBLIC cxx_std_20)

  # if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
  #     # Enable Warnings as Errors (Modern CMake 3.24+)
  #     set_target_properties(${_target} PROPERTIES 
  #         INTERFACE_COMPILE_WARNING_AS_ERROR ON
  #     )
  # else()
  #     # Enable warnings as errors
  #     target_compile_options(${_target} PRIVATE -Wall -Wextra -Werror)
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
      )
      set_target_properties(${_target} PROPERTIES
          CXX_CLANG_TIDY "${CLANG_TIDY_ARGS}"
      )
    endif()

endforeach()

include(GoogleTest)
gtest_discover_tests(test_model)
