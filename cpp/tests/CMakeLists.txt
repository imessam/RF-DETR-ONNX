cmake_minimum_required(VERSION 3.15...3.31)

find_package(GTest QUIET)
if(GTest_FOUND)
  message(STATUS "RF-DETR-ONNX: using system GTest ${GTest_VERSION}")
else()
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
  )
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

add_executable(generate_onnx ${CMAKE_CURRENT_LIST_DIR}/generate_onnx.cpp)
target_compile_features(generate_onnx PUBLIC cxx_std_20)
target_link_libraries(generate_onnx PRIVATE rfdetr_onnx)

add_executable(test_utils ${CMAKE_CURRENT_LIST_DIR}/test_utils.cpp)
target_compile_features(test_utils PUBLIC cxx_std_20)
target_link_libraries(test_utils PRIVATE rfdetr_onnx GTest::gtest GTest::gtest_main)

add_executable(test_model ${CMAKE_CURRENT_LIST_DIR}/test_model.cpp)
target_compile_features(test_model PUBLIC cxx_std_20)
target_link_libraries(test_model PRIVATE rfdetr_onnx GTest::gtest GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(test_utils)
gtest_discover_tests(test_model)
