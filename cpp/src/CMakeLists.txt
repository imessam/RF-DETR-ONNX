cmake_minimum_required(VERSION 3.15...3.31)

project(RFDETRLib VERSION 1.0
                  DESCRIPTION "RF-DETR-ONNX Library"
                  LANGUAGES CXX)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/common.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/../../libs/CMakeLists.txt)

set(RFDETRLib_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/onnx_runtime.cpp
  ${CMAKE_CURRENT_LIST_DIR}/rfdetr_model.cpp
)

if(NOT TARGET rfdetr_onnx)

  add_library(rfdetr_onnx STATIC ${RFDETRLib_SOURCES})

  target_compile_features(rfdetr_onnx PUBLIC cxx_std_20)

  target_compile_definitions(rfdetr_onnx PUBLIC
    "SOURCE_ROOT_RFDETR=${CMAKE_CURRENT_LIST_DIR}/../../"
  )

  target_include_directories(rfdetr_onnx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<BUILD_INTERFACE:${libs_include_rfdetr_onnx}>
    $<BUILD_INTERFACE:${ONNXRUNTIME_INCLUDE_DIR}>
    $<INSTALL_INTERFACE:include>
  )

  set(DEPS
    ${OpenCV_LIBS}
    ${ONNXRUNTIME_LIBRARY}
    Threads::Threads
  )

  if(HAS_EXTERNAL_LOGGER_FOUND AND TARGET Logger::logger)
    target_compile_definitions(rfdetr_onnx PUBLIC HAS_EXTERNAL_LOGGER=1)
    list(APPEND DEPS Logger::logger)
  endif()

  target_link_libraries(rfdetr_onnx PUBLIC ${DEPS})

  if(RFDETR_CLANG_TIDY_CMD)
    set_target_properties(rfdetr_onnx PROPERTIES
      CXX_CLANG_TIDY "${RFDETR_CLANG_TIDY_CMD}"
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

  install(DIRECTORY ${libs_include_rfdetr_onnx}/
    DESTINATION include
  )

endif()
