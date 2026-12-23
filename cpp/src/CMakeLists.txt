cmake_minimum_required(VERSION 3.15...3.31)

get_filename_component(RFDETR_PROJECT_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
include(${RFDETR_PROJECT_ROOT}/libs/CMakeLists.txt)

set(RFDETRLib_SOURCES
  ${CMAKE_CURRENT_LIST_DIR}/utils.cpp
  ${CMAKE_CURRENT_LIST_DIR}/rfdetr_model.cpp
)

if(NOT TARGET rfdetr_onnx)
  add_library(rfdetr_onnx STATIC ${RFDETRLib_SOURCES})

  target_compile_features(rfdetr_onnx PUBLIC cxx_std_20)

  target_compile_definitions(rfdetr_onnx PUBLIC
    "SOURCE_ROOT_RFDETR=${RFDETR_PROJECT_ROOT}/"
  )

  target_include_directories(rfdetr_onnx PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/../include>
    $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(rfdetr_onnx PUBLIC ${libs_targets_rfdetr_onnx})

  if(RFDETR_IS_STANDALONE)
    set(_rfdetr_install_targets
      rfdetr_onnx
      cv_core_detection_data
      cv_core_logger
      cv_core_onnx_runtime
    )
    if(TARGET cv_core_external_logger)
      list(APPEND _rfdetr_install_targets cv_core_external_logger)
    endif()
    install(TARGETS ${_rfdetr_install_targets}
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
endif()
