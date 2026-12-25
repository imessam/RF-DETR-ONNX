#pragma once

#include "onnx_runtime/onnx_runtime.hpp"

namespace rfdetr {

using onnx_rt::OnnxRuntimeSession;
using onnx_rt::Provider;
using onnx_rt::providerFromString;
using onnx_rt::providerToString;
using onnx_rt::shape_to_string;
using onnx_rt::tensor_type_to_string;

} // namespace rfdetr
