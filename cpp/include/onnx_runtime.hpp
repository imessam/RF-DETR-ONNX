#pragma once

#include "cv_core/onnx_runtime.hpp"

namespace rfdetr {

using cv_core::OnnxRuntimeSession;
using cv_core::Provider;
using cv_core::providerFromString;
using cv_core::providerToString;
using cv_core::shape_to_string;
using cv_core::tensor_type_to_string;

} // namespace rfdetr
