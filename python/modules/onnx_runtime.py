import os
import sys

_ORT_PY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "libs", "OnnxRuntime", "python")
)
if os.path.isdir(_ORT_PY_DIR) and _ORT_PY_DIR not in sys.path:
    sys.path.insert(0, _ORT_PY_DIR)

from onnx_runtime_wrapper import (  # noqa: E402
    OnnxRuntimeSession,
    Provider,
    TrtProfileConfig,
    provider_from_string,
)

__all__ = [
    "OnnxRuntimeSession",
    "Provider",
    "TrtProfileConfig",
    "provider_from_string",
]
