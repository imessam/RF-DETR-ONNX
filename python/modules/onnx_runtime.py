import logging
import os
from typing import Optional

import numpy as np
import onnxruntime as ort

logger = logging.getLogger(__name__)

VALID_PROVIDERS = {"auto", "tensorrt", "cuda", "cpu"}


class OnnxRuntimeSession:
    """Wrapper class for ONNX Runtime session."""

    def __init__(
        self,
        model_path: str,
        device: str = "gpu",
        provider: str = "auto",
        trt_cache_path: Optional[str] = None,
    ):
        """
        Initialize the ONNX Runtime session with the best available provider.

        Args:
            model_path (str): Path to the ONNX model file.
            device (str): Device preference ("gpu" or "cpu").
            provider (str): Optional provider filter ("auto", "tensorrt", "cuda", "cpu").
            trt_cache_path (Optional[str]): Optional TensorRT engine cache directory.
        """
        try:
            self.provider_filter = provider.lower() if provider else "auto"
            if self.provider_filter not in VALID_PROVIDERS:
                raise ValueError(
                    f"Unsupported provider '{provider}'. "
                    "Expected 'auto', 'tensorrt', 'cuda', or 'cpu'."
                )
            self.trt_cache_path = trt_cache_path

            providers = self._get_best_providers(device, self.provider_filter, trt_cache_path)
            sess_options = ort.SessionOptions()
            # ORT_ENABLE_ALL allows the optimizer to convert FP16 nodes to FP32
            # when running on CPU (which does not natively support float16 tensors).
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.session = ort.InferenceSession(
                model_path, sess_options=sess_options, providers=providers
            )
            self.input_info = self.session.get_inputs()[0]
            self.input_name = self.input_info.name
            self.input_shape = self.input_info.shape
            self.input_dtype = self._ort_type_to_numpy_dtype(self.input_info.type)

            logger.info("Input metadata:")
            logger.info("  - Name:  %s", self.input_name)
            logger.info("  - Shape: %s", self.input_shape)
            logger.info("  - Type:  %s -> numpy: %s", self.input_info.type, self.input_dtype)

            active_providers = self.session.get_providers()
            self.active_provider = active_providers[0] if active_providers else "CPUExecutionProvider"
            logger.info("ONNX Runtime: Using %s for inference", self.active_provider)

            outputs = self.session.get_outputs()
            self.output_names = [output.name for output in outputs]
            logger.info("Output metadata (%d outputs):", len(outputs))
            for i, output in enumerate(outputs):
                logger.info("  Output %d: name=%s shape=%s type=%s", i, output.name, output.shape, output.type)

            # Perform a warmup run to initialize CUDA/TensorRT
            if "TensorrtExecutionProvider" in active_providers or "CUDAExecutionProvider" in active_providers:
                warmup_shape = [
                    dim if isinstance(dim, int) and dim > 0 else 1
                    for dim in self.input_shape
                ]
                if len(warmup_shape) == 4 and warmup_shape[2] > 1 and warmup_shape[3] > 1:
                    logger.info("ONNX Runtime: Warming up GPU...")
                    dummy_input = np.zeros(warmup_shape, dtype=self.input_dtype)
                    self.session.run(None, {self.input_name: dummy_input})
                    logger.info("ONNX Runtime: Warmup complete")
                else:
                    logger.debug("Skipping GPU warmup for dynamic spatial shape: %s", self.input_shape)
        except Exception as e:
            logger.error("Failed to load model '%s' on %s: %s", model_path, device, e)
            raise

    @staticmethod
    def _ort_type_to_numpy_dtype(ort_type: str) -> np.dtype:
        """
        Map an ONNX Runtime type string (e.g. 'tensor(float16)') to a numpy dtype.
        """
        mapping = {
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
            "tensor(double)": np.float64,
            "tensor(int8)": np.int8,
            "tensor(int16)": np.int16,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
            "tensor(uint8)": np.uint8,
        }
        return np.dtype(mapping.get(ort_type, np.float32))

    def _get_best_providers(
        self,
        device: str = "gpu",
        provider_filter: str = "auto",
        trt_cache_path: Optional[str] = None,
    ) -> list:
        """
        Determine the best available execution providers based on device & filter.
        """
        device_norm = device.lower()
        if device_norm not in {"gpu", "cpu"}:
            raise ValueError(f"Unsupported device '{device}'. Expected 'gpu' or 'cpu'.")

        available = ort.get_available_providers()
        providers: list = []

        if device_norm == "gpu" and provider_filter != "cpu":
            if provider_filter in {"auto", "tensorrt"} and "TensorrtExecutionProvider" in available:
                if trt_cache_path:
                    os.makedirs(trt_cache_path, exist_ok=True)
                    providers.append(
                        (
                            "TensorrtExecutionProvider",
                            {
                                "trt_fp16_enable": True,
                                "trt_engine_cache_enable": True,
                                "trt_engine_cache_path": trt_cache_path,
                            },
                        )
                    )
                else:
                    providers.append("TensorrtExecutionProvider")
            if provider_filter in {"auto", "cuda"} and "CUDAExecutionProvider" in available:
                providers.append("CUDAExecutionProvider")

        providers.append("CPUExecutionProvider")
        return providers

    def run(self, input_data: np.ndarray) -> list[np.ndarray]:
        """Run inference with the provided input data, casting to the model's expected dtype."""
        if input_data.dtype != self.input_dtype:
            input_data = input_data.astype(self.input_dtype)
        return self.session.run(None, {self.input_name: input_data})

    def get_input_shape(self) -> list:
        """Get the expected input shape of the model."""
        return self.input_shape

    def get_input_name(self) -> str:
        """Get the name of the input tensor."""
        return self.input_name

    def get_output_names(self) -> list[str]:
        """Get the names of all output tensors."""
        return list(self.output_names)

    def get_active_provider(self) -> str:
        """Get the primary active execution provider."""
        return self.active_provider

    def get_inputs(self) -> list:
        """Get all input information."""
        return self.session.get_inputs()
