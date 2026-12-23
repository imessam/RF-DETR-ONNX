import os
import sys
import time
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image

from .onnx_runtime import OnnxRuntimeSession
from .utils import box_cxcywh_to_xywh, open_image, sigmoid

# Import shared ComputerVision-core detection data structures
_CV_CORE_PY_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "libs", "ComputerVision-core", "python")
)
if _CV_CORE_PY_DIR not in sys.path:
    sys.path.insert(0, _CV_CORE_PY_DIR)

from cv_core.detection_data import (  # noqa: E402
    BoundingBox,
    Detection,
    Detections,
    NormalizedBoundingBox,
)

ImageInput = Union[str, os.PathLike, np.ndarray, Image.Image]

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_MAX_NUMBER_BOXES = 300


def _class_color(label: int) -> tuple[int, int, int]:
    """Derive a deterministic, visually distinct BGR color per class ID."""
    h = (int(label) * 2654435761) & 0xFFFFFFFF
    return (h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF)


class RFDETRModel:
    """High-level class for RF-DETR model inference."""

    MEANS = [0.485, 0.456, 0.406]
    STDS = [0.229, 0.224, 0.225]

    def __init__(
        self,
        model_path: str,
        device: str = "gpu",
        provider: str = "auto",
        trt_cache_path: Optional[str] = None,
    ):
        """
        Initialize the RF-DETR model.

        Args:
            model_path (str): Path to the ONNX model file.
            device (str): Device preference ("gpu" or "cpu").
            provider (str): Provider filter ("auto", "tensorrt", "cuda", "cpu").
            trt_cache_path (Optional[str]): Optional TensorRT engine cache directory.
        """
        self.ort_session_ = OnnxRuntimeSession(
            model_path,
            device=device,
            provider=provider,
            trt_cache_path=trt_cache_path,
        )
        input_shape = self.ort_session_.get_input_shape()
        if len(input_shape) != 4:
            raise ValueError(f"Expected 4D NCHW model input shape, got {input_shape}")

        channels = input_shape[1]
        height, width = input_shape[2], input_shape[3]
        if not (isinstance(height, int) and height > 0 and isinstance(width, int) and width > 0):
            raise ValueError(
                f"Model input spatial dimensions must be static positive integers, got {input_shape}"
            )

        self.input_channels = channels if isinstance(channels, int) and channels > 0 else 3
        self.input_height = height
        self.input_width = width

        # Pre-convert normalization constants for speed (supports 1-channel or 3-channel models)
        means = [self.MEANS[i % 3] for i in range(self.input_channels)]
        stds = [self.STDS[i % 3] for i in range(self.input_channels)]
        self.means = np.array(means, dtype=np.float32).reshape(self.input_channels, 1, 1)
        self.stds = np.array(stds, dtype=np.float32).reshape(self.input_channels, 1, 1)

    @staticmethod
    def _load_bgr_image(image: ImageInput) -> np.ndarray:
        """Load or normalize an image input into a 3-channel BGR uint8 OpenCV array."""
        if isinstance(image, (str, os.PathLike)):
            path_str = os.fspath(image)
            if path_str.startswith(("http://", "https://")):
                pil_img = open_image(path_str)
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            bgr = cv2.imread(path_str)
            if bgr is None:
                if not os.path.exists(path_str):
                    raise FileNotFoundError(f"Could not load image: {path_str}")
                pil_img = open_image(path_str)
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            return bgr

        if isinstance(image, Image.Image):
            return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

        if isinstance(image, np.ndarray):
            if image.size == 0:
                raise ValueError("Input image array is empty.")
            if image.ndim == 2:
                return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            if image.ndim == 3 and image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if image.ndim == 3 and image.shape[2] == 3:
                return image
            raise ValueError(f"Unsupported image shape: {image.shape}")

        raise TypeError(
            f"Unsupported image type '{type(image).__name__}'. "
            "Expected file path/URL, numpy.ndarray (BGR), or PIL.Image.Image."
        )

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess the input image for inference.

        Args:
            image (np.ndarray): Input image (H, W, C) in BGR format.

        Returns:
            np.ndarray: Preprocessed image batch (1, C, H, W).
        """
        if self.input_channels == 1:
            converted = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(converted, (self.input_width, self.input_height))
            chw = (resized.astype(np.float32) / 255.0)[np.newaxis, :, :]
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.input_width, self.input_height))
            chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))

        normalized = (chw - self.means) / self.stds
        return np.expand_dims(normalized.astype(np.float32, copy=False), axis=0)

    def _resolve_outputs(
        self, outputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Resolve (boxes, logits, optional masks) by output name or positional fallback."""
        if len(outputs) < 2:
            raise ValueError(f"Expected at least 2 model outputs (boxes, logits), got {len(outputs)}")

        output_names = (
            self.ort_session_.get_output_names()
            if hasattr(self.ort_session_, "get_output_names")
            else []
        )
        name_to_idx = {name.lower(): idx for idx, name in enumerate(output_names)}

        boxes_idx = None
        for key in ("dets", "pred_boxes", "boxes"):
            if key in name_to_idx:
                boxes_idx = name_to_idx[key]
                break

        logits_idx = None
        for key in ("labels", "pred_logits", "logits"):
            if key in name_to_idx:
                logits_idx = name_to_idx[key]
                break

        masks_idx = None
        for key in ("masks", "pred_masks"):
            if key in name_to_idx:
                masks_idx = name_to_idx[key]
                break

        if boxes_idx is None:
            boxes_idx = 0
        if logits_idx is None:
            logits_idx = 1 if boxes_idx != 1 else 0

        boxes = np.asarray(outputs[boxes_idx], dtype=np.float32)
        logits = np.asarray(outputs[logits_idx], dtype=np.float32)

        masks = None
        if masks_idx is not None and outputs[masks_idx].ndim == 4:
            masks = np.asarray(outputs[masks_idx], dtype=np.float32)
        elif masks_idx is None and len(outputs) >= 3 and outputs[2].ndim == 4:
            masks = np.asarray(outputs[2], dtype=np.float32)

        return boxes, logits, masks

    def _post_process(
        self,
        outputs: list[np.ndarray],
        origin_height: int,
        origin_width: int,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES,
    ) -> list[Detection]:
        """
        Post-process model outputs into ComputerVision-core Detection objects.
        """
        if max_number_boxes <= 0:
            return []

        raw_boxes, raw_logits, raw_masks = self._resolve_outputs(outputs)

        boxes_b0 = raw_boxes[0] if raw_boxes.ndim == 3 else raw_boxes
        logits_b0 = raw_logits[0] if raw_logits.ndim == 3 else raw_logits
        masks_b0 = (raw_masks[0] if raw_masks.ndim == 4 else raw_masks) if raw_masks is not None else None

        if boxes_b0.shape[0] == 0 or logits_b0.shape[0] == 0 or logits_b0.shape[-1] == 0:
            return []

        # Numerically stable sigmoid in float32
        prob = sigmoid(logits_b0)

        scores = np.max(prob, axis=-1)
        labels = np.argmax(prob, axis=-1)
        num_to_keep = min(int(max_number_boxes), len(scores))
        sorted_idx = np.argsort(scores)[::-1][:num_to_keep]

        scores = scores[sorted_idx]
        labels = labels[sorted_idx]
        boxes = boxes_b0[sorted_idx]
        masks = masks_b0[sorted_idx] if masks_b0 is not None else None

        confidence_mask = scores > confidence_threshold
        scores = scores[confidence_mask]
        labels = labels[confidence_mask]
        boxes = boxes[confidence_mask]
        if masks is not None:
            masks = masks[confidence_mask]

        if len(scores) == 0:
            return []

        norm_boxes = box_cxcywh_to_xywh(boxes)

        unnorm_boxes = norm_boxes.copy()
        unnorm_boxes[..., [0, 2]] *= origin_width
        unnorm_boxes[..., [1, 3]] *= origin_height

        processed_masks = []
        if masks is not None:
            for i in range(len(masks)):
                m = cv2.resize(masks[i].astype(np.float32, copy=False), (origin_width, origin_height))
                m = (m > 0).astype(np.uint8) * 255
                processed_masks.append(m)

        detections: list[Detection] = []
        for i in range(len(scores)):
            mask = processed_masks[i] if processed_masks else None
            detections.append(
                Detection(
                    box=BoundingBox(
                        int(round(float(unnorm_boxes[i, 0]))),
                        int(round(float(unnorm_boxes[i, 1]))),
                        int(round(float(unnorm_boxes[i, 2]))),
                        int(round(float(unnorm_boxes[i, 3]))),
                    ),
                    normalized_box=NormalizedBoundingBox(
                        float(norm_boxes[i, 0]),
                        float(norm_boxes[i, 1]),
                        float(norm_boxes[i, 2]),
                        float(norm_boxes[i, 3]),
                    ),
                    conf=float(scores[i]),
                    class_id=int(labels[i]),
                    mask=mask,
                )
            )

        return detections

    def predict(
        self,
        image: ImageInput,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES,
    ) -> tuple[list[Detection], dict[str, float]]:
        """
        Predict bounding boxes and masks for a single image.
        """
        start_total = time.perf_counter()

        image_bgr = self._load_bgr_image(image)
        origin_height, origin_width = image_bgr.shape[:2]

        start_pre = time.perf_counter()
        input_tensor = self._preprocess(image_bgr)
        end_pre = time.perf_counter()

        start_run = time.perf_counter()
        outputs = self.ort_session_.run(input_tensor)
        end_run = time.perf_counter()

        start_post = time.perf_counter()
        detections = self._post_process(
            outputs,
            origin_height,
            origin_width,
            confidence_threshold,
            max_number_boxes,
        )
        end_post = time.perf_counter()

        end_total = time.perf_counter()

        timings = {
            "preprocess": (end_pre - start_pre) * 1000,
            "ort_run": (end_run - start_run) * 1000,
            "postprocess": (end_post - start_post) * 1000,
            "total": (end_total - start_total) * 1000,
        }

        return detections, timings

    def save_detections(
        self,
        image: ImageInput,
        detections: list[Detection],
        save_image_path: Union[str, os.PathLike],
    ) -> None:
        """
        Draw bounding boxes, masks and class labels on the original image and save it.
        """
        image_bgr = self._load_bgr_image(image)
        result = image_bgr.copy()
        overlay = image_bgr.copy()

        unique_labels = {det.class_id for det in detections}
        label_colors = {label: _class_color(label) for label in unique_labels}

        has_masks = False
        for det in detections:
            if det.mask is not None:
                color = label_colors[det.class_id]
                mask_bool = det.mask > 0
                overlay[mask_bool] = color
                has_masks = True

        if has_masks:
            alpha = 0.5
            cv2.addWeighted(overlay, alpha, result, 1 - alpha, 0, result)

        for det in detections:
            if det.box is None:
                continue
            label = det.class_id
            color = label_colors[label]
            x, y, w, h = det.box.x, det.box.y, det.box.width, det.box.height

            cv2.rectangle(result, (x, y), (x + w, y + h), color, 4)

            text = str(label)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1

            (text_width, text_height), _ = cv2.getTextSize(text, font, font_scale, thickness)

            text_x = x + 5
            text_y = y + 5 + text_height

            cv2.rectangle(
                result,
                (text_x, text_y - text_height - 5),
                (text_x + text_width, text_y + 5),
                color,
                -1,
            )

            cv2.putText(
                result,
                text,
                (text_x, text_y),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )

        save_path_str = os.fspath(save_image_path)
        parent_dir = os.path.dirname(save_path_str)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        if not cv2.imwrite(save_path_str, result):
            raise RuntimeError(f"Failed to save annotated image to: {save_path_str}")


__all__ = [
    "BoundingBox",
    "NormalizedBoundingBox",
    "Detection",
    "Detections",
    "RFDETRModel",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "DEFAULT_MAX_NUMBER_BOXES",
]
