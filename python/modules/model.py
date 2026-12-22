import os
import time
from dataclasses import dataclass
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image

from .onnx_runtime import OnnxRuntimeSession
from .utils import box_cxcywh_to_xywh, open_image, sigmoid

ImageInput = Union[str, os.PathLike, np.ndarray, Image.Image]


@dataclass
class Detection:
    score: float
    label: int
    normalized_box: np.ndarray  # [x, y, w, h] normalized
    unnormalized_box: np.ndarray  # [x, y, w, h] in pixels
    mask: Optional[np.ndarray] = None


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

    def __init__(self, model_path: str, device: str = "gpu"):
        """
        Initialize the RF-DETR model.

        Args:
            model_path (str): Path to the ONNX model file.
            device (str): Device preference ("gpu" or "cpu").
        """
        self.ort_session_ = OnnxRuntimeSession(model_path, device=device)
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
                # Fallback to PIL for formats OpenCV may not decode directly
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
            # Convert BGR (OpenCV) to RGB
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Resize the image to the model's input size
            resized = cv2.resize(rgb, (self.input_width, self.input_height))
            # Convert to float32 [0, 1] and HWC -> CHW
            chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))

        # Normalize (vectorized) and add batch dimension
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
            # Only treat a 3rd output as masks when it has 4D shape (B, Q, H, W)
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
        Post-process the model's output to extract bounding boxes, masks, and class information.
        Inspired by the PostProcess class in rfdetr/lwdetr.py: https://github.com/roboflow/rf-detr/blob/1.3.0/rfdetr/models/lwdetr.py#L701

        Args:
            outputs (list[np.ndarray]): Raw model outputs.
            origin_height (int): Original image height.
            origin_width (int): Original image width.
            confidence_threshold (float): Confidence threshold for filtering.
            max_number_boxes (int): Maximum number of boxes to return.

        Returns:
            list[Detection]: A list of Detection objects.
        """
        if max_number_boxes <= 0:
            return []

        raw_boxes, raw_logits, raw_masks = self._resolve_outputs(outputs)

        # Index batch 0 explicitly (safe for any query count, e.g. 200 for Femto/Pico or 300 for Nano..2XL)
        boxes_b0 = raw_boxes[0] if raw_boxes.ndim == 3 else raw_boxes
        logits_b0 = raw_logits[0] if raw_logits.ndim == 3 else raw_logits
        masks_b0 = (raw_masks[0] if raw_masks.ndim == 4 else raw_masks) if raw_masks is not None else None

        if boxes_b0.shape[0] == 0 or logits_b0.shape[0] == 0 or logits_b0.shape[-1] == 0:
            return []

        # Apply numerically stable sigmoid in float32
        prob = sigmoid(logits_b0)

        # Get detections with highest confidence and limit to max_number_boxes
        scores = np.max(prob, axis=-1)
        labels = np.argmax(prob, axis=-1)
        num_to_keep = min(int(max_number_boxes), len(scores))
        sorted_idx = np.argsort(scores)[::-1][:num_to_keep]

        scores = scores[sorted_idx]
        labels = labels[sorted_idx]
        boxes = boxes_b0[sorted_idx]
        masks = masks_b0[sorted_idx] if masks_b0 is not None else None

        # Filter detections based on the confidence threshold
        confidence_mask = scores > confidence_threshold
        scores = scores[confidence_mask]
        labels = labels[confidence_mask]
        boxes = boxes[confidence_mask]
        if masks is not None:
            masks = masks[confidence_mask]

        if len(scores) == 0:
            return []

        # Convert boxes from cxcywh to xywh format (normalized)
        norm_boxes = box_cxcywh_to_xywh(boxes)

        # Calculate unnormalized boxes
        unnorm_boxes = norm_boxes.copy()
        unnorm_boxes[..., [0, 2]] *= origin_width
        unnorm_boxes[..., [1, 3]] *= origin_height

        # Resize the masks to the original image size if available (always float32 for OpenCV)
        processed_masks = []
        if masks is not None:
            for i in range(len(masks)):
                m = cv2.resize(masks[i].astype(np.float32, copy=False), (origin_width, origin_height))
                m = (m > 0).astype(np.uint8) * 255
                processed_masks.append(m)

        # Create list of Detection objects
        detections = []
        for i in range(len(scores)):
            mask = processed_masks[i] if processed_masks else None
            detections.append(
                Detection(
                    score=float(scores[i]),
                    label=int(labels[i]),
                    normalized_box=norm_boxes[i],
                    unnormalized_box=unnorm_boxes[i],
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

        Args:
            image: Input image (file path, URL, OpenCV BGR numpy array, or PIL Image).
            confidence_threshold: Confidence threshold for filtering boxes.
            max_number_boxes: Maximum number of boxes to return.

        Returns:
            A tuple of (detections, timings).
        """
        start_total = time.perf_counter()

        # 0. Load / normalize input image to BGR numpy array
        image_bgr = self._load_bgr_image(image)
        origin_height, origin_width = image_bgr.shape[:2]

        # 1. Pre-process
        start_pre = time.perf_counter()
        input_tensor = self._preprocess(image_bgr)
        end_pre = time.perf_counter()

        # 2. Inference
        start_run = time.perf_counter()
        outputs = self.ort_session_.run(input_tensor)
        end_run = time.perf_counter()

        # 3. Post-process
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

        Args:
            image: Original image (file path, URL, OpenCV BGR array, or PIL Image).
            detections (list[Detection]): List of Detection objects.
            save_image_path: Path to save the result.
        """
        image_bgr = self._load_bgr_image(image)
        result = image_bgr.copy()
        overlay = image_bgr.copy()

        # Generate a deterministic color for each unique label (BGR)
        unique_labels = {det.label for det in detections}
        label_colors = {label: _class_color(label) for label in unique_labels}

        # Draw masks on the overlay
        has_masks = False
        for det in detections:
            if det.mask is not None:
                color = label_colors[det.label]
                mask_bool = det.mask > 0
                overlay[mask_bool] = color
                has_masks = True

        # Blend the overlay with the original image when masks are present
        if has_masks:
            alpha = 0.5
            cv2.addWeighted(overlay, alpha, result, 1 - alpha, 0, result)

        # Draw boxes and labels on the result
        for det in detections:
            label = det.label
            color = label_colors[label]
            box = det.unnormalized_box

            # box is [x, y, w, h] float or int, convert to int for cv2
            x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])

            # Draw bounding box
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 4)

            # Draw label text background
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

            # Draw label text
            text_color = (255, 255, 255)
            cv2.putText(
                result,
                text,
                (text_x, text_y),
                font,
                font_scale,
                text_color,
                thickness,
                cv2.LINE_AA,
            )

        # Ensure parent directory exists and verify write succeeded
        save_path_str = os.fspath(save_image_path)
        parent_dir = os.path.dirname(save_path_str)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        if not cv2.imwrite(save_path_str, result):
            raise RuntimeError(f"Failed to save annotated image to: {save_path_str}")
