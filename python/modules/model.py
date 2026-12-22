import numpy as np
import random
import sys
import time
import os
from typing import Optional, Union, List
from PIL import Image
import cv2
import onnxruntime as ort
from .onnx_runtime import OnnxRuntimeSession
from .utils import sigmoid, box_cxcywh_to_xywh

# Add DetectionData to path
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "..", "libs", "DetectionData", "python", "modules"))
from detection import Detection, BoundingBox, NormalizedBoundingBox

DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_MAX_NUMBER_BOXES = 300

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
        self.ort_session = OnnxRuntimeSession(model_path, device=device)
        input_shape = self.ort_session.get_input_shape()
        self.input_height, self.input_width = input_shape[2:]
        
        # Pre-convert normalization constants for speed
        self.means = np.array(self.MEANS, dtype=np.float32).reshape(3, 1, 1)
        self.stds = np.array(self.STDS, dtype=np.float32).reshape(3, 1, 1)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess the input image for inference.

        Args:
            image (np.ndarray): Input image (H, W, C) in BGR format.

        Returns:
            np.ndarray: Preprocessed image batch (1, C, H, W).
        """
        # Convert BGR (OpenCV) to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Resize the image to the model's input size
        image = cv2.resize(image, (self.input_width, self.input_height))

        # Convert image to float32 and normalize pixel values
        image = image.astype(np.float32) / 255.0

        # Change dimensions from HWC to CHW before normalization
        image = np.transpose(image, (2, 0, 1))

        # Normalize (vectorized)
        image = (image - self.means) / self.stds

        # Add batch dimension
        image = np.expand_dims(image.astype(np.float32), axis=0)

        return image

    def _post_process(
        self, 
        outputs: list[np.ndarray], 
        origin_height: int, 
        origin_width: int, 
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD, 
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES
    ) -> list[Detection]:
        """
        Post-process the model's output to extract bounding boxes and class information.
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
        # Apply sigmoid activation
        prob = sigmoid(outputs[1]) 
        
        # Get detections with highest confidence and limit to max_number_boxes
        scores = np.max(prob, axis=2).squeeze()
        labels = np.argmax(prob, axis=2).squeeze()
        sorted_idx = np.argsort(scores)[::-1]
        
        scores = scores[sorted_idx]
        labels = labels[sorted_idx]
        boxes = outputs[0].squeeze()[sorted_idx]
        
        # Filter detections based on the confidence threshold
        confidence_mask = scores > confidence_threshold
        scores = scores[confidence_mask][:max_number_boxes]
        labels = labels[confidence_mask][:max_number_boxes]
        boxes = boxes[confidence_mask][:max_number_boxes]
        
        # Convert boxes from cxcywh to xywh format (normalized)
        # Note: input boxes are already normalized cxcywh from the model
        from .utils import box_cxcywh_to_xywh
        norm_boxes = box_cxcywh_to_xywh(boxes)
        
        # Calculate unnormalized boxes
        unnorm_boxes = norm_boxes.copy()
        unnorm_boxes[..., [0, 2]] *= origin_width
        unnorm_boxes[..., [1, 3]] *= origin_height
        
        # Create list of Detection objects
        detections = []
        for i in range(len(scores)):
            det = Detection()
            det.conf = float(scores[i])
            det.class_id = int(labels[i])
            det.normalized_box = NormalizedBoundingBox(
                float(norm_boxes[i, 0]),
                float(norm_boxes[i, 1]),
                float(norm_boxes[i, 2]),
                float(norm_boxes[i, 3])
            )
            det.box = BoundingBox(
                int(unnorm_boxes[i, 0]),
                int(unnorm_boxes[i, 1]),
                int(unnorm_boxes[i, 2]),
                int(unnorm_boxes[i, 3])
            )
            detections.append(det)
            
        return detections

    def predict(
        self, 
        image: Union[np.ndarray, Image.Image], 
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD, 
        max_number_boxes: int = DEFAULT_MAX_NUMBER_BOXES
    ) -> tuple[list[Detection], dict[str, float]]:
        """
        Predict bounding boxes for a single image.
        
        Args:
            image: Input image (OpenCV format BGR or PIL Image).
            confidence_threshold: Confidence threshold for filtering boxes.
            max_number_boxes: Maximum number of boxes to return.
            
        Returns:
            A tuple of (detections, timings).
        """
        start_total = time.perf_counter()
        
        # 0. Convert PIL image to OpenCV context if necessary
        if isinstance(image, Image.Image):
            image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
        origin_height, origin_width = image.shape[:2]
        
        # 1. Pre-process
        start_pre = time.perf_counter()
        input_tensor = self._preprocess(image)
        end_pre = time.perf_counter()
        
        # 2. Inference
        start_run = time.perf_counter()
        outputs = self.ort_session.run(input_tensor)
        end_run = time.perf_counter()
        
        # 3. Post-process
        start_post = time.perf_counter()
        detections = self._post_process(
            outputs, 
            origin_height, 
            origin_width, 
            confidence_threshold, 
            max_number_boxes
        )
        end_post = time.perf_counter()
        
        end_total = time.perf_counter()
        
        timings = {
            "preprocess": (end_pre - start_pre) * 1000,
            "ort_run": (end_run - start_run) * 1000,
            "postprocess": (end_post - start_post) * 1000,
            "total": (end_total - start_total) * 1000
        }
        
        return detections, timings

    def save_detections(
        self, 
        image: np.ndarray, 
        detections: list[Detection], 
        save_image_path: str
    ) -> None:
        """
        Draw bounding boxes and class labels on the original image and save it.

        Args:
            image (np.ndarray): Original image (BGR).
            detections (list[Detection]): List of Detection objects.
            save_image_path (str): Path to save the result.
        """
        result = image.copy()

        # Generate a color for each unique label (BGR)
        unique_labels = {det.class_id for det in detections}
        label_colors = {
            label: (random.randint(0, 255),
                    random.randint(0, 255),
                    random.randint(0, 255))
            for label in unique_labels
        }

        # Draw boxes and labels on the result
        for det in detections:
            label = det.class_id
            color = label_colors[label]
            box = det.box
            
            # box is BoundingBox object
            x, y, w, h = box.x, box.y, box.width, box.height
            
            # Draw bounding box
            cv2.rectangle(result, (x, y), (x + w, y + h), color, 4)

            # Draw label text background
            text = str(label)
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
            
            text_x = x + 5
            text_y = y + 5 + text_height
            
            cv2.rectangle(result, (text_x, text_y - text_height - 5), (text_x + text_width, text_y + 5), color, -1)
            
            # Draw label text
            text_color = (255, 255, 255)
            cv2.putText(result, text, (text_x, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)

        # Save
        cv2.imwrite(save_image_path, result)
