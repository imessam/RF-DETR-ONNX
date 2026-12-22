from typing import Any, List, Optional


class BoundingBox:
    """Bounding box in pixel coordinates [x, y, width, height]."""

    def __init__(self, x: int = 0, y: int = 0, width: int = 0, height: int = 0):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def to_list(self) -> list[int]:
        """Return bounding box coordinates as [x, y, width, height]."""
        return [self.x, self.y, self.width, self.height]


class NormalizedBoundingBox:
    """Normalized bounding box in [0, 1] coordinates [x, y, width, height]."""

    def __init__(
        self, x: float = 0.0, y: float = 0.0, width: float = 0.0, height: float = 0.0
    ):
        self.x = x
        self.y = y
        self.width = width
        self.height = height

    def to_list(self) -> list[float]:
        """Return normalized bounding box coordinates as [x, y, width, height]."""
        return [self.x, self.y, self.width, self.height]


class Detection:
    """Single object detection with optional tracking and segmentation mask."""

    def __init__(
        self,
        box: Optional[BoundingBox] = None,
        normalized_box: Optional[NormalizedBoundingBox] = None,
        conf: float = 0.0,
        class_id: int = -1,
        track_id: int = -1,
        is_tracked: bool = False,
        mask: Optional[Any] = None,
    ):
        self.box: Optional[BoundingBox] = box
        self.normalized_box: Optional[NormalizedBoundingBox] = normalized_box
        self.conf: float = conf
        self.class_id: int = class_id
        self.track_id: int = track_id
        self.is_tracked: bool = is_tracked
        self.mask: Optional[Any] = mask


class Detections:
    """Collection of detections with detection FPS metadata."""

    def __init__(
        self,
        vec_detections: Optional[List[Detection]] = None,
        fps_detection: float = 0.0,
    ):
        self.vec_detections: Optional[List[Detection]] = vec_detections
        self.fps_detection: float = fps_detection
