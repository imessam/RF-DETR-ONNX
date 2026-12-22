from typing import List, Union

class BoundingBox:
    def __init__(self, x : int = 0, y : int = 0, width : int = 0, height : int = 0):

        """
        Initializes a BoundingBox object with the given parameters.

        Parameters:
            x (int): The x coordinate of the bounding box.
            y (int): The y coordinate of the bounding box.
            width (int): The width of the bounding box.
            height (int): The height of the bounding box.
        """
        self.x = x
        self.y = y
        self.width = width
        self.height = height


class NormalizedBoundingBox:

    def __init__(self, x : float = 0.0, y : float = 0.0, width : float = 0.0, height : float = 0.0):

        """
        Initializes a NormalizedBoundingBox object with the given parameters.

        Parameters:
            x (float): The x coordinate of the normalized bounding box.
            y (float): The y coordinate of the normalized bounding box.
            width (float): The width of the normalized bounding box.
            height (float): The height of the normalized bounding box.
        """
        self.x = x
        self.y = y
        self.width = width
        self.height = height


class Detection:
    def __init__(self):
        
        """
        Initializes a Detection object with the given parameters.

        Parameters:
            box (BoundingBox): The bounding box associated with the detection.
            conf (float): The confidence of the detection.
            classId (int): The class ID of the detection.
            trackId (int): The tracking ID of the detection.
            is_tracked (bool): Whether the detection is being tracked.
        """
        self.box : Union[BoundingBox, None] = None
        self.normalized_box : Union[NormalizedBoundingBox, None] = None
        self.conf : float = 0.0
        self.class_id : int = -1
        self.track_id : int  = -1
        self.is_tracked : bool = False

class Detections:
    def __init__(self):
        self.vec_detections : Union[List[Detection], None] = None
        self.fps_detection : float = 0.0

