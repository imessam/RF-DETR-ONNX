import io
import os
from typing import Union

import numpy as np
import requests
from PIL import Image


def open_image(path: Union[str, os.PathLike], timeout: float = 30.0) -> Image.Image:
    """Open an image from a local path or an HTTP(S) URL as RGB."""
    path_str = os.fspath(path)
    if path_str.startswith(("http://", "https://")):
        response = requests.get(path_str, timeout=timeout)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content))
    else:
        if os.path.exists(path_str):
            img = Image.open(path_str)
        else:
            raise FileNotFoundError(f"The file {path_str} does not exist.")
    return img.convert("RGB")


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Compute a numerically stable sigmoid in at least float32 precision."""
    arr = np.asarray(x)
    work_dtype = np.result_type(arr.dtype, np.float32)
    clipped = np.clip(arr.astype(work_dtype, copy=False), -88.0, 88.0)
    return 1.0 / (1.0 + np.exp(-clipped))

def box_cxcywh_to_xyxyn(x: np.ndarray) -> np.ndarray:
    """Convert boxes from center x, y, width, height (cxcywh) to min/max format (xyxyn)."""
    cx, cy, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    xmin = cx - w / 2
    ymin = cy - h / 2
    xmax = cx + w / 2
    ymax = cy + h / 2
    return np.stack([xmin, ymin, xmax, ymax], axis=-1)

def box_cxcywh_to_xywh(x: np.ndarray) -> np.ndarray:
    """Convert boxes from center x, y, width, height (cxcywh) to x_left, y_top, width, height (xywh)."""
    cx, cy, w, h = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    x_left = cx - w / 2
    y_top = cy - h / 2
    return np.stack([x_left, y_top, w, h], axis=-1)

