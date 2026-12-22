import os
import sys

import numpy as np
import pytest
from PIL import Image

# Add project root to path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from modules.utils import box_cxcywh_to_xywh, box_cxcywh_to_xyxyn, open_image, sigmoid


def test_sigmoid():
    x = np.array([-100.0, 0.0, 100.0], dtype=np.float32)
    output = sigmoid(x)

    assert np.all(np.isfinite(output))
    assert output[0] < 0.01
    assert abs(output[1] - 0.5) < 1e-6
    assert output[2] > 0.99


def test_sigmoid_fp16_stability():
    # Extreme negative logits (common in DETR background queries) overflow float16 exp(-x)
    x = np.array([-20.0, -12.0, 0.0, 4.0, 20.0], dtype=np.float16)
    output = sigmoid(x)

    assert output.dtype == np.float32
    assert np.all(np.isfinite(output))
    assert output[0] < 1e-6
    assert abs(output[2] - 0.5) < 1e-6
    assert output[3] > 0.98
    assert output[4] > 0.9999


def test_box_cxcywh_to_xyxyn():
    # Input: cx, cy, w, h
    x = np.array([[0.5, 0.5, 0.2, 0.4]])
    expected = np.array([[0.4, 0.3, 0.6, 0.7]])
    output = box_cxcywh_to_xyxyn(x)

    np.testing.assert_allclose(output, expected, atol=1e-6)


def test_box_cxcywh_to_xywh():
    # Input: cx, cy, w, h
    x = np.array([[0.5, 0.5, 0.2, 0.4]])
    expected = np.array([[0.4, 0.3, 0.2, 0.4]])
    output = box_cxcywh_to_xywh(x)

    np.testing.assert_allclose(output, expected, atol=1e-6)


def test_open_image_local_and_missing(tmp_path):
    img_path = tmp_path / "sample.png"
    Image.new("RGBA", (16, 12), color=(10, 20, 30, 128)).save(img_path)

    loaded = open_image(img_path)
    assert loaded.mode == "RGB"
    assert loaded.size == (16, 12)

    with pytest.raises(FileNotFoundError):
        open_image(tmp_path / "does_not_exist.png")

