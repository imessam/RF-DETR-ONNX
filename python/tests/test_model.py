import os
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image
import pytest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
for p in (REPO_ROOT, PYTHON_DIR, TOOLS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from modules.model import RFDETRModel


def _build_synthetic_rfdetr_onnx(
    out_path: Path,
    height: int = 32,
    width: int = 32,
    num_queries: int = 10,
    num_classes: int = 5,
    fp16: bool = False,
    with_masks: bool = False,
    dynamic_batch: bool = False,
    reverse_box_logit_order: bool = False,
    extra_3d_output: bool = False,
) -> Path:
    """Create a minimal, valid ONNX model mimicking RF-DETR I/O contracts."""
    elem_type = TensorProto.FLOAT16 if fp16 else TensorProto.FLOAT
    np_dtype = np.float16 if fp16 else np.float32

    boxes_val = np.zeros((1, num_queries, 4), dtype=np_dtype)
    boxes_val[0, 0] = [0.5, 0.5, 0.4, 0.2]  # cx, cy, w, h -> xywh: [0.3, 0.4, 0.4, 0.2]
    boxes_val[0, 1] = [0.25, 0.75, 0.2, 0.3]

    logits_val = np.full((1, num_queries, num_classes), -15.0, dtype=np_dtype)
    logits_val[0, 0, 2] = 4.0  # sigmoid(4.0) ~ 0.982
    logits_val[0, 1, 4] = 2.0  # sigmoid(2.0) ~ 0.881

    boxes_init = numpy_helper.from_array(boxes_val, name="boxes_const")
    logits_init = numpy_helper.from_array(logits_val, name="logits_const")
    initializers = [boxes_init, logits_init]

    nodes = [
        helper.make_node("Identity", inputs=["boxes_const"], outputs=["dets"]),
        helper.make_node("Identity", inputs=["logits_const"], outputs=["labels"]),
    ]

    batch_dim = "batch_size" if dynamic_batch else 1
    input_vi = helper.make_tensor_value_info("input", elem_type, [batch_dim, 3, height, width])
    dets_vi = helper.make_tensor_value_info("dets", elem_type, [1, num_queries, 4])
    labels_vi = helper.make_tensor_value_info("labels", elem_type, [1, num_queries, num_classes])

    outputs_vi = [labels_vi, dets_vi] if reverse_box_logit_order else [dets_vi, labels_vi]

    if with_masks:
        masks_val = np.full((1, num_queries, 8, 8), -2.0, dtype=np_dtype)
        masks_val[0, 0, 2:6, 2:6] = 3.0
        masks_val[0, 1, 0:4, 0:4] = 2.5
        initializers.append(numpy_helper.from_array(masks_val, name="masks_const"))
        nodes.append(helper.make_node("Identity", inputs=["masks_const"], outputs=["masks"]))
        outputs_vi.append(helper.make_tensor_value_info("masks", elem_type, [1, num_queries, 8, 8]))

    if extra_3d_output:
        kp_val = np.zeros((1, num_queries, 51), dtype=np_dtype)
        initializers.append(numpy_helper.from_array(kp_val, name="kp_const"))
        nodes.append(helper.make_node("Identity", inputs=["kp_const"], outputs=["keypoints"]))
        outputs_vi.append(helper.make_tensor_value_info("keypoints", elem_type, [1, num_queries, 51]))

    graph = helper.make_graph(
        nodes=nodes,
        name="synthetic_rfdetr",
        inputs=[input_vi],
        outputs=outputs_vi,
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


@pytest.mark.parametrize(
    "height,width,num_queries",
    [
        (380, 380, 300),  # RF-DETR Atto
        (384, 384, 200),  # RF-DETR Femto
        (560, 560, 200),  # RF-DETR Pico
        (312, 312, 200),  # RF-DETR Seg Nano
    ],
)
def test_new_rfdetr_model_resolutions_and_queries(tmp_path, height, width, num_queries):
    model_path = _build_synthetic_rfdetr_onnx(
        tmp_path / f"model_{height}_{num_queries}.onnx",
        height=height,
        width=width,
        num_queries=num_queries,
    )
    model = RFDETRModel(str(model_path), device="cpu")
    img = np.full((100, 200, 3), 128, dtype=np.uint8)

    dets, timings = model.predict(img, confidence_threshold=0.5)
    assert len(dets) == 2
    assert dets[0].class_id == 2
    assert dets[0].conf > 0.95
    np.testing.assert_allclose(dets[0].normalized_box.to_list(), [0.3, 0.4, 0.4, 0.2], atol=1e-4)
    np.testing.assert_allclose(dets[0].box.to_list(), [60, 40, 80, 20], atol=1)
    assert dets[1].class_id == 4
    assert timings["total"] >= 0.0


def test_pure_fp16_segmentation_model(tmp_path):
    """Pure FP16 model (FP16 inputs + FP16 boxes/logits/masks) must not overflow or crash cv2.resize."""
    model_path = _build_synthetic_rfdetr_onnx(
        tmp_path / "seg_fp16.onnx",
        height=32,
        width=32,
        num_queries=16,
        fp16=True,
        with_masks=True,
    )
    model = RFDETRModel(str(model_path), device="cpu")
    img = np.full((64, 80, 3), 200, dtype=np.uint8)

    dets, _ = model.predict(img, confidence_threshold=0.5)
    assert len(dets) == 2
    assert dets[0].mask is not None
    assert dets[0].mask.shape == (64, 80)
    assert dets[0].mask.dtype == np.uint8
    assert np.any(dets[0].mask == 255)

    out_img = tmp_path / "nested" / "seg_out.jpg"
    model.save_detections(img, dets, out_img)
    assert out_img.is_file()


def test_predict_and_save_accept_path_and_pil_formats(tmp_path):
    model_path = _build_synthetic_rfdetr_onnx(tmp_path / "det.onnx", dynamic_batch=True)
    model = RFDETRModel(str(model_path), device="cpu")

    img_path = tmp_path / "input.png"
    pil_rgba = Image.new("RGBA", (120, 80), color=(40, 80, 120, 255))
    pil_rgba.save(img_path)

    dets_str, _ = model.predict(str(img_path))
    assert len(dets_str) == 2

    dets_path, _ = model.predict(img_path)
    assert len(dets_path) == 2

    dets_rgba, _ = model.predict(pil_rgba)
    dets_gray, _ = model.predict(pil_rgba.convert("L"))
    assert len(dets_rgba) == 2
    assert len(dets_gray) == 2

    out_path = tmp_path / "annotated" / "out.jpg"
    model.save_detections(str(img_path), dets_str, str(out_path))
    assert out_path.is_file()
    saved = cv2.imread(str(out_path))
    assert saved is not None and saved.shape[:2] == (80, 120)


def test_reordered_outputs_and_extra_non_mask_output(tmp_path):
    model_path = _build_synthetic_rfdetr_onnx(
        tmp_path / "reordered.onnx",
        reverse_box_logit_order=True,
        extra_3d_output=True,
    )
    model = RFDETRModel(str(model_path), device="cpu")
    img = np.zeros((50, 50, 3), dtype=np.uint8)

    dets, _ = model.predict(img, confidence_threshold=0.5)
    assert len(dets) == 2
    assert dets[0].class_id == 2
    assert dets[0].mask is None


def test_invalid_device_provider_and_zero_max_boxes(tmp_path):
    model_path = _build_synthetic_rfdetr_onnx(tmp_path / "det.onnx")
    with pytest.raises(ValueError, match="Unsupported device"):
        RFDETRModel(str(model_path), device="tpu")

    with pytest.raises(ValueError, match="Unsupported provider"):
        RFDETRModel(str(model_path), device="gpu", provider="rocm")

    model = RFDETRModel(str(model_path), device="gpu", provider="cpu")
    assert model.ort_session_.get_active_provider() == "CPUExecutionProvider"

    img = np.zeros((40, 40, 3), dtype=np.uint8)
    dets, _ = model.predict(img, max_number_boxes=0)
    assert dets == []


def test_export_roboflow_model_registry_includes_all_new_sizes():
    import export_roboflow

    expected = {
        "atto",
        "femto",
        "pico",
        "nano",
        "small",
        "medium",
        "large",
        "base",
        "xlarge",
        "2xlarge",
        "seg-nano",
        "seg-small",
        "seg-medium",
        "seg-large",
        "seg-xlarge",
        "seg-2xlarge",
        "seg-preview",
        "keypoint-preview",
    }
    assert expected.issubset(set(export_roboflow.MODEL_REGISTRY.keys()))
