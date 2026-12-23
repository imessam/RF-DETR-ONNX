# Python API Reference

Auto-generated API documentation for all Python modules in the `python/modules/` package.

---

## `modules.model`

The main high-level module for running RF-DETR inference. Returns shared `Detection` objects from `cv_core.detection_data` (in `libs/ComputerVision-core`, re-exported by `modules.model`).

::: modules.model.RFDETRModel
    options:
      show_root_heading: true
      members:
        - __init__
        - predict
        - save_detections

---

## `modules.onnx_runtime`

Re-exports the shared `OnnxRuntimeSession` from `cv_core.onnx_runtime` (`libs/ComputerVision-core`), supporting `device` (`"gpu"` / `"cpu"`), `provider` (`"auto"` / `"tensorrt"` / `"cuda"` / `"cpu"`), and `trt_cache_path`.

::: cv_core.onnx_runtime.session.OnnxRuntimeSession
    options:
      show_root_heading: true
      members:
        - __init__
        - run
        - get_input_shape
        - get_input_name
        - get_output_names
        - get_active_provider
        - get_inputs

---

## `modules.utils`

::: modules.utils
    options:
      show_root_heading: true
      members:
        - open_image
        - sigmoid
        - box_cxcywh_to_xywh
        - box_cxcywh_to_xyxyn

---

## Data Structures (`libs/ComputerVision-core`)

### `Detection`

| Field | Type | Description |
|-------|------|-------------|
| `box` | `BoundingBox \| None` | Pixel bounding box (`.x`, `.y`, `.width`, `.height`, `.to_list()`) |
| `normalized_box` | `NormalizedBoundingBox \| None` | Normalized `[0, 1]` bounding box (`.x`, `.y`, `.width`, `.height`, `.to_list()`) |
| `conf` | `float` | Confidence score in `[0, 1]` |
| `class_id` | `int` | Predicted class index |
| `track_id` | `int` | Optional tracking ID (`-1` when untracked) |
| `is_tracked` | `bool` | Whether the detection is tracked |
| `mask` | `np.ndarray \| None` | Binary uint8 segmentation mask `(H, W)`, or `None` for detection-only models |

### Timings Dictionary

| Key | Description |
|-----|-------------|
| `"preprocess"` | Image resize + normalize + tensor creation (ms) |
| `"ort_run"` | ONNX Runtime session execution (ms) |
| `"postprocess"` | Score filtering, box decoding, mask resize (ms) |
| `"total"` | End-to-end wall time including I/O (ms) |

---

## Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `DEFAULT_CONFIDENCE_THRESHOLD` | `0.5` | Default score cutoff |
| `DEFAULT_MAX_NUMBER_BOXES` | `300` | Max detections returned |
