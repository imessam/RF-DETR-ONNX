# Tools

The `tools/` directory contains scripts for exporting RF-DETR models from PyTorch checkpoints to ONNX format.

---

## `export_roboflow.py`

Export a Roboflow fine-tuned RF-DETR checkpoint (`.pth`) to ONNX.

### Requirements

Install the `export` extra:

```bash
uv sync --extra export
# or
pip install ".[export]"
```

### Usage

```bash
uv run python tools/export_roboflow.py \
    --weights path/to/checkpoint.pth \
    --model-type nano \
    --output-dir models/ \
    --opset 17
```

### Parameters

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--model-type` | `str` | **Required** | Architecture: `atto`, `femto`, `pico`, `nano`, `small`, `medium`, `large`, `base`, `xlarge`, `2xlarge`, `seg-nano`, `seg-small`, `seg-medium`, `seg-large`, `seg-xlarge`, `seg-2xlarge`, `seg-preview`, `keypoint-preview` |
| `--weights` | `str` | `None` | Optional path to a local `.pth` checkpoint (omit to export pretrained COCO weights) |
| `--output-dir` | `str` | `models/` | Directory to save the exported ONNX model |
| `--opset` | `int` | `17` | ONNX opset version |
| `--batch-size` | `int` | `1` | Static batch size for export |
| `--dynamic-batch` | flag | off | Export with a dynamic batch dimension (`rfdetr >= 1.9`) |
| `--resolution` | `int` | `None` | Optional custom square input resolution |
| `--cpu-compact` | flag | off | Export compact CPU ONNX for `atto`/`femto`/`pico` (`rfdetr_plus >= 1.3`) |
| `--no-simplify` | flag | off | Disable `onnxsim` simplification (for legacy `rfdetr < 1.9`) |

### Output

The script places the exported ONNX model under a folder named after the checkpoint stem (or `rf-detr-<model-type>` when exporting pretrained weights):

```
<output-dir>/<stem>/
```

---

## `export.py`

Low-level ONNX export utility. Uses `rfdetr.from_checkpoint()` (with legacy backbone-parameter fallback) to auto-detect the model architecture from a checkpoint and export it to ONNX.

### Usage

```bash
uv run python tools/export.py \
    --checkpoint path/to/checkpoint.pth \
    --model-name output.onnx
```

### Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | **Required** | Path to the `.pth`, `.pt`, or `.ckpt` checkpoint file |
| `--model-name` | *(derived from checkpoint name)* | Output ONNX filename |
| `--no-simplify` | off | Disable `onnxsim` simplification |
| `--accept-platform-license` | off | Confirm acceptance of Roboflow PML 1.0 when exporting Plus models |

---

## `download_onnx.sh`

Downloads the **ONNX Runtime C++ library** (not models) for Linux x64. Useful when you need to manually install the ONNX Runtime C++ library for the C++ build.

```bash
# Download CPU version (default)
bash tools/download_onnx.sh

# Download GPU version
bash tools/download_onnx.sh -d gpu

# Specify a version and output directory
bash tools/download_onnx.sh -v 1.21.0 -d gpu -o libs/onnx
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `-v <version>` | `1.21.0` | ONNX Runtime version to download |
| `-d <device>` | `cpu` | Device type: `cpu` or `gpu` |
| `-o <dir>` | `libs/onnx` | Output directory |

After downloading, pass the extracted directory to CMake:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT_DIR=$(pwd)/libs/onnx/onnxruntime-linux-x64-1.21.0
```

!!! tip "Pre-converted ONNX models"
    To download pre-converted RF-DETR ONNX **models** (not the runtime), run the benchmark or test scripts — they auto-download models from the GitHub release. Or download manually from [Hugging Face](https://huggingface.co/PierreMarieCurie/rf-detr-onnx/tree/main).

---

## `export_fp16.py`

Convert an existing ONNX model to **FP16 (float16)** or **mixed-precision**. This is highly recommended for GPU inference to reduce model size by 50% and improve throughput.

### Requirements

Install the `export` extra:

```bash
uv sync --extra export
# or
pip install ".[export]"
```

### Usage

**Full FP16 Conversion:**

```bash
uv run python tools/export_fp16.py \
    --input models/rf-detr-nano.onnx \
    --output models/rf-detr-nano_fp16.onnx \
    --keep-io-types
```

**Mixed-Precision (GPU only):**

```bash
uv run python tools/export_fp16.py \
    --input models/rf-detr-nano.onnx \
    --mixed-precision \
    --sample-input sample_input.npy
```

### Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--input` | **Required** | Path to the input `.onnx` model |
| `--output` | *(input_stem)_fp16.onnx* | Path for the output ONNX model |
| `--keep-io-types` / `--no-keep-io-types` | `False` (FP16) / `True` (mixed) | Keep model inputs/outputs as float32 |
| `--mixed-precision` | `False` | Use auto mixed-precision (requires GPU + `--sample-input`) |
| `--sample-input` | `None` | Path to a `.npy` file with sample input (for mixed-precision) |
| `--op-block-list` | `DEFAULT` | List of op types to leave as float32 |
| `--node-block-list` | `None` | List of node names to leave as float32 |

---

## Supported Model Types

### Object Detection

| `--model-type` | Class | Backbone | Params | Default Resolution | License / Extra |
|----------------|-------|----------|--------|--------------------|-----------------|
| `atto` | `RFDETRAtto` | PE-Core-T | 7.4M | 380×380 | PML 1.0 (`export-plus`) |
| `femto` | `RFDETRFemto` | PE-Core-T | 7.9M | 384×384 | PML 1.0 (`export-plus`) |
| `pico` | `RFDETRPico` | PE-Core-T | 8.4M | 560×560 | PML 1.0 (`export-plus`) |
| `nano` | `RFDETRNano` | DINOv2-S | 30.5M | 384×384 | Apache 2.0 (`export`) |
| `small` | `RFDETRSmall` | DINOv2-S | 32.1M | 512×512 | Apache 2.0 (`export`) |
| `medium` | `RFDETRMedium` | DINOv2-S | 33.7M | 576×576 | Apache 2.0 (`export`) |
| `large` | `RFDETRLarge` | DINOv2-S | 33.9M | 704×704 | Apache 2.0 (`export`) |
| `xlarge` | `RFDETRXLarge` | DINOv2-B | 126.4M | 700×700 | PML 1.0 (`export-plus`) |
| `2xlarge` | `RFDETR2XLarge` | DINOv2-B | 126.9M | 880×880 | PML 1.0 (`export-plus`) |

### Instance Segmentation (All Apache 2.0)

| `--model-type` | Class | Params | Default Resolution |
|----------------|-------|--------|--------------------|
| `seg-nano` | `RFDETRSegNano` | 33.6M | 312×312 |
| `seg-small` | `RFDETRSegSmall` | 33.7M | 384×384 |
| `seg-medium` | `RFDETRSegMedium` | 35.7M | 432×432 |
| `seg-large` | `RFDETRSegLarge` | 36.2M | 504×504 |
| `seg-xlarge` | `RFDETRSegXLarge` | 38.1M | 624×624 |
| `seg-2xlarge` | `RFDETRSeg2XLarge` | 38.6M | 768×768 |

### Keypoint Detection (Preview, Apache 2.0)

| `--model-type` | Class | Params | Default Resolution |
|----------------|-------|--------|--------------------|
| `keypoint-preview` | `RFDETRKeypointPreview` | 40.7M | 576×576 |
