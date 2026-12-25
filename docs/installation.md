# Installation

## Requirements

- Python 3.10+
- (Optional) CUDA-capable GPU for accelerated inference

---

## Using uv (Recommended)

[uv](https://docs.astral.sh/uv/) is the recommended package manager. Install it first, then:

```bash
git clone https://github.com/imessam/rf-detr-onnx.git
cd rf-detr-onnx
```

`onnxruntime-gpu` is a **base dependency** — GPU acceleration is enabled by default with `uv sync`. There is no separate `--extra gpu`.

```bash
# Default install (GPU via onnxruntime-gpu)
uv sync

# With model export support (Apache 2.0 models)
uv sync --extra export

# With RF-DETR+ export support (Atto, Femto, Pico, XLarge, 2XLarge — PML 1.0)
uv sync --extra export-plus

# With test support
uv sync --extra test

# With documentation tools
uv sync --extra docs
```

!!! tip "CPU-only override"
    If you don't have a GPU, override `onnxruntime-gpu` after syncing:

    ```bash
    uv sync
    .venv/bin/pip uninstall -y onnxruntime-gpu
    .venv/bin/pip install onnxruntime
    ```

---

## Using pip

From the repository root:

```bash
pip install .
```

With optional extras:

```bash
pip install ".[export]"       # Model export (Apache 2.0 sizes)
pip install ".[export-plus]"  # Model export including RF-DETR+ sizes (PML 1.0)
pip install ".[test]"         # Unit & accuracy testing with pytest
pip install ".[docs]"         # Build documentation locally
```

!!! tip "CPU-only installation"
    If you don't have a GPU and `onnxruntime-gpu` fails to install, replace it with the CPU version:

    ```bash
    pip uninstall -y onnxruntime-gpu
    pip install onnxruntime
    ```

---

## C++ Build Requirements

The C++ implementation requires:

| Dependency | Version | Notes |
|------------|---------|-------|
| CMake | ≥ 3.15 | Build system |
| OpenCV | ≥ 4.x | Image processing |
| ONNX Runtime C++ | ≥ 1.17 | Inference engine (≥ 1.23.2 for compact CPU PE models) |
| `imessam/Logger` | Optional | Auto-used when installed or `-DFETCH_EXTERNAL_LOGGER=ON` (built-in header-only fallback otherwise) |
| GoogleTest | Optional | Only required with `-DENABLE_TESTS=ON` (uses system GTest or `FetchContent`) |

### Build

```bash
# Optional: download ONNX Runtime C++ for Linux x64
bash tools/download_onnx.sh -v 1.21.0 -d cpu -o libs/onnx

cd cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT_DIR=/path/to/onnxruntime
make -j$(nproc)
```

!!! tip
    Set `ONNXRUNTIME_ROOT_DIR` to the root of your ONNX Runtime C++ installation (the
    folder that contains `include/` and `lib/`). The default search path is `/opt/onnxruntime`.

---

## Downloading Models

Pre-converted ONNX models are available from:

- **[Hugging Face](https://huggingface.co/PierreMarieCurie/rf-detr-onnx/tree/main)**: Download manually.
- **Automatic download**: `benchmarks/run_benchmarks.sh` and `tests/run_tests.sh` download release models automatically if none are found in `models/`.
- **Export directly from pretrained weights**: Run `uv run python tools/export_roboflow.py --model-type <size>`.

Place model files in the `models/` directory (any subfolder is OK).
