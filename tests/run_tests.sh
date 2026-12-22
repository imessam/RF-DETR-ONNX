#!/bin/bash
set -e

# Default Configuration
VERBOSE=0
MODEL_PTH_URL="https://github.com/imessam/RF-DETR-ONNX/releases/download/models/torch.zip"
MODEL_ONNX_URL="https://github.com/imessam/RF-DETR-ONNX/releases/download/models/onnx.zip"
DEVICE="gpu"


usage() {
    echo "Usage: ./run_tests.sh [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  -d <string> Device to use (gpu/cpu, default: gpu)"
    echo "  -v          Enable verbose logging"
    echo "  -p <url>    URL for PTH zip (default: $MODEL_PTH_URL)"
    echo "  -n <url>    URL for ONNX zip (default: $MODEL_ONNX_URL)"
    echo "  -o <path>   ONNX Runtime root directory (optional)"


    echo "  -h          Show this help message"

    echo ""
    exit 0
}

# Parse CLI arguments
while getopts "d:p:n:o:vh" opt; do
    case "$opt" in
        d) DEVICE=$OPTARG ;;
        p) MODEL_PTH_URL=$OPTARG ;;
        n) MODEL_ONNX_URL=$OPTARG ;;
        o) ONNX_ROOT=$OPTARG ;;


        v) VERBOSE=1 ;;

        h) usage ;;
        *) usage ;;
    esac
done

# Paths
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TEST_DIR="$REPO_ROOT/tests"
RESULTS_DIR="$TEST_DIR/results"
ASSETS_DIR="$TEST_DIR/assets/images"

VERBOSE_PY_ARG=""
if [ "$VERBOSE" -eq 1 ]; then
    VERBOSE_PY_ARG="--verbose"
fi

CMAKE_ONNX_ARG=""
if [ -n "$ONNX_ROOT" ]; then
    # Convert relative path to absolute path based on repository root
    if [[ ! "$ONNX_ROOT" = /* ]]; then
        ONNX_ROOT="$REPO_ROOT/$ONNX_ROOT"
    fi
    CMAKE_ONNX_ARG="-DONNXRUNTIME_ROOT_DIR=$ONNX_ROOT"
fi


# Clean old results
echo ">>> Cleaning old results..."
rm -rf "$RESULTS_DIR/python_onnx" "$RESULTS_DIR/cpp_onnx" "$RESULTS_DIR/reference"
mkdir -p "$RESULTS_DIR/python_onnx" "$RESULTS_DIR/cpp_onnx" "$RESULTS_DIR/reference"

# Ensure environment is synced
echo ">>> Syncing Python environment..."
cd "$REPO_ROOT"
uv sync --extra test

# 0. Asset Check
if [ ! -d "$ASSETS_DIR" ] || [ -z "$(ls -A "$ASSETS_DIR" 2>/dev/null)" ]; then
    echo ">>> Downloading Default Test Asset..."
    mkdir -p "$ASSETS_DIR"
    curl -L -f -o "$ASSETS_DIR/coco_1.jpg" https://images.cocodataset.org/val2017/000000000139.jpg
else
    echo ">>> Using existing assets in $ASSETS_DIR"
fi

# 1. Build C++ Library & Run Unit Tests
echo ">>> Building C++ Library (Release)..."
cd "$REPO_ROOT/cpp"
mkdir -p build && cd build
cmake $CMAKE_ONNX_ARG -DCMAKE_BUILD_TYPE=Release -DENABLE_TESTS=ON ..
make -j$(nproc)

echo ">>> Running C++ Unit Tests..."
ctest --output-on-failure

echo ">>> Running Python Unit Tests..."
cd "$REPO_ROOT"
uv run pytest python/tests/


# 2. Manage Models (prefer root models/, else download)
echo ">>> Managing Models..."
MODELS_DIR="$REPO_ROOT/models"
TORCH_DIR="$MODELS_DIR/torch"
ONNX_DIR="$MODELS_DIR/onnx"

mkdir -p "$TORCH_DIR" "$ONNX_DIR"

# Check if models exist (recursive under root models, sorted for determinism)
TORCH_MODEL=$(find "$MODELS_DIR" -type f -name "*.pth" 2>/dev/null | sort | head -n 1)
ONNX_MODEL=$(find "$MODELS_DIR" -type f -name "*.onnx" 2>/dev/null | sort | head -n 1)

# PTH Model Download
if [ -z "$TORCH_MODEL" ]; then
    echo ">>> Downloading PTH models from $MODEL_PTH_URL..."
    TEMP_DIR=$(mktemp -d)
    ZIP_PATH="$TEMP_DIR/pth_models.zip"
    if curl -L -f -o "$ZIP_PATH" "$MODEL_PTH_URL"; then
        echo ">>> Extracting..."
        unzip -q "$ZIP_PATH" -d "$TORCH_DIR"
        TORCH_MODEL=$(find "$MODELS_DIR" -type f -name "*.pth" 2>/dev/null | sort | head -n 1)
    else
        echo "⚠️ Warning: Failed to download PTH model from $MODEL_PTH_URL"
    fi
    rm -rf "$TEMP_DIR"
fi

# ONNX Model Download
if [ -z "$ONNX_MODEL" ]; then
    echo ">>> Downloading ONNX models from $MODEL_ONNX_URL..."
    TEMP_DIR=$(mktemp -d)
    ZIP_PATH="$TEMP_DIR/onnx_models.zip"
    if curl -L -f -o "$ZIP_PATH" "$MODEL_ONNX_URL"; then
        echo ">>> Extracting..."
        unzip -q "$ZIP_PATH" -d "$ONNX_DIR"
        ONNX_MODEL=$(find "$MODELS_DIR" -type f -name "*.onnx" 2>/dev/null | sort | head -n 1)
    else
        echo "⚠️ Warning: Failed to download ONNX model from $MODEL_ONNX_URL"
    fi
    rm -rf "$TEMP_DIR"
fi

# Pair the chosen .pth model with its matching .onnx model (preferring FP32)
if [ -n "$TORCH_MODEL" ]; then
    TORCH_STEM=$(basename "$TORCH_MODEL" .pth)
    MATCHING_ONNX=$(find "$MODELS_DIR" -type f -name "${TORCH_STEM}*.onnx" ! -name "*fp16*" 2>/dev/null | sort | head -n 1)
    if [ -z "$MATCHING_ONNX" ]; then
        MATCHING_ONNX=$(find "$MODELS_DIR" -type f -name "${TORCH_STEM}*.onnx" 2>/dev/null | sort | head -n 1)
    fi
    if [ -n "$MATCHING_ONNX" ]; then
        ONNX_MODEL="$MATCHING_ONNX"
    fi
fi

if [ -z "$TORCH_MODEL" ] || [ -z "$ONNX_MODEL" ]; then
    echo "❌ Error: Required models (.pth and .onnx) not found."
    exit 1
fi

# Infer --model-type from checkpoint filename (longest match first)
TORCH_LOWER=$(basename "$TORCH_MODEL" | tr '[:upper:]' '[:lower:]')
MODEL_TYPE="nano"
for candidate in seg-2xlarge seg-xlarge seg-large seg-medium seg-small seg-nano seg-preview keypoint-preview 2xlarge xlarge large medium small nano base pico femto atto; do
    if [[ "$TORCH_LOWER" == *"$candidate"* ]]; then
        MODEL_TYPE="$candidate"
        break
    fi
done

echo ">>> Using Torch model: $TORCH_MODEL (model-type: $MODEL_TYPE)"
echo ">>> Using ONNX model:  $ONNX_MODEL"

# 3. Generate Reference (Torch)
echo ">>> Generating Torch Reference..."
cd "$REPO_ROOT"
uv run python tests/generate_reference.py --weights "$TORCH_MODEL" --model-type "$MODEL_TYPE" --assets_dir "$ASSETS_DIR" --output_dir "$RESULTS_DIR/reference" --device "$DEVICE"

# 4. Generate Python ONNX Results
echo ">>> Generating Python ONNX results..."
uv run python python/tests/generate_onnx.py --model "$ONNX_MODEL" --input "$ASSETS_DIR" --device "$DEVICE" --output "$RESULTS_DIR/python_onnx" $VERBOSE_PY_ARG

# 5. Generate C++ ONNX Results
echo ">>> Generating C++ ONNX results..."
"$REPO_ROOT/cpp/build/tests/generate_onnx" "$ONNX_MODEL" "$ASSETS_DIR" "$DEVICE" "$RESULTS_DIR/cpp_onnx"

# 6. Run Accuracy Verification
echo ">>> Running Accuracy Verification..."
uv run pytest tests/test_equivalence.py --reference "$RESULTS_DIR/reference" --python_onnx "$RESULTS_DIR/python_onnx" --cpp_onnx "$RESULTS_DIR/cpp_onnx"

# 7. Generate Final Report
echo ">>> Generating Summary Report..."
uv run python tests/generate_report.py --results-dir "$RESULTS_DIR" --output "$RESULTS_DIR/accuracy_report.md"

echo ""
echo ">>> All Tests Complete!"
echo "Report saved to: $RESULTS_DIR/accuracy_report.md"
