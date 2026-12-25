import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Optional

base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
if base_path not in sys.path:
    sys.path.insert(0, base_path)

# Maps CLI model-type name -> (rfdetr class name, requires rfdetr[plus])
MODEL_REGISTRY: dict[str, tuple[str, bool]] = {
    # Ultra-lightweight PE-Core-T detection (PML 1.0, rfdetr[plus] >= 1.2.0)
    "atto": ("RFDETRAtto", True),
    "femto": ("RFDETRFemto", True),
    "pico": ("RFDETRPico", True),
    # Core DINOv2-S detection (Apache 2.0)
    "nano": ("RFDETRNano", False),
    "small": ("RFDETRSmall", False),
    "medium": ("RFDETRMedium", False),
    "large": ("RFDETRLarge", False),
    "base": ("RFDETRBase", False),  # Legacy / deprecated
    # High-capacity DINOv2-B detection (PML 1.0, rfdetr[plus])
    "xlarge": ("RFDETRXLarge", True),
    "2xlarge": ("RFDETR2XLarge", True),
    # Instance segmentation (Apache 2.0)
    "seg-nano": ("RFDETRSegNano", False),
    "seg-small": ("RFDETRSegSmall", False),
    "seg-medium": ("RFDETRSegMedium", False),
    "seg-large": ("RFDETRSegLarge", False),
    "seg-xlarge": ("RFDETRSegXLarge", False),
    "seg-2xlarge": ("RFDETRSeg2XLarge", False),
    "seg-preview": ("RFDETRSegPreview", False),  # Legacy / deprecated
    # Keypoint detection preview (Apache 2.0)
    "keypoint-preview": ("RFDETRKeypointPreview", False),
}

PE_COMPACT_MODELS = frozenset({"atto", "femto", "pico"})


def resolve_model_class(model_type: str):
    """Import and return the RF-DETR model class for a given model_type."""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model type '{model_type}'. Supported: {', '.join(MODEL_REGISTRY)}"
        )

    class_name, is_plus = MODEL_REGISTRY[model_type]

    import rfdetr

    if hasattr(rfdetr, class_name):
        try:
            return getattr(rfdetr, class_name)
        except ImportError as exc:
            if is_plus:
                raise ImportError(
                    f"Model '{model_type}' ({class_name}) requires the RF-DETR+ extension "
                    f"(PML 1.0 license). Install with: uv sync --extra export-plus "
                    f"or pip install 'rfdetr[plus]' 'rfdetr_plus>=1.2.0'."
                ) from exc
            raise

    if is_plus:
        try:
            import rfdetr_plus

            if hasattr(rfdetr_plus, class_name):
                return getattr(rfdetr_plus, class_name)
        except ImportError as exc:
            raise ImportError(
                f"Model '{model_type}' ({class_name}) requires the RF-DETR+ extension "
                f"(PML 1.0 license). Install with: uv sync --extra export-plus "
                f"or pip install 'rfdetr[plus]' 'rfdetr_plus>=1.2.0'."
            ) from exc

    raise ImportError(
        f"Class '{class_name}' is not available in the installed 'rfdetr' version. "
        "Please upgrade rfdetr (pip install -U rfdetr)."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export RF-DETR model via Roboflow API")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to a local checkpoint (.pth) file (omit to export pretrained COCO weights)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        required=True,
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture type",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(base_path, "models"),
        help="Directory to save the exported model",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for export")
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Export with a dynamic batch dimension (requires rfdetr >= 1.9)",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Optional custom square input resolution (must match model patch/window divisibility)",
    )
    parser.add_argument(
        "--cpu-compact",
        action="store_true",
        help="Use rfdetr_plus compact CPU ONNX export (atto, femto, pico only; requires rfdetr_plus >= 1.3)",
    )
    parser.add_argument(
        "--no-simplify",
        action="store_true",
        help="Disable ONNX simplification (for legacy rfdetr < 1.9)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_class = resolve_model_class(args.model_type)
    init_kwargs: dict = {}
    if args.weights:
        init_kwargs["pretrain_weights"] = args.weights
    if args.resolution is not None:
        init_kwargs["resolution"] = args.resolution

    print(
        f"Initializing {model_class.__name__}"
        + (f" with weights: {args.weights}" if args.weights else " (pretrained COCO weights)")
    )
    model = model_class(**init_kwargs)

    stem = Path(args.weights).stem if args.weights else f"rf-detr-{args.model_type}"
    output_dir = os.path.join(args.output_dir, stem)
    os.makedirs(output_dir, exist_ok=True)

    if args.cpu_compact:
        if args.model_type not in PE_COMPACT_MODELS:
            raise ValueError(
                f"--cpu-compact is only supported for {sorted(PE_COMPACT_MODELS)}, got '{args.model_type}'."
            )
        if not hasattr(model, "export_cpu_onnx"):
            raise RuntimeError(
                "model.export_cpu_onnx() is unavailable. Upgrade rfdetr_plus >= 1.3.0."
            )
        print(f"Exporting compact CPU ONNX to {output_dir}...")
        exported_path = model.export_cpu_onnx(output_dir=output_dir)
        print(f"Export complete: {exported_path}")
        return

    # Build export kwargs dynamically to stay compatible across rfdetr < 1.9 and >= 1.9
    export_sig = inspect.signature(model.export).parameters
    export_kwargs: dict = {
        "output_dir": output_dir,
        "opset_version": args.opset,
        "verbose": True,
        "batch_size": args.batch_size,
    }
    shape: Optional[tuple[int, int]] = (
        (args.resolution, args.resolution) if args.resolution is not None else None
    )
    if "shape" in export_sig:
        export_kwargs["shape"] = shape
    if "dynamic_batch" in export_sig and args.dynamic_batch:
        export_kwargs["dynamic_batch"] = True
    if "simplify" in export_sig:
        export_kwargs["simplify"] = not args.no_simplify
    if "force" in export_sig:
        export_kwargs["force"] = True

    print(f"Exporting to {output_dir} (opset {args.opset})...")
    result = model.export(**export_kwargs)
    if result is not None:
        print(f"Export complete: {result}")


if __name__ == "__main__":
    main()