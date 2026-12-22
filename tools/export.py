# ------------------------------------------------------------------------
# MIT License
# Copyright (c) 2026 PierreMarieCurie
#
# Portions of this file use RF-DETR
# Copyright (c) Roboflow
# Licensed under the Apache License, Version 2.0
# See https://www.apache.org/licenses/LICENSE-2.0 for details.
# ------------------------------------------------------------------------

import os
import sys

base_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
if base_path not in sys.path:
    sys.path.insert(0, base_path)

import argparse
from pathlib import Path
from typing import Optional
import warnings

import onnx
import torch


def _get_legacy_backbone_map() -> dict[int, type]:
    """Build legacy backbone parameter-count mapping across installed rfdetr versions."""
    import rfdetr

    candidates: list[tuple[int, str]] = [
        (23_266_048, "RFDETRNano"),
        (23_438_080, "RFDETRSmall"),
        (23_501_440, "RFDETRBase"),
        (23_542_528, "RFDETRMedium"),
        (23_788_288, "RFDETRLarge"),
        (119_037_696, "RFDETRLargeDeprecated"),
        (23_175_424, "RFDETRSegNano"),
        (23_309_056, "RFDETRSegSmall"),
        (23_593_216, "RFDETRSegLarge"),
        (23_954_176, "RFDETRSegXLarge"),
        (24_488_704, "RFDETRSeg2XLarge"),
    ]
    mapping: dict[int, type] = {}
    for count, cls_name in candidates:
        cls = getattr(rfdetr, cls_name, None)
        if cls is not None:
            mapping[count] = cls

    # Optional Plus models (PML 1.0)
    for count, cls_name in ((92_713_216, "RFDETRXLarge"), (93_259_264, "RFDETR2XLarge")):
        try:
            cls = getattr(rfdetr, cls_name)
            mapping[count] = cls
        except (AttributeError, ImportError):
            pass

    return mapping


def load_rfdetr_model(ckpt: str, accept_platform_license: bool = False):
    """Load RF-DETR model from checkpoint, supporting all modern and legacy sizes."""
    import rfdetr

    try:
        print(f"Loading checkpoint: {ckpt}...")

        # Prefer modern rfdetr.from_checkpoint() when available — supports Atto, Femto, Pico,
        # Nano..2XLarge, SegNano..Seg2XLarge, and KeypointPreview natively.
        if hasattr(rfdetr, "from_checkpoint"):
            try:
                return rfdetr.from_checkpoint(ckpt)
            except Exception as modern_err:
                warnings.warn(
                    f"rfdetr.from_checkpoint() failed ({modern_err}); falling back to legacy heuristic.",
                    UserWarning,
                    stacklevel=2,
                )

        # Legacy fallback for older checkpoints/rfdetr versions without embedded metadata
        obj = torch.load(ckpt, weights_only=False)
        backbone_params = sum(
            p.numel()
            for k, p in obj["model"].items()
            if "backbone" in k and isinstance(p, torch.Tensor)
        )

        if backbone_params == 23_413_504:
            if "transformer.decoder.layers.4.self_attn.in_proj_weight" in obj["model"]:
                model_class = getattr(rfdetr, "RFDETRSegMedium")
            else:
                model_class = getattr(rfdetr, "RFDETRSegPreview")
        else:
            model_class = _get_legacy_backbone_map().get(backbone_params)

        if model_class is None:
            raise ValueError(
                f"Unknown model architecture (backbone params={backbone_params}). "
                "Use tools/export_roboflow.py --model-type <size> instead."
            )

        print(f"Assuming the checkpoint corresponds to {model_class.__name__}")
        if model_class.__name__ in {"RFDETRXLarge", "RFDETR2XLarge", "RFDETRAtto", "RFDETRFemto", "RFDETRPico"}:
            if not accept_platform_license:
                raise RuntimeError(
                    f"Model '{model_class.__name__}' is licensed under the Roboflow Platform Model "
                    "License 1.0 (https://roboflow.com/platform-model-license-1-0). "
                    "Pass --accept-platform-license to confirm acceptance."
                )
            return model_class(pretrain_weights=ckpt, accept_platform_model_license=True)

        return model_class(pretrain_weights=ckpt)

    except Exception as e:
        raise RuntimeError(f"Error loading RF-DETR model from checkpoint '{ckpt}'") from e


def export_onnx(
    checkpoint: str,
    onnx_name: Optional[str] = None,
    no_simplify: bool = False,
    accept_platform_license: bool = False,
) -> None:
    """
    Export an RF-DETR model to ONNX format.

    Args:
        checkpoint (str): Path to the model checkpoint file (e.g. "rf-detr-nano.pth").
        onnx_name (str): Name of the output ONNX file.
        no_simplify (bool): Do not simplify the ONNX model (disabled by default).
        accept_platform_license (bool): Confirm acceptance of PML 1.0 for Plus models.
    """
    try:
        if not isinstance(checkpoint, str):
            raise TypeError(f"Expected 'checkpoint' to be a str, got {type(checkpoint).__name__}")
        path = Path(checkpoint)
        if path.suffix not in {".pt", ".pth", ".ckpt"}:
            raise ValueError(f"Invalid model file: {checkpoint}. Expected a .pt, .pth, or .ckpt file.")
        if onnx_name is None:
            onnx_name = path.with_suffix(".onnx").name

        # Load RF-DETR model
        rfdetr_model = load_rfdetr_model(
            checkpoint, accept_platform_license=accept_platform_license
        )
        model = rfdetr_model.model.model
        config = rfdetr_model.model_config

        # Forward pass to get output layer names
        resolution = config.resolution
        device = config.device
        dummy_input = torch.randn(1, 3, resolution, resolution, device=device)
        model.eval()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with torch.no_grad():
                output = model(dummy_input)

        if isinstance(output, dict):
            keys = list(output.keys())
            if "pred_masks" in keys:
                output_names = ["dets", "labels", "masks"]
            elif len(keys) >= 2:
                output_names = ["dets", "labels"]
            else:
                raise ValueError(f"Unexpected model output keys: {keys}")
        else:
            raise ValueError("Unexpected model output structure")

        # Export to ONNX
        print(f"Exporting model to ONNX: {onnx_name}...")
        model.export()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                model,
                dummy_input,
                onnx_name,
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["input"],
                output_names=output_names,
            )

        # Simplify ONNX model
        if not no_simplify:
            from onnxsim import simplify

            print("Simplifying ONNX model...")
            onnx_model = onnx.load(onnx_name)
            model_simplified, check = simplify(onnx_model)
            if check:
                onnx.save(model_simplified, onnx_name)
            else:
                raise RuntimeError("ONNX simplification check failed")

        print(f"Model successfully exported to {onnx_name}")

    except Exception as e:
        raise RuntimeError(f"Failed to export model from checkpoint '{checkpoint}'") from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export RF-DETR model to ONNX format")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--model-name", type=str, default=None, help="Output ONNX filename")
    parser.add_argument("--no-simplify", action="store_true", help="Do not simplify model")
    parser.add_argument(
        "--accept-platform-license",
        action="store_true",
        help="Confirm acceptance of Roboflow PML 1.0 when exporting Plus models",
    )
    args = parser.parse_args()

    export_onnx(
        args.checkpoint,
        args.model_name,
        args.no_simplify,
        accept_platform_license=args.accept_platform_license,
    )