import os
import sys
import time
import argparse
import json
import cv2
import torch
import numpy as np
from PIL import Image

# Add project root and python dir to path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON_DIR = os.path.join(REPO_ROOT, "python")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

from export_roboflow import MODEL_REGISTRY, resolve_model_class

try:
    from rfdetr.assets.coco_classes import COCO_CLASSES
except ImportError:
    try:
        from rfdetr.util.coco_classes import COCO_CLASSES
    except ImportError:
        COCO_CLASSES = {}


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Torch ground-truth reference results.")
    parser.add_argument("--weights", type=str, help="Path to Torch (.pth) weights")
    parser.add_argument(
        "--model-type",
        type=str,
        default="nano",
        choices=list(MODEL_REGISTRY.keys()),
        help="Model architecture type (default: nano)",
    )
    parser.add_argument("--assets_dir", type=str, required=True, help="Directory containing test images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save JSON results")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--device", type=str, default="gpu", choices=["cpu", "gpu"], help="Device to use")
    return parser.parse_args()


def save_detections_json(output_path, asset_name, boxes, labels, scores, latency_ms, img_w, img_h):
    detections = []
    for i in range(len(boxes)):
        class_id = int(labels[i])
        # Convert from unnormalized xyxy to normalized xywh
        x1, y1, x2, y2 = boxes[i]
        x_left = x1 / img_w
        y_top = y1 / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h

        detections.append({
            "bbox": [float(x_left), float(y_top), float(width), float(height)],
            "class_id": class_id,
            "class_name": COCO_CLASSES.get(class_id, f"class_{class_id}"),
            "score": float(scores[i]),
        })

    data = {
        "asset": asset_name,
        "implementation": "Torch (Reference)",
        "latency_ms": latency_ms,
        "detections": detections,
    }

    with open(output_path, "w") as f:
        json.dump(data, f, indent=4)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    device = "cuda" if args.device == "gpu" and torch.cuda.is_available() else "cpu"
    print(f"Initializing Torch Reference Model ({args.model_type}) on {device}...")

    model_kwargs = {}
    if args.weights:
        model_kwargs["pretrain_weights"] = args.weights

    model_class = resolve_model_class(args.model_type)
    model = model_class(device=device, **model_kwargs)
    if hasattr(model, "optimize_for_inference"):
        model.optimize_for_inference()

    assets = sorted(
        f for f in os.listdir(args.assets_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if not assets:
        print(f"No images found in {args.assets_dir}")
        return
 
    print(f"Generating reference results for {len(assets)} assets...")
    for asset_name in assets:
        asset_path = os.path.join(args.assets_dir, asset_name)
        image_bgr = cv2.imread(asset_path)
        if image_bgr is None:
            continue
            
        img_h, img_w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(image_rgb)
        
        start_time = time.perf_counter()
        res = model.predict(image_pil, threshold=args.threshold)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = (time.perf_counter() - start_time) * 1000
        
        base_name = os.path.splitext(asset_name)[0]
        output_json = os.path.join(args.output_dir, f"{base_name}.json")
        save_detections_json(output_json, asset_name, res.xyxy, res.class_id, res.confidence, latency, img_w, img_h)

        print(f"  - {asset_name}: {len(res.xyxy)} detections ({latency:.2f} ms)")

if __name__ == "__main__":
    main()
