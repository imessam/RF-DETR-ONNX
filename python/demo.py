"""Minimal end-to-end Python demo for RF-DETR-ONNX."""

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PYTHON_DIR = os.path.dirname(os.path.abspath(__file__))
if PYTHON_DIR not in sys.path:
    sys.path.insert(0, PYTHON_DIR)

from modules.model import RFDETRModel


def main() -> None:
    parser = argparse.ArgumentParser(description="RF-DETR-ONNX Python Demo")
    parser.add_argument(
        "--model",
        default=os.path.join(REPO_ROOT, "models/onnx/onnx/rf-detr-nanol.sim.onnx"),
        help="Path to RF-DETR ONNX model",
    )
    parser.add_argument(
        "--image",
        default=os.path.join(REPO_ROOT, "assets/drone.jpg"),
        help="Path or URL to input image",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
    parser.add_argument("--provider", default="auto", choices=["auto", "tensorrt", "cuda", "cpu"])
    parser.add_argument(
        "--output",
        default=os.path.join(REPO_ROOT, "output/demo_rfdetr_py.jpg"),
        help="Path to save annotated output image",
    )
    args = parser.parse_args()

    model = RFDETRModel(args.model, device=args.device, provider=args.provider)
    detections, timings = model.predict(args.image)
    proc_ms = timings["preprocess"] + timings["ort_run"] + timings["postprocess"]
    fps = (1000.0 / proc_ms) if proc_ms > 0 else 0.0

    print("=== RF-DETR Python Demo ===")
    print(f"Model:       {args.model}")
    print(f"Provider:    {model.ort_session_.get_active_provider()}")
    print(f"Image:       {args.image}")
    print(
        f"Timings:     pre={timings['preprocess']:.2f} ms, ort={timings['ort_run']:.2f} ms, "
        f"post={timings['postprocess']:.2f} ms, total={proc_ms:.2f} ms ({fps:.2f} FPS)"
    )
    print(f"Detections:  {len(detections)}")
    for i, det in enumerate(detections[:10]):
        mask_tag = " (mask)" if det.mask is not None else ""
        print(
            f"  [{i}] class_id={det.class_id} conf={det.conf:.2f} "
            f"box={det.box.to_list() if det.box else None}{mask_tag}"
        )

    model.save_detections(args.image, detections, args.output)
    print(f"Saved annotated output to: {args.output}")


if __name__ == "__main__":
    main()
