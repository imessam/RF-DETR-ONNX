import argparse
import logging
import os
import sys

python_dir = os.path.dirname(os.path.abspath(__file__))
base_path = os.path.abspath(os.path.join(python_dir, "../"))
if python_dir not in sys.path:
    sys.path.insert(0, python_dir)

from modules.model import DEFAULT_CONFIDENCE_THRESHOLD, DEFAULT_MAX_NUMBER_BOXES, RFDETRModel


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference with a RF-DETR ONNX model."
    )
    parser.add_argument(
        "--model",
        required=True,
        type=str,
        help="Path to the ONNX model file (e.g., rf-detr-base.onnx)",
    )
    parser.add_argument(
        "--image",
        required=True,
        type=str,
        help="Path or URL to the input image",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(base_path, "output/output.jpg"),
        type=str,
        help="Path to save the output image with detections (default: output/output.jpg)",
    )
    parser.add_argument(
        "--threshold",
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        type=float,
        help=f"Confidence threshold for filtering detections (default: {DEFAULT_CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--max_number_boxes",
        default=DEFAULT_MAX_NUMBER_BOXES,
        type=int,
        help=f"Maximum number of boxes to return (default: {DEFAULT_MAX_NUMBER_BOXES})",
    )
    parser.add_argument(
        "--device",
        default="gpu",
        choices=["gpu", "cpu"],
        type=str,
        help="Device to use for inference (default: gpu)",
    )
    return parser.parse_args()


def main() -> None:
    """Main inference demo function."""
    logging.basicConfig(level=logging.INFO, format="[RFDETR][%(levelname)s] %(message)s")
    args = parse_args()

    # Initialize the model
    model = RFDETRModel(args.model, device=args.device)

    # Load image (supports local path or HTTP(S) URL)
    image = model._load_bgr_image(args.image)

    # Run inference and get detections, measuring time
    detections, timings = model.predict(image, args.threshold, args.max_number_boxes)

    # Calculate pure processing time (Pre + ORT + Post)
    processing_time = timings["preprocess"] + timings["ort_run"] + timings["postprocess"]
    processing_fps = 1000.0 / processing_time if processing_time > 0 else 0.0
    total_fps = 1000.0 / timings["total"] if timings["total"] > 0 else 0.0

    print("--- Inference Results ---")
    print(f"Preprocessing:  {timings['preprocess']:.2f} ms")
    print(f"ORT Run:        {timings['ort_run']:.2f} ms")
    print(f"Postprocessing: {timings['postprocess']:.2f} ms")
    print("---------------------------------")
    print(f"Processing (Pre+ORT+Post): {processing_time:.2f} ms")
    print(f"Processing FPS:           {processing_fps:.2f}")
    print("---------------------------------")
    print(f"Total Latency (inc. I/O):  {timings['total']:.2f} ms")
    print(f"Total FPS:                {total_fps:.2f}")
    print("---------------------------------")
    print(f"Detections found: {len(detections)}")

    # Draw and save detections
    model.save_detections(image, detections, args.output)
    print(f"Detections saved to: {args.output}")


if __name__ == "__main__":
    main()
