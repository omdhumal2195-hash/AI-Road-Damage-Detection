import argparse
from pathlib import Path
from ultralytics import YOLO
import cv2

def parse_args():
    parser = argparse.ArgumentParser(
        description="AI-Based Road Damage Detection using a custom YOLOv8 model"
    )
    parser.add_argument("--source", required=True,
                        help="Path to an image/video, webcam index (0), or stream URL")
    parser.add_argument("--weights", default="runs/detect/road_damage/weights/best.pt",
                        help="Path to trained road-damage weights")
    parser.add_argument("--confidence", type=float, default=0.35,
                        help="Detection confidence threshold (0 to 1)")
    parser.add_argument("--output", default="outputs",
                        help="Directory where annotated results are saved")
    parser.add_argument("--show", action="store_true",
                        help="Display prediction window while processing")
    return parser.parse_args()

def main():
    args = parse_args()
    weights = Path(args.weights)

    if not weights.exists():
        raise SystemExit(
            f"\nCustom model not found: {weights}\n"
            "Train the model first using:\n"
            "  python train.py --data data.yaml --epochs 30\n"
            "Then run detection again.\n"
            "Note: yolov8n.pt is a general COCO model and does not reliably detect road cracks/potholes."
        )

    model = YOLO(str(weights))
    source = int(args.source) if args.source.isdigit() else args.source

    results = model.predict(
        source=source,
        conf=args.confidence,
        save=True,
        project=args.output,
        name="road_damage",
        exist_ok=True,
        show=args.show,
        line_width=2
    )

    print("\nDetection completed.")
    print(f"Annotated output folder: {Path(args.output) / 'road_damage'}")
    for result in results:
        if result.boxes is None or len(result.boxes) == 0:
            print("No road damage detected in this frame/image.")
            continue
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            print(f"- {names[cls_id]} ({confidence:.2f})")

if __name__ == "__main__":
    main()
