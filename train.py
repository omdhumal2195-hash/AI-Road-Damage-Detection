import argparse
from pathlib import Path
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 for road damage detection")
    parser.add_argument("--data", default="data.yaml", help="Dataset YAML file")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained model (lightweight default)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4, help="Keep small for 8GB RAM/CPU")
    parser.add_argument("--workers", type=int, default=0, help="0 is safer on Windows")
    parser.add_argument("--device", default="cpu", help="Use cpu; set 0 only if compatible CUDA GPU is available")
    args = parser.parse_args()

    data_file = Path(args.data)
    if not data_file.exists():
        raise SystemExit(f"Dataset config not found: {data_file.resolve()}")

    model = YOLO(args.model)
    model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project="runs/detect",
        name="road_damage",
        patience=10,
        plots=True,
        cache=False
    )
    print("\nTraining finished. Best weights should be at:")
    print("runs/detect/road_damage/weights/best.pt")

if __name__ == "__main__":
    main()
