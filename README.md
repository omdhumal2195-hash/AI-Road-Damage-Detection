# AI-Based Road Damage Detection System

A Python project that uses a custom-trained YOLOv8 model to detect road damage in images and videos.

## Features
- Detect potholes and road cracks using a trained YOLO model.
- Run predictions on images, videos, webcam, or a stream URL.
- Save annotated output with bounding boxes and confidence scores.
- Train and evaluate a lightweight YOLOv8n model.
- Designed to start on a Windows laptop with CPU and limited RAM.

## 1. Open in VS Code
Extract the ZIP file, open the `AI_Road_Damage_Detection` folder in VS Code, then open Terminal.

```powershell
python --version
```

Python 3.10–3.12 is recommended for the smoothest compatibility with ML libraries. If you already have a working Ultralytics installation, you can use that environment.

## 2. Create a virtual environment (recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 3. Add a dataset

This project needs a **road-damage dataset labelled in YOLO format**. The general `yolov8n.pt` model is only used as a starting point for training; it does not automatically know pothole/crack classes.

Expected structure:

```text
dataset/
  train/
    images/
    labels/
  valid/
    images/
    labels/
  test/
    images/
    labels/
```

Update `data.yaml` if your dataset has different folder names or class names. The class IDs and order in `data.yaml` must match the dataset labels exactly.

## 4. Train

For a laptop with 8 GB RAM, start with a small run:

```powershell
python train.py --data data.yaml --epochs 30 --imgsz 640 --batch 4 --device cpu
```

CPU training can be slow. For an initial pipeline test, use `--epochs 3 --imgsz 416 --batch 2`.

After successful training, the best model is normally saved at:

```text
runs/detect/road_damage/weights/best.pt
```

## 5. Detect damage

Image:
```powershell
python main.py --source dataset/valid/images/example.jpg
```

Video:
```powershell
python main.py --source road_video.mp4
```

Webcam:
```powershell
python main.py --source 0 --show
```

Use a different model path if needed:
```powershell
python main.py --source road_video.mp4 --weights runs/detect/road_damage/weights/best.pt --confidence 0.4
```

Annotated results are saved in `outputs/road_damage/`.

## 6. Evaluate

```powershell
python evaluate.py --weights runs/detect/road_damage/weights/best.pt --data data.yaml
```

The evaluation prints precision, recall, mAP50 and mAP50-95.

## Important notes
- No trained road-damage weights or dataset are included in this starter project.
- A dataset must be downloaded and added before custom training. Do not assume the four example class names match every dataset.
- If your dataset uses classes such as `D00`, `D10`, `D20`, `D40`, update `data.yaml` to match its exact names and IDs.
- Distance, physical pothole depth, and real-world damage severity are not measured by this starter version. Bounding-box size alone is not a reliable physical measurement.
- This is a project starter implementation; validate it on real road footage before any real-world use.
