# Training Commands

Run these in the project directory with venv activated.

## Setup (NixOS fix)

```bash
export LD_LIBRARY_PATH=/nix/store/pqcyw2k3c7bfarh2p5s1dwxhhc5pak9v-steam-run-1.0.0.85-fhsenv-rootfs/usr/lib64:$LD_LIBRARY_PATH
```

## Quick Test (5 epochs, ~5 min)

```bash
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=5 imgsz=640 batch=16 seed=42 project=runs/detect name=quick_test
```

## Full Training - YOLOv8n (fast, ~1-2 hrs on GPU)

```bash
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 seed=42 project=runs/detect name=snooker_n
```

## Full Training - YOLOv8s (better accuracy, ~3-4 hrs on GPU)

```bash
yolo detect train data=data/snooker.yaml model=yolov8s.pt epochs=100 imgsz=640 batch=16 seed=42 project=runs/detect name=snooker_s
```

## Inference

```bash
# Single image
yolo detect predict model=runs/detect/snooker_n/weights/best.pt source=test_image.jpg

# Video
yolo detect predict model=runs/detect/snooker_n/weights/best.pt source=video.mp4

# Directory of images
yolo detect predict model=runs/detect/snooker_n/weights/best.pt source=path/to/images/
```

## Evaluate

```bash
yolo detect val model=runs/detect/snooker_n/weights/best.pt data=data/snooker.yaml
```

## Project Structure

```
data/
├── snooker.yaml              # Dataset config
└── raw/
    └── snooker_ball_detection/  # Dataset (5,796 train / 242 val / 242 test)
```
