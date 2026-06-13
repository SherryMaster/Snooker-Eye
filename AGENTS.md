# AGENTS.md

## Project

Snooker Eye — real-time snooker ball detection and tracking using YOLOv8 + Deep SORT. Phase 1 (benchmarking) is complete. Main stack: PyTorch, Ultralytics YOLOv8, OpenCV, deep-sort-realtime.

## Quick Commands

```bash
# Training (run from project root with venv activated)
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=5 imgsz=640 batch=16 seed=42 project=runs/detect name=quick_test

# Full training (~1-2 hrs on GPU)
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 seed=42 project=runs/detect name=snooker_n

# Inference
yolo detect predict model=runs/detect/snooker_n/weights/best.pt source=video.mp4

# Evaluate
yolo detect val model=runs/detect/snooker_n/weights/best.pt data=data/snooker.yaml

# Run experiment runner (from src/ directory)
cd src && python run_experiment.py --video ../data/sample.mp4 --experiment all
```

## NixOS Requirement

This machine runs NixOS. Before any GPU/CUDA operation, export:

```bash
export LD_LIBRARY_PATH=/nix/store/pqcyw2k3c7bfarh2p5s1dwxhhc5pak9v-steam-run-1.0.0.85-fhsenv-rootfs/usr/lib64:$LD_LIBRARY_PATH
```

Without this, PyTorch/YOLO will fail to find CUDA libraries.

## Dataset Setup

Datasets are gitignored. Download via Roboflow API:

```bash
export ROBOFLOW_API_KEY="your-key"
python src/data/download.py
```

Or manually from Roboflow Universe (YOLOv8 format zip). Place in `data/raw/`.

## Key Gotcha: Hardcoded Path

`data/snooker.yaml:4` contains an absolute path:
```yaml
path: /home/sherry/Documents/UCP/Sem 6/CV/Project/data/raw/snooker_ball_detection
```
If moving repos or running on another machine, update this path.

## Structure

- `src/run_experiment.py` — main entry point for inference/tracking experiments (uses relative imports, must run from `src/`)
- `src/models/` — color_detector.py (HSV baseline), yolo_detector.py (YOLOv8 wrapper)
- `src/tracking/deep_sort.py` — Deep SORT and ByteTrack wrappers
- `src/data/` — download, merge, split, visualize scripts
- `configs/experiment.yaml` — all hyperparameters and experiment settings
- `data/snooker.yaml` — YOLO dataset config (8 ball-color classes)
- `runs/detect/` — training output (gitignored)
- `yolov8n.pt`, `best.pt` — model weights (gitignored)

## No Test/Lint Infrastructure

This is a research CV project. There are no unit tests, linters, or type checks configured. Verify changes by running training or inference.
