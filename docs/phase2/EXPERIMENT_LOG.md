# Experiment Log


| Run ID | Model | Input | Major change | Best epoch | mAP50 | mAP50-95 | Precision | Recall | FPS | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| E0 | yolov8n.pt | 640 | Baseline (defaults) | - | 0.990 | 0.708 | 0.991 | 0.991 | 136.7 | Baseline (defaults) |
| E1 | yolov8n.pt | 640 | Augmentation + weighted sampler | - | 0.992 | 0.735 | 0.991 | 0.991 | - | Augmentation + weighted sampler |
| E2 | yolov8s.pt | 640 | Model: YOLOv8s (capacity) | - | 0.992 | 0.767 | 0.993 | 0.994 | - | Model: YOLOv8s (capacity) |
| E3 | best detector | 640 | tracking sweep not yet run | - | - | - | - | - | - | tracking sweep not yet run |
