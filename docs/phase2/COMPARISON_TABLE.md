# Phase 1 vs Phase 2 Comparison Table


| Metric | Phase 1 classical | Phase 2 YOLO | Absolute change | Relative change (%) | Interpretation |
|---|---|---|---|---|---|
| Precision | 0.9900 | 0.9909 | +0.0009 | +0.1 | (see report) |
| Recall | 0.9930 | 0.9907 | -0.0023 | -0.2 | (see report) |
| F1 | 0.9915 | 0.9908 | -0.0007 | -0.1 | (see report) |
| mAP50 | 0.9920 | 0.9903 | -0.0017 | -0.2 | (see report) |
| mAP50-95 | 0.7090 | 0.7082 | -0.0008 | -0.1 | (see report) |
| Latency ms/sample | 126.9000 | 7.3147 | -119.5853 | -94.2 | (see report) |
| FPS | 7.8000 | 136.7115 | +128.9115 | +1652.7 | (see report) |
| Model size | yolov8n.pt | see benchmark.json | - | - | (qualitative) |
| Failure rate (difficult subgroup) | red-cluster zone FP | (see error analysis) | - | - | (qualitative) |
