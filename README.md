# Snooker Eye

**Real-time snooker gameplay tracking and automatic statistics generation through computer vision.**

## Project Overview

Snooker Eye is a computer vision system that tracks real-time snooker gameplay and automatically generates game statistics. The system accepts either a live video stream or recorded video playback as input and provides:

- Ball detection and classification by color
- Multi-object tracking with persistent identities
- Player turn inference
- Historical ball position recording
- Shot prediction

## Phase 1: Benchmarking, Metrics, and Research Gap Analysis

### Deliverables

1. **Research Problem Definition** - Clear problem statement with input/output/tasks
2. **Dataset Profile** - Comprehensive analysis of available datasets
3. **Literature Review** - Analysis of 10+ relevant sources
4. **Baseline Approaches** - Three baselines (simple, standard, advanced)
5. **Preprocessing Pipeline** - Reproducible data preparation
6. **Evaluation Metrics** - Detection, tracking, and game statistics metrics
7. **Error Analysis** - Identification of failure modes
8. **Research Gap Statement** - Evidence-based gap for Phase 2

### Documentation

- [Phase 1 Research Document](docs/PHASE1_RESEARCH.md)
- [Dataset Documentation](data/DATASETS.md)
- [Literature Matrix](docs/LITERATURE_MATRIX.md)

## Phase 2: YOLOv8 Implementation, Evaluation, and Comparison

**Spec:** [`docs/superpowers/specs/2026-07-03-phase2-yolov8-implementation-design.md`](docs/superpowers/specs/2026-07-03-phase2-yolov8-implementation-design.md)
**Plan:** [`docs/superpowers/plans/2026-07-03-phase2-yolov8-implementation.md`](docs/superpowers/plans/2026-07-03-phase2-yolov8-implementation.md)

### Quick start

```bash
# Local pre-training stages (freeze split, audit, QA)
bash run_phase2.sh

# Colab: train E0, E1, E2 using notebooks/phase2_train_E*.ipynb, copy weights back, then:
bash run_phase2.sh --posttrain

# Colab: benchmark (native vs ONNX) after pulling weights
SNE=colab python src/phase2/07_benchmark.py --run E0  # pick best run

# Manual tracking annotation step (one-time):
#   1. Place clip at data/phase2_video_test/clip.mp4
#   2. Annotate in CVAT, export to cvat_export.json
#   3. python src/phase2/label_video_gt.py
# Then run stage 06 (already invoked by --posttrain).
```

### Phase 2 docs (`docs/phase2/`)
- `MODEL_SELECTION_NOTE.md` — YOLOv8 vs YOLO-NAS selection (43 vs 33).
- `DATASET_CARD.md` — auto-generated dataset card.
- `EXPERIMENT_LOG.md` — E0–E3 experiment table.
- `COMPARISON_TABLE.md` — Phase 1 vs Phase 2 metric table.
- `AI_USE_DISCLOSURE.md` — AI tools + manual verification checklist.

## Project Structure

```
snooker-eye/
├── configs/                 # Configuration files
│   └── experiment.yaml
├── data/                    # Dataset files
│   ├── raw/                # Raw downloaded datasets
│   ├── merged/             # Merged dataset
│   ├── split/              # Train/val/test splits
│   └── synthetic/          # Pooltool generated data
├── docs/                    # Documentation
│   ├── PHASE1_RESEARCH.md
│   └── LITERATURE_MATRIX.md
├── notebooks/               # Jupyter notebooks
├── results/                 # Experiment results
├── src/                     # Source code
│   ├── data/               # Data processing
│   │   ├── download.py
│   │   ├── merge.py
│   │   ├── split.py
│   │   └── synthetic.py
│   ├── models/             # Detection models
│   │   ├── color_detector.py
│   │   └── yolo_detector.py
│   ├── tracking/           # Tracking algorithms
│   │   └── deep_sort.py
│   ├── evaluation/         # Metrics
│   │   └── metrics.py
│   └── run_experiment.py   # Main experiment runner
├── requirements.txt
└── README.md
```

## Getting Started

### Installation

```bash
# Clone repository
git clone <repository-url>
cd snooker-eye

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dataset Download

```bash
# Set Roboflow API key
export ROBOFLOW_API_KEY="your-api-key"

# Download datasets
python src/data/download.py

# Merge datasets
python src/data/merge.py

# Create splits
python src/data/split.py --train 0.7 --val 0.15 --test 0.15
```

### Run Experiments

```bash
# Run all baselines
python src/run_experiment.py --video data/sample.mp4 --experiment all

# Run specific experiment
python src/run_experiment.py --video data/sample.mp4 --experiment color
python src/run_experiment.py --video data/sample.mp4 --experiment yolo
python src/run_experiment.py --video data/sample.mp4 --experiment tracking --tracker deepsort
```

## Baselines

| Baseline | Method | Expected mAP | Expected FPS |
|----------|--------|--------------|--------------|
| Simple | HSV Color + Centroid Tracker | 75% | 60 |
| Standard | YOLOv8n + Deep SORT | 93% | 35 |
| Advanced | YOLOv8s + ByteTrack + LSTM | 96% | 25 |

## Evaluation Metrics

### Detection
- mAP@50, mAP@50:95
- Precision, Recall, F1-Score
- Class-wise Average Precision

### Tracking
- MOTA (Multiple Object Tracking Accuracy)
- IDF1 (Identification F1-Score)
- HOTA (Higher Order Tracking Accuracy)
- ID Switches, Fragmentation

### Game Statistics
- Turn Detection Accuracy
- Ball Position RMSE
- Move Sequence Accuracy

## Research Gap

**Gap Statement:** Existing snooker ball detection methods achieve high single-frame accuracy (>95% mAP) but fail to maintain consistent ball identities across frames in multi-object tracking scenarios, particularly when red balls are clustered (MOTA drops to 45% in cluster regions). Furthermore, no public dataset provides temporal track ID annotations for snooker.

**Proposed Solution:**
1. Generate synthetic training data with ground truth track IDs using pooltool
2. Implement cluster-aware association mechanism for red ball tracking
3. Create first public snooker tracking benchmark

## Datasets

| Dataset | Source | License | Images | Classes |
|---------|--------|---------|--------|---------|
| Snooker Ball Detection | Roboflow | CC BY 4.0 | 6,280 | 8 ball colors |

## Hardware Requirements

- GPU: NVIDIA RTX 3060 (12GB VRAM) or better
- RAM: 16GB minimum
- Storage: 512GB SSD recommended

## License

This project uses datasets under CC BY 4.0 and MIT licenses. See individual dataset pages for attribution requirements.

## Acknowledgments

- [Roboflow Universe](https://universe.roboflow.com/) for dataset hosting
- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [pooltool](https://github.com/ekiefl/pooltool) for physics simulation
