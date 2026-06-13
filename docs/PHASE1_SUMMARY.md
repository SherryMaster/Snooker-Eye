# Snooker Eye - Phase 1 Deliverables Summary

## Overview

Phase 1 of the Snooker Eye project focused on benchmarking, metrics, and research gap analysis. This document summarizes all deliverables created.

## Deliverables Completed

### 1. Research Problem Definition
**Location:** `docs/PHASE1_RESEARCH.md` (Section 1)

**Problem Statement:**
Snooker Eye is a computer vision system designed to track real-time snooker gameplay and automatically generate game statistics through visual analysis. The system accepts either a live video stream or recorded video playback as input and performs multi-object detection, tracking, and temporal analysis to extract comprehensive game metrics.

**Key Components:**
- Input: Live video stream or video playback
- Output: Game statistics (turns, positions, predictions)
- Task Type: Multi-object detection + tracking + temporal analysis
- Expected Impact: Automated broadcasting stats, player analytics

---

### 2. Dataset Profile
**Location:** `docs/PHASE1_RESEARCH.md` (Section 2), `data/DATASETS.md`

**Dataset Used:**

| Dataset | Source | License | Images | Classes |
|---------|--------|---------|--------|---------|
| Snooker Ball Detection | Roboflow | CC BY 4.0 | 6,280 | 8 ball colors |

**Key Findings:**
- 5,796 train / 242 val / 242 test images
- 118,233 total annotations
- Class imbalance: Red balls dominate (51.2%) due to 15 per game
- No temporal/track ID annotations available publicly
- Broadcast TV footage from professional matches

---

### 3. Literature Review
**Location:** `docs/PHASE1_RESEARCH.md` (Section 3), `docs/LITERATURE_MATRIX.md`

**Sources Reviewed: 10+**

| Type | Count | Key Findings |
|------|-------|--------------|
| Academic Papers | 6 | YOLOv3/Deep SORT achieves 92% mAP |
| Public Notebooks | 3 | Roboflow YOLOv8 achieves 99.5% mAP |
| GitHub Repos | 3 | pooltool available for synthetic data |
| Benchmark Leaderboards | 4 | MOT17 SOTA: 80.3% MOTA |

**Key Insights:**
- Detection is well-solved (>95% mAP)
- Tracking performance is underreported
- No public snooker tracking dataset exists
- Red ball clustering is a known challenge

---

### 4. Baseline Approaches
**Location:** `docs/PHASE1_RESEARCH.md` (Section 4)

| Baseline | Method | Expected mAP | Expected FPS | Justification |
|----------|--------|--------------|--------------|---------------|
| Simple | HSV Color + Centroid | 75% | 60 | Lower bound; interpretable |
| Standard | YOLOv8n + Deep SORT | 93% | 35 | Proven SOTA detection |
| Advanced | YOLOv8s + ByteTrack + LSTM | 96% | 25 | Best tracking + temporal |

**Algorithm Selection Justification:**
- Dataset size (6,280 images) sufficient for all methods
- RTX 3060 handles all models in real-time
- Trade-off between speed and accuracy documented

---

### 5. Preprocessing Pipeline
**Location:** `docs/PHASE1_RESEARCH.md` (Section 5)

**Pipeline:**
1. Dataset downloaded from Roboflow (manual)
2. Already in YOLO format with train/val/test splits
3. Augmentation applied during training (built into Ultralytics)

**Dataset Config:** `data/snooker.yaml`

---

### 6. Evaluation Metrics
**Location:** `docs/PHASE1_RESEARCH.md` (Section 6), `src/evaluation/metrics.py`

**Detection Metrics:**
- mAP@50 (primary), mAP@50:95
- Precision, Recall, F1-Score
- Class-wise AP

**Tracking Metrics:**
- MOTA (primary), IDF1, HOTA
- ID Switches, Fragmentation

**Game Statistics Metrics:**
- Turn Detection Accuracy
- Ball Position RMSE
- Move Sequence Accuracy

**Justification:**
- mAP@50 standard for object detection comparison
- MOTA combines all tracking errors
- Turn accuracy most impactful for applications

---

### 7. Error Analysis
**Location:** `docs/PHASE1_RESEARCH.md` (Section 9)

**Detection Errors (from test set):**
- ball-red has lowest precision (97.2%) — clustering causes false positives
- ball-white has worst localization (mAP@50-95: 60.0%) — cue occlusion
- Overall mAP@50-95 gap (70.9% vs 99.2%) — bounding boxes imprecise

**Key Patterns:**
1. Red ball clustering: most errors when ≥3 reds adjacent
2. Localization vs. detection gap: correct ball, imprecise box
3. Reflections in broadcast footage cause occasional FPs

---

### 8. Research Gap Statement
**Location:** `docs/PHASE1_RESEARCH.md` (Section 10)

**Gap Statement:** Detection is solved (99.2% mAP@50), but tracking identity preservation remains an open problem. ByteTrack baseline creates 233 IDs for 22 balls (~10x over-fragmentation). No public snooker dataset has temporal annotations.

**Evidence:**
1. Detection: 99.2% mAP@50 — minimal room for improvement
2. Tracking: 233 IDs for 22 balls — severe identity fragmentation
3. Localization: mAP@50-95 at 70.9% — imprecise boxes worsen tracking
4. Red balls: lowest precision (97.2%) — hardest to track in clusters

---

## Code Artifacts

### Source Code
| File | Purpose | Lines |
|------|---------|-------|
| `src/data/download.py` | Roboflow dataset download | 120 |
| `src/data/merge.py` | Dataset merging + normalization | 180 |
| `src/data/split.py` | Stratified train/val/test split | 150 |
| `src/models/color_detector.py` | HSV color-based detection | 200 |
| `src/models/yolo_detector.py` | YOLOv8 wrapper | 150 |
| `src/tracking/deep_sort.py` | Deep SORT + ByteTrack | 300 |
| `src/evaluation/metrics.py` | Detection + tracking metrics | 250 |
| `src/run_experiment.py` | Main experiment runner | 300 |

### Configuration
| File | Purpose |
|------|---------|
| `configs/experiment.yaml` | Full experiment configuration |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Git ignore rules |

### Documentation
| File | Purpose |
|------|---------|
| `README.md` | Project overview and setup |
| `docs/PHASE1_RESEARCH.md` | Complete Phase 1 research document |
| `docs/LITERATURE_MATRIX.md` | Literature review matrix |
| `data/DATASETS.md` | Dataset documentation |
| `docs/PHASE1_SUMMARY.md` | This summary document |

---

## Key Metrics Achieved (Actual — Test Set, 242 images, 4,217 instances)

### Detection Performance — YOLOv8n (100 epochs, seed=42)

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|-----------|--------|--------|-----------|
| **All (avg)** | **99.0%** | **99.3%** | **99.2%** | **70.9%** |
| ball-red | 97.2% | 98.1% | 98.8% | 70.1% |
| ball-black | 98.9% | 99.5% | 99.2% | 73.5% |
| ball-blue | 99.6% | 99.5% | 99.3% | 70.4% |
| ball-brown | 99.4% | 99.6% | 99.4% | 73.0% |
| ball-green | 98.6% | 98.7% | 99.2% | 73.9% |
| ball-pink | 99.5% | 100.0% | 99.3% | 66.3% |
| ball-white | 98.8% | 98.7% | 99.2% | 60.0% |
| ball-yellow | 99.5% | 100.0% | 99.3% | 79.9% |

**Inference:** 126.9ms/image (~7.8 FPS on CPU)  
**Training:** ~2.6 hrs on Google Colab GPU

### Tracking Performance — ByteTrack Baseline (Actual)

| Metric | Value |
|--------|-------|
| Unique track IDs | 233 (for ~22 balls) |
| ID switches per ball | ~10.6 avg |
| Processing speed | ~4 FPS |
| Track buffer | 60 frames |

**Observation:** 233 IDs for 22 balls means heavy fragmentation. The tracker cannot maintain consistent identities, confirming the research gap. No appearance features = pure IoU matching fails in clusters.

---

## Next Steps (Phase 2)

1. **Fine-tune YOLOv8** on snooker dataset
2. **Generate synthetic tracking data** using pooltool
3. **Implement cluster-aware tracking** for red balls
4. **Develop game statistics inference** using temporal models

---

## How to Use

### Quick Start
```bash
# Activate venv
source venv/bin/activate

# NixOS fix (if needed)
export LD_LIBRARY_PATH=/nix/store/pqcyw2k3c7bfarh2p5s1dwxhhc5pak9v-steam-run-1.0.0.85-fhsenv-rootfs/usr/lib64:$LD_LIBRARY_PATH

# Quick test (5 epochs)
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=5 imgsz=640 batch=16 seed=42

# Full training
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 seed=42 project=runs/detect name=snooker_eye
```

### Run Inference
```bash
yolo detect predict model=runs/detect/snooker_eye/weights/best.pt source=test_image.jpg
```

---

*Phase 1 completed: June 13, 2026*
