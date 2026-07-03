# Phase 2 (YOLOv8) Implementation Design — Snooker Eye

**Date:** 2026-07-03
**Status:** Approved (all design sections)
**Source requirement:** `Computer_Vision_Project_Phase_2_YOLOv8_YOLONAS_Guidelines.pdf` (16 pages)
**Implementer profile:** Smaller model — files kept under ~200 lines each, one script per stage, independently verifiable by a one-line acceptance check.

---

## 1. Context: Current Project State

Phase 1 is complete (`docs/PHASE1_SUMMARY.md`, `docs/PHASE1_RESEARCH.md`). Real measured metrics on the 242-image test set:

- YOLOv8n (100 epochs, seed=42): **99.2% mAP@50 / 70.9% mAP@50-95**, 126.9 ms/image on CPU.
- ByteTrack baseline: **233 track IDs for ~22 balls** — severe identity fragmentation. This is the Phase 1 research gap.

**Existing assets reused by Phase 2:**
- `src/models/yolo_detector.py`, `src/tracking/deep_sort.py`, `src/evaluation/metrics.py`, `src/run_experiment.py`
- `data/raw/snooker_ball_detection/` (6,280 images, 118,233 annotations, YOLO format, CC BY 4.0)
- `data/snooker.yaml` (will be superseded by `data/snooker_phase2.yaml`)
- `configs/experiment.yaml` (read-only reference; Phase 2 config lives in `configs/phase2.yaml`)
- `migration_context.md` (Colab path mapping: absolute → relative / Colab path)

**Phase 2 gaps to close (from the guidelines):** model-selection note, dataset card, annotation QA, leakage-free 70/15/15 split with frozen test, ≥3 controlled experiments (one factor changed at a time), locked-test one-shot evaluation, deployment benchmark (ONNX), Phase 1 vs Phase 2 comparison table, error analysis, 7 required plots, experiment log, reproducibility package, AI-use disclosure.

---

## 2. Scope Decisions (locked at design time)

| Decision | Choice | Rationale |
|---|---|---|
| Model family | **YOLOv8 only** | Reuses trained YOLOv8n baseline and YOLO-format dataset; minimal switching risk. Model-selection note justifies this over YOLO-NAS. |
| Tracking role | **Tracking is the Phase 2 focus** | Phase 1's gap is identity fragmentation, not detection. E3 becomes the substantive contribution. |
| Dataset split | **Re-split merged dataset 70/15/15, freeze test before tuning** | Current 92/4/4 split is test-starved and has unknown Roboflow split semantics; guidelines recommend 70/15/15. |
| Experiment design | **E0–E2 detection (one factor each) + E3 tracking-focused** | Satisfies "≥3 controlled experiments" and directly addresses the research gap. |
| Tracking ground truth | **Manually annotate 1–2 short broadcast clips (~300–500 frames)** | No public snooker tracking dataset exists; this gives real IDF1/MOTA/ID-switch numbers on the actual gap. |
| Deployment | **ONNX export + native-vs-ONNX latency with 100 warm-up iterations** | Satisfies Stage 8 without TensorRT/quantization scope creep. |
| Spec coverage | **Code + experiment artifacts only**; final report/presentation are manual student work | An AI implementer can't honestly write the failure-severity discussion or do the viva. |
| Implementation structure | **Modular per-stage scripts + `run_phase2.sh` orchestrator** | Most reliable for a smaller implementer; each file <200 lines, independently verifiable. |

**Compute split (locked):**
- **Local (NixOS, CPU-only):** stages 01, 02, 03, 05, 06, 08, 09, manual video labeling.
- **Colab (GPU, reported as "Google Colab T4 (16GB)"):** stage 04 training (E0–E2), stage 07 benchmark.
- Same script files work in both environments; `$SNOOKER_EYE_ENV` env var guards wrong-env execution.

---

## 3. Architecture

### 3.1 New directory layout (additive — does not touch existing Phase 1 files)

```
src/phase2/
├── __init__.py
├── common.py              # shared: config loading, paths, class names, seeding, env guard
├── 01_freeze_split.py     # leakage-free 70/15/15 split + freeze manifest
├── 02_dataset_audit.py    # counts, sizes, duplicate-hash, class/size dist → JSON + plots
├── 03_annotation_qa.py    # structural label validation + visual-audit sample sheet
├── 04_train_experiment.py # generic trainer: --run {E0,E1,E2} (Colab only)
├── 04_train_notebook.py   # generates notebooks/phase2_train_<run_id>.ipynb for Colab
├── 05_eval_lock.py        # locked test eval for a run → test_metrics JSON + per-class CSV
├── 06_track_eval.py       # tracker sweep on locked video clip vs manual GT → MOT metrics
├── 07_benchmark.py        # native vs ONNX latency (100 warm-up), model size (Colab only)
├── 08_make_plots.py       # all 7 required plots + Phase1-vs-Phase2 comparison plot
├── 09_experiment_log.py   # aggregate runs/detect/*/results.csv → E0–E3 table + comparison
└── label_video_gt.py      # helper: convert CVAT export → gt.json schema for stage 06

configs/phase2.yaml        # all run configs, run_ids, split seed, tracker params, paths, compute
data/snooker_phase2.yaml   # NEW dataset yaml for frozen split (relative path)
data/raw/snooker_ball_detection_phase2/   # NEW frozen split output (images/labels/{train,val,test})
data/phase2_video_test/    # locked video test clip + manual GT annotations (gt.json, clip.mp4)
docs/phase2/
├── MODEL_SELECTION_NOTE.md
├── DATASET_CARD.md
├── EXPERIMENT_LOG.md
├── COMPARISON_TABLE.md
└── AI_USE_DISCLOSURE.md
results/phase2/            # all artifacts: metrics JSON, per-class CSV, plots, benchmark, tracking
runs/detect/               # YOLO training outputs (gitignored weights; results.csv/png in git)
notebooks/                 # generated Colab training notebooks
run_phase2.sh              # orchestrates stages with set -e + marker-file re-entrancy
```

Every script:
- reads `configs/phase2.yaml` via `common.load_config()`
- writes deterministic filenames under `results/phase2/`
- exits non-zero on failure with a clear message
- is idempotent and skips its stage if `results/phase2/.markers/<stage>.done` exists (re-runnable)
- enforces env via `common.assert_env("local" or "colab")`

### 3.2 Data flow

```
data/raw/snooker_ball_detection ──[01]─► frozen split + snooker_phase2.yaml + freeze_manifest.json
                                              │
                                              ├──[02]─► dataset_audit.json + 3 plots + DATASET_CARD.md
                                              ├──[03]─► qa_report.json + visual_audit/*.jpg
                                              ├──[04]─► runs/detect/phase2_<run_id>/{weights/best.pt,results.csv}
                                              │              (Colab; weights pulled back via Drive)
                                              │              └──[05]─► test_metrics.json + per_class.csv + confusion_matrix.png  (once per run_id)
                                              │              └──[07]─► benchmark.json + phase2_<run_id>.onnx  (Colab)
                                              └──└─► snooker_phase2.yaml consumed by [04] and [05]
data/phase2_video_test/{clip.mp4,gt.json} ──[06]─► tracking_sweep.json + best_tracking_config.json + tracking_demos/*.avi
runs/detect/* + results/phase2/* ──[08]─► 7 plots
                              └──[09]─► EXPERIMENT_LOG.md (E0–E3 table) + COMPARISON_TABLE.md
```

---

## 4. Experiments (one factor changed at a time)

All runs: `seed=42`, `imgsz=640`, pretrained weights, same frozen split, Ultralytics version pinned in `env.json` per run.

| Run ID | Factor changed vs E0 | Config | Expected outcome |
|---|---|---|---|
| **E0** | — (baseline) | YOLOv8n, 100 epochs, batch=16, default aug, 640, pretrained | Re-validated on frozen 70/15/15 split; calibration reference |
| **E1** | Augmentation targeting the gap | E0 + `mosaic=0.0`, `hsv_h=0.02, hsv_s=0.7, hsv_v=0.5, degrees=10, translate=0.2, scale=0.5`, class-balanced sampler | Measures red-cluster robustness from data-side interventions |
| **E2** | Model capacity | YOLOv8**s** instead of YOLOv8n, else identical to E0 | Capacity-vs-cost trade-off; localization gain (mAP50-95 up) aids tracking |
| **E3** | Tracker + threshold/deployment | Frozen best-of-{E0,E1,E2} detector; sweep {Deep SORT w/ ReID, ByteTrack} × conf ∈ {0.25, 0.5, 0.7} × match_thresh ∈ {0.5, 0.7, 0.9}; + ONNX benchmark of chosen detector | Best tracking config + latency table; answers the Phase 1 research gap |

**Detector selection rule:** choose F1/mAP50-95 leader across E0/E1/E2 on **validation** (never test), then run stage 05 once on the locked test set. That same detector feeds stages 06 and 07.

**E3 tracking metrics (per Section 7.2):** MOTA, IDF1 (via `motmetrics`), ID switches, fragmentation (mean tracks-per-GT-id), counting MAE per frame. Report a sweep table + best config.

**Cluster-aware red-ball association** (Phase 1 proposed solution) is **not** a trained component in Phase 2 — the guidelines don't cover retraining a tracker. Phase 2 closes the gap by *measuring* it (IDF1/MOTA on real annotated video) and *tuning* tracker params + ReID features. The trained cluster-aware mechanism is listed as future work in the report.

Run IDs use stable deterministic paths: `runs/detect/phase2_E0`, `runs/detect/phase2_E1`, etc. — `09_experiment_log.py` globs these.

---

## 5. Per-script contracts

Each script's input, output, and acceptance check. The acceptance check is run by the implementer (and the orchestrator) to verify the stage.

### `common.py` (~60 lines)
- `load_config() -> dict` reads `configs/phase2.yaml`
- `paths` dataclass: project root, `data/raw/snooker_ball_detection_phase2/`, `results/phase2/`, `runs/detect/`, `data/phase2_video_test/`
- `CLASS_NAMES = ["ball-black","ball-blue","ball-brown","ball-green","ball-pink","ball-red","ball-white","ball-yellow"]` (matches Phase 1 order)
- `ensure_dir(p)`, `write_json(path, obj, indent=2)`, `read_json(path)`
- `assert_env(expected)` — checks `$SNOOKER_EYE_ENV`; errors clearly if mismatched
- `run_id(name) -> "phase2_<name>"`
- `mark_done(stage)` writes `results/phase2/.markers/<stage>.done`; `is_done(stage) -> bool`

### `01_freeze_split.py` (~120 lines, local)
- **Input:** `data/raw/snooker_ball_detection/` (existing 5796/242/242 split is discarded)
- **Does:** stratified 70/15/15 split by class, `seed=42`, writes `data/raw/snooker_ball_detection_phase2/{images,labels}/{train,val,test}/` (hardlink copies to save disk). Writes `data/snooker_phase2.yaml` with **relative** `path: data/raw/snooker_ball_detection_phase2`. Computes perceptual hashes (PIL `imagehash`) of all images and groups near-duplicates into the same split (leakage control). Writes `results/phase2/freeze_manifest.json` (counts per split per class, split fractions, SHA256 of filename list, seed, timestamp, duplicate-group count).
- **Output:** `data/snooker_ball_detection_phase2/`, `data/snooker_phase2.yaml`, `results/phase2/freeze_manifest.json`
- **Acceptance:** `python src/phase2/01_freeze_split.py && python -c "import json; m=json.load(open('results/phase2/freeze_manifest.json')); assert abs(m['splits']['train']['frac']-0.70)<0.01 and abs(m['splits']['test']['frac']-0.15)<0.01, m"`

### `02_dataset_audit.py` (~150 lines, local)
- **Input:** `data/snooker_phase2.yaml`
- **Does:** per split per class counts (images, objects, empty images); resolution + aspect ratio distributions; blur (Laplacian variance); box w/h/area distributions; COCO small/medium/large buckets (<32², 32–96², >96²); class-imbalance ratio (most/least). Writes `results/phase2/dataset_audit.json`. Plots to `results/phase2/plots/`: `class_freq.png`, `size_dist.png`, `object_size_buckets.png`. Fills `docs/phase2/DATASET_CARD.md` from a fixed template (no free-text creativity — fields map to JSON keys).
- **Output:** `dataset_audit.json`, 3 plots, `DATASET_CARD.md`
- **Acceptance:** `python src/phase2/02_dataset_audit.py && python -c "import json; m=json.load(open('results/phase2/dataset_audit.json')); assert 'train' in m['splits'] and 'ball-red' in m['class_counts'] and 'small' in m['object_size_buckets']"`

### `03_annotation_qa.py` (~130 lines, local)
- **Input:** frozen split, labels
- **Does:** structural validation — missing label files, invalid class IDs (>=8 or <0), negative/zero-area boxes, out-of-bounds coords (>1.0 or <0), orphan labels (label w/o image) and images (image w/o label, counted only if not in an "empty-images-allowed" list). Writes `results/phase2/qa_report.json` with per-error-type counts and offending file lists. Renders 50 random annotated images (or 10% of dataset, whichever larger) to `results/phase2/visual_audit/*.jpg` with drawn boxes + label text. Exits non-zero if any error type > 0 (forces corrections before training).
- **Output:** `qa_report.json`, `visual_audit/*.jpg`
- **Acceptance:** `python src/phase2/03_annotation_qa.py && python -c "import json; m=json.load(open('results/phase2/qa_report.json')); assert all(v==0 for k,v in m['error_counts'].items())" && ls results/phase2/visual_audit | wc -l` (≥50)

### `04_train_experiment.py` (~140 lines, Colab only) + `04_train_notebook.py` (~80 lines)
- **Input (.py):** `--run {E0,E1,E2}`, `configs/phase2.yaml`
- **Does (.py):** resolves run hyperparams from `phase2.yaml:experiments.<run_id>`, rewrites dataset `path:` to Colab path `/content/snooker-eye/data/raw/snooker_ball_detection_phase2` (per `migration_context.md`), runs `YOLO(f"yolov8<size>.pt").train(...)` with pinned args, copies `results.csv` and plot PNGs to `results/phase2/<run_id>/`, writes `results/phase2/<run_id>/env.json` (CUDA version, PyTorch version, Ultralytics version, GPU name from `torch.cuda.get_device_name`, Python version, OS). Fails if `assert_env("colab")` fails.
- **Does (notebook generator):** `python 04_train_notebook.py --run E0` writes `notebooks/phase2_train_E0.ipynb` with pre-populated cells: install pinned deps, mount Drive, clone repo, run `python src/phase2/04_train_experiment.py --run E0`, copy weights to Drive. Implementer just runs the notebook top-to-bottom on Colab.
- **Output:** `runs/detect/phase2_<run_id>/{weights/best.pt, results.csv, *.png}`, `results/phase2/<run_id>/{results.csv, env.json}`
- **Acceptance:** after Colab run + copying back: `test -f runs/detect/phase2_<run_id>/weights/best.pt && python -c "import csv; r=list(csv.DictReader(open('results/phase2/<run_id>/results.csv'))); assert len(r)==<n_epochs>"`

### `05_eval_lock.py` (~110 lines, local)
- **Input:** `--run <run_id>`, `data/snooker_phase2.yaml`
- **Does:** loads `runs/detect/phase2_<run_id>/weights/best.pt`, runs `model.val(data=snooker_phase2.yaml, split="test", save_json=True)` **once**. Writes `results/phase2/<run_id>/test_metrics.json` (mAP50, mAP50-95, precision, recall, F1, num_images, num_instances) + `per_class.csv` (per-class P/R/mAP50/mAP50-95 for all 8 classes) + copies Ultralytics' confusion matrix image to `results/phase2/<run_id>/confusion_matrix.png`. Marker file `results/phase2/.markers/eval_<run_id>.done` prevents re-runs (locked-test rule).
- **Output:** `test_metrics.json`, `per_class.csv`, `confusion_matrix.png`
- **Acceptance:** `python src/phase2/05_eval_lock.py --run E0 && python -c "import json; m=json.load(open('results/phase2/E0/test_metrics.json')); assert all(m[k] is not None for k in ['mAP50','mAP50-95','precision','recall','F1'])" && [ $(wc -l < results/phase2/E0/per_class.csv) -eq 9 ]`

### `06_track_eval.py` (~180 lines, local)
- **Input:** `runs/detect/phase2_<best_run_id>/weights/best.pt` (best run selected by validation), `data/phase2_video_test/clip.mp4`, `data/phase2_video_test/gt.json` (schema: `{"frame_idx": [{"bbox":[x1,y1,x2,y2], "class_id":int, "track_id":int}]}`), tracker config from `phase2.yaml:tracking`
- **Does:** for each (tracker ∈ {deepsort_reid, bytetrack}) × (conf ∈ {0.25, 0.5, 0.7}) × (match_thresh ∈ {0.5, 0.7, 0.9}) combo, runs detector + tracker over the clip, matches predictions to GT by IoU+class (Hungarian assignment), computes MOTA, IDF1 (via `motmetrics` library), ID switches, fragmentation (mean tracks-per-GT-id ratio), counting MAE per frame. Writes `results/phase2/tracking_sweep.json` (table with one entry per combo) + `best_tracking_config.json` (best IDF1 combo). Saves one annotated demo AVI per combo to `results/phase2/tracking_demos/`. The sweep is bounded: 2 trackers × 3 confs × 3 thresholds = 18 configs.
- **Output:** `tracking_sweep.json`, `best_tracking_config.json`, `tracking_demos/*.avi`
- **Acceptance:** `python src/phase2/06_track_eval.py && python -c "import json; s=json.load(open('results/phase2/tracking_sweep.json')); assert len(s['combos'])==18; b=json.load(open('results/phase2/best_tracking_config.json')); assert all(k in b for k in ['tracker','conf','match_thresh','IDF1','MOTA'])"`

### `07_benchmark.py` (~120 lines, Colab only)
- **Input:** `--run <run_id>`
- **Does:** 100 warm-up + 200 timed iterations of single-image inference, native (PyTorch) then ONNX (after `model.export(format="onnx")`). Reports latency mean/p50/p95, FPS, model size on disk for both formats. Writes `results/phase2/<run_id>/benchmark.json` (with GPU name, CUDA version, PyTorch/Ultralytics versions, OS). Confirms qualitative consistency: IoU between native and ONNX outputs on 10 random test images ≥0.95 (mean).
- **Output:** `benchmark.json`, `runs/detect/phase2_<run_id>/phase2_<run_id>.onnx`
- **Acceptance:** `python src/phase2/07_benchmark.py --run E0 && python -c "import json; b=json.load(open('results/phase2/E0/benchmark.json')); assert b['native']['fps']>0 and b['onnx']['fps']>0 and b['hardware'] and b['consistency_iou']>=0.95, b"`

### `08_make_plots.py` (~160 lines, local)
- **Input:** `results/phase2/<run_id>/results.csv` for E0–E2, `test_metrics.json` for each run, Phase 1 metrics (constants defined in the script, sourced from `PHASE1_SUMMARY.md` lines 173–201), `results/phase2/tracking_sweep.json`, `results/phase2/*/benchmark.json`
- **Does:** produces the 7 required plots to `results/phase2/plots/`:
  1. `training_loss.png` — loss curves from results.csv
  2. `val_metrics_epochs.png` — P/R/mAP50/mAP50-95 across epochs
  3. `confusion_matrix.png` — copied from Ultralytics output per run
  4. `per_class_ap.png` — per-class AP bar chart from per_class.csv
  5. `class_size_dist.png` — class freq + object-size buckets (from 02 outputs)
  6. `latency_vs_accuracy.png` — FPS vs mAP50 across E0/E1/E2 (from benchmark.json + test_metrics.json)
  7. `phase1_vs_phase2.png` — the **required** direct comparison plot: bar chart of P/R/F1/mAP50/mAP50-95/FPS for Phase 1 (classical—YOLOv8n Phase 1 baseline) vs Phase 2 (best run) on the same locked test set
- **Output:** 7 PNGs in `plots/`
- **Acceptance:** `python src/phase2/08_make_plots.py && for f in training_loss val_metrics_epochs confusion_matrix per_class_ap class_size_dist latency_vs_accuracy phase1_vs_phase2; do test -f results/phase2/plots/$f.png || exit 1; done`

### `09_experiment_log.py` (~90 lines, local)
- **Input:** `results/phase2/*/` glob, `configs/phase2.yaml`, Phase 1 metrics constants
- **Does:** writes `docs/phase2/EXPERIMENT_LOG.md` — the E0–E3 table from the guidelines (columns: Run ID, Model, Input, Major change, Best epoch, mAP50, mAP50-95, Precision, Recall, FPS, Notes). Also writes `docs/phase2/COMPARISON_TABLE.md` — the Phase 1 vs Phase 2 metric table (Precision, Recall, F1, mAP50, Latency ms/sample, FPS, Model size, Failure rate in difficult subgroup) with absolute change and relative change % per the guidelines' formula `100 × (P2 − P1) / |P1|`.
- **Output:** `EXPERIMENT_LOG.md`, `COMPARISON_TABLE.md`
- **Acceptance:** `python src/phase2/09_experiment_log.py && grep -q E0 docs/phase2/EXPERIMENT_LOG.md && grep -q "Precision" docs/phase2/COMPARISON_TABLE.md && grep -q "Relative change" docs/phase2/COMPARISON_TABLE.md`

### `run_phase2.sh` (~80 lines)
- Bash glue: `set -euo pipefail`, sets `LD_LIBRARY_PATH` only if running on local NixOS (detect via `/etc/os-release`), exports `SNOOKER_EYE_ENV`. Local mode: runs 01 → 03, prints "Switch to Colab for stages 04 and 07; re-run after pulling runs/detect/ back", exits 0. Colab mode (`$SNOOKER_EYE_ENV=colab`): expects `--run E0|E1|E2` or `--stage benchmark --run ...`, runs only the requested Colab stage. Marker files in `results/phase2/.markers/` enable re-entrancy.
- **Acceptance:** `bash run_phase2.sh` (local) completes without error up to the Colab handoff message.

### `label_video_gt.py` (~80 lines, local, manual-step helper)
- Helper, not part of the main pipeline. Reads a CVAT-exported annotations JSON for the locked clip and converts to the per-frame `gt.json` schema `06_track_eval.py` expects. Documented in the spec as a manual annotation step preceding stage 06.

**Total implementation size:** ~1,400 lines across 12 small files, each under 200 lines — well within a smaller model's reliable single-file output range.

---

## 6. Configuration: `configs/phase2.yaml`

Skeleton (to be filled in by implementer per Phase 1 values):

```yaml
project:
  name: "Snooker Eye — Phase 2"
  phase: 2

compute:
  train_env: colab          # scripts in stage 04/07 require $SNE=colab
  eval_env: local           # all other stages run locally on CPU
  benchmark_hardware: "Google Colab T4 (16GB)"  # reported honestly by stage 07

dataset:
  source_yaml: data/snooker.yaml            # Phase 1 source (for reference)
  frozen_root: data/raw/snooker_ball_detection_phase2
  phase2_yaml: data/snooker_phase2.yaml      # produced by stage 01
  split:
    train: 0.70
    val: 0.15
    test: 0.15
    seed: 42
  classes: [ball-black, ball-blue, ball-brown, ball-green, ball-pink, ball-red, ball-white, ball-yellow]
  duplicate_hash_threshold: 5              # imagehash perceptual difference

experiments:
  E0:
    model: yolov8n.pt
    epochs: 100
    imgsz: 640
    batch: 16
    seed: 42
    pretrained: true
    # augmentation: ultralytics defaults
  E1:
    model: yolov8n.pt
    epochs: 100
    imgsz: 640
    batch: 16
    seed: 42
    augmentation:
      mosaic: 0.0
      hsv_h: 0.02
      hsv_s: 0.7
      hsv_v: 0.5
      degrees: 10
      translate: 0.2
      scale: 0.5
    sampler: weighted        # class-balanced sampling
  E2:
    model: yolov8s.pt        # capacity jump
    epochs: 100
    imgsz: 640
    batch: 16
    seed: 42
    pretrained: true

selection_rule:
  detector_metric: mAP50-95      # choose best run by val metric (never test)
  tiebreak: F1
  chosen_run_for_tracking: null    # filled in by stages 05/06 after E0-E2 val
  chosen_run_for_benchmark: null

tracking:
  video_clip: data/phase2_video_test/clip.mp4
  ground_truth: data/phase2_video_test/gt.json
  trackers: [deepsort_reid, bytetrack]
  conf_values: [0.25, 0.5, 0.7]
  match_thresh_values: [0.5, 0.7, 0.9]
  deepsort:
    max_age: 30
    n_init: 3
    max_cosine_distance: 0.2
    nn_budget: 100
  bytetrack:
    track_buffer: 60
    frame_rate: 30

benchmark:
  warmup_iters: 100
  timed_iters: 200
  export_format: onnx
  consistency_iou_min: 0.95
  n_consistency_images: 10

phase1_baseline_metrics:    # constants sourced from docs/PHASE1_SUMMARY.md
  mAP50: 0.992
  mAP50_95: 0.709
  precision: 0.990
  recall: 0.993
  F1: null                   # computed from P/R
  latency_ms_per_image: 126.9
  FPS: 7.8
  tracking_unique_ids: 233
  tracking_true_balls: 22

software:
  python_local: "3.10.12"
  pytorch_local: "2.1.0"
  ultralytics_local: "8.0.196"
  opencv_local: "4.8.1"
  cuda_local: "12.1"
  # Colab versions captured per-run into env.json by stage 04/07

logging:
  results_dir: results/phase2
  markers_dir: results/phase2/.markers
  plots_dir: results/phase2/plots
```

The implementer fills `selection_rule.chosen_run_for_tracking` after stage 05 inspection (the spec is explicit about this — it is *not* a hardcoded choice but selected from val metrics).

---

## 7. Reproducibility & Disclosure Artifacts

Produced automatically by the pipeline:

- `docs/phase2/MODEL_SELECTION_NOTE.md` — YOLOv8 vs YOLO-NAS scoring table (1–5 across 9 criteria per Section 5.1); selected = YOLOv8 with highest justified score. Pre-filled template; implementer just fills the scoring cells from `configs/phase2.yaml` selection criteria.
- `docs/phase2/DATASET_CARD.md` — template-filled from `results/phase2/dataset_audit.json` by stage 02.
- `docs/phase2/EXPERIMENT_LOG.md` — E0–E3 table produced by stage 09.
- `docs/phase2/COMPARISON_TABLE.md` — Phase 1 vs Phase 2 table produced by stage 09.
- `docs/phase2/AI_USE_DISCLOSURE.md` — template listing tools used (Ultralytics docs, opencode/AI code assistant, motmetrics docs), with manually-maintained "what I verified" checklist. Implementer produces the template; student fills the verification list manually.
- Per-run `env.json` (Colab), `freeze_manifest.json`, `qa_report.json`, `tracking_sweep.json`, `benchmark.json` — all machine-readable, checkable into git.

The `requirements.txt` is already pinned; the spec adds a `requirements-phase2.txt` stub line `motmetrics` and `imagehash` if missing (implementer checks existing `requirements.txt` first and only appends if absent).

---

## 8. Testing / Verification Strategy

There is no unit test framework (per `AGENTS.md`). Each script ships with a **one-line acceptance command** (Section 5 contracts). The implementer:

1. Writes one script at a time
2. Runs that script
3. Runs its acceptance one-liner
4. Fixes until the acceptance passes
5. Commits the script + moves to the next

The orchestrator `run_phase2.sh` runs stages in order and skips completed stages via marker files; it exits non-zero if any acceptance check fails.

---

## 9. Out of Scope (explicitly listed to bound the work)

- YOLO-NAS training (model-selection note justifies the YOLOv8 choice instead).
- TensorRT / FP16 / INT8 quantization (ONNX only).
- Trained cluster-aware red-ball association (measured + tuned only; future work).
- Synthetic pooltool data generation (manual broadcast clip annotation chosen instead).
- The 9-section final report, presentation slides, and live demo (manual student work using artifacts produced by this spec).
- Multi-GPU or distributed training (single Colab GPU only).

---

## 10. Open Questions Resolved at Design Time

1. **Model family?** YOLOv8 only.
2. **Tracking focus?** Yes — E3 is the substantive Phase 2 contribution.
3. **Split?** Re-split 70/15/15, freeze test before tuning.
4. **Experiments?** E0–E2 detection (one factor each) + E3 tracking-focused.
5. **Tracking GT?** Manual annotation of 1–2 short broadcast clips.
6. **Deployment?** ONNX export + native-vs-ONNX latency with 100 warm-ups.
7. **Spec coverage?** Code + artifacts only; report/presentation are manual.
8. **Implementation structure?** Modular per-stage scripts under `src/phase2/` + `run_phase2.sh`.
9. **Compute?** Colab for training + benchmark; local CPU for everything else. Hardware disclosed per-run in `env.json` and `benchmark.json`.

No open questions remain. This spec is ready for implementation planning.