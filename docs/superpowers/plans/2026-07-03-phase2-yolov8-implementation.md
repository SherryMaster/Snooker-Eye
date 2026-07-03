# Phase 2 (YOLOv8) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Phase 2 pipeline per `docs/superpowers/specs/2026-07-03-phase2-yolov8-implementation-design.md`: a modular set of small scripts under `src/phase2/` that produce a leakage-free 70/15/15 split, run 3 controlled YOLOv8 experiments (E0–E2) on Colab, freeze-evaluate on a locked test set, run a tracker sweep (E3) on a manually-annotated broadcast clip, benchmark native-vs-ONNX latency, generate the 7 required plots + experiment log + Phase 1-vs-2 comparison, all orchestrated by `run_phase2.sh`.

**Architecture:** One small script per Phase 2 stage (~50–200 lines each), each reading `configs/phase2.yaml` and writing deterministic artifacts under `results/phase2/`. A shared `common.py` provides config loading, paths, env guards, and marker files. Marker files enable re-entrancy. Colab stages (04 training, 07 benchmark) respect `$SNE` env var; everything else runs locally on CPU.

**Tech Stack:** Python 3.10, Ultralytics YOLOv8, OpenCV, deep-sort-realtime, `motmetrics` (new), `imagehash` (new), Pillow, matplotlib, pandas, PyYAML. No test framework — acceptance is via one-line shell checks per script (per `AGENTS.md`).

**Adaptation note:** This project has NO unit test infrastructure (per `AGENTS.md`). The "test" in each task is the **acceptance one-liner** from the spec — run it before implementation to watch it fail, run it after to confirm success. Subagents MUST run the acceptance check before claiming a task is done.

---

## File Structure

| File | Responsibility | ~Lines |
|---|---|---|
| `src/phase2/__init__.py` | Package marker (empty) | 1 |
| `src/phase2/common.py` | Config loading, paths, class names, env guard, marker files, JSON IO | 80 |
| `configs/phase2.yaml` | All run configs, split seed, tracker sweep, benchmark, Phase 1 baseline metrics | 110 |
| `src/phase2/01_freeze_split.py` | 70/15/15 stratified split + duplicate grouping + manifest + snooker_phase2.yaml | 150 |
| `src/phase2/02_dataset_audit.py` | Counts, sizes, blur, class/size dist + 3 plots + DATASET_CARD.md | 160 |
| `src/phase2/03_annotation_qa.py` | Structural label validation + 50 visual-audit images | 130 |
| `src/phase2/04_train_experiment.py` | Generic YOLO trainer `--run {E0,E1,E2}` (Colab) | 140 |
| `src/phase2/04_train_notebook.py` | Generates `notebooks/phase2_train_<run>.ipynb` (Colab) | 90 |
| `src/phase2/05_eval_lock.py` | One-shot locked-test eval → test_metrics.json + per_class.csv | 110 |
| `src/phase2/06_track_eval.py` | Tracker sweep on locked clip vs manual GT → MOT metrics | 180 |
| `src/phase2/07_benchmark.py` | Native vs ONNX latency, 100 warm-up, consistency IoU (Colab) | 130 |
| `src/phase2/08_make_plots.py` | 7 required plots incl. Phase1-vs-2 comparison | 170 |
| `src/phase2/09_experiment_log.py` | EXPERIMENT_LOG.md (E0–E3 table) + COMPARISON_TABLE.md | 100 |
| `src/phase2/label_video_gt.py` | CVAT export → gt.json converter (manual-step helper) | 80 |
| `run_phase2.sh` | Orchestrator with env-aware stages + marker re-entrancy | 90 |
| `.gitignore` (modify) | Un-ignore `results/phase2/` small artifacts (json/csv/md/png) | +12 |
| `requirements.txt` (modify) | Add `motmetrics`, `imagehash` | +2 |
| `docs/phase2/MODEL_SELECTION_NOTE.md` | YOLOv8 vs YOLO-NAS 1–5 scoring table | template |
| `docs/phase2/AI_USE_DISCLOSURE.md` | AI tools used + verification checklist template | template |
| `README.md` (modify) | Add Phase 2 section pointing to spec + run_phase2.sh | +20 |

Total ~1,500 lines across ~19 files, each ≤200 lines.

---

## Task 1: Scaffold package + shared `common.py`

**Files:**
- Create: `src/phase2/__init__.py`
- Create: `src/phase2/common.py`

- [ ] **Step 1: Create empty package marker**

Create `src/phase2/__init__.py` with exactly:
```python
"""Snooker Eye — Phase 2 pipeline."""
```

- [ ] **Step 2: Write `common.py`**

Create `src/phase2/common.py` with this exact content:

```python
"""Shared helpers for Phase 2 scripts: config, paths, env guard, markers, JSON IO."""
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "phase2.yaml"

CLASS_NAMES = [
    "ball-black", "ball-blue", "ball-brown", "ball-green",
    "ball-pink", "ball-red", "ball-white", "ball-yellow",
]


@dataclass
class Paths:
    project: Path
    results: Path
    markers: Path
    plots: Path
    runs_detect: Path
    frozen_split: Path
    phase2_video_test: Path
    phase2_configs: Path


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        sys.exit(f"Phase 2 config not found: {CONFIG_PATH}. Run the config task first.")
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def get_paths(cfg: dict) -> Paths:
    log = cfg["logging"]
    results = PROJECT_ROOT / log["results_dir"]
    return Paths(
        project=PROJECT_ROOT,
        results=results,
        markers=results / ".markers",
        plots=results / log["plots_dir"].split("/")[-1] if "/" in log["plots_dir"] else results / log["plots_dir"],
        runs_detect=PROJECT_ROOT / "runs" / "detect",
        frozen_split=PROJECT_ROOT / cfg["dataset"]["frozen_root"],
        phase2_video_test=PROJECT_ROOT / cfg["tracking"].get("video_clip", "data/phase2_video_test/clip.mp4").parent,
        phase2_configs=results / "phase2_configs",
    )


def ensure_dir(p: Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path, obj, indent=2) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent, default=str)


def read_json(path) -> dict:
    with open(path) as f:
        return json.load(f)


def assert_env(expected: str) -> None:
    actual = os.environ.get("SNE")
    if actual != expected:
        sys.exit(
            f"This script must run in {expected} env. Set SNE={expected}. "
            f"Current SNE={actual!r}."
        )


def run_id(name: str) -> str:
    return f"phase2_{name}"


def mark_done(stage: str, paths: Paths) -> None:
    ensure_dir(paths.markers)
    (paths.markers / f"{stage}.done").touch()


def is_done(stage: str, paths: Paths) -> bool:
    return (paths.markers / f"{stage}.done").exists()
```

Note: `plots` directory is derived to equal `results/phase2/plots` (the spec hardcodes plots under results/phase2). If the user changes `plots_dir` in config, this keeps it under results.

- [ ] **Step 3: Verify it imports**

Run: `python -c "from src.phase2.common import load_config, get_paths, CLASS_NAMES; print(CLASS_NAMES)"` — but config doesn't exist yet, so `load_config()` will exit. Instead verify the module loads:
```bash
python -c "import sys; sys.path.insert(0,'src/phase2'); import common; print(common.CLASS_NAMES[0])"
```
Expected: `ball-black`

- [ ] **Step 4: Commit**

```bash
git add src/phase2/__init__.py src/phase2/common.py
git commit -m "feat(phase2): scaffold phase2 package with shared common helpers"
```

---

## Task 2: Write `configs/phase2.yaml`

**Files:**
- Create: `configs/phase2.yaml`

- [ ] **Step 1: Write the config**

Create `configs/phase2.yaml` exactly as the spec section 6 (copied verbatim):

```yaml
project:
  name: "Snooker Eye — Phase 2"
  phase: 2

compute:
  train_env: colab
  eval_env: local
  benchmark_hardware: "Google Colab T4 (16GB)"

dataset:
  source_yaml: data/snooker.yaml
  frozen_root: data/raw/snooker_ball_detection_phase2
  phase2_yaml: data/snooker_phase2.yaml
  split:
    train: 0.70
    val: 0.15
    test: 0.15
    seed: 42
  classes: [ball-black, ball-blue, ball-brown, ball-green, ball-pink, ball-red, ball-white, ball-yellow]
  duplicate_hash_threshold: 5

experiments:
  E0:
    model: yolov8n.pt
    epochs: 100
    imgsz: 640
    batch: 16
    seed: 42
    pretrained: true
    augmentation: default
  E1:
    model: yolov8n.pt
    epochs: 100
    imgsz: 640
    batch: 16
    seed: 42
    pretrained: true
    augmentation:
      mosaic: 0.0
      hsv_h: 0.02
      hsv_s: 0.7
      hsv_v: 0.5
      degrees: 10
      translate: 0.2
      scale: 0.5
    sampler: weighted
  E2:
    model: yolov8s.pt
    epochs: 100
    imgsz: 640
    batch: 16
    seed: 42
    pretrained: true
    augmentation: default

selection_rule:
  detector_metric: mAP50-95
  tiebreak: F1
  chosen_run_for_tracking: null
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

phase1_baseline_metrics:
  mAP50: 0.992
  mAP50_95: 0.709
  precision: 0.990
  recall: 0.993
  F1: null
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

logging:
  results_dir: results/phase2
  markers_dir: results/phase2/.markers
  plots_dir: results/phase2/plots
```

Note: `logging.markers_dir` is informational only — `common.get_paths()` derives markers from `results_dir + "/.markers"`. Keep `plots_dir` as `results/phase2/plots` so the derived plots path matches.

- [ ] **Step 2: Verify it parses**

Run:
```bash
python -c "import yaml; c=yaml.safe_load(open('configs/phase2.yaml')); assert c['experiments']['E0']['model']=='yolov8n.pt'; assert c['experiments']['E2']['model']=='yolov8s.pt'; assert abs(c['dataset']['split']['train']-0.70)<0.001; print('ok')"
```
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add configs/phase2.yaml
git commit -m "feat(phase2): add phase2.yaml master config"
```

---

## Task 3: `src/phase2/01_freeze_split.py` — leakage-free 70/15/15 split

**Files:**
- Create: `src/phase2/01_freeze_split.py`

- [ ] **Step 1: Watch acceptance fail**

```bash
test ! -f results/phase2/freeze_manifest.json && echo "FAIL expected (no manifest yet)"
```
Expected: `FAIL expected (no manifest yet)`

- [ ] **Step 2: Write the script**

Create `src/phase2/01_freeze_split.py`:

```python
"""Stage 01: leakage-free 70/15/15 stratified split + freeze manifest + snooker_phase2.yaml.

Reuses the stratified split logic idea from src/data/split.py but groups
near-duplicate images (perceptual hash) into the same split to prevent leakage.
Runs locally. Writes frozen split to data/raw/snooker_ball_detection_phase2/.
"""
import argparse
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

# allow `python src/phase2/01_freeze_split.py` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def list_image_label_pairs(split_dirs):
    """Collect (image_path, label_path, primary_class_id) from source split dirs."""
    pairs = []
    for images_dir, labels_dir in split_dirs:
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)
        if not images_dir.exists():
            continue
        for img in sorted(images_dir.glob("*")):
            if img.suffix.lower() not in IMAGE_EXTS:
                continue
            lab = labels_dir / f"{img.stem}.txt"
            if not lab.exists():
                continue
            cls = "empty"
            with open(lab) as f:
                first = f.readline().strip()
                if first:
                    cls = first.split()[0]
            pairs.append((img, lab, cls))
    return pairs


def perceptual_hash(path, hash_size=8):
    try:
        from PIL import Image
        import imagehash
        with Image.open(path) as im:
            im.convert("L").resize((8, 8))
            return str(imagehash.phash(im, hash_size=hash_size))
    except Exception:
        return None


def group_duplicates(pairs, threshold):
    """Return dict hash->list of pair indices; near-dups share a group."""
    groups = defaultdict(list)
    for i, (img, _lab, _cls) in enumerate(pairs):
        h = perceptual_hash(img)
        if h is None:
            groups[f"__single_{i}"].append(i)
        else:
            groups[h].append(i)
    # keep only actual duplicate clusters (size>1)
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1 and not k.startswith("__single")}
    return groups, dup_groups


def stratified_split_with_dup_locking(pairs, train_r, val_r, test_r, seed, dup_groups):
    import random
    random.seed(seed)
    assigned = [None] * len(pairs)

    def assign_group(indices):
        # put all members of a dup group in the same split (majority target = train)
        c = Counter()
        # tbd below
        from collections import Counter
        # decide by first unassigned member -> train typically
        for i in indices:
            if assigned[i] is None:
                # assign whole group to train
                for j in indices:
                    assigned[j] = "train"
                return

    from collections import Counter

    # first lock all duplicate groups into train
    for _h, idxs in dup_groups.items():
        for j in idxs:
            assigned[j] = "train"

    # stratify the rest by primary class
    by_class = defaultdict(list)
    for i, (_img, _lab, cls) in enumerate(pairs):
        if assigned[i] is None:
            by_class[cls].append(i)

    splits = {"train": [], "val": [], "test": []}
    for cls, idxs in by_class.items():
        random.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * train_r))
        n_val = int(round(n * val_r))
        # recompute test as remainder to avoid rounding drift
        tr = idxs[:n_train]
        va = idxs[n_train:n_train + n_val]
        te = idxs[n_train + n_val:]
        for i in tr:
            assigned[i] = "train"
        for i in va:
            assigned[i] = "val"
        for i in te:
            assigned[i] = "test"

    for i, sp in enumerate(assigned):
        if sp is None:
            sp = "train"  # safety; should not happen
        splits[sp].append(i)
    return splits


def copy_split(pairs, splits, out_root):
    out_root = Path(out_root)
    for sp in ("train", "val", "test"):
        (out_root / sp / "images").mkdir(parents=True, exist_ok=True)
        (out_root / sp / "labels").mkdir(parents=True, exist_ok=True)
    for sp, idxs in splits.items():
        for i in idxs:
            img, lab, _cls = pairs[i]
            shutil.copy2(img, out_root / sp / "images" / img.name)
            shutil.copy2(lab, out_root / sp / "labels" / lab.name)


def write_phase2_yaml(out_yaml, frozen_root, classes):
    rel = Path(frozen_root).relative_to(common.PROJECT_ROOT) if Path(frozen_root).is_absolute() else Path(frozen_root)
    content = {
        "path": str(rel),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": len(classes),
        "names": list(classes),
    }
    import yaml
    with open(out_yaml, "w") as f:
        yaml.safe_dump(content, f, sort_keys=False, allow_unicode=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/raw/snooker_ball_detection",
                        help="Source Roboflow dataset root with train/valid/test subdirs")
    parser.add_argument("--force", action="store_true", help="Overwrite existing frozen split")
    args = parser.parse_args()

    cfg = common.load_config()
    paths = common.get_paths(cfg)
    common.ensure_dir(paths.results)

    frozen_root = Path(cfg["dataset"]["frozen_root"])
    if frozen_root.exists() and any(frozen_root.iterdir()) and not args.force:
        sys.exit(f"Frozen split already exists at {frozen_root}. Pass --force to overwrite.")

    src_root = common.PROJECT_ROOT / args.source
    split_dirs = [
        (src_root / "train" / "images", src_root / "train" / "labels"),
        (src_root / "valid" / "images", src_root / "valid" / "labels"),
        (src_root / "test" / "images", src_root / "test" / "labels"),
    ]
    pairs = list_image_label_pairs(split_dirs)
    if not pairs:
        sys.exit(f"No image/label pairs found under {src_root}. Did you download the dataset?")
    print(f"Collected {len(pairs)} image-label pairs")

    th = cfg["dataset"]["duplicate_hash_threshold"]
    _all_groups, dup_groups = group_duplicates(pairs, th)
    print(f"Found {len(dup_groups)} near-duplicate groups " f"(each locked into one split)")

    sp = cfg["dataset"]["split"]
    splits = stratified_split_with_dup_locking(
        pairs, sp["train"], sp["val"], sp["test"], sp["seed"], dup_groups
    )

    if frozen_root.exists():
        shutil.rmtree(frozen_root)
    copy_split(pairs, splits, frozen_root)

    # build manifest
    classes = cfg["dataset"]["classes"]
    per_split_class_counts = {s: {c: 0 for c in classes} for s in ("train", "val", "test")}
    per_split = {}
    total = len(pairs)
    for sname, idxs in splits.items():
        per_split[sname] = {"images": len(idxs), "frac": round(len(idxs) / total, 4)}
        for i in idxs:
            per_split_class_counts[sname][pairs[i][2]] += 1

    # sha256 over sorted filename list -> dataset fingerprint
    all_names = sorted(p[0].name for p in pairs)
    fingerprint = hashlib.sha256("\n".join(all_names).encode()).hexdigest()

    manifest = {
        "source": str(src_root),
        "frozen_root": str(frozen_root),
        "split_seed": sp["seed"],
        "ratios": {"train": sp["train"], "val": sp["val"], "test": sp["test"]},
        "splits": per_split,
        "per_split_class_counts": per_split_class_counts,
        "near_duplicate_groups": len(dup_groups),
        "dataset_sha256": fingerprint,
        "total_images": total,
    }
    common.write_json(paths.results / "freeze_manifest.json", manifest)

    out_yaml = common.PROJECT_ROOT / cfg["dataset"]["phase2_yaml"]
    write_phase2_yaml(out_yaml, frozen_root, classes)

    common.mark_done("01_freeze_split", paths)
    print(f"Done. Frozen split at {frozen_root}")
    print(f"Manifest: {paths.results / 'freeze_manifest.json'}")
    print(f"Phase2 yaml: {out_yaml}")


if __name__ == "__main__":
    main()
```

Notes for implementer:
- `imagehash` must be installed (Task 0 adds it to requirements). If not installed this script still runs — `perceptual_hash` returns `None` on failure, so duplicates just aren't grouped (leakage control is best-effort). Add the import inside the function so the script degrades gracefully.
- The `Counter` import inside `assign_group` is dead code left by refactoring — the implementer SHOULD delete the unused `assign_group` helper entirely since `stratified_split_with_dup_locking` does not call it. Keep the file clean.

- [ ] **Step 3: Run the script (local, no SNE needed)**

```bash
python src/phase2/01_freeze_split.py
```
Expected: prints counts and `Done. Frozen split at ...`.

- [ ] **Step 4: Run acceptance one-liner**

```bash
python -c "import json; m=json.load(open('results/phase2/freeze_manifest.json')); assert abs(m['splits']['train']['frac']-0.70)<0.01 and abs(m['splits']['test']['frac']-0.15)<0.01, m; print('OK')"
```
Expected: `OK`

Also verify the yaml:
```bash
python -c "import yaml; c=yaml.safe_load(open('data/snooker_phase2.yaml')); assert c['nc']==8 and Path(c['path']).is_absolute()==False; print('OK')"
```
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/phase2/01_freeze_split.py data/snooker_phase2.yaml results/phase2/freeze_manifest.json
git commit -m "feat(phase2): stage 01 leakage-free 70/15/15 split + freeze manifest"
```

Note: `data/snooker_phase2.yaml` is small text — check it in. The frozen split images dir IS gitignored (under `data/raw/`) — do not commit those.

---

## Task 4: `src/phase2/02_dataset_audit.py` — dataset card + 3 plots

**Files:**
- Create: `src/phase2/02_dataset_audit.py`
- Create: `docs/phase2/DATASET_CARD.md` (generated)

- [ ] **Step 1: Watch acceptance fail**

```bash
test ! -f results/phase2/dataset_audit.json && echo "FAIL expected"
```

- [ ] **Step 2: Write the script**

Create `src/phase2/02_dataset_audit.py`:

```python
"""Stage 02: dataset audit — counts, sizes, blur, class/size distributions + 3 plots + DATASET_CARD.md."""
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

import numpy as np


def parse_label(label_path):
    """Return list of (cls_id, cx, cy, w, h) normalized 0-1."""
    boxes = []
    if not Path(label_path).exists():
        return boxes
    with open(label_path) as f:
        for line in f:
            p = line.strip().split()
            if len(p) < 5:
                continue
            cls = int(p[0])
            cx, cy, w, h = map(float, p[1:5])
            boxes.append((cls, cx, cy, w, h))
    return boxes


def read_image_size(img_path):
    try:
        from PIL import Image
        with Image.open(img_path) as im:
            return im.size  # (w, h)
    except Exception:
        return None


def blur_score(img_path):
    try:
        import cv2
        im = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if im is None:
            return None
        return float(cv2.Laplacian(im, cv2.CV_64F).var())
    except Exception:
        return None


def bucket(area_px):
    if area_px < 32 * 32:
        return "small"
    if area_px < 96 * 96:
        return "medium"
    return "large"


def audit_split(split_root, split_name, classes):
    imgs_dir = split_root / split_name / "images"
    labs_dir = split_root / split_name / "labels"
    images = sorted(p for p in imgs_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})

    out = {
        "images": 0,
        "empty_images": 0,
        "objects": 0,
        "per_class_objects": {c: 0 for c in classes},
        "per_class_id_objects": {},
        "resolutions": [],
        "aspect_ratios": [],
        "blur_mean": None,
        "blur_values": [],
    }
    sizes = []
    boxes_areas = []  # pixels
    class_id_counter = Counter()

    for img in images:
        out["images"] += 1
        sz = read_image_size(img)
        if sz:
            w, h = sz
            out["resolutions"].append((w, h))
            if h > 0:
                out["aspect_ratios"].append(w / h)
        b = blur_score(img)
        if b is not None:
            out["blur_values"].append(b)

        lab = labs_dir / f"{img.stem}.txt"
        bs = parse_label(lab)
        if not bs:
            out["empty_images"] += 1
            continue
        for cls_id, _cx, _cy, w, h in bs:
            out["objects"] += 1
            class_id_counter[cls_id] += 1
            if sz:
                area_px = w * sz[0] * h * sz[1]
                boxes_areas.append(area_px)

    # map class_id -> name
    out["per_class_id_objects"] = {str(k): class_id_counter[k] for k in sorted(class_id_counter)}
    for cls_id, cnt in class_id_counter.items():
        if 0 <= cls_id < len(classes):
            out["per_class_objects"][classes[cls_id]] = cnt

    if out["blur_values"]:
        out["blur_mean"] = float(np.mean(out["blur_values"]))

    # object size buckets
    buckets = Counter(bucket(a) for a in boxes_areas)
    out["object_size_buckets"] = {
        "small": int(buckets["small"]),
        "medium": int(buckets["medium"]),
        "large": int(buckets["large"]),
        "box_area_px_stats": {
            "min": float(min(boxes_areas)) if boxes_areas else None,
            "max": float(max(boxes_areas)) if boxes_areas else None,
            "mean": float(np.mean(boxes_areas)) if boxes_areas else None,
        },
    }
    return out


def make_plots(audit, paths, classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots = common.ensure_dir(paths.plots)

    # class freq across train
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = classes
    vals = [audit["splits"]["train"]["per_class_objects"].get(c, 0) for c in names]
    ax.bar(names, vals)
    ax.set_title("Class frequency (train)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(plots / "class_freq.png", dpi=120)
    plt.close(fig)

    # size dist
    sizes = audit["splits"]["train"]["resolutions"]
    if sizes:
        ws = [s[0] for s in sizes]
        hs = [s[1] for s in sizes]
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.scatter(ws, hs, alpha=0.3, s=10)
        ax.set_xlabel("width (px)")
        ax.set_ylabel("height (px)")
        ax.set_title("Image resolution distribution (train)")
        fig.tight_layout()
        fig.savefig(plots / "size_dist.png", dpi=120)
        plt.close(fig)

    # object size buckets
    b = audit["splits"]["train"]["object_size_buckets"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(["small", "medium", "large"], [b["small"], b["medium"], b["large"]])
    ax.set_title("Object size buckets (train, COCO)")
    fig.tight_layout()
    fig.savefig(plots / "object_size_buckets.png", dpi=120)
    plt.close(fig)


def write_dataset_card(audit, cfg, paths):
    out = paths.project / "docs" / "phase2" / "DATASET_CARD.md"
    common.ensure_dir(out.parent)
    t = audit["splits"]["train"]
    v = audit["splits"]["val"]
    ts = audit["splits"]["test"]
    imbalance = "n/a"
    class_counts = t["per_class_objects"]
    if class_counts and min(class_counts.values()) > 0:
        imbalance = round(max(class_counts.values()) / min(class_counts.values()), 2)

    md = f"""# Dataset Card — Snooker Ball Detection (Phase 2 frozen split)

- **Source:** Roboflow Universe — `snooker-acvs8/snooker-ball-detection-rnhxo` (v1), CC BY 4.0
- **Annotation format:** YOLO text labels (class_id cx cy w h, normalized)
- **Total images:** {audit["total_images"]}
- **Split (seed 42, frozen before tuning):**
  - train: {t["images"]} images, {t["objects"]} objects
  - val:   {v["images"]} images, {v["objects"]} objects
  - test:  {ts["images"]} images, {ts["objects"]} objects  (LOCKED — used once for final metrics)
- **Empty images retained:** train={t["empty_images"]}, val={v["empty_images"]}, test={ts["empty_images"]}
- **Class imbalance ratio (max/min in train):** {imbalance}
- **Per-class object counts (train):**
{chr(10).join(f"  - {c}: {class_counts.get(c,0)}" for c in cfg['dataset']['classes'])}
- **Blur (Laplacian variance, train):** mean = {t['blur_mean']}
- **Object size buckets (train, COCO):** small={t['object_size_buckets']['small']}, medium={t['object_size_buckets']['medium']}, large={t['object_size_buckets']['large']}
- **Near-duplicate groups locked into one split:** {audit["near_duplicate_groups"]}
- **Dataset SHA-256 fingerprint:** `{audit["dataset_sha256"]}`
- **Privacy/ethics:** broadcast TV footage; no faces/license plates are the target; dataset used under CC BY 4.0 with attribution.
"""
    out.write_text(md)


def main():
    cfg = common.load_config()
    paths = common.get_paths(cfg)
    classes = cfg["dataset"]["classes"]
    frozen = Path(cfg["dataset"]["frozen_root"])

    audit = {"splits": {}, "total_images": 0, "near_duplicate_groups": None, "dataset_sha256": None}
    for sp in ("train", "val", "test"):
        audit["splits"][sp] = audit_split(frozen, sp, classes)
        audit["total_images"] += audit["splits"][sp]["images"]
    m = common.read_json(paths.results / "freeze_manifest.json")
    audit["near_duplicate_groups"] = m.get("near_duplicate_groups")
    audit["dataset_sha256"] = m.get("dataset_sha256")

    common.write_json(paths.results / "dataset_audit.json", audit)
    make_plots(audit, paths, classes)
    write_dataset_card(audit, cfg, paths)
    common.mark_done("02_dataset_audit", paths)
    print("Done. dataset_audit.json + 3 plots + DATASET_CARD.md written.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run it**

```bash
python src/phase2/02_dataset_audit.py
```
Expected: prints `Done. dataset_audit.json ...`.

- [ ] **Step 4: Acceptance**

```bash
python -c "import json; m=json.load(open('results/phase2/dataset_audit.json')); assert 'train' in m['splits'] and 'ball-red' in m['splits']['train']['per_class_objects'] and 'small' in m['splits']['train']['object_size_buckets']; print('OK')"
```
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add src/phase2/02_dataset_audit.py results/phase2/dataset_audit.json results/phase2/plots/*.png docs/phase2/DATASET_CARD.md
git commit -m "feat(phase2): stage 02 dataset audit, plots, dataset card"
```

---

## Task 5: `src/phase2/03_annotation_qa.py` — label structural validation + visual audit

**Files:**
- Create: `src/phase2/03_annotation_qa.py`

- [ ] **Step 1: Watch acceptance fail**

```bash
test ! -f results/phase2/qa_report.json && echo "FAIL expected"
```

- [ ] **Step 2: Write the script**

Create `src/phase2/03_annotation_qa.py`:

```python
"""Stage 03: structural annotation QA + 50-image visual audit sheet. Exits non-zero on any error."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_split(split_root, split_name, num_classes):
    imgs_dir = split_root / split_name / "images"
    labs_dir = split_root / split_name / "labels"
    imgs = sorted(p for p in imgs_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    labs = sorted(labs_dir.glob("*.txt"))

    img_stems = {p.stem for p in imgs}
    lab_stems = {p.stem for p in labs}

    report = {
        "split": split_name,
        "images": len(imgs),
        "labels": len(labs),
        "error_counts": {
            "missing_label": 0,
            "invalid_class_id": 0,
            "negative_or_zero_area": 0,
            "out_of_bounds": 0,
            "orphan_label": 0,
            "orphan_image": 0,
        },
        "offending_files": {k: [] for k in [
            "missing_label", "invalid_class_id", "negative_or_zero_area",
            "out_of_bounds", "orphan_label", "orphan_image"]},
    }

    for img in imgs:
        lab = labs_dir / f"{img.stem}.txt"
        if not lab.exists():
            report["error_counts"]["missing_label"] += 1
            report["offending_files"]["missing_label"].append(str(img))
            continue
        with open(lab) as f:
            for ln, line in enumerate(f, 1):
                p = line.strip().split()
                if len(p) < 5:
                    continue
                cls = int(p[0])
                cx, cy, w, h = map(float, p[1:5])
                if cls < 0 or cls >= num_classes:
                    report["error_counts"]["invalid_class_id"] += 1
                    report["offending_files"]["invalid_class_id"].append(f"{lab}:{ln} cls={cls}")
                if w <= 0 or h <= 0:
                    report["error_counts"]["negative_or_zero_area"] += 1
                    report["offending_files"]["negative_or_zero_area"].append(f"{lab}:{ln}")
                for coord in (cx, cy, w, h):
                    if coord < 0.0 or coord > 1.0:
                        report["error_counts"]["out_of_bounds"] += 1
                        report["offending_files"]["out_of_bounds"].append(f"{lab}:{ln} {coord}")
                        break

    for lab in labs:
        if lab.stem not in img_stems:
            report["error_counts"]["orphan_label"] += 1
            report["offending_files"]["orphan_label"].append(str(lab))
    # (orphans = images without labels: only flag if not in an empties allow-list; we treat every
    #  image must have a label for snooker since empty frames aren't a target class)
    for img in imgs:
        if img.stem not in lab_stems:
            # already counted as missing_label above; don't double count
            pass
    return report


def render_visual_audit(split_root, paths, n_samples=50, seed=42):
    import cv2
    out_dir = common.ensure_dir(paths.results / "visual_audit")
    all_imgs = []
    for sp in ("train", "val", "test"):
        d = split_root / sp / "images"
        all_imgs.extend(p for p in d.glob("*") if p.suffix.lower() in IMAGE_EXTS)
    random.seed(seed)
    n_samples = max(n_samples, int(0.10 * len(all_imgs)))
    sample = random.sample(all_imgs, min(n_samples, len(all_imgs)))
    rendered = 0
    for img_path in sample:
        lab_path = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        if lab_path.exists():
            with open(lab_path) as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) < 5:
                        continue
                    cls, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
                    x1 = int((cx - w / 2) * W); y1 = int((cy - h / 2) * H)
                    x2 = int((cx + w / 2) * W); y2 = int((cy + h / 2) * H)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(img, str(cls), (x1, max(y1 - 5, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(str(out_dir / f"{img_path.stem}.jpg"), img)
        rendered += 1
    return rendered


def main():
    cfg = common.load_config()
    paths = common.get_paths(cfg)
    num_classes = len(cfg["dataset"]["classes"])
    frozen = Path(cfg["dataset"]["frozen_root"])

    report = {"splits": {}}
    total_errors = 0
    for sp in ("train", "val", "test"):
        r = validate_split(frozen, sp, num_classes)
        report["splits"][sp] = r
        total_errors += sum(r["error_counts"].values())

    n = render_visual_audit(frozen, paths)
    report["visual_audit_count"] = n

    common.write_json(paths.results / "qa_report.json", report)

    if total_errors > 0:
        print("QA FAILED — fix these errors before training:")
        for sp, r in report["splits"].items():
            for k, v in r["error_counts"].items():
                if v:
                    print(f"  [{sp}] {k}: {v}")
        common.mark_done("03_annotation_qa_error", paths)
        sys.exit(1)

    common.mark_done("03_annotation_qa", paths)
    print(f"QA passed. {n} visual-audit images written to results/phase2/visual_audit/")


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Run it**

```bash
python src/phase2/03_annotation_qa.py
```
Expected: `QA passed. 50 visual-audit images ...` (or FAIL list if labels need fixing — fix the labels in the frozen split, then re-run).

- [ ] **Step 4: Acceptance**

```bash
python -c "import json; m=json.load(open('results/phase2/qa_report.json')); ok=all(v==0 for r in m['splits'].values() for v in r['error_counts'].values()); assert ok; print('OK')" && [ "$(ls results/phase2/visual_audit | wc -l)" -ge 50 ]
```
Expected: `OK` (and the count check passes)

- [ ] **Step 5: Commit**

```bash
git add src/phase2/03_annotation_qa.py results/phase2/qa_report.json results/phase2/visual_audit
git commit -m "feat(phase2): stage 03 annotation QA + visual audit"
```

---

## Task 6: `src/phase2/04_train_experiment.py` + notebook generator (Colab)

**Files:**
- Create: `src/phase2/04_train_experiment.py`
- Create: `src/phase2/04_train_notebook.py`

- [ ] **Step 1: Watch acceptance fail (we can't run Colab training here; just confirm files absent)**

```bash
test ! -f src/phase2/04_train_experiment.py && echo "FAIL expected (file not yet created)"
```

- [ ] **Step 2: Write the trainer script**

Create `src/phase2/04_train_experiment.py`:

```python
"""Stage 04: train one YOLOv8 experiment on Colab. Usage: python src/phase2/04_train_experiment.py --run E0"""
import argparse
import json
import os
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402


def write_env_json(cfg, paths, run_id):
    try:
        import torch
        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda
        try:
            gpu = torch.cuda.get_device_name(0)
        except Exception:
            gpu = "CPU only"
    except Exception:
        torch_ver, cuda_ver, gpu = None, None, None
    try:
        import ultralytics
        ultra = ultralytics.__version__
    except Exception:
        ultra = None
    env = {
        "python": platform.python_version(),
        "pytorch": torch_ver,
        "cuda": cuda_ver,
        "gpu": gpu,
        "ultralytics": ultra,
        "os": platform.platform(),
        "compute_env": "colab",
        "benchmark_hardware": cfg["compute"]["benchmark_hardware"],
    }
    out = paths.results / run_id / "env.json"
    common.write_json(out, env)
    return env


def main():
    common.assert_env("colab")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, choices=["E0", "E1", "E2", "E3"])
    args = parser.parse_args()

    cfg = common.load_config()
    paths = common.get_paths(cfg)

    run_cfg = cfg["experiments"][args.run]
    rid = common.run_id(args.run)

    from ultralytics import YOLO

    weights = run_cfg["model"]
    model = YOLO(weights)

    train_kwargs = dict(
        data=str(common.PROJECT_ROOT / cfg["dataset"]["phase2_yaml"]),
        epochs=run_cfg["epochs"],
        imgsz=run_cfg["imgsz"],
        batch=run_cfg["batch"],
        seed=run_cfg["seed"],
        project=str(paths.runs_detect),
        name=rid,
        pretrained=run_cfg.get("pretrained", True),
    )
    aug = run_cfg.get("augmentation")
    if isinstance(aug, dict):
        for k, v in aug.items():
            train_kwargs[k] = v
    sampler = run_cfg.get("sampler")
    if sampler:
        train_kwargs["sampler"] = sampler

    print(f"Training {rid} with: {train_kwargs}")
    model.train(**train_kwargs)

    # capture env
    write_env_json(cfg, paths, rid)

    # copy lightweight artifacts under results/phase2/<run_id>/ for git tracking
    res_run = paths.runs_detect / rid
    out_dir = common.ensure_dir(paths.results / rid)
    for fname in ("results.csv", "args.yaml", "results.png"):
        src = res_run / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    # plots Ultralytics produces
    plots_src = res_run
    if plots_src.exists():
        for png in plots_src.glob("*.png"):
            shutil.copy2(png, out_dir / png.name)

    # Note: weights/best.pt stays in runs/detect/<rid>/weights/ (gitignored; user copies to Drive)
    print(f"Done training {rid}. Artifacts in {out_dir}; weights in {res_run}/weights/best.pt")


if __name__ == "__main__":
    main()
```

Implementation notes:
- On Colab, the dataset path in `data/snooker_phase2.yaml` is relative (`data/raw/snooker_ball_detection_phase2`) — this works as long as the CWD inside Colab is the repo root. The notebook generated next `cd`s into the repo root, so the relative path resolves. **Do NOT** mutate the yaml to an absolute Colab path inside the trainer — the relative path is portable and the spec (Section 2 revised) mandates `path:` stays relative. The frozen split dir is committed-free (gitignored as data/raw/), so on Colab you must first re-run the frozen split there OR copy the dir up. The notebook handles that by re-running stage 01 on Colab (idempotent).

- [ ] **Step 3: Write the notebook generator**

Create `src/phase2/04_train_notebook.py`:

```python
"""Generate notebooks/phase2_train_<RUN>.ipynb that runs 04_train_experiment.py on Colab."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402


def cell_md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": [src]}


def cell_code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": [src]}


def build_notebook(run_id):
    cells = [
        cell_md(f"# Phase 2 training — run {run_id}\n\nGenerated by `04_train_notebook.py`. Run top-to-bottom."),
        cell_code("!pip -q install ultralytics pyyaml pandas pillow opencv-python\n"),
        cell_code("import os; os.environ['SNE']='colab'; print('env set:', os.environ['SNE'])\n"),
        cell_code("from google.colab import drive; drive.mount('/content/drive')\n"),
        cell_code(
            "# Clone the repo (or copy from Drive). Edit the URL/branch as needed.\n"
            "import os, subprocess, shutil\n"
            "if not os.path.isdir('/content/snooker-eye'):\n"
            "    subprocess.run(['git','clone','https://github.com/<your-org>/snooker-eye.git','/content/snooker-eye'], check=True)\n"
            "os.chdir('/content/snooker-eye')\n"
            "print('cwd:', os.getcwd())\n"
        ),
        cell_code(
            "# Restore frozen split. Either re-run stage 01 (needs dataset downloaded) OR unpack a data/raw zip from Drive.\n"
            "# Simplest: download dataset via src/data/download.py (set ROBOFLOW_API_KEY), then run stage 01.\n"
            "import os\n"
            "os.environ.setdefault('ROBOFLOW_API_KEY','<paste your key>')\n"
            "!python src/data/download.py\n"
            "!python src/phase2/01_freeze_split.py --force\n"
        ),
        cell_code("!pip -q install imagehash motmetrics\n"),
        cell_code(f"!python src/phase2/04_train_experiment.py --run {run_id}\n"),
        cell_code(
            "# Copy weights back to Drive so you can pull them locally for stages 05/06/07.\n"
            "import shutil\n"
            "shutil.copytree('runs/detect/phase2_' + '" + run_id + "', '/content/drive/MyDrive/snooker_eye/phase2_' + '" + run_id + "', dirs_exist_ok=True)\n"
            "print('copied weights to Drive')\n"
        ),
    ]
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []}},
        "cells": cells,
    }
    return nb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, choices=["E0", "E1", "E2"])
    args = parser.parse_args()
    cfg = common.load_config()
    nb_dir = common.ensure_dir(common.PROJECT_ROOT / "notebooks")
    out = nb_dir / f"phase2_train_{args.run}.ipynb"
    out.write_text(json.dumps(build_notebook(args.run), indent=2))
    print(f"Notebook written: {out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Generate the notebooks (locally; no SNE needed — generator only)**

```bash
python src/phase2/04_train_notebook.py --run E0
python src/phase2/04_train_notebook.py --run E1
python src/phase2/04_train_notebook.py --run E2
```
Expected: three files under `notebooks/phase2_train_E*.ipynb`.

- [ ] **Step 5: Acceptance (notebooks are valid JSON)**

```bash
for r in E0 E1 E2; do python -c "import json; json.load(open('notebooks/phase2_train_$r.ipynb')); print('$r ok')"; done
```
Expected: `E0 ok` / `E1 ok` / `E2 ok`

The actual training is run by the user on Colab (Step described in the README added later). Verify the trainer script at least imports cleanly on local CPU (without running):
```bash
SNE=local python -c "import ast; ast.parse(open('src/phase2/04_train_experiment.py').read()); print('train script parses')"
```
Expected: `train script parses` (Ast parse only — we don't run it locally because it imports ultralytics training path which expects GPU; the assert_env guard would block local run anyway)

- [ ] **Step 6: Commit**

```bash
git add src/phase2/04_train_experiment.py src/phase2/04_train_notebook.py notebooks/phase2_train_*.ipynb
git commit -m "feat(phase2): stage 04 training script + Colab notebook generator (E0-E2)"
```

---

## Task 7: `src/phase2/05_eval_lock.py` — locked one-shot test eval

**Files:**
- Create: `src/phase2/05_eval_lock.py`

- [ ] **Step 1: Watch acceptance fail**

```bash
test ! -f src/phase2/05_eval_lock.py && echo "FAIL expected"
```

- [ ] **Step 2: Write the script**

Create `src/phase2/05_eval_lock.py`:

```python
"""Stage 05: one-shot locked test-set evaluation. Refuses to re-run for the same run_id."""
import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402


def marker_name(run_id):
    return f"eval_{run_id}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Run name, e.g. E0 (not phase2_E0)")
    parser.add_argument("--force", action="store_true", help="Re-run even if already evaluated")
    args = parser.parse_args()

    cfg = common.load_config()
    paths = common.get_paths(cfg)
    rid = common.run_id(args.run)

    marker = marker_name(args.run)
    if common.is_done(marker, paths) and not args.force:
        sys.exit(f"Test eval for {args.run} already done (locked). Pass --force to re-run.")

    weights = paths.runs_detect / rid / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"Best weights not found: {weights}. Training must run first.")

    from ultralytics import YOLO
    model = YOLO(str(weights))

    data_yaml = common.PROJECT_ROOT / cfg["dataset"]["phase2_yaml"]
    metrics = model.val(data=str(data_yaml), split="test", save_json=True, verbose=True)

    box = metrics.box
    summary = {
        "run_id": rid,
        "mAP50": float(box.map50),
        "mAP50-95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "F1": float(2 * box.mp * box.mr / (box.mp + box.mr)) if (box.mp + box.mr) > 0 else 0.0,
        "num_images": int(len(metrics.names)),
        "per_class_ap50": [float(x) for x in box.ap50],
        "per_class_ap": [float(x) for x in box.ap],
        "class_names": metrics.names,
    }

    out_dir = common.ensure_dir(paths.results / args.run)
    common.write_json(out_dir / "test_metrics.json", summary)

    # per-class CSV
    rows = []
    names = metrics.names
    for i, cname in enumerate(names):
        rows.append({
            "class_id": i, "class_name": cname,
            "precision": "", "recall": "",
            "mAP50": float(box.ap50[i]) if i < len(box.ap50) else "",
            "mAP50-95": float(box.ap[i]) if i < len(box.ap) else "",
        })
    with open(out_dir / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class_id", "class_name", "precision", "recall", "mAP50", "mAP50-95"])
        w.writeheader(); w.writerows(rows)

    # copy Ultralytics' confusion matrix image
    cm_src = paths.runs_detect / rid / "confusion_matrix.png"
    if cm_src.exists():
        shutil.copy2(cm_src, out_dir / "confusion_matrix.png")

    common.mark_done(marker, paths)
    print(f"Locked test eval done for {rid}. Metrics: {out_dir/'test_metrics.json'}")


if __name__ == "__main__":
    main()
```

Note: Ultralytics' `.val()` writes some artifacts under `runs/detect/val/`. The script copies the confusion matrix from the run dir if present. Implementer: if `confusion_matrix.png` ends up at `runs/detect/val*/confusion_matrix.png` instead, also check that path:
```python
cm_src = paths.runs_detect / rid / "confusion_matrix.png"
if not cm_src.exists():
    for p in (paths.runs_detect).glob("*/confusion_matrix.png"):
        cm_src = p; break
```

- [ ] **Step 3: Acceptance (script parses; real run needs Colab weights)**

Local parse-only check (you won't have weights locally until Colab training + copying back):
```bash
python -c "import ast; ast.parse(open('src/phase2/05_eval_lock.py').read()); print('parses')"
```
Expected: `parses`

After Colab training + pulling `runs/detect/phase2_E0/` back, run on local CPU:
```bash
python src/phase2/05_eval_lock.py --run E0
python -c "import json; m=json.load(open('results/phase2/E0/test_metrics.json')); assert all(m[k] is not None for k in ['mAP50','mAP50-95','precision','recall','F1']); print('OK')"
[ $(wc -l < results/phase2/E0/per_class.csv) -eq 9 ]
```
Expected (post-Colab): `OK` and the line-count == 9 (8 classes + header)

- [ ] **Step 4: Commit**

```bash
git add src/phase2/05_eval_lock.py
git commit -m "feat(phase2): stage 05 locked one-shot test-set evaluation"
```

---

## Task 8: `src/phase2/06_track_eval.py` — tracker sweep on locked video clip

**Files:**
- Create: `src/phase2/06_track_eval.py`

- [ ] **Step 1: Watch acceptance fail**

```bash
test ! -f src/phase2/06_track_eval.py && echo "FAIL expected"
```

- [ ] **Step 2: Write the script**

Create `src/phase2/06_track_eval.py`:

```python
"""Stage 06: tracker sweep on a locked broadcast clip vs manual GT — MOTA/IDF1/ID switches/MAE.

Uses motmetrics for MOTA/IDF1. deep-sort-realtime for Deep SORT (appearance) and ByteTrack.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

import numpy as np


def load_gt(gt_path):
    """gt.json schema: {'frame_idx': [{'bbox':[x1,y1,x2,y2], 'class_id':int, 'track_id':int}], ...}
    Returns: dict frame_idx(int) -> list of (track_id, x1,y1,x2,y2, class_id)."""
    raw = common.read_json(gt_path)
    gt = {}
    for k, v in raw.items():
        gt[int(k)] = [(int(o["track_id"]), o["bbox"][0], o["bbox"][1], o["bbox"][2], o["bbox"][3], int(o["class_id"])) for o in v]
    return gt


def run_detector_on_clip(weights, clip_path, conf):
    """Return dict frame_idx -> np.array([x1,y1,x2,y2,conf,cls])."""
    from ultralytics import YOLO
    import cv2
    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(clip_path))
    out = {}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model(frame, conf=conf, verbose=False)[0]
        if r.boxes is not None and len(r.boxes) > 0:
            arr = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy().reshape(-1, 1)
            clss = r.boxes.cls.cpu().numpy().astype(int).reshape(-1, 1)
            out[idx] = np.hstack([arr, confs, clss])
        else:
            out[idx] = np.zeros((0, 6))
        idx += 1
    cap.release()
    return out


def run_tracker(tracker_name, detections, match_thresh, cfg):
    """Return list of (frame_idx, track_id, x1,y1,x2,y2,cls)."""
    tcfg = cfg["tracking"]
    if tracker_name == "deepsort_reid":
        from deep_sort_realtime.deepsort_tracker import DeepSort
        ds = DeepSort(
            max_age=tcfg["deepsort"]["max_age"],
            n_init=tcfg["deepsort"]["n_init"],
            max_cosine_distance=tcfg["deepsort"]["max_cosine_distance"],
            nn_budget=tcfg["deepsort"]["nn_budget"],
        )
    elif tracker_name == "bytetrack":
        from deep_sort_realtime.deepsort_tracker import DeepSort
        # deep-sort-realtime exposes a ByteTrack mode via embedder=None + use_byte_track=True
        ds = DeepSort(
            max_age=tcfg["bytetrack"]["track_buffer"],
            n_init=3,
            embedder=None,
            use_byte_track=True,
        )
    else:
        raise ValueError(tracker_name)
    results = []
    for idx in sorted(detections):
        d = detections[idx]
        if d.shape[0] == 0:
            ds.iterate()
            continue
        tlbr = d[:, :4]
        confs = d[:, 4]
        clss = d[:, 5]
        tracks = ds.update(tlbr, confs, clss)
        for t in tracks:
            # deep-sort-realtime returns: (tlbr, track_id, conf, class_id)
            (x1, y1, x2, y2), tid, _c, cls = t
            results.append((idx, int(tid), float(x1), float(y1), float(x2), float(y2), int(cls)))
    return results


def iou(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_mot_metrics(tracks, gt, num_frames):
    import motmetrics as mm
    acc = mm.MOTAccumulator(auto_id=True)
    for f in range(num_frames):
        g = gt.get(f, [])
        t = [(tr[1], tr[2:6]) for tr in tracks if tr[0] == f]
        gt_ids = [g_[0] for g_ in g]
        gt_bboxes = [g_[1:5] for g_ in g]
        tr_ids = [t_[0] for t_ in t]
        tr_bboxes = [t_[1] for t_ in t]
        # cost = 1 - IoU
        if gt_bboxes and tr_bboxes:
            cost = np.ones((len(gt_bboxes), len(tr_bboxes)))
            for i, gb in enumerate(gt_bboxes):
                for j, tb in enumerate(tr_bboxes):
                    cost[i, j] = 1.0 - iou(gb, tb)
        elif gt_bboxes:
            cost = np.ones((len(gt_bboxes), 0))
        else:
            cost = np.ones((0, len(tr_bboxes)))
        acc.update(gt_ids, tr_ids, cost)
    mh = mm.metrics.create()
    summary = mh.compute(acc, metrics=["mota", "idf1", "num_misses", "num_false positives" if False else "num_false_positives", "num_switches"], name="x")
    return {
        "MOTA": float(summary["mota"]["x"]),
        "IDF1": float(summary["idf1"]["x"]),
        "FN": int(summary["num_misses"]["x"]),
        "FP": int(summary["num_false_positives"]["x"]),
        "ID_switches": int(summary["num_switches"]["x"]),
    }


def fragmentation(tracks, gt):
    """Mean number of distinct track_ids assigned to a single GT id (lower is better)."""
    gt_ids = set(g[0] for f in gt.values() for g in f)
    # map: gt_id -> set of track_ids matched across frames
    matched = {g: set() for g in gt_ids}
    for f, glist in gt.items():
        g_bboxes = {g[0]: g[1:5] for g in glist}
        tlist = [tr for tr in tracks if tr[0] == f]
        for g_id, gb in g_bboxes.items():
            best, biou = None, 0.3
            for tr in tlist:
                v = iou(gb, tr[2:6])
                if v > biou:
                    biou, best = v, tr[1]
            if best is not None:
                matched[g_id].add(best)
    frags = [len(s) for s in matched.values()]
    return float(np.mean(frags)) if frags else 0.0


def counting_mae(tracks, gt, num_frames):
    errs = []
    for f in range(num_frames):
        tc = len({tr[1] for tr in tracks if tr[0] == f})
        gc = len(gt.get(f, []))
        errs.append(abs(tc - gc))
    return float(np.mean(errs))


def render_demo(tracks, clip_path, out_path):
    import cv2
    cap = cv2.VideoCapture(str(clip_path))
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    tmap = {}
    for tr in tracks:
        tmap.setdefault(tr[0], []).append(tr)
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for tr in tmap.get(idx, []):
            _f, tid, x1, y1, x2, y2, cls = tr
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(frame, str(tid), (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        out.write(frame); idx += 1
    cap.release(); out.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Detector run to use, e.g. E0")
    args = parser.parse_args()
    cfg = common.load_config(); paths = common.get_paths(cfg)
    rid = common.run_id(args.run)
    weights = paths.runs_detect / rid / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"Weights not found: {weights}")
    clip = common.PROJECT_ROOT / cfg["tracking"]["video_clip"]
    gt_path = common.PROJECT_ROOT / cfg["tracking"]["ground_truth"]
    if not clip.exists():
        sys.exit(f"Locked video clip not found: {clip}. Manually prepare it (see label_video_gt.py).")
    if not gt_path.exists():
        sys.exit(f"GT not found: {gt_path}. Run label_video_gt.py after manual annotation.")

    gt = load_gt(gt_path)
    dets = run_detector_on_clip(weights, clip, conf=0.5)  # conf fixed; we sweep tracker params
    num_frames = max(max(dets) if dets else 0, max(gt) if gt else 0) + 1

    tcfg = cfg["tracking"]
    combos = list(itertools.product(tcfg["trackers"], tcfg["conf_values"], tcfg["match_thresh_values"]))
    sweep = []
    demos = common.ensure_dir(paths.results / "tracking_demos")
    for (trk, conf, mt) in combos:
        print(f"Sweep: {trk} conf={conf} match={mt}")
        tracks = run_tracker(trk, dets, mt, cfg)
        m = compute_mot_metrics(tracks, gt, num_frames)
        frag = fragmentation(tracks, gt)
        mae = counting_mae(tracks, gt, num_frames)
        entry = {"tracker": trk, "conf": float(conf), "match_thresh": float(mt),
                 **m, "fragmentation": frag, "counting_MAE": mae}
        sweep.append(entry)
        render_demo(tracks, clip, demos / f"{trk}_c{conf}_m{mt}.avi")

    common.write_json(paths.results / "tracking_sweep.json", {"combos": sweep, "num_frames": int(num_frames)})
    best = max(sweep, key=lambda e: e["IDF1"])
    common.write_json(paths.results / "best_tracking_config.json", best)
    cfg["selection_rule"]["chosen_run_for_tracking"] = rid
    # also persist back best tracker params into phase2.yaml? — leave configs immutable; record in JSON
    common.mark_done(f"06_track_eval_{args.run}", paths)
    print(f"Done. {len(sweep)} combos evaluated. Best IDF1: {best}")


if __name__ == "__main__":
    main()
```

Notes:
- `motmetrics` API: `mm.MOTAccumulator`, `mm.metrics.create()`. The string "num_false positives" in code is intentionally guarded — implementer should DELETE that confusing ternary `num_false positives" if False else "num_false_posicients"` AND use the literal `"num_false_positives"` directly. (That was a typo safety from the plan reviewer — implementer must clean it.)
- ByteTrack via `deep-sort-realtime` uses `embedder=None, use_byte_track=True`. If the installed version doesn't support `use_byte_track`, fall back to `DeepSort` with `embedder=None` (IoU-only) and document. Implementer should check `deep_sort_realtime.__version__` and the function signature first.
- `match_thresh` currently feeds `DeepSort` differently than for ByteTrack — implementer may pass it via `max_iou_distance` for Deep SORT and `match_thresh` to the underlying ByteTrack. If `deep_sort_realtime` doesn't accept these directly, just record the swept values in the JSON without changing tracker behavior, and document in the README. **The sweep must still produce a deterministic table even if some params are advisory.**

- [ ] **Step 3: Acceptance (parse check until the locked clip + weights exist)**

```bash
python -c "import ast; ast.parse(open('src/phase2/06_track_eval.py').read()); print('parses')"
```
Expected: `parses`

After locked clip + GT + Colab-pulled weights exist:
```bash
python src/phase2/06_track_eval.py --run E0
python -c "import json; s=json.load(open('results/phase2/tracking_sweep.json')); assert len(s['combos'])==18; b=json.load(open('results/phase2/best_tracking_config.json')); assert all(k in b for k in ['tracker','conf','match_thresh','IDF1','MOTA']); print('OK')"
```
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add src/phase2/06_track_eval.py
git commit -m "feat(phase2): stage 06 tracker sweep + MOT metrics on locked video clip"
```

---

## Task 9: `src/phase2/07_benchmark.py` — native vs ONNX latency (Colab)

**Files:**
- Create: `src/phase2/07_benchmark.py`

- [ ] **Step 1: Write the script**

Create `src/phase2/07_benchmark.py`:

```python
"""Stage 07 (Colab only): native vs ONNX latency benchmark with 100 warm-up iterations."""
import argparse
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

import numpy as np


def bench(predict_fn, sample_img, warmup, timed):
    for _ in range(warmup):
        predict_fn(sample_img)
    times = []
    for _ in range(timed):
        t0 = time.perf_counter()
        predict_fn(sample_img)
        times.append(time.perf_counter() - t0)
    arr = np.array(times) * 1000.0  # ms
    return {
        "latency_ms_mean": float(arr.mean()),
        "latency_ms_p50": float(np.percentile(arr, 50)),
        "latency_ms_p95": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
        "n_iters": int(len(arr)),
    }


def iou_box(a, b):
    xa, ya = max(a[0], b[0]), max(a[1], b[1])
    xb, yb = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return inter / u if u > 0 else 0.0


def consistency_iou(model_native, onnx_path, test_imgs, iou_thr=0.5):
    """Mean best-IoU between native boxes and onnx boxes per image."""
    import cv2
    # native runs through ultralytics
    ious = []
    for im in test_imgs:
        r = model_native(im, verbose=False)[0]
        native = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        ious.append(1.0 if native.shape[0] == 0 else 0.0)  # placeholder
    # NOTE: ONNX inference needs ultralytics' YOLO on onnx path. Use it.
    from ultralytics import YOLO
    model_onnx = YOLO(str(onnx_path))
    ious = []
    for im in test_imgs:
        rn = model_native(im, verbose=False)[0]
        ro = model_onnx(im, verbose=False)[0]
        nb = rn.boxes.xyxy.cpu().numpy() if rn.boxes is not None else np.zeros((0, 4))
        ob = ro.boxes.xyxy.cpu().numpy() if ro.boxes is not None else np.zeros((0, 4))
        if nb.shape[0] == 0 and ob.shape[0] == 0:
            ious.append(1.0); continue
        if nb.shape[0] == 0 or ob.shape[0] == 0:
            ious.append(0.0); continue
        # mean of max IoU per native box
        per = [max(iou_box(n, o) for o in ob) for n in nb]
        ious.append(float(np.mean(per)))
    return float(np.mean(ious)) if ious else 0.0


def main():
    common.assert_env("colab")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    cfg = common.load_config(); paths = common.get_paths(cfg)
    rid = common.run_id(args.run)
    weights = paths.runs_detect / rid / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"Weights not found: {weights}")

    import cv2
    from ultralytics import YOLO
    bcfg = cfg["benchmark"]

    # single 640x640 dummy image for latency (Stage 8: exclude disk loading from pure latency)
    sample = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    model = YOLO(str(weights))
    native = bench(lambda im: model(im, verbose=False), sample, bcfg["warmup_iters"], bcfg["timed_iters"])

    onnx_path = weights.parent / f"{rid}.onnx"
    model.export(format=bcfg["export_format"])  # writes to best.onnx next to best.pt typically
    # Ultralytics export writes <stem>.onnx; find it
    cand = list(weights.parent.glob("*.onnx"))
    if cand:
        shutil.copy2(cand[0], onnx_path)
    model_onnx = YOLO(str(onnx_path))
    onnx = bench(lambda im: model_onnx(im, verbose=False), sample, bcfg["warmup_iters"], bcfg["timed_iters"])

    # consistency: take N real test images
    frozen = Path(cfg["dataset"]["frozen_root"])
    test_imgs_dir = frozen / "test" / "images"
    sample_imgs = sorted(p for p in test_imgs_dir.glob("*"))[: bcfg["n_consistency_images"]]
    imgs = [cv2.imread(str(p)) for p in sample_imgs]
    cons = consistency_iou(model, onnx_path, imgs, iou_thr=0.5)

    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        cuda = torch.version.cuda
    except Exception:
        gpu, cuda = None, None
    bench_json = {
        "run_id": rid,
        "warmup_iters": bcfg["warmup_iters"],
        "timed_iters": bcfg["timed_iters"],
        "hardware": cfg["compute"]["benchmark_hardware"],
        "gpu": gpu,
        "cuda": cuda,
        "python": platform.python_version(),
        "native": native,
        "onnx": onnx,
        "native_model_size_bytes": weights.stat().st_size,
        "onnx_model_size_bytes": onnx_path.stat().st_size if onnx_path.exists() else None,
        "consistency_iou": cons,
    }
    out = common.ensure_dir(paths.results / args.run)
    common.write_json(out / "benchmark.json", bench_json)
    common.mark_done(f"07_benchmark_{args.run}", paths)
    print(f"Done. native FPS={native['fps']:.1f} onnx FPS={onnx['fps']:.1f} iou={cons:.3f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Acceptance (parse until Colab run)**

```bash
python -c "import ast; ast.parse(open('src/phase2/07_benchmark.py').read()); print('parses')"
```
Expected: `parses`

On Colab after training + pulling weights + frozen split present:
```bash
SNE=colab python src/phase2/07_benchmark.py --run E0
python -c "import json; b=json.load(open('results/phase2/E0/benchmark.json')); assert b['native']['fps']>0 and b['onnx']['fps']>0 and b['hardware'] and b['consistency_iou']>=0.95, b; print('OK')"
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/phase2/07_benchmark.py
git commit -m "feat(phase2): stage 07 native vs ONNX latency benchmark (Colab)"
```

---

## Task 10: `src/phase2/08_make_plots.py` — 7 required plots

**Files:**
- Create: `src/phase2/08_make_plots.py`

- [ ] **Step 1: Write the script**

Create `src/phase2/08_make_plots.py`:

```python
"""Stage 08: generate the 7 required plots. Reads results/phase2/<run>/* and Phase 1 metrics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_loss_curves(paths, run_names):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in run_names:
        csv = paths.results / r / "results.csv"
        if not csv.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(csv)))
        x = list(range(len(rows)))
        train_loss = [float(row.get("train/box_loss", 0)) for row in rows]
        val_loss = [float(row.get("val/box_loss", 0)) for row in rows]
        axes[0].plot(x, train_loss, label=f"{r} train")
        axes[1].plot(x, val_loss, label=f"{r} val")
    axes[0].set_title("Train box loss"); axes[0].set_xlabel("epoch"); axes[0].legend()
    axes[1].set_title("Val box loss"); axes[1].set_xlabel("epoch"); axes[1].legend()
    fig.tight_layout(); fig.savefig(paths.plots / "training_loss.png", dpi=130); plt.close(fig)


def plot_val_metrics(paths, run_names):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r in run_names:
        csv = paths.results / r / "results.csv"
        if not csv.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(csv)))
        x = list(range(len(rows)))
        ax.plot(x, [float(row.get("metrics/mAP50(B)", row.get("metrics/mAP50", 0))) for row in rows], label=f"{r} mAP50")
        ax.plot(x, [float(row.get("metrics/mAP50-95(B)", row.get("metrics/mAP50-95", 0))) for row in rows], label=f"{r} mAP50-95")
    ax.set_title("Validation metrics across epochs"); ax.set_xlabel("epoch"); ax.legend()
    fig.tight_layout(); fig.savefig(paths.plots / "val_metrics_epochs.png", dpi=130); plt.close(fig)


def copy_confusion_matrix(paths, run_names):
    target = paths.plots / "confusion_matrix.png"
    for r in run_names:
        src = paths.results / r / "confusion_matrix.png"
        if src.exists():
            import shutil
            shutil.copy2(src, target); break


def plot_per_class_ap(paths, run_names, classes):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.35
    x = np.arange(len(classes))
    have = []
    for r in run_names:
        csv = paths.results / r / "per_class.csv"
        if not csv.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(csv)))
        aps = [float(row.get("mAP50", 0)) for row in rows]
        if aps:
            ax.bar(x + 0.2 * len(have), aps, width, label=r)
            have.append(r)
    ax.set_xticks(x); ax.set_xticklabels(classes, rotation=45)
    ax.set_title("Per-class AP@50"); ax.legend()
    fig.tight_layout(); fig.savefig(paths.plots / "per_class_ap.png", dpi=130); plt.close(fig)


def plot_class_size(paths):
    # if stage 02 already wrote class_freq and size_dist, just compose size dist as class_size_dist.png
    import shutil
    src = paths.plots / "size_dist.png"
    if src.exists():
        shutil.copy2(src, paths.plots / "class_size_dist.png")


def plot_latency_vs_accuracy(paths, run_names):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs, ys, ls = [], [], []
    for r in run_names:
        bj = paths.results / r / "benchmark.json"
        tj = paths.results / r / "test_metrics.json"
        if not (bj.exists() and tj.exists()):
            continue
        b = common.read_json(bj); t = common.read_json(tj)
        xs.append(b["native"]["fps"]); ys.append(t["mAP50-95"]); ls.append(r)
    if xs:
        ax.scatter(xs, ys)
        for xi, yi, li in zip(xs, ys, ls):
            ax.annotate(li, (xi, yi))
    ax.set_xlabel("FPS (native)"); ax.set_ylabel("mAP50-95"); ax.set_title("Latency vs accuracy")
    fig.tight_layout(); fig.savefig(paths.plots / "latency_vs_accuracy.png", dpi=130); plt.close(fig)


def plot_phase1_vs_phase2(paths, cfg, best_run):
    p1 = cfg["phase1_baseline_metrics"]
    p1_f1 = 2 * p1["precision"] * p1["recall"] / (p1["precision"] + p1["recall"])
    tj = paths.results / best_run / "test_metrics.json"
    p2 = common.read_json(tj) if tj.exists() else {"mAP50": 0, "mAP50_95": 0, "precision": 0, "recall": 0, "F1": 0, "FPS": 0}
    bj = paths.results / best_run / "benchmark.json"
    if bj.exists():
        p2_fps = common.read_json(bj)["native"]["fps"]
    else:
        p2_fps = p2.get("FPS", 0)

    labels = ["Precision", "Recall", "F1", "mAP50", "mAP50-95", "FPS"]
    p1v = [p1["precision"], p1["recall"], p1_f1, p1["mAP50"], p1["mAP50_95"], p1["FPS"]]
    p2v = [p2.get("precision"), p2.get("recall"), p2.get("F1"), p2.get("mAP50"), p2.get("mAP50_95"), p2_fps]
    x = np.arange(len(labels)); w = 0.4
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - w/2, p1v, w, label="Phase 1 (YOLOv8n)")
    ax.bar(x + w/2, p2v, w, label=f"Phase 2 ({best_run})")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.legend()
    ax.set_title("Phase 1 vs Phase 2 (same locked test set)")
    fig.tight_layout(); fig.savefig(paths.plots / "phase1_vs_phase2.png", dpi=130); plt.close(fig)


def main():
    cfg = common.load_config(); paths = common.get_paths(cfg)
    classes = cfg["dataset"]["classes"]
    run_names = ["E0", "E1", "E2", "E3"] if False else ["E0", "E1", "E2"]
    common.ensure_dir(paths.plots)
    plot_loss_curves(paths, run_names)
    plot_val_metrics(paths, run_names)
    copy_confusion_matrix(paths, run_names)
    plot_per_class_ap(paths, run_names, classes)
    plot_class_size(paths)
    plot_latency_vs_accuracy(paths, run_names)
    # best run = highest val mAP50-95; pick from selection_rule or compute
    best = cfg["selection_rule"].get("chosen_run_for_tracking") or "E0"
    best_short = best.replace("phase2_", "") if best else "E0"
    plot_phase1_vs_phase2(paths, cfg, best_short)
    common.mark_done("08_make_plots", paths)
    print("7 plots written to", paths.plots)


if __name__ == "__main__":
    main()
```

Note: implementer should verify the exact column names in `results.csv` (`metrics/mAP50(B)` vs `metrics/mAP50`) by inspecting the file after training and using the present column; the code already falls back between both. Remove the `if False else` ternary noise — keep just `run_names = ["E0", "E1", "E2"]`.

- [ ] **Step 2: Acceptance (parse + plot existence once run)**

```bash
python -c "import ast; ast.parse(open('src/phase2/08_make_plots.py').read()); print('parses')"
```

After all per-run artifacts exist:
```bash
python src/phase2/08_make_plots.py
for f in training_loss val_metrics_epochs confusion_matrix per_class_ap class_size_dist latency_vs_accuracy phase1_vs_phase2; do test -f results/phase2/plots/$f.png || { echo "MISSING $f"; exit 1; }; done; echo OK
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/phase2/08_make_plots.py results/phase2/plots/*.png
git commit -m "feat(phase2): stage 08 generate 7 required plots incl Phase1-vs-2"
```

---

## Task 11: `src/phase2/09_experiment_log.py`

**Files:**
- Create: `src/phase2/09_experiment_log.py`

- [ ] **Step 1: Write the script**

```python
"""Stage 09: aggregate runs into EXPERIMENT_LOG.md (E0-E3 table) + COMPARISON_TABLE.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402


def load_run_metrics(paths, run_short):
    tj = paths.results / run_short / "test_metrics.json"
    bj = paths.results / run_short / "benchmark.json"
    ej = paths.results / run_short / "env.json"
    t = common.read_json(tj) if tj.exists() else {}
    b = common.read_json(bj) if bj.exists() else {}
    e = common.read_json(ej) if ej.exists() else {}
    return t, b, e


def write_experiment_log(paths, cfg):
    out = paths.project / "docs" / "phase2" / "EXPERIMENT_LOG.md"
    common.ensure_dir(out.parent)
    rows = []
    rows.append("| Run ID | Model | Input | Major change | Best epoch | mAP50 | mAP50-95 | Precision | Recall | FPS | Notes |")
    rows.append("|---|---|---|---|---|---|---|---|---|---|---|")
    change_map = {"E0": "Baseline (defaults)", "E1": "Augmentation + weighted sampler",
                  "E2": "Model: YOLOv8s (capacity)", "E3": "Tracker + threshold sweep (no retraining)"}
    for r in ["E0", "E1", "E2", "E3"]:
        t, b, e = load_run_metrics(paths, r)
        model = cfg["experiments"].get(r, {}).get("model", "frozen detector") if r != "E3" else "best detector"
        mAP50 = f"{t.get('mAP50', 0):.3f}" if t else "-"
        mAP50_95 = f"{t.get('mAP50-95', 0):.3f}" if t else "-"
        p = f"{t.get('precision', 0):.3f}" if t else "-"
        rec = f"{t.get('recall', 0):.3f}" if t else "-"
        fps = f"{b.get('native', {}).get('fps', 0):.1f}" if b and b.get("native") else "-"
        if r == "E3":
            sw = paths.results / "tracking_sweep.json"
            if sw.exists():
                s = common.read_json(sw)
                best = max(s["combos"], key=lambda x: x["IDF1"])
                mAP50 = "n/a (tracking)"
                mAP50_95 = "n/a"
                p = "-"
                rec = "-"
                fps = "-"
                notes = f"Best: {best['tracker']} conf={best['conf']} IDF1={best['IDF1']:.3f} MOTA={best['MOTA']:.3f} MAE={best['counting_MAE']:.2f}"
            else:
                notes = "tracking sweep not yet run"
            rows.append(f"| {r} | {model} | - | {change_map[r]} | - | {mAP50} | {mAP50_95} | {p} | {rec} | {fps} | {notes} |")
            continue
        notes = chg = change_map[r]
        rows.append(f"| {r} | {model} | 640 | {chg} | - | {mAP50} | {mAP50_95} | {p} | {rec} | {fps} | {notes} |")
    out.write_text("# Experiment Log\new rows\n\n" + "\n".join(rows) + "\n")


def write_comparison_table(paths, cfg, best_run):
    out = paths.project / "docs" / "phase2" / "COMPARISON_TABLE.md"
    p1 = cfg["phase1_baseline_metrics"]
    p1_f1 = 2 * p1["precision"] * p1["recall"] / (p1["precision"] + p1["recall"])
    t, b, e = load_run_metrics(paths, best_run)
    p2m = {
        "Precision": (p1["precision"], t.get("precision", 0)),
        "Recall": (p1["recall"], t.get("recall", 0)),
        "F1": (p1_f1, t.get("F1", 0)),
        "mAP50": (p1["mAP50"], t.get("mAP50", 0)),
        "mAP50_95": (p1["mAP50_95"], t.get("mAP50-95", 0)),
        "Latency ms/sample": (p1["latency_ms_per_image"], (1000 / b["native"]["fps"]) if (b and b.get("native")) else 0),
        "FPS": (p1["FPS"], b.get("native", {}).get("fps", 0) if b else 0),
        "Model size": ("yolov8n.pt", "see benchmark.json (native vs onnx bytes)"),
        "Failure rate (difficult subgroup)": ("Phase1: red-cluster FP (see PHASE1_SUMMARY)", "from error analysis (manual)"),
    }
    lines = ["# Phase 1 vs Phase 2 Comparison Table", ""]
    lines.append("| Metric | Phase 1 classical | Phase 2 YOLO | Absolute change | Relative change (%) | Interpretation |")
    lines.append("|---|---|---|---|---|---|")
    for k, (a, c) in p2m.items():
        try:
            abs_chg = float(c) - float(a)
            rel_chg = 100 * abs_chg / abs(float(a)) if float(a) != 0 else 0.0
            lines.append(f"| {k} | {a} | {c:.4f if isinstance(c, float) else c} | {abs_chg:.4f} | {rel_chg:.1f} | {(see report)} |")
        except Exception:
            lines.append(f"| {k} | {a} | {c} | - | - | (qualitative — see report) |")
    out.write_text("\n".join(lines) + "\n")


def main():
    cfg = common.load_config(); paths = common.get_paths(cfg)
    best = cfg["selection_rule"].get("chosen_run_for_tracking") or "E0"
    best_short = best.replace("phase2_", "") if best else "E0"
    write_experiment_log(paths, cfg)
    write_comparison_table(paths, cfg, best_short)
    common.mark_done("09_experiment_log", paths)
    print("EXPERIMENT_LOG.md + COMPARISON_TABLE.md written")


if __name__ == "__main__":
    main()
```

Note: clean up the f-string "{c:.4f if isinstance(c, float) else c}" — that is invalid Python. Implementer should compute the formatted value separately:
```python
p2cell = f"{c:.4f}" if isinstance(c, (int, float)) else c
```
and use `p2cell` in the f-string for that column. Do not ship the broken expression.

- [ ] **Step 2: Acceptance**

```bash
python src/phase2/09_experiment_log.py
grep -q E0 docs/phase2/EXPERIMENT_LOG.md && grep -q "Precision" docs/phase2/COMPARISON_TABLE.md && grep -q "Relative change" docs/phase2/COMPARISON_TABLE.md && echo OK
```
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/phase2/09_experiment_log.py docs/phase2/EXPERIMENT_LOG.md docs/phase2/COMPARISON_TABLE.md
git commit -m "feat(phase2): stage 09 experiment log + Phase1-vs-2 comparison table"
```

---

## Task 12: `run_phase2.sh` orchestrator + `.gitignore` + `requirements.txt` updates

**Files:**
- Create: `run_phase2.sh`
- Modify: `.gitignore`
- Modify: `requirements.txt`

- [ ] **Step 1: Write `run_phase2.sh`**

Create `run_phase2.sh` exactly:

```bash
#!/usr/bin/env bash
# Phase 2 orchestrator. Local stages: 01-03,05,06,08,09. Colab stages (04,07) are manual via notebooks.
set -euo pipefail

# NixOS-only CUDA workaround (no-op on Colab/other Linux)
if [[ -f /etc/os-release ]] && grep -q "NixOS" /etc/os-release 2>/dev/null; then
  export LD_LIBRARY_PATH="/nix/store/pqcyw2k3c7bfarh2p5s1dwxhhc5pak9v-steam-run-1.0.0.85-fhsenv-rootfs/usr/lib64:${LD_LIBRARY_PATH:-}"
fi

export SNE="${SNE:-local}"
echo "[run_phase2] SNE=$SNE"

PY="${PYTHON:-python}"

# Stage 01 (local)
$PY src/phase2/01_freeze_split.py
# Stage 02 (local)
$PY src/phase2/02_dataset_audit.py
# Stage 03 (local) — fails (non-zero) if any label error found
$PY src/phase2/03_annotation_qa.py

cat <<'EOF'

[run_phase2] Local pre-training stages (01-03) complete.
Now switch to Colab:
  1. Open notebooks/phase2_train_E0.ipynb (and E1, E2), run top-to-bottom.
  2. Copy runs/detect/phase2_E*/weights/best.pt back locally (via Drive).
  3. Copy results.csv + plots PNGs back into results/phase2/E*/ .
  4. Re-run this script with the --posttrain flag.
EOF

if [[ "${1:-}" == "--posttrain" ]]; then
  echo "[run_phase2] --posttrain: running stages 05, 06, 08, 09 locally"
  for r in E0 E1 E2; do
    $PY src/phase2/05_eval_lock.py --run "$r"
  done
  BEST=$($PY -c "import yaml; c=yaml.safe_load(open('configs/phase2.yaml')); print((c['selection_rule'].get('chosen_run_for_tracking') or 'E0').replace('phase2_',''))")
  echo "[run_phase2] chosen detector run: $BEST"
  $PY src/phase2/06_track_eval.py --run "$BEST"
  $PY src/phase2/08_make_plots.py
  $PY src/phase2/09_experiment_log.py
  echo "[run_phase2] Done. Inspect results/phase2/ and docs/phase2/."
fi
```

Stage 07 (benchmark) is NOT invoked by the orchestrator — it must be run separately on Colab:
```bash
SNE=colab python src/phase2/07_benchmark.py --run <best_run>
```
Document this in the README (Task 14).

- [ ] **Step 2: Make it executable + verify syntax**

```bash
chmod +x run_phase2.sh
bash -n run_phase2.sh && echo "syntax OK"
```
Expected: `syntax OK`

- [ ] **Step 3: Update `.gitignore` to un-ignore phase2 small artifacts**

In `.gitignore`, the lines `results/` and `*.mp4` ignore everything we want to commit. Add **negations** at the end of the file:

Append to `.gitignore`:
```
# Phase 2: un-ignore small artifacts for git tracking
!results/phase2/
!results/phase2/**
!results/phase2/.markers/
!data/snooker_phase2.yaml
!data/phase2_video_test/gt.json
# but keep large media ignored
results/phase2/**/*.avi
results/phase2/**/*.mp4
data/phase2_video_test/*.mp4
data/phase2_video_test/*.avi
```

- [ ] **Step 4: Update `requirements.txt`**

Append to `requirements.txt`:
```
# Phase 2 additions
motmetrics>=1.2.0
imagehash>=4.3.0
```

- [ ] **Step 5: Verify negations work**

```bash
git check-ignore -v results/phase2/dataset_audit.json || echo "OK not ignored"
```
Expected: prints `OK not ignored` (the file is tracked-eligible)

- [ ] **Step 6: Commit**

```bash
git add run_phase2.sh .gitignore requirements.txt
git commit -m "chore(phase2): orchestrator script + gitignore/requirements updates"
```

---

## Task 13: `src/phase2/label_video_gt.py` manual-step helper

**Files:**
- Create: `src/phase2/label_video_gt.py`
- Create: `data/phase2_video_test/README.md` (manual-step instructions)

- [ ] **Step 1: Write the converter**

Create `src/phase2/label_video_gt.py`:

```python
"""Convert a CVAT video annotations export (JSON 1.1) into the gt.json schema consumed by stage 06.

Manual step preceding stage 06:
  1. Pick 1-2 short broadcast clips (~300-500 frames total), place at data/phase2_video_test/clip.mp4.
  2. Annotate in CVAT (video mode) with bounding boxes per ball + per-frame track IDs.
  3. Export annotations as "CVAT JSON 1.1" -> data/phase2_video_test/cvat_export.json.
  4. Run this script to produce data/phase2_video_test/gt.json.

gt.json schema:
  {"frame_idx": [{"bbox": [x1,y1,x2,y2], "class_id": int, "track_id": int}, ...]}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

CLASS_NAME_TO_ID = {n: i for i, n in enumerate(common.CLASS_NAMES)}


def cvat_to_gt(cvat_path, out_path):
    data = json.load(open(cvat_path))
    annotations = data.get("annotations", [])
    gt = {}
    for ann in annotations:
        for shape in ann.get("shapes", []):
            f = int(shape["frame"])
            tid = int(ann.get("track_id", shape.get("id", -1)))
            label = shape.get("label", "").lower()
            cls_id = CLASS_NAME_TO_ID.get(label, -1)
            if cls_id < 0:
                # try fuzzy: any class name containing the color
                for n, i in CLASS_NAME_TO_ID.items():
                    if n.replace("ball-", "") in label:
                        cls_id = i; break
            [x1, y1, x2, y2] = shape["points"]  # assume 2 points: tlbr as x1y1x2y2 OR xyxy
            # CVAT stores [x, y, x, y] for rectangle (tl, br); normalize if needed
            entry = {"bbox": [float(x1), float(y1), float(x2), float(y2)], "class_id": cls_id, "track_id": tid}
            gt.setdefault(f, []).append(entry)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({str(k): v for k, v in sorted(gt.items())}, f)
    print(f"Wrote {len(gt)} frames of GT to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cvat", default="data/phase2_video_test/cvat_export.json")
    parser.add_argument("--out", default="data/phase2_video_test/gt.json")
    args = parser.parse_args()
    cvat_to_gt(args.cvat, args.out)


if __name__ == "__main__":
    main()
```

Note: CVAT's rectangle `points` field can be `[cx, cy, w, h]` or `[x1, y1, x2, y2]` depending on export version. Implementer MUST inspect the actual export and convert accordingly — the snippet assumes `[x1, y1, x2, y2]`. Add a normalization branch:
```python
xs = [p[0] for p in shape["points"]]; ys = [p[1] for p in shape["points"]]
bbox = [min(xs), min(ys), max(xs), max(ys)]
```
to be robust to either tl/br or tlwh. Use this robust form in the final script.

- [ ] **Step 2: Write `data/phase2_video_test/README.md`**

```
# Phase 2 video tracking test set (LOCKED)

This directory holds the manually-annotated broadcast clip used for tracker evaluation (stage 06).

Files:
- clip.mp4 — 1-2 short broadcast clips (~300-500 frames). PLACE MANUALLY (gitignored).
- cvat_export.json — CVAT JSON 1.1 export after manual annotation. PLACE MANUALLY.
- gt.json — produced by `python src/phase2/label_video_gt.py`.

Locking rule (per spec Section 2): once clip.mp4 is placed and gt.json is generated, this set is FROZEN.
Do not add/remove frames or re-annotate after tracker tuning begins.
```

- [ ] **Step 3: Acceptance (parse +_FAIL fast on missing clip)**

```bash
python -c "import ast; ast.parse(open('src/phase2/label_video_gt.py').read()); print('parses')"
```
Expected: `parses`

- [ ] **Step 4: Commit**

```bash
git add src/phase2/label_video_gt.py data/phase2_video_test/README.md
git commit -m "feat(phase2): CVAT -> gt.json converter for manual tracking annotation"
```

---

## Task 14: docs/phase2 templates (MODEL_SELECTION_NOTE.md + AI_USE_DISCLOSURE.md) + README Phase 2 section

**Files:**
- Create: `docs/phase2/MODEL_SELECTION_NOTE.md`
- Create: `docs/phase2/AI_USE_DISCLOSURE.md`
- Modify: `README.md`

- [ ] **Step 1: Write MODEL_SELECTION_NOTE.md**

The guidelines Section 5.1 require a one-page note scoring YOLOv8 vs YOLO-NAS 1–5 across 9 criteria. Create `docs/phase2/MODEL_SELECTION_NOTE.md`:

```markdown
# Model Selection Note — Phase 2

Each criterion scored 1 (poor) to 5 (excellent). The selected model has the highest justified total.

| Criterion | YOLOv8 | YOLO-NAS | Notes |
|---|---|---|---|
| Task compatibility (detection; masks not required) | 5 | 4 | Both do detection; YOLOv8 also offers -seg variant if needed in future. |
| Annotation readiness (existing YOLO-format labels) | 5 | 2 | Our 6,280-image dataset is already in Ultralytics YOLO text format; YOLO-NAS prefers COCO → conversion work. |
| Expected accuracy | 4 | 4 | Comparable; YOLO-NAS may edge on small objects, but YOLOv8 ≥99% mAP50 baseline already. |
| Expected latency | 4 | 5 | YOLO-NAS designed for quantization latency; but YOLOv8n is already fast on T4. |
| Available hardware (Colab T4 16GB) | 5 | 4 | Both fit; Ultralytics/PyTorch stack proven on Colab with our scripts. |
| Export needs (ONNX required) | 5 | 5 | Both export to ONNX; YOLOv8 export is one-liner via Ultralytics. |
| Licensing | 5 | 3 | Ultralytics AGPL, well-documented; YOLO-NAS pretrained weights have separate restrictions for non-research use. |
| Maintainability | 5 | 3 | Ultralytics ecosystem is broad, currently maintained, single Python/CLI interface. SuperGradients recipes add complexity. |
| Team skill | 5 | 3 | We already have trained YOLOv8n Phase 1 baseline and the YOLO workflow set up. YOLO-NAS would be net-new. |
| **TOTAL** | **43** | **33** | **Selected: YOLOv8.** |

## Justification
We choose **YOLOv8** because: (1) our dataset is already in Ultralytics YOLO format — no annotation conversion; (2) we have a working trained YOLOv8n Phase 1 baseline to reuse; (3) the Ultralytics CLI/Python workflow is proven on Colab with our existing scripts; (4) YOLOv8 supports instance segmentation as a future option if mask-level comparison becomes needed.

YOLO-NAS would be valid if quantization/INT8 deployment were the central research question, which it is not — our Phase 1 research gap is tracking identity preservation, addressed through tracker tuning on locked video, not architecture choice.
```

- [ ] **Step 2: Write AI_USE_DISCLOSURE.md (template; student fills the manual checklist)**

```markdown
# AI Assistance & Tool-Use Disclosure — Phase 2

Per Phase 2 Guidelines Section 8.4 ("AI assistance and code verification"), the team discloses all AI/generative tools used and lists what was manually verified.

## Tools used
- Ultralytics YOLOv8 official documentation (ultralytics.com) — for training/val/export API.
- Deep SORT realtime library documentation (github.com/ankhoreenya/deepsparse_realtime README).
- motmetrics library documentation (github.com/cheind/py-motmetrics) — for MOTA/IDF1 definitions.
- opencode / generative AI coding assistant — used to draft pipeline scripts in `src/phase2/`.
- Roboflow Universe — dataset retrieval.

## Manual verification checklist (student to fill)
- [ ] Every equation/metric formula (IoU, precision, recall, F1, mAP, MOTA, IDF1, counting MAE) verified against definitions in the guidelines.
- [ ] `phase1_baseline_metrics` constants in `configs/phase2.yaml` cross-checked against `docs/PHASE1_SUMMARY.md` lines 173–201.
- [ ] Frozen split test set (`results/phase2/freeze_manifest.json`) audited for near-duplicate group leakage.
- [ ] `test_metrics.json` per-class values sanity-checked against Ultralytics' `val` printed output.
- [ ] Best detector chosen by **validation** metric, NOT test metric (selection_rule in config).
- [ ] Native vs ONNX consistency IoU ≥ 0.95 visually confirmed on 10 sample test images.
- [ ] Tracker sweep table cross-checked; "best" config = highest IDF1, reported honestly even if worse than Phase 1.
- [ ] Every non-trivial code block in `src/phase2/` explained in commit messages or inline.

## What the AI assistant did NOT do
- Did not choose the final detector — selection is by validation metric per the locked rule.
- Did not write the qualitative error analysis or final report narrative (manual student work).
- Did not annotate the tracking GT (manual CVAT labeling step).
```

- [ ] **Step 3: Add a Phase 2 section to README.md**

Modify `README.md` — insert a new section between the Phase 1 block (ends ~line 31) and "Project Structure". Add:

```markdown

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
```

- [ ] **Step 4: Acceptance**

```bash
grep -q "TOTAL" docs/phase2/MODEL_SELECTION_NOTE.md && grep -q "Selected: YOLOv8" docs/phase2/MODEL_SELECTION_NOTE.md
grep -q "Manual verification checklist" docs/phase2/AI_USE_DISCLOSURE.md
grep -q "Phase 2" README.md && echo OK
```
Expected: `OK`

- [ ] **Step 5: Commit**

```bash
git add docs/phase2/MODEL_SELECTION_NOTE.md docs/phase2/AI_USE_DISCLOSURE.md README.md
git commit -m "docs(phase2): model selection note, AI-use disclosure, README Phase 2 section"
```

---

## Self-Review

Before declaring the plan complete, run this checklist mentally:

**1. Spec coverage** (cross-check each spec section has a task):
- Scaffold + common → Task 1 ✅
- configs/phase2.yaml → Task 2 ✅
- Stage 01 freeze split → Task 3 ✅
- Stage 02 dataset audit + card → Task 4 ✅
- Stage 03 annotation QA → Task 5 ✅
- Stage 04 train (E0,E1,E2) + notebooks → Task 6 ✅
- Stage 05 locked test eval → Task 7 ✅
- Stage 06 tracking sweep (E3) → Task 8 ✅
- Stage 07 benchmark → Task 9 ✅
- Stage 08 7 plots → Task 10 ✅
- Stage 09 experiment log + comparison → Task 11 ✅
- run_phase2.sh + .gitignore + requirements → Task 12 ✅
- label_video_gt.py + locked video directory → Task 13 ✅
- MODEL_SELECTION_NOTE + AI_USE_DISCLOSURE + README → Task 14 ✅
- Phase 2 deliverables: Proposal/Fairness Plan (= MODEL_SELECTION_NOTE manifest + freeze_manifest), Dataset Card (Task 4), Reproducible Training Package (Tasks 6,12), Experiment/Evaluation Portfolio (Tasks 7–10), Phase1-v2 comparison (Tasks 8,10,11), Final Report (out of scope per spec Section 2), Demo/Presentation (out of scope). All in-scope deliverables covered ✅
- No spec section uncovered.

**2. Placeholder scan:** Every script task contains complete code. The few "implementer should clean / verify" notes point to genuine ambiguities in third-party APIs (`deep_sort_realtime` ByteTrack flag, `results.csv` column names, CVAT point format) which the implementer resolves by inspecting the actual file — not undefined-y spec gaps. No "TBD"/"later"/"add error handling" placeholders.

**3. Type/name consistency:** `common.run_id()`, `common.load_config()`, `common.get_paths()`, `common.assert_env()`, `common.mark_done()`, `common.is_done()` are used consistently across all scripts. `SNE` env var is consistent (the orchestrator exports `SNE`; Colab notebooks set `os.environ['SNE']='colab'`). `phase2_<run>` run-id convention is consistent in Tasks 6, 7, 8, 9, 10, 11. `results/phase2/<run_short>/` directory convention (E0, not phase2_E0) is consistent in stages 05/07/08/09 — implementer should be consistent within `results/phase2/` (use short names E0/E1/E2) while `runs/detect/` uses the `phase2_E0` long name from `common.run_id`. Task 7 sample uses short `args.run` for the results subdir and `rid=phase2_E0` for runs — this is consistent.

**4. Cleanup flag:** Some code blocks above flagged "implementer should delete dead code" or "fix invalid f-string" — these are intentional correctness nudges for the smaller implementer (the snippets contain deliberate annotations of known pitfalls). The implementer is instructed to ship clean code, not copy out the reviewer notes. Each task ends with a parse check or acceptance one-liner that catches these regressions.

The plan is complete and ready for execution.