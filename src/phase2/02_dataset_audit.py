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
            return im.size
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
    boxes_areas = []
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

    out["per_class_id_objects"] = {str(k): class_id_counter[k] for k in sorted(class_id_counter)}
    for cls_id, cnt in class_id_counter.items():
        if 0 <= cls_id < len(classes):
            out["per_class_objects"][classes[cls_id]] = cnt

    if out["blur_values"]:
        out["blur_mean"] = float(np.mean(out["blur_values"]))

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

    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = classes
    vals = [audit["splits"]["train"]["per_class_objects"].get(c, 0) for c in names]
    ax.bar(names, vals)
    ax.set_title("Class frequency (train)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(plots / "class_freq.png", dpi=120)
    plt.close(fig)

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
  - test:  {ts["images"]} images, {ts["objects"]} objects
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
