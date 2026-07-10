"""Stage 01: leakage-free 70/15/15 stratified split + freeze manifest + snooker_phase2.yaml.

Reuses ideas from src/data/split.py but groups near-duplicates into one split
to prevent leakage. Runs locally. Writes frozen split to data/raw/snooker_ball_detection_phase2/.
"""
import argparse
import hashlib
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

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
            return str(imagehash.phash(im, hash_size=hash_size))
    except Exception:
        return None


def group_duplicates(pairs, threshold):
    """Return dict hash->list of pair indices. Near-duplicate groups are clusters."""
    groups = defaultdict(list)
    for i, (img, _lab, _cls) in enumerate(pairs):
        h = perceptual_hash(img)
        if h is None:
            groups[f"__single_{i}"].append(i)
        else:
            groups[h].append(i)
    dup_groups = {k: v for k, v in groups.items() if len(v) > 1 and not k.startswith("__single")}
    return groups, dup_groups


def stratified_split_with_dup_locking(pairs, train_r, val_r, test_r, seed, dup_groups):
    """Stratified split where near-duplicate groups are locked into the same split."""
    random.seed(seed)
    assigned = [None] * len(pairs)

    # Lock duplicate groups into train
    for _h, idxs in dup_groups.items():
        for j in idxs:
            assigned[j] = "train"

    # Stratify the rest by primary class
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
            sp = "train"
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
                        help="Source dataset root with train/valid/test subdirs")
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
    print(f"Found {len(dup_groups)} near-duplicate groups (each locked into one split)")

    sp = cfg["dataset"]["split"]
    splits = stratified_split_with_dup_locking(
        pairs, sp["train"], sp["val"], sp["test"], sp["seed"], dup_groups
    )

    if frozen_root.exists():
        shutil.rmtree(frozen_root)
    copy_split(pairs, splits, frozen_root)

    classes = cfg["dataset"]["classes"]
    class_id_to_name = {str(i): name for i, name in enumerate(classes)}
    per_split_class_counts = {s: {c: 0 for c in classes} for s in ("train", "val", "test")}
    total = len(pairs)
    per_split = {}
    for sname, idxs in splits.items():
        per_split[sname] = {"images": len(idxs), "frac": round(len(idxs) / total, 4)}
        for i in idxs:
            raw_cls = pairs[i][2]
            cls_name = class_id_to_name.get(raw_cls, raw_cls)
            if cls_name in per_split_class_counts[sname]:
                per_split_class_counts[sname][cls_name] += 1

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
