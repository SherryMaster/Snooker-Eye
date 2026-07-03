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
                    x1 = int((cx - w / 2) * W)
                    y1 = int((cy - h / 2) * H)
                    x2 = int((cx + w / 2) * W)
                    y2 = int((cy + h / 2) * H)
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
