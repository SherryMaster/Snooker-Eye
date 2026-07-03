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
    parser.add_argument("--run", required=True, help="Run name, e.g. E0")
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

    rows = []
    names = metrics.names
    for i, cname in enumerate(names):
        rows.append({
            "class_id": i,
            "class_name": cname,
            "precision": "",
            "recall": "",
            "mAP50": float(box.ap50[i]) if i < len(box.ap50) else "",
            "mAP50-95": float(box.ap[i]) if i < len(box.ap) else "",
        })
    with open(out_dir / "per_class.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["class_id", "class_name", "precision", "recall", "mAP50", "mAP50-95"])
        w.writeheader()
        w.writerows(rows)

    cm_src = paths.runs_detect / rid / "confusion_matrix.png"
    if not cm_src.exists():
        for p in sorted(paths.runs_detect.glob("*/confusion_matrix.png")):
            cm_src = p
            break
    if cm_src.exists():
        shutil.copy2(cm_src, out_dir / "confusion_matrix.png")

    common.mark_done(marker, paths)
    print(f"Locked test eval done for {rid}. Metrics: {out_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
