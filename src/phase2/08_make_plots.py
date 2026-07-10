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
        csv_path = paths.results / r / "results.csv"
        if not csv_path.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(csv_path)))
        x = list(range(len(rows)))
        train_loss = [float(row.get("train/box_loss", 0)) for row in rows]
        val_loss = [float(row.get("val/box_loss", 0)) for row in rows]
        axes[0].plot(x, train_loss, label=f"{r} train")
        axes[1].plot(x, val_loss, label=f"{r} val")
    axes[0].set_title("Train box loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].set_title("Val box loss")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(paths.plots / "training_loss.png", dpi=130)
    plt.close(fig)


def plot_val_metrics(paths, run_names):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for r in run_names:
        csv_path = paths.results / r / "results.csv"
        if not csv_path.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(csv_path)))
        x = list(range(len(rows)))
        m50 = [float(row.get("metrics/mAP50(B)", row.get("metrics/mAP50", 0))) for row in rows]
        m5095 = [float(row.get("metrics/mAP50-95(B)", row.get("metrics/mAP50-95", 0))) for row in rows]
        ax.plot(x, m50, label=f"{r} mAP50")
        ax.plot(x, m5095, label=f"{r} mAP50-95")
    ax.set_title("Validation metrics across epochs")
    ax.set_xlabel("epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths.plots / "val_metrics_epochs.png", dpi=130)
    plt.close(fig)


def copy_confusion_matrix(paths, run_names):
    target = paths.plots / "confusion_matrix.png"
    for r in run_names:
        src = paths.results / r / "confusion_matrix.png"
        if src.exists():
            import shutil
            shutil.copy2(src, target)
            break


def plot_per_class_ap(paths, run_names, classes):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(classes))
    width = 0.35
    plotted = []
    for r in run_names:
        csv_path = paths.results / r / "per_class.csv"
        if not csv_path.exists():
            continue
        import csv as _csv
        rows = list(_csv.DictReader(open(csv_path)))
        aps = [float(row.get("mAP50", 0)) for row in rows]
        if aps:
            ax.bar(x + 0.2 * len(plotted), aps, width, label=r)
            plotted.append(r)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45)
    ax.set_title("Per-class AP@50")
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths.plots / "per_class_ap.png", dpi=130)
    plt.close(fig)


def plot_latency_vs_accuracy(paths, run_names):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs, ys, ls = [], [], []
    for r in run_names:
        bj = paths.results / r / "benchmark.json"
        tj = paths.results / r / "test_metrics.json"
        if not (bj.exists() and tj.exists()):
            continue
        b = common.read_json(bj)
        t = common.read_json(tj)
        xs.append(b["native"]["fps"])
        ys.append(t["mAP50-95"])
        ls.append(r)
    if xs:
        ax.scatter(xs, ys)
        for xi, yi, li in zip(xs, ys, ls):
            ax.annotate(li, (xi, yi))
    ax.set_xlabel("FPS (native)")
    ax.set_ylabel("mAP50-95")
    ax.set_title("Latency vs accuracy")
    fig.tight_layout()
    fig.savefig(paths.plots / "latency_vs_accuracy.png", dpi=130)
    plt.close(fig)


def plot_class_size(paths):
    src = paths.plots / "size_dist.png"
    if src.exists():
        import shutil
        shutil.copy2(src, paths.plots / "class_size_dist.png")


def plot_phase1_vs_phase2(paths, cfg, best_run):
    p1 = cfg["phase1_baseline_metrics"]
    p1_f1 = 2 * p1["precision"] * p1["recall"] / (p1["precision"] + p1["recall"])
    tj = paths.results / best_run / "test_metrics.json"
    if tj.exists():
        p2 = common.read_json(tj)
    else:
        p2 = {"mAP50": 0, "mAP50_95": 0, "precision": 0, "recall": 0, "F1": 0}
    bj = paths.results / best_run / "benchmark.json"
    p2_fps = common.read_json(bj)["native"]["fps"] if bj.exists() else 0.0

    labels = ["Precision", "Recall", "F1", "mAP50", "mAP50-95", "FPS"]
    p1v = [p1["precision"], p1["recall"], p1_f1, p1["mAP50"], p1["mAP50_95"], p1["FPS"]]
    p2v = [p2.get("precision", 0) or 0, p2.get("recall", 0) or 0, p2.get("F1", p1_f1) or p1_f1, p2.get("mAP50", 0) or 0, p2.get("mAP50-95", 0) or 0, p2_fps or 0]
    x = np.arange(len(labels))
    w = 0.4
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - w / 2, p1v, w, label="Phase 1 (YOLOv8n)")
    ax.bar(x + w / 2, p2v, w, label=f"Phase 2 ({best_run})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_title("Phase 1 vs Phase 2 (same locked test set)")
    fig.tight_layout()
    fig.savefig(paths.plots / "phase1_vs_phase2.png", dpi=130)
    plt.close(fig)


def main():
    cfg = common.load_config()
    paths = common.get_paths(cfg)
    classes = cfg["dataset"]["classes"]
    run_names = ["E0", "E1", "E2"]
    common.ensure_dir(paths.plots)
    plot_loss_curves(paths, run_names)
    plot_val_metrics(paths, run_names)
    copy_confusion_matrix(paths, run_names)
    plot_per_class_ap(paths, run_names, classes)
    plot_class_size(paths)
    plot_latency_vs_accuracy(paths, run_names)
    best = cfg["selection_rule"].get("chosen_run_for_tracking") or "E0"
    best_short = best.replace("phase2_", "") if best else "E0"
    plot_phase1_vs_phase2(paths, cfg, best_short)
    common.mark_done("08_make_plots", paths)
    print("7 plots written to", paths.plots)


if __name__ == "__main__":
    main()
