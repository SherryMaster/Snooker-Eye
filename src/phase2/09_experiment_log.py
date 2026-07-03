"""Stage 09: aggregate runs into EXPERIMENT_LOG.md (E0-E3 table) + COMPARISON_TABLE.md."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402


def load_run_metrics(paths, run_short):
    tj = paths.results / run_short / "test_metrics.json"
    bj = paths.results / run_short / "benchmark.json"
    t = common.read_json(tj) if tj.exists() else {}
    b = common.read_json(bj) if bj.exists() else {}
    return t, b


def write_experiment_log(paths, cfg):
    out = paths.project / "docs" / "phase2" / "EXPERIMENT_LOG.md"
    common.ensure_dir(out.parent)
    changes = {"E0": "Baseline (defaults)", "E1": "Augmentation + weighted sampler",
               "E2": "Model: YOLOv8s (capacity)", "E3": "Tracker + threshold sweep"}
    rows = ["# Experiment Log\n", ""]
    rows.append("| Run ID | Model | Input | Major change | Best epoch | mAP50 | mAP50-95 | Precision | Recall | FPS | Notes |")
    rows.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in ["E0", "E1", "E2", "E3"]:
        t, b = load_run_metrics(paths, r)
        model = cfg["experiments"][r]["model"] if r in cfg["experiments"] else "best detector"
        m50 = f"{t.get('mAP50', 0):.3f}" if t else "-"
        m95 = f"{t.get('mAP50-95', 0):.3f}" if t else "-"
        pr = f"{t.get('precision', 0):.3f}" if t else "-"
        rc = f"{t.get('recall', 0):.3f}" if t else "-"
        fps = f"{b.get('native', {}).get('fps', 0):.1f}" if b and b.get("native") else "-"
        if r == "E3":
            sw = paths.results / "tracking_sweep.json"
            if sw.exists():
                s = common.read_json(sw)
                best = max(s["combos"], key=lambda x: x["IDF1"])
                m50 = "n/a"
                m95 = "n/a"
                pr = "-"
                rc = "-"
                fps = "-"
                note = f"Best: {best['tracker']} conf={best['conf']} IDF1={best['IDF1']:.3f} MOTA={best['MOTA']:.3f}"
            else:
                note = "tracking sweep not yet run"
        else:
            note = changes.get(r, "")
        rows.append(f"| {r} | {model} | 640 | {note} | - | {m50} | {m95} | {pr} | {rc} | {fps} | {note} |")
    out.write_text("\n".join(rows) + "\n")


def write_comparison_table(paths, cfg, best_run):
    out = paths.project / "docs" / "phase2" / "COMPARISON_TABLE.md"
    p1 = cfg["phase1_baseline_metrics"]
    p1_f1 = 2 * p1["precision"] * p1["recall"] / (p1["precision"] + p1["recall"])
    t, b = load_run_metrics(paths, best_run)
    categories = [
        ("Precision", p1["precision"], t.get("precision", 0)),
        ("Recall", p1["recall"], t.get("recall", 0)),
        ("F1", p1_f1, t.get("F1", p1_f1)),
        ("mAP50", p1["mAP50"], t.get("mAP50", 0)),
        ("mAP50-95", p1["mAP50_95"], t.get("mAP50-95", 0)),
        ("Latency ms/sample", p1["latency_ms_per_image"], (1000.0 / b.get("native", {}).get("fps", 1)) if b else 0),
        ("FPS", p1["FPS"], b.get("native", {}).get("fps", 0) if b else 0),
        ("Model size", "yolov8n.pt", "see benchmark.json"),
        ("Failure rate (difficult subgroup)", "red-cluster zone FP", "(see error analysis)"),
    ]
    lines = ["# Phase 1 vs Phase 2 Comparison Table\n", ""]
    lines.append("| Metric | Phase 1 classical | Phase 2 YOLO | Absolute change | Relative change (%) | Interpretation |")
    lines.append("|---|---|---|---|---|---|")
    for name, p1v, p2v in categories:
        if isinstance(p1v, (int, float)) and isinstance(p2v, (int, float)):
            abs_chg = p2v - p1v
            rel_chg = 100.0 * abs_chg / abs(p1v) if p1v != 0 else 0.0
            lines.append(f"| {name} | {p1v:.4f} | {p2v:.4f} | {abs_chg:+.4f} | {rel_chg:+.1f} | (see report) |")
        else:
            lines.append(f"| {name} | {p1v} | {p2v} | - | - | (qualitative) |")
    out.write_text("\n".join(lines) + "\n")


def main():
    cfg = common.load_config()
    paths = common.get_paths(cfg)
    best = cfg["selection_rule"].get("chosen_run_for_tracking") or "E0"
    best_short = best.replace("phase2_", "") if best else "E0"
    write_experiment_log(paths, cfg)
    write_comparison_table(paths, cfg, best_short)
    common.mark_done("09_experiment_log", paths)
    print("EXPERIMENT_LOG.md + COMPARISON_TABLE.md written")


if __name__ == "__main__":
    main()
