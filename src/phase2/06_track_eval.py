"""Stage 06: tracker sweep on a locked broadcast clip vs manual GT — MOTA/IDF1/ID switches/MAE."""
import argparse
import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

import numpy as np


def load_gt(gt_path):
    raw = common.read_json(gt_path)
    gt = {}
    for k, v in raw.items():
        gt[int(k)] = [(int(o["track_id"]), o["bbox"][0], o["bbox"][1], o["bbox"][2], o["bbox"][3], int(o["class_id"])) for o in v]
    return gt


def run_detector_on_clip(weights, clip_path, conf):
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
    tcfg = cfg["tracking"]
    results = []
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
        ds = DeepSort(
            max_age=tcfg["bytetrack"]["track_buffer"],
            n_init=3,
            embedder=None,
            use_byte_track=True,
        )
    else:
        raise ValueError(tracker_name)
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
    summary = mh.compute(acc, metrics=["mota", "idf1", "num_misses", "num_false_positives", "num_switches"], name="x")
    return {
        "MOTA": float(summary["mota"]["x"]),
        "IDF1": float(summary["idf1"]["x"]),
        "FN": int(summary["num_misses"]["x"]),
        "FP": int(summary["num_false_positives"]["x"]),
        "ID_switches": int(summary["num_switches"]["x"]),
    }


def fragmentation(tracks, gt):
    gt_ids = set(g[0] for f in gt.values() for g in f)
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
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    tmap = {tr[0]: [] for tr in tracks}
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
        out.write(frame)
        idx += 1
    cap.release()
    out.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, help="Detector run to use, e.g. E0")
    args = parser.parse_args()
    cfg = common.load_config()
    paths = common.get_paths(cfg)
    rid = common.run_id(args.run)
    weights = paths.runs_detect / rid / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"Weights not found: {weights}")
    clip = common.PROJECT_ROOT / cfg["tracking"]["video_clip"]
    gt_path = common.PROJECT_ROOT / cfg["tracking"]["ground_truth"]
    if not clip.exists():
        sys.exit(f"Locked video clip not found: {clip}. Manually prepare it first.")
    if not gt_path.exists():
        sys.exit(f"GT not found: {gt_path}. Run label_video_gt.py after manual annotation.")

    gt = load_gt(gt_path)
    dets = run_detector_on_clip(weights, clip, conf=0.5)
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
        entry = {"tracker": trk, "conf": float(conf), "match_thresh": float(mt), **m, "fragmentation": frag, "counting_MAE": mae}
        sweep.append(entry)
        render_demo(tracks, clip, demos / f"{trk}_c{conf}_m{mt}.avi")

    common.write_json(paths.results / "tracking_sweep.json", {"combos": sweep, "num_frames": int(num_frames)})
    best = max(sweep, key=lambda e: e["IDF1"])
    common.write_json(paths.results / "best_tracking_config.json", best)
    common.mark_done(f"06_track_eval_{args.run}", paths)
    print(f"Done. {len(sweep)} combos evaluated. Best IDF1: {best['tracker']} {best['IDF1']:.3f}")


if __name__ == "__main__":
    main()
