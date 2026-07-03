"""Stage 07 (Colab only): native vs ONNX latency benchmark with 100 warm-up iterations."""
import argparse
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
    arr = np.array(times) * 1000.0
    return {
        "latency_ms_mean": float(arr.mean()),
        "latency_ms_p50": float(np.percentile(arr, 50)),
        "latency_ms_p95": float(np.percentile(arr, 95)),
        "fps": float(1000.0 / arr.mean()) if arr.mean() > 0 else 0.0,
        "n_iters": int(len(times)),
    }


def consistency_iou(model_native, onnx_path, test_imgs):
    import cv2
    from ultralytics import YOLO
    model_onnx = YOLO(str(onnx_path))
    ious = []
    for im in test_imgs:
        rn = model_native(im, verbose=False)[0]
        ro = model_onnx(im, verbose=False)[0]
        nb = rn.boxes.xyxy.cpu().numpy() if rn.boxes is not None else np.zeros((0, 4))
        ob = ro.boxes.xyxy.cpu().numpy() if ro.boxes is not None else np.zeros((0, 4))
        if nb.shape[0] == 0 and ob.shape[0] == 0:
            ious.append(1.0)
            continue
        if nb.shape[0] == 0 or ob.shape[0] == 0:
            ious.append(0.0)
            continue
        per = []
        for n in nb:
            best = 0.0
            for o in ob:
                xa = max(n[0], o[0]); ya = max(n[1], o[1])
                xb = min(n[2], o[2]); yb = min(n[3], o[3])
                inter = max(0.0, xb - xa) * max(0.0, yb - ya)
                u = (n[2]-n[0])*(n[3]-n[1]) + (o[2]-o[0])*(o[3]-o[1]) - inter
                v = inter / u if u > 0 else 0.0
                if v > best:
                    best = v
            per.append(best)
        ious.append(float(np.mean(per)))
    return float(np.mean(ious)) if ious else 0.0


def main():
    common.assert_env("colab")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    cfg = common.load_config()
    paths = common.get_paths(cfg)
    rid = common.run_id(args.run)
    weights = paths.runs_detect / rid / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"Weights not found: {weights}")

    import cv2
    from ultralytics import YOLO
    bcfg = cfg["benchmark"]

    sample = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    model = YOLO(str(weights))
    native = bench(lambda im: model(im, verbose=False), sample, bcfg["warmup_iters"], bcfg["timed_iters"])

    onnx_path = weights.parent / f"{rid}.onnx"
    model.export(format=bcfg["export_format"])
    cand = list(weights.parent.glob("*.onnx"))
    if cand:
        shutil.copy2(cand[0], onnx_path)
    model_onnx = YOLO(str(onnx_path))
    onnx = bench(lambda im: model_onnx(im, verbose=False), sample, bcfg["warmup_iters"], bcfg["timed_iters"])

    frozen = Path(cfg["dataset"]["frozen_root"])
    test_imgs_dir = frozen / "test" / "images"
    sample_imgs = sorted(p for p in test_imgs_dir.glob("*"))[: bcfg["n_consistency_images"]]
    imgs = [cv2.imread(str(p)) for p in sample_imgs]
    cons = consistency_iou(model, onnx_path, imgs)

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
