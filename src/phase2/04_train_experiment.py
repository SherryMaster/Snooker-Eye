"""Stage 04: train one YOLOv8 experiment on Colab. Usage: python src/phase2/04_train_experiment.py --run E0"""
import argparse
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
    parser.add_argument("--resume", action="store_true", help="Resume training from last.pt checkpoint")
    args = parser.parse_args()

    cfg = common.load_config()
    paths = common.get_paths(cfg)

    run_cfg = cfg["experiments"][args.run]
    rid = common.run_id(args.run)

    from ultralytics import YOLO

    # KEY FIX: If resuming, load model FROM last.pt (not from pretrained)
    # This is the ONLY way Ultralytics resume=True works
    last_pt = paths.runs_detect / rid / "weights" / "last.pt"
    if args.resume and last_pt.exists():
        print(f"Resuming from checkpoint: {last_pt}")
        model = YOLO(str(last_pt))
        train_kwargs = dict(
            data=str(common.PROJECT_ROOT / cfg["dataset"]["phase2_yaml"]),
            resume=True,
        )
    else:
        if args.resume:
            print("WARNING: --resume passed but no last.pt found. Starting fresh.")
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
            exist_ok=True,
        )
        aug = run_cfg.get("augmentation")
        if isinstance(aug, dict):
            for k, v in aug.items():
                train_kwargs[k] = v

    print(f"Training {rid} with: {train_kwargs}")
    model.train(**train_kwargs)

    write_env_json(cfg, paths, rid)

    res_run = paths.runs_detect / rid
    out_dir = common.ensure_dir(paths.results / args.run)
    for fname in ("results.csv", "args.yaml", "results.png"):
        src = res_run / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    plots_src = res_run
    if plots_src.exists():
        for png in plots_src.glob("*.png"):
            shutil.copy2(png, out_dir / png.name)
    print(f"Done training {rid}. Artifacts in {out_dir}; weights in {res_run}/weights/best.pt")


if __name__ == "__main__":
    main()
