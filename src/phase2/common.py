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
        plots=PROJECT_ROOT / log["plots_dir"],
        runs_detect=PROJECT_ROOT / "runs" / "detect",
        frozen_split=PROJECT_ROOT / cfg["dataset"]["frozen_root"],
        phase2_video_test=PROJECT_ROOT / Path(cfg["tracking"]["video_clip"]).parent,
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
    path = Path(path)
    if not path.exists():
        sys.exit(f"File not found: {path}")
    with open(path) as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            sys.exit(f"Invalid JSON in {path}: {e}")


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
