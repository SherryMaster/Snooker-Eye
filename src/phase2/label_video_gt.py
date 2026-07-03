"""Convert CVAT JSON 1.1 video annotation export into gt.json consumed by 06_track_eval.py.

Manual step before stage 06:
  1. Pick 1-2 short broadcast clips (~300-500 frames), place at data/phase2_video_test/clip.mp4.
  2. Annotate in CVAT (video mode) with bounding boxes + track IDs.
  3. Export from CVAT as "JSON 1.1" -> data/phase2_video_test/cvat_export.json.
  4. Run: python src/phase2/label_video_gt.py
  5. Produces: data/phase2_video_test/gt.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2 import common  # noqa: E402

CLASS_NAME_TO_ID = {n: i for i, n in enumerate(common.CLASS_NAMES)}


def unbox(shape):
    """Convert CVAT rectangle annotation to [x1, y1, x2, y2]."""
    pts = shape.get("points", [])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(xs) == 2:
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]
    elif len(xs) == 4:
        cx, cy = xs[0], ys[0]
        w, h = xs[2] - xs[0], ys[2] - ys[0]
        return [float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)]
    return None


def cvat_to_gt(cvat_path, out_path):
    data = json.load(open(cvat_path))
    annotations = data.get("annotations", [])
    gt = {}
    for ann in annotations:
        for shape in ann.get("shapes", []):
            f = int(shape["frame"])
            tid = int(ann.get("track_id", shape.get("id", -1)))
            label = shape.get("label", "").lower().replace("ball-", "")
            cls_id = -1
            for n, i in CLASS_NAME_TO_ID.items():
                if label in n.replace("ball-", ""):
                    cls_id = i
                    break
            if cls_id < 0:
                continue
            bbox = unbox(shape)
            if bbox is None:
                continue
            entry = {"bbox": bbox, "class_id": cls_id, "track_id": tid}
            gt.setdefault(f, []).append(entry)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({str(k): v for k, v in sorted(gt.items())}, f)
    print(f"Wrote {len(gt)} frames of GT to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cvat", default="data/phase2_video_test/cvat_export.json")
    parser.add_argument("--out", default="data/phase2_video_test/gt.json")
    args = parser.parse_args()
    cvat_to_gt(args.cvat, args.out)


if __name__ == "__main__":
    main()
