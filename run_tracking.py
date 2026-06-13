"""
Run ByteTrack on video.mp4 with YOLOv8 detections.
Saves tracked output video with ball IDs.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent / "src"))
from tracking.deep_sort import ByteTrackBallTracker

CLASS_NAMES = [
    "black", "blue", "brown", "green", "pink", "red", "white", "yellow",
]

COLORS = [
    (0, 0, 0),       # black
    (255, 128, 0),   # blue
    (0, 128, 255),   # brown
    (0, 200, 0),     # green
    (180, 0, 255),   # pink
    (0, 0, 255),     # red
    (255, 255, 255), # white
    (0, 255, 255),   # yellow
]


def main():
    model_path = "best.pt"
    video_path = "video.mp4"
    output_path = "results/tracked_bytetrack.mp4"
    conf_thresh = 0.25

    Path("results").mkdir(exist_ok=True)

    # Load model
    print("Loading model...")
    model = YOLO(model_path)

    # Init tracker
    tracker = ByteTrackBallTracker(
        track_thresh=0.3,
        match_thresh=0.7,
        track_buffer=60,
        frame_rate=30,
    )

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {video_path} ({w}x{h}, {fps:.1f} FPS, {total} frames)")

    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    # Track history for trail visualization
    track_history = {}

    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect
        results = model(frame, conf=conf_thresh, verbose=False)

        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            clss = results[0].boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confs, clss):
                x1, y1, x2, y2 = box
                detections.append(((int(x1), int(y1), int(x2), int(y2)), float(conf), int(cls_id)))

        # Track
        tracks = tracker.update(detections)

        # Draw
        annotated = frame.copy()

        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            tid = track.track_id
            cls_id = track.class_id
            color = COLORS[cls_id % len(COLORS)]

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label
            label = f"ID:{tid} {track.class_name} {track.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
            cv2.putText(annotated, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Trail
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            if tid not in track_history:
                track_history[tid] = []
            track_history[tid].append(center)
            if len(track_history[tid]) > 30:
                track_history[tid] = track_history[tid][-30:]

            # Draw trail
            points = track_history[tid]
            for i in range(1, len(points)):
                thickness = max(1, int(2 * i / len(points)))
                cv2.line(annotated, points[i - 1], points[i], color, thickness)

        # Info bar
        n_active = len(tracks)
        n_total_ids = len(track_history)
        elapsed = time.time() - t0
        current_fps = frame_idx / elapsed if elapsed > 0 else 0

        info = f"Frame {frame_idx}/{total} | FPS: {current_fps:.1f} | Active: {n_active} | Total IDs: {n_total_ids}"
        cv2.putText(annotated, info, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        writer.write(annotated)

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"  Processed {frame_idx}/{total} ({current_fps:.1f} FPS, {n_active} tracks, {n_total_ids} total IDs)")

    cap.release()
    writer.release()

    elapsed = time.time() - t0
    print(f"\nDone: {frame_idx} frames, {len(track_history)} unique track IDs, {elapsed:.1f}s")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
