"""
Snooker Eye - Main Experiment Runner
Runs baseline experiments and generates evaluation reports.
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List

import numpy as np
import cv2
import yaml

from models.color_detector import ColorBallDetector, CentroidTracker
from models.yolo_detector import YOLOBallDetector, fine_tune_yolo
from tracking.deep_sort import DeepSORTBallTracker, ByteTrackBallTracker
from evaluation.metrics import (
    compute_detection_metrics,
    compute_tracking_metrics,
    print_detection_report,
    print_tracking_report,
)


def load_config(config_path: str) -> Dict:
    """Load experiment configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def run_color_baseline(
    video_path: str,
    output_path: str,
) -> Dict:
    """
    Run color-based baseline experiment.

    Args:
        video_path: Path to input video
        output_path: Path to save results

    Returns:
        Results dictionary
    """
    print("\n" + "=" * 60)
    print("RUNNING COLOR-BASED BASELINE")
    print("=" * 60)

    # Initialize detector and tracker
    detector = ColorBallDetector()
    tracker = CentroidTracker(max_disappeared=10, max_distance=50)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Frames: {frame_count}")

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Run detection
    all_detections = []
    all_tracks = []
    processing_times = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Detect
        detections = detector.detect_with_nms(frame)
        all_detections.append(detections)

        # Track
        det_tuples = [(d.bbox, d.confidence, d.class_id) for d in detections]
        tracks = tracker.update(det_tuples)
        all_tracks.append(tracks)

        processing_times.append(time.time() - start_time)

        # Draw results
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{det.class_name}: {det.confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        for track_id, track in tracks.items():
            x1, y1, x2, y2 = track.bbox
            cv2.putText(
                frame,
                f"ID: {track_id}",
                (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2,
            )

        out.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{frame_count} frames")

    cap.release()
    out.release()

    # Compute statistics
    avg_fps = 1.0 / np.mean(processing_times) if processing_times else 0
    total_dets = sum(len(d) for d in all_detections)
    avg_dets_per_frame = total_dets / frame_count if frame_count > 0 else 0

    results = {
        "method": "Color-based + Centroid Tracker",
        "video": video_path,
        "frames_processed": frame_count,
        "avg_fps": avg_fps,
        "total_detections": total_dets,
        "avg_detections_per_frame": avg_dets_per_frame,
        "processing_time_ms": np.mean(processing_times) * 1000,
    }

    print(f"\nResults:")
    print(f"  Average FPS: {avg_fps:.2f}")
    print(f"  Total Detections: {total_dets}")
    print(f"  Avg Detections/Frame: {avg_dets_per_frame:.2f}")

    return results


def run_yolo_baseline(
    video_path: str,
    output_path: str,
    model_path: str = None,
    confidence: float = 0.5,
) -> Dict:
    """
    Run YOLOv8 baseline experiment.

    Args:
        video_path: Path to input video
        output_path: Path to save results
        model_path: Path to YOLO model (optional)
        confidence: Confidence threshold

    Returns:
        Results dictionary
    """
    print("\n" + "=" * 60)
    print("RUNNING YOLOv8 BASELINE")
    print("=" * 60)

    # Initialize detector
    detector = YOLOBallDetector(model_path=model_path, confidence_threshold=confidence)

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Frames: {frame_count}")

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Run detection
    all_detections = []
    processing_times = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Detect
        detections = detector.detect(frame)
        all_detections.append(detections)

        processing_times.append(time.time() - start_time)

        # Draw results
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{det.class_name}: {det.confidence:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        out.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{frame_count} frames")

    cap.release()
    out.release()

    # Compute statistics
    avg_fps = 1.0 / np.mean(processing_times) if processing_times else 0
    total_dets = sum(len(d) for d in all_detections)
    avg_dets_per_frame = total_dets / frame_count if frame_count > 0 else 0

    results = {
        "method": "YOLOv8",
        "model": model_path or "yolov8n.pt",
        "confidence": confidence,
        "video": video_path,
        "frames_processed": frame_count,
        "avg_fps": avg_fps,
        "total_detections": total_dets,
        "avg_detections_per_frame": avg_dets_per_frame,
        "processing_time_ms": np.mean(processing_times) * 1000,
    }

    print(f"\nResults:")
    print(f"  Average FPS: {avg_fps:.2f}")
    print(f"  Total Detections: {total_dets}")
    print(f"  Avg Detections/Frame: {avg_dets_per_frame:.2f}")

    return results


def run_tracking_experiment(
    video_path: str,
    output_path: str,
    model_path: str = None,
    tracker_type: str = "deepsort",
) -> Dict:
    """
    Run full detection + tracking experiment.

    Args:
        video_path: Path to input video
        output_path: Path to save results
        model_path: Path to YOLO model (optional)
        tracker_type: 'deepsort' or 'bytetrack'

    Returns:
        Results dictionary
    """
    print("\n" + "=" * 60)
    print(f"RUNNING TRACKING EXPERIMENT ({tracker_type.upper()})")
    print("=" * 60)

    # Initialize detector
    detector = YOLOBallDetector(model_path=model_path, confidence_threshold=0.5)

    # Initialize tracker
    if tracker_type == "deepsort":
        tracker = DeepSORTBallTracker()
    else:
        tracker = ByteTrackBallTracker()

    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Video: {video_path}")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Frames: {frame_count}")

    # Setup video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Run tracking
    all_tracks = []
    processing_times = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Detect
        detections = detector.detect(frame)
        det_tuples = [(d.bbox, d.confidence, d.class_id) for d in detections]

        # Track
        tracks = tracker.update(det_tuples, frame=frame)
        all_tracks.append(tracks)

        processing_times.append(time.time() - start_time)

        # Draw results
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 128), (0, 128, 128),
        ]

        for track in tracks:
            x1, y1, x2, y2 = track.bbox
            color = colors[track.track_id % len(colors)]

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                f"ID:{track.track_id} {track.class_name}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        out.write(frame)
        frame_idx += 1

        if frame_idx % 100 == 0:
            print(f"Processed {frame_idx}/{frame_count} frames")

    cap.release()
    out.release()

    # Compute statistics
    avg_fps = 1.0 / np.mean(processing_times) if processing_times else 0
    unique_tracks = set()
    for tracks in all_tracks:
        for track in tracks:
            unique_tracks.add(track.track_id)

    results = {
        "method": f"YOLOv8 + {tracker_type}",
        "tracker": tracker_type,
        "video": video_path,
        "frames_processed": frame_count,
        "avg_fps": avg_fps,
        "unique_tracks": len(unique_tracks),
        "processing_time_ms": np.mean(processing_times) * 1000,
    }

    print(f"\nResults:")
    print(f"  Average FPS: {avg_fps:.2f}")
    print(f"  Unique Tracks: {len(unique_tracks)}")

    return results


def save_results(results: List[Dict], output_path: str) -> None:
    """Save experiment results to JSON."""
    output = {
        "timestamp": datetime.now().isoformat(),
        "experiments": results,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nResults saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Snooker Eye Experiments")
    parser.add_argument("--config", default="configs/experiment.yaml", help="Config file")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument(
        "--experiment",
        choices=["color", "yolo", "tracking", "all"],
        default="all",
        help="Experiment to run",
    )
    parser.add_argument("--model", help="YOLO model path")
    parser.add_argument("--tracker", choices=["deepsort", "bytetrack"], default="deepsort")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    # Run experiments
    if args.experiment in ["color", "all"]:
        color_results = run_color_baseline(
            args.video,
            str(output_dir / "color_baseline.mp4"),
        )
        results.append(color_results)

    if args.experiment in ["yolo", "all"]:
        yolo_results = run_yolo_baseline(
            args.video,
            str(output_dir / "yolo_baseline.mp4"),
            model_path=args.model,
        )
        results.append(yolo_results)

    if args.experiment in ["tracking", "all"]:
        tracking_results = run_tracking_experiment(
            args.video,
            str(output_dir / f"tracking_{args.tracker}.mp4"),
            model_path=args.model,
            tracker_type=args.tracker,
        )
        results.append(tracking_results)

    # Save results
    save_results(results, str(output_dir / "experiment_results.json"))


if __name__ == "__main__":
    main()
