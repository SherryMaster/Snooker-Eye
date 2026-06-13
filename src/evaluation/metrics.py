"""
Snooker Eye - Evaluation Metrics
Implements detection and tracking metrics for snooker ball detection.
"""

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class DetectionMetrics:
    """Container for detection metrics."""
    mAP50: float
    mAP50_95: float
    precision: float
    recall: float
    f1: float
    class_ap: Dict[str, float]


@dataclass
class TrackingMetrics:
    """Container for tracking metrics."""
    MOTA: float
    IDF1: float
    HOTA: float
    id_switches: int
    fragmentation: int


def compute_iou(bbox1: Tuple[int, int, int, int], bbox2: Tuple[int, int, int, int]) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes.

    Args:
        bbox1: (x1, y1, x2, y2) format
        bbox2: (x1, y1, x2, y2) format

    Returns:
        IoU value (0-1)
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2

    # Intersection coordinates
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)

    # Handle no intersection
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0

    # Compute areas
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def compute_ap(
    predictions: List[Tuple[float, bool]],
    total_positives: int,
) -> float:
    """
    Compute Average Precision (AP) for a single class.

    Args:
        predictions: List of (confidence, is_correct) sorted by confidence descending
        total_positives: Total number of ground truth positives

    Returns:
        AP value
    """
    if total_positives == 0:
        return 0.0

    tp_cumsum = 0
    fp_cumsum = 0
    precisions = []
    recalls = []

    for conf, is_correct in predictions:
        if is_correct:
            tp_cumsum += 1
        else:
            fp_cumsum += 1

        precision = tp_cumsum / (tp_cumsum + fp_cumsum)
        recall = tp_cumsum / total_positives

        precisions.append(precision)
        recalls.append(recall)

    # Compute AP using 11-point interpolation
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        prec_at_recall = [p for p, r in zip(precisions, recalls) if r >= t]
        if prec_at_recall:
            ap += max(prec_at_recall) / 11.0

    return ap


def compute_detection_metrics(
    ground_truth: List[Dict],
    predictions: List[Dict],
    iou_threshold: float = 0.5,
    class_names: List[str] = None,
) -> DetectionMetrics:
    """
    Compute detection metrics.

    Args:
        ground_truth: List of {bbox, class_name, image_id}
        predictions: List of {bbox, class_name, confidence, image_id}
        iou_threshold: IoU threshold for matching
        class_names: List of class names for per-class AP

    Returns:
        DetectionMetrics object
    """
    if class_names is None:
        class_names = list(set(g["class_name"] for g in ground_truth))

    # Group by image
    gt_by_image = defaultdict(list)
    pred_by_image = defaultdict(list)

    for gt in ground_truth:
        gt_by_image[gt["image_id"]].append(gt)

    for pred in predictions:
        pred_by_image[pred["image_id"]].append(pred)

    # Compute per-class AP
    class_ap = {}
    all_tp = 0
    all_fp = 0
    all_fn = 0

    for class_name in class_names:
        # Collect predictions for this class
        class_predictions = []
        class_total_positives = 0

        for image_id in gt_by_image:
            # Get ground truth for this class
            gt_class = [g for g in gt_by_image[image_id] if g["class_name"] == class_name]
            class_total_positives += len(gt_class)

            # Get predictions for this class
            pred_class = [p for p in pred_by_image.get(image_id, []) if p["class_name"] == class_name]

            # Match predictions to ground truth
            matched_gt = set()
            for pred in sorted(pred_class, key=lambda x: x["confidence"], reverse=True):
                best_iou = 0
                best_gt_idx = -1

                for idx, gt in enumerate(gt_class):
                    if idx in matched_gt:
                        continue
                    iou = compute_iou(pred["bbox"], gt["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = idx

                if best_iou >= iou_threshold and best_gt_idx >= 0:
                    matched_gt.add(best_gt_idx)
                    class_predictions.append((pred["confidence"], True))
                else:
                    class_predictions.append((pred["confidence"], False))

                # Count TP/FP/FN
                if best_iou >= iou_threshold:
                    all_tp += 1
                else:
                    all_fp += 1

            # Count false negatives
            all_fn += len(gt_class) - len(matched_gt)

        # Sort predictions by confidence
        class_predictions.sort(key=lambda x: x[0], reverse=True)

        # Compute AP
        class_ap[class_name] = compute_ap(class_predictions, class_total_positives)

    # Compute overall metrics
    mAP50 = np.mean(list(class_ap.values()))

    precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0
    recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return DetectionMetrics(
        mAP50=mAP50,
        mAP50_95=mAP50,  # Simplified; would need multiple IoU thresholds
        precision=precision,
        recall=recall,
        f1=f1,
        class_ap=class_ap,
    )


def compute_tracking_metrics(
    ground_truth_tracks: Dict[int, List[Tuple[int, Tuple]]],
    predicted_tracks: Dict[int, List[Tuple[int, Tuple]]],
    iou_threshold: float = 0.5,
) -> TrackingMetrics:
    """
    Compute tracking metrics (MOTA, IDF1, HOTA).

    Args:
        ground_truth_tracks: Dict mapping track_id to list of (frame_idx, bbox)
        predicted_tracks: Dict mapping track_id to list of (frame_idx, bbox)
        iou_threshold: IoU threshold for matching

    Returns:
        TrackingMetrics object
    """
    # Collect all frames
    all_frames = set()
    for track_id, frames in ground_truth_tracks.items():
        for frame_idx, _ in frames:
            all_frames.add(frame_idx)
    for track_id, frames in predicted_tracks.items():
        for frame_idx, _ in frames:
            all_frames.add(frame_idx)

    total_gt = 0
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_id_switches = 0
    total_fragmentation = 0

    prev_matches = {}  # frame_idx -> {pred_id: gt_id}

    for frame_idx in sorted(all_frames):
        # Get ground truth and predictions for this frame
        gt_this_frame = {}
        for track_id, frames in ground_truth_tracks.items():
            for f_idx, bbox in frames:
                if f_idx == frame_idx:
                    gt_this_frame[track_id] = bbox
                    break

        pred_this_frame = {}
        for track_id, frames in predicted_tracks.items():
            for f_idx, bbox in frames:
                if f_idx == frame_idx:
                    pred_this_frame[track_id] = bbox
                    break

        total_gt += len(gt_this_frame)

        # Match predictions to ground truth
        matched_gt = set()
        matched_pred = set()

        for pred_id, pred_bbox in pred_this_frame.items():
            best_iou = 0
            best_gt_id = -1

            for gt_id, gt_bbox in gt_this_frame.items():
                if gt_id in matched_gt:
                    continue
                iou = compute_iou(pred_bbox, gt_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_id = gt_id

            if best_iou >= iou_threshold and best_gt_id >= 0:
                matched_gt.add(best_gt_id)
                matched_pred.add(pred_id)
                total_tp += 1

                # Check for ID switch
                if frame_idx in prev_matches and pred_id in prev_matches[frame_idx]:
                    prev_gt = prev_matches[frame_idx][pred_id]
                    if prev_gt != best_gt_id:
                        total_id_switches += 1
            else:
                total_fp += 1

        total_fn += len(gt_this_frame) - len(matched_gt)

        # Update previous matches
        prev_matches[frame_idx] = {}
        for pred_id, gt_id in zip(matched_pred, matched_gt):
            prev_matches[frame_idx][pred_id] = gt_id

    # Compute MOTA
    mota = 1 - (total_fn + total_fp + total_id_switches) / total_gt if total_gt > 0 else 0

    # Compute IDF1 (simplified)
    idf1 = total_tp / (total_tp + 0.5 * total_fn + 0.5 * total_fp) if (total_tp + total_fn + total_fp) > 0 else 0

    # HOTA (simplified as average of detection and association)
    hota = np.sqrt(mota * idf1) if mota >= 0 and idf1 >= 0 else 0

    return TrackingMetrics(
        MOTA=max(0, mota),
        IDF1=max(0, idf1),
        HOTA=max(0, hota),
        id_switches=total_id_switches,
        fragmentation=total_fragmentation,
    )


def print_detection_report(metrics: DetectionMetrics) -> None:
    """Print formatted detection metrics report."""
    print("\n" + "=" * 50)
    print("DETECTION METRICS REPORT")
    print("=" * 50)
    print(f"mAP@50:      {metrics.mAP50:.4f} ({metrics.mAP50*100:.2f}%)")
    print(f"Precision:   {metrics.precision:.4f} ({metrics.precision*100:.2f}%)")
    print(f"Recall:      {metrics.recall:.4f} ({metrics.recall*100:.2f}%)")
    print(f"F1-Score:    {metrics.f1:.4f} ({metrics.f1*100:.2f}%)")
    print("\nClass-wise AP:")
    for class_name, ap in sorted(metrics.class_ap.items()):
        print(f"  {class_name}: {ap:.4f} ({ap*100:.2f}%)")


def print_tracking_report(metrics: TrackingMetrics) -> None:
    """Print formatted tracking metrics report."""
    print("\n" + "=" * 50)
    print("TRACKING METRICS REPORT")
    print("=" * 50)
    print(f"MOTA:        {metrics.MOTA:.4f} ({metrics.MOTA*100:.2f}%)")
    print(f"IDF1:        {metrics.IDF1:.4f} ({metrics.IDF1*100:.2f}%)")
    print(f"HOTA:        {metrics.HOTA:.4f} ({metrics.HOTA*100:.2f}%)")
    print(f"ID Switches: {metrics.id_switches}")
    print(f"Fragmentation: {metrics.fragmentation}")
