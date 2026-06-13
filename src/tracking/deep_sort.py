"""
Snooker Eye - Deep SORT Tracker Wrapper
Provides interface to Deep SORT for multi-object tracking.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
from collections import defaultdict

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
except ImportError:
    DeepSort = None


@dataclass
class Track:
    """Single tracked object."""
    track_id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    class_name: str
    class_id: int
    confidence: float


class DeepSORTBallTracker:
    """Deep SORT-based ball tracker."""

    CLASS_NAMES = [
        "ball-black",
        "ball-blue",
        "ball-brown",
        "ball-green",
        "ball-pink",
        "ball-red",
        "ball-white",
        "ball-yellow",
    ]

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 3,
        max_iou_distance: float = 0.7,
        max_cosine_distance: float = 0.2,
        nn_budget: Optional[int] = 100,
    ):
        """
        Initialize Deep SORT tracker.

        Args:
            max_age: Maximum frames to keep track alive without detection
            n_init: Number of frames before track is confirmed
            max_iou_distance: Maximum IoU distance for matching
            max_cosine_distance: Maximum cosine distance for appearance matching
            nn_budget: Maximum number of samples in appearance descriptor gallery
        """
        if DeepSort is None:
            raise ImportError(
                "deep-sort-realtime package not installed. "
                "Run: pip install deep-sort-realtime"
            )

        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
            max_cosine_distance=max_cosine_distance,
            nn_budget=nn_budget,
        )

        self.tracks: Dict[int, Track] = {}

    def update(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], float, int]],
        frame: Optional[np.ndarray] = None,
    ) -> List[Track]:
        """
        Update tracker with new detections.

        Args:
            detections: List of (bbox, confidence, class_id) tuples
            frame: Current frame (optional, for appearance features)

        Returns:
            List of active tracks
        """
        # Convert to Deep SORT format
        # Format: ([left, top, w, h], confidence, class)
        deepsort_detections = []
        for bbox, conf, cls_id in detections:
            x1, y1, x2, y2 = bbox
            w = x2 - x1
            h = y2 - y1
            deepsort_detections.append(([x1, y1, w, h], conf, cls_id))

        # Update tracker
        raw_tracks = self.tracker.update_tracks(deepsort_detections, frame=frame)

        # Convert to Track objects
        self.tracks.clear()
        active_tracks = []

        for raw_track in raw_tracks:
            if not raw_track.is_confirmed():
                continue

            track_id = raw_track.track_id
            ltrb = raw_track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            # Get class from detection
            if raw_track.get_det_class() is not None:
                cls_id = raw_track.get_det_class()
            else:
                cls_id = 0  # Default

            if cls_id < len(self.CLASS_NAMES):
                class_name = self.CLASS_NAMES[cls_id]
            else:
                class_name = f"class-{cls_id}"

            track = Track(
                track_id=track_id,
                bbox=(x1, y1, x2, y2),
                class_name=class_name,
                class_id=cls_id,
                confidence=raw_track.get_det_conf() or 0.0,
            )

            self.tracks[track_id] = track
            active_tracks.append(track)

        return active_tracks

    def get_track_history(self) -> Dict[int, List[Tuple[int, int, int, int]]]:
        """
        Get tracking history for all objects.

        Returns:
            Dictionary mapping track_id to list of bboxes
        """
        # This would need to be maintained across frames
        # For now, return current tracks
        return {tid: [t.bbox] for tid, t in self.tracks.items()}


class ByteTrackBallTracker:
    """
    ByteTrack-based ball tracker.
    ByteTrack associates every detection box instead of
    only high confidence ones.
    """

    CLASS_NAMES = [
        "ball-black",
        "ball-blue",
        "ball-brown",
        "ball-green",
        "ball-pink",
        "ball-red",
        "ball-white",
        "ball-yellow",
    ]

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        frame_rate: int = 30,
    ):
        """
        Initialize ByteTrack tracker.

        Args:
            track_thresh: High confidence threshold
            match_thresh: Matching threshold
            track_buffer: Number of frames to keep lost tracks
            frame_rate: Video frame rate
        """
        # ByteTrack implementation
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.frame_rate = frame_rate

        # Simple ByteTrack implementation
        self.tracks: Dict[int, Dict] = {}
        self.next_id = 0
        self.frame_count = 0

        # Kalman filter parameters
        self.dt = 1.0 / frame_rate
        self.process_noise = 1.0
        self.measurement_noise = 10.0

    def _kalman_predict(self, state: np.ndarray, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simple Kalman filter prediction step."""
        F = np.eye(6)
        F[0, 2] = self.dt
        F[1, 3] = self.dt
        F[2, 4] = self.dt
        F[3, 5] = self.dt

        Q = np.eye(6) * self.process_noise

        state_pred = F @ state
        P_pred = F @ P @ F.T + Q

        return state_pred, P_pred

    def _kalman_update(
        self, state: np.ndarray, P: np.ndarray, measurement: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Simple Kalman filter update step."""
        H = np.zeros((4, 6))
        H[0, 0] = 1
        H[1, 1] = 1
        H[2, 0] = 1
        H[3, 1] = 1
        H[0, 2] = 1
        H[1, 3] = 1
        H[2, 2] = 1
        H[3, 3] = 1

        R = np.eye(4) * self.measurement_noise

        y = measurement - H @ state
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)

        state_upd = state + K @ y
        P_upd = (np.eye(6) - K @ H) @ P

        return state_upd, P_upd

    def update(
        self,
        detections: List[Tuple[Tuple[int, int, int, int], float, int]],
    ) -> List[Track]:
        """
        Update tracker with new detections.

        Args:
            detections: List of (bbox, confidence, class_id) tuples

        Returns:
            List of active tracks
        """
        self.frame_count += 1

        # Separate high and low confidence detections
        high_conf_dets = [(d, c, i) for d, c, i in detections if c >= self.track_thresh]
        low_conf_dets = [(d, c, i) for d, c, i in detections if c < self.track_thresh]

        # Simple greedy matching for high confidence
        matched = []
        unmatched_dets = list(range(len(high_conf_dets)))
        unmatched_tracks = list(self.tracks.keys())

        # IoU matching
        for det_idx in unmatched_dets[:]:
            det_bbox = high_conf_dets[det_idx][0]
            best_iou = 0
            best_track = None

            for track_id in unmatched_tracks:
                track_bbox = self.tracks[track_id]["bbox"]
                iou = self._compute_iou(det_bbox, track_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_track = track_id

            if best_track is not None and best_iou > self.match_thresh:
                matched.append((det_idx, best_track))
                unmatched_dets.remove(det_idx)
                unmatched_tracks.remove(best_track)

        # Update matched tracks
        for det_idx, track_id in matched:
            det_bbox, conf, cls_id = high_conf_dets[det_idx]
            self.tracks[track_id]["bbox"] = det_bbox
            self.tracks[track_id]["confidence"] = conf
            self.tracks[track_id]["class_id"] = cls_id
            self.tracks[track_id]["age"] = 0

        # Create new tracks for unmatched high conf detections
        for det_idx in unmatched_dets:
            det_bbox, conf, cls_id = high_conf_dets[det_idx]
            self.tracks[self.next_id] = {
                "bbox": det_bbox,
                "confidence": conf,
                "class_id": cls_id,
                "age": 0,
                "hits": 1,
            }
            self.next_id += 1

        # Age all tracks
        for track_id in list(self.tracks.keys()):
            self.tracks[track_id]["age"] += 1
            if self.tracks[track_id]["age"] > 30:  # track_buffer
                del self.tracks[track_id]

        # Convert to Track objects
        result_tracks = []
        for track_id, track_data in self.tracks.items():
            cls_id = track_data["class_id"]
            if cls_id < len(self.CLASS_NAMES):
                class_name = self.CLASS_NAMES[cls_id]
            else:
                class_name = f"class-{cls_id}"

            result_tracks.append(
                Track(
                    track_id=track_id,
                    bbox=track_data["bbox"],
                    class_name=class_name,
                    class_id=cls_id,
                    confidence=track_data["confidence"],
                )
            )

        return result_tracks

    def _compute_iou(self, bbox1: Tuple, bbox2: Tuple) -> float:
        """Compute IoU between two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2

        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # Union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0
