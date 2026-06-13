"""
Snooker Eye - Simple Baseline: Color-Based Ball Detection
Uses HSV color space thresholding for ball detection.
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class Detection:
    """Single ball detection."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_name: str
    class_id: int


# HSV color ranges for snooker balls
# Format: (lower_hsv, upper_hsv, class_name, class_id)
BALL_COLORS = [
    # Red ball (high saturation, red hue)
    ((0, 100, 100), (10, 255, 255), "ball-red", 5),
    ((160, 100, 100), (180, 255, 255), "ball-red", 5),
    # White ball (low saturation, high value)
    ((0, 0, 200), (180, 30, 255), "ball-white", 6),
    # Yellow ball
    ((20, 100, 100), (35, 255, 255), "ball-yellow", 7),
    # Green ball
    ((35, 100, 100), (85, 255, 255), "ball-green", 3),
    # Brown ball
    ((10, 100, 50), (20, 255, 200), "ball-brown", 2),
    # Blue ball
    ((100, 100, 100), (130, 255, 255), "ball-blue", 1),
    # Pink ball
    ((140, 50, 150), (170, 255, 255), "ball-pink", 4),
    # Black ball (low value)
    ((0, 0, 0), (180, 255, 50), "ball-black", 0),
]


class ColorBallDetector:
    """Color-based ball detector using HSV thresholding."""

    def __init__(
        self,
        min_ball_area: int = 100,
        max_ball_area: int = 10000,
        morph_kernel_size: int = 5,
    ):
        """
        Initialize detector.

        Args:
            min_ball_area: Minimum contour area to consider as ball
            max_ball_area: Maximum contour area to consider as ball
            morph_kernel_size: Morphological operation kernel size
        """
        self.min_ball_area = min_ball_area
        self.max_ball_area = max_ball_area
        self.morph_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size)
        )

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect balls in a frame.

        Args:
            frame: BGR image

        Returns:
            List of detections
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        detections = []

        for lower_hsv, upper_hsv, class_name, class_id in BALL_COLORS:
            # Create mask
            mask = cv2.inRange(hsv, np.array(lower_hsv), np.array(upper_hsv))

            # Morphological operations
            mask = cv2.erode(mask, self.morph_kernel, iterations=1)
            mask = cv2.dilate(mask, self.morph_kernel, iterations=1)

            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for contour in contours:
                area = cv2.contourArea(contour)

                # Filter by area
                if area < self.min_ball_area or area > self.max_ball_area:
                    continue

                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                bbox = (x, y, x + w, y + h)

                # Calculate confidence based on area ratio
                # Assuming circular ball, area should be ~pi*r^2
                expected_area = np.pi * (min(w, h) / 2) ** 2
                confidence = min(area / expected_area, 1.0) if expected_area > 0 else 0

                detections.append(
                    Detection(
                        bbox=bbox,
                        confidence=confidence,
                        class_name=class_name,
                        class_id=class_id,
                    )
                )

        return detections

    def detect_with_nms(
        self, frame: np.ndarray, nms_threshold: float = 0.3
    ) -> List[Detection]:
        """
        Detect balls with Non-Maximum Suppression.

        Args:
            frame: BGR image
            nms_threshold: NMS IoU threshold

        Returns:
            Filtered detections
        """
        detections = self.detect(frame)

        if not detections:
            return []

        # Apply NMS per class
        filtered = []
        for class_id in range(8):  # 8 ball classes
            class_dets = [d for d in detections if d.class_id == class_id]
            if not class_dets:
                continue

            # Convert to format for cv2.dnn.NMSBoxes
            boxes = [[d.bbox[0], d.bbox[1], d.bbox[2] - d.bbox[0], d.bbox[3] - d.bbox[1]] for d in class_dets]
            scores = [d.confidence for d in class_dets]

            # Apply NMS
            indices = cv2.dnn.NMSBoxes(boxes, scores, 0.5, nms_threshold)

            if len(indices) > 0:
                for i in indices.flatten():
                    filtered.append(class_dets[i])

        return filtered


class CentroidTracker:
    """Simple centroid-based tracker."""

    def __init__(self, max_disappeared: int = 10, max_distance: float = 50):
        """
        Initialize tracker.

        Args:
            max_disappeared: Max frames before removing object
            max_distance: Max distance for matching
        """
        self.next_object_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def update(self, detections: List[Detection]) -> Dict[int, Detection]:
        """
        Update tracker with new detections.

        Args:
            detections: List of current detections

        Returns:
            Dictionary of tracked objects
        """
        # If no detections, mark existing objects as disappeared
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    del self.objects[object_id]
                    del self.disappeared[object_id]
            return self.objects

        # Get centroids of current detections
        input_centroids = []
        for det in detections:
            cx = (det.bbox[0] + det.bbox[2]) // 2
            cy = (det.bbox[1] + det.bbox[3]) // 2
            input_centroids.append((cx, cy))

        # If no existing objects, register all detections
        if len(self.objects) == 0:
            for i, det in enumerate(detections):
                self.objects[self.next_object_id] = det
                self.disappeared[self.next_object_id] = 0
                self.next_object_id += 1
            return self.objects

        # Match existing objects to new detections
        object_ids = list(self.objects.keys())
        object_centroids = []
        for oid in object_ids:
            det = self.objects[oid]
            cx = (det.bbox[0] + det.bbox[2]) // 2
            cy = (det.bbox[1] + det.bbox[3]) // 2
            object_centroids.append((cx, cy))

        # Compute distance matrix
        D = np.zeros((len(object_centroids), len(input_centroids)))
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = np.sqrt((oc[0] - ic[0]) ** 2 + (oc[1] - ic[1]) ** 2)

        # Match using greedy approach
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            if D[row, col] > self.max_distance:
                continue

            # Match found
            object_id = object_ids[row]
            self.objects[object_id] = detections[col]
            self.disappeared[object_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing objects
        for row in range(len(object_centroids)):
            if row not in used_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    del self.objects[object_id]
                    del self.disappeared[object_id]

        # Register unmatched detections
        for col in range(len(input_centroids)):
            if col not in used_cols:
                self.objects[self.next_object_id] = detections[col]
                self.disappeared[self.next_object_id] = 0
                self.next_object_id += 1

        return self.objects


if __name__ == "__main__":
    # Example usage
    detector = ColorBallDetector()
    tracker = CentroidTracker()

    # Create a test frame (blank)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Detect
    detections = detector.detect(frame)
    print(f"Detected {len(detections)} balls")

    # Track
    tracked = tracker.update(detections)
    print(f"Tracking {len(tracked)} objects")
