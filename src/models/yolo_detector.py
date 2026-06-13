"""
Snooker Eye - YOLOv8 Ball Detection Wrapper
Provides interface to YOLOv8 for ball detection.
"""

import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None


@dataclass
class YOLODetection:
    """Single YOLO detection."""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str


class YOLOBallDetector:
    """YOLOv8-based ball detector."""

    # Class names for snooker balls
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
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.5,
        device: str = "auto",
    ):
        """
        Initialize YOLO detector.

        Args:
            model_path: Path to YOLO model weights. If None, uses pretrained YOLOv8n.
            confidence_threshold: Minimum confidence for detections
            device: Device to run inference on ('cpu', 'cuda', 'auto')
        """
        if YOLO is None:
            raise ImportError("ultralytics package not installed. Run: pip install ultralytics")

        self.confidence_threshold = confidence_threshold
        self.device = device

        # Load model
        if model_path and Path(model_path).exists():
            self.model = YOLO(model_path)
            print(f"Loaded model from {model_path}")
        else:
            self.model = YOLO("yolov8n.pt")
            print("Using pretrained YOLOv8n (will need fine-tuning for snooker)")

    def detect(
        self,
        frame: np.ndarray,
        imgsz: int = 640,
    ) -> List[YOLODetection]:
        """
        Detect balls in a frame.

        Args:
            frame: BGR image
            imgsz: Input image size

        Returns:
            List of detections
        """
        results = self.model(
            frame,
            imgsz=imgsz,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(boxes, confidences, class_ids):
                x1, y1, x2, y2 = box.astype(int)

                # Map class ID to class name
                if cls_id < len(self.CLASS_NAMES):
                    class_name = self.CLASS_NAMES[cls_id]
                else:
                    class_name = f"class-{cls_id}"

                detections.append(
                    YOLODetection(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        confidence=float(conf),
                        class_id=int(cls_id),
                        class_name=class_name,
                    )
                )

        return detections

    def detect_batch(
        self,
        frames: List[np.ndarray],
        imgsz: int = 640,
    ) -> List[List[YOLODetection]]:
        """
        Detect balls in multiple frames.

        Args:
            frames: List of BGR images
            imgsz: Input image size

        Returns:
            List of detection lists
        """
        results = self.model(
            frames,
            imgsz=imgsz,
            conf=self.confidence_threshold,
            device=self.device,
            verbose=False,
        )

        all_detections = []

        for result in results:
            detections = []
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls_id in zip(boxes, confidences, class_ids):
                    x1, y1, x2, y2 = box.astype(int)
                    if cls_id < len(self.CLASS_NAMES):
                        class_name = self.CLASS_NAMES[cls_id]
                    else:
                        class_name = f"class-{cls_id}"

                    detections.append(
                        YOLODetection(
                            bbox=(int(x1), int(y1), int(x2), int(y2)),
                            confidence=float(conf),
                            class_id=int(cls_id),
                            class_name=class_name,
                        )
                    )
            all_detections.append(detections)

        return all_detections


def fine_tune_yolo(
    dataset_yaml: str,
    epochs: int = 100,
    batch_size: int = 16,
    imgsz: int = 640,
    model_size: str = "n",
    seed: int = 42,
) -> str:
    """
    Fine-tune YOLOv8 on snooker dataset.

    Args:
        dataset_yaml: Path to dataset YAML file
        epochs: Number of training epochs
        batch_size: Batch size
        imgsz: Input image size
        model_size: YOLOv8 model size (n, s, m, l, x)
        seed: Random seed

    Returns:
        Path to fine-tuned model
    """
    if YOLO is None:
        raise ImportError("ultralytics package not installed")

    # Load base model
    model = YOLO(f"yolov8{model_size}.pt")

    # Train
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        seed=seed,
        project="runs/detect",
        name="snooker_eye",
    )

    # Return path to best model
    best_model_path = Path("runs/detect/snooker_eye/weights/best.pt")
    print(f"Fine-tuned model saved to {best_model_path}")
    return str(best_model_path)


if __name__ == "__main__":
    import cv2

    # Example usage
    detector = YOLOBallDetector()

    # Create a test frame
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Detect
    detections = detector.detect(frame)
    print(f"Detected {len(detections)} balls")

    for det in detections:
        print(f"  {det.class_name}: {det.confidence:.2f} at {det.bbox}")
