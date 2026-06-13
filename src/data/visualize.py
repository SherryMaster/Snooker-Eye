"""
Snooker Eye - Dataset Visualization Script
Visualizes sample images with annotations.
"""

import cv2
import numpy as np
from pathlib import Path
import random


# Class names mapping (class_id -> name)
CLASS_NAMES = {
    0: "black",
    1: "blue",
    2: "brown",
    3: "green",
    4: "pink",
    5: "red",
    6: "white",
    7: "yellow",
}

# Colors for each ball (BGR format)
BALL_COLORS = {
    0: (0, 0, 0),        # black
    1: (255, 0, 0),      # blue
    2: (0, 128, 255),    # brown
    3: (0, 255, 0),      # green
    4: (203, 192, 255),  # pink
    5: (0, 0, 255),      # red
    6: (255, 255, 255),  # white
    7: (0, 255, 255),    # yellow
}


def draw_annotations(image: np.ndarray, label_path: Path) -> np.ndarray:
    """Draw bounding box annotations on image."""
    img = image.copy()
    h, w = img.shape[:2]

    if not label_path.exists():
        return img

    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            class_id = int(parts[0])
            x_center = float(parts[1]) * w
            y_center = float(parts[2]) * h
            width = float(parts[3]) * w
            height = float(parts[4]) * h

            # Convert to corner coordinates
            x1 = int(x_center - width / 2)
            y1 = int(y_center - height / 2)
            x2 = int(x_center + width / 2)
            y2 = int(y_center + height / 2)

            # Get color and name
            color = BALL_COLORS.get(class_id, (0, 255, 0))
            name = CLASS_NAMES.get(class_id, f"class_{class_id}")

            # Draw bounding box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # Draw label background
            label = f"{name}"
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)

            # Draw label text
            cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return img


def visualize_samples(dataset_dir: str, num_samples: int = 8, output_path: str = None):
    """
    Visualize random samples from dataset.

    Args:
        dataset_dir: Path to dataset (e.g., data/raw/snooker_ball_detection)
        num_samples: Number of samples to visualize
        output_path: Path to save visualization
    """
    dataset_path = Path(dataset_dir)
    images_dir = dataset_path / "train" / "images"
    labels_dir = dataset_path / "train" / "labels"

    # Get all images
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))

    if not image_files:
        print(f"No images found in {images_dir}")
        return

    # Sample random images
    sampled = random.sample(image_files, min(num_samples, len(image_files)))

    # Create grid
    images_per_row = 4
    rows = (len(sampled) + images_per_row - 1) // images_per_row

    # Load and annotate images
    annotated_images = []
    for img_path in sampled:
        # Load image
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Get corresponding label
        label_path = labels_dir / f"{img_path.stem}.txt"

        # Draw annotations
        annotated = draw_annotations(img, label_path)

        # Resize to fixed size
        annotated = cv2.resize(annotated, (400, 300))
        annotated_images.append(annotated)

    # Create grid
    grid_rows = []
    for i in range(0, len(annotated_images), images_per_row):
        row = annotated_images[i : i + images_per_row]
        # Pad row if needed
        while len(row) < images_per_row:
            row.append(np.zeros((300, 400, 3), dtype=np.uint8))
        grid_rows.append(np.hstack(row))

    grid = np.vstack(grid_rows)

    # Add title
    title = f"Snooker Dataset Samples ({len(image_files)} total images)"
    cv2.putText(grid, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    # Save or display
    if output_path:
        cv2.imwrite(output_path, grid)
        print(f"Saved visualization to {output_path}")
    else:
        cv2.imshow("Dataset Samples", grid)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys

    dataset_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw/snooker_ball_detection"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "results/dataset_samples.jpg"

    # Create output directory
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    visualize_samples(dataset_dir, num_samples=8, output_path=output_path)
