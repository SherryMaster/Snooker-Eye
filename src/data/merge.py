"""
Snooker Eye - Dataset Merge Script
Merges multiple datasets and normalizes class names.
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Tuple
import hashlib
from collections import defaultdict


# Class name mapping (original -> normalized)
CLASS_MAPPING = {
    "black-ball": "ball-black",
    "blue-ball": "ball-blue",
    "brown-ball": "ball-brown",
    "green-ball": "ball-green",
    "pink-ball": "ball-pink",
    "red-ball": "ball-red",
    "white-ball": "ball-white",
    "yellow-ball": "ball-yellow",
    "r": "ball-red",
    "black": "ball-black",
    "blue": "ball-blue",
    "brown": "ball-brown",
    "green": "ball-green",
    "pink": "ball-pink",
    "red": "ball-red",
    "white": "ball-white",
    "yellow": "ball-yellow",
}

# Normalized class names to class IDs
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
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}


def compute_file_hash(file_path: Path) -> str:
    """Compute MD5 hash of a file for deduplication."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize_class_name(class_name: str) -> str:
    """Normalize a class name using the mapping."""
    return CLASS_MAPPING.get(class_name.lower(), f"ball-{class_name.lower()}")


def convert_yolo_annotation(
    line: str, class_mapping: Dict[str, int]
) -> Tuple[str, bool]:
    """
    Convert a YOLO annotation line to normalized format.

    Args:
        line: Original YOLO annotation line
        class_mapping: Mapping from class names to IDs

    Returns:
        Tuple of (converted line, success)
    """
    parts = line.strip().split()
    if len(parts) < 5:
        return "", False

    # Extract class name (first element)
    original_class = parts[0]

    # Normalize class name
    normalized_class = normalize_class_name(original_class)

    # Map to class ID
    if normalized_class not in class_mapping:
        return "", False

    class_id = class_mapping[normalized_class]

    # Reconstruct line with class ID
    converted = " ".join([str(class_id)] + parts[1:])
    return converted, True


def merge_datasets(
    input_dirs: List[str],
    output_dir: str,
    class_mapping: Dict[str, int] = CLASS_TO_ID,
) -> Dict[str, int]:
    """
    Merge multiple datasets into a single dataset.

    Args:
        input_dirs: List of input dataset directories
        output_dir: Output directory for merged dataset
        class_mapping: Mapping from class names to IDs

    Returns:
        Statistics dictionary
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create subdirectories
    for split in ["train", "val", "test"]:
        (output_path / split / "images").mkdir(parents=True, exist_ok=True)
        (output_path / split / "labels").mkdir(parents=True, exist_ok=True)

    # Track statistics
    stats = {
        "total_images": 0,
        "total_annotations": 0,
        "duplicates_removed": 0,
        "class_counts": defaultdict(int),
        "failed_conversions": 0,
    }

    # Hash set for deduplication
    image_hashes = set()

    # Process each input directory
    for input_dir in input_dirs:
        input_path = Path(input_dir)
        if not input_path.exists():
            print(f"Warning: {input_dir} does not exist, skipping.")
            continue

        # Find images and labels
        images_dir = input_path / "train" / "images"
        labels_dir = input_path / "train" / "labels"

        if not images_dir.exists():
            # Try alternative structure
            images_dir = input_path / "images"
            labels_dir = input_path / "labels"

        if not images_dir.exists():
            print(f"Warning: No images found in {input_dir}, skipping.")
            continue

        # Process each image
        for image_file in images_dir.glob("*"):
            if image_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
                continue

            # Compute hash for deduplication
            image_hash = compute_file_hash(image_file)
            if image_hash in image_hashes:
                stats["duplicates_removed"] += 1
                continue

            image_hashes.add(image_hash)

            # Find corresponding label file
            label_file = labels_dir / f"{image_file.stem}.txt"
            if not label_file.exists():
                continue

            # Convert annotations
            converted_lines = []
            with open(label_file, "r") as f:
                for line in f:
                    converted, success = convert_yolo_annotation(line, class_mapping)
                    if success:
                        converted_lines.append(converted)
                        # Update class count
                        class_id = int(converted.split()[0])
                        stats["class_counts"][CLASS_NAMES[class_id]] += 1
                    else:
                        stats["failed_conversions"] += 1

            if not converted_lines:
                continue

            # Copy image and converted labels to output
            # For now, use train split (can be split later)
            output_image = output_path / "train" / "images" / image_file.name
            output_label = output_path / "train" / "labels" / f"{image_file.stem}.txt"

            shutil.copy2(image_file, output_image)
            with open(output_label, "w") as f:
                f.write("\n".join(converted_lines))

            stats["total_images"] += 1
            stats["total_annotations"] += len(converted_lines)

    return stats


def create_dataset_yaml(output_dir: str, class_names: List[str] = CLASS_NAMES) -> None:
    """Create a YOLO dataset YAML file."""
    yaml_content = f"""# Snooker Eye Dataset Configuration
# Generated by merge.py

path: {output_dir}
train: train/images
val: val/images
test: test/images

# Classes
nc: {len(class_names)}
names: {class_names}
"""
    yaml_path = Path(output_dir) / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"Created dataset.yaml at {yaml_path}")


if __name__ == "__main__":
    # Example usage
    input_dirs = [
        "data/raw/snooker_ball_detection",
        "data/raw/snooker_supplementary",
    ]

    output_dir = "data/merged"

    print("Merging datasets...")
    stats = merge_datasets(input_dirs, output_dir)

    print(f"\nMerge Statistics:")
    print(f"  Total images: {stats['total_images']}")
    print(f"  Total annotations: {stats['total_annotations']}")
    print(f"  Duplicates removed: {stats['duplicates_removed']}")
    print(f"  Failed conversions: {stats['failed_conversions']}")
    print(f"\nClass distribution:")
    for class_name, count in sorted(stats["class_counts"].items()):
        print(f"  {class_name}: {count}")

    # Create dataset YAML
    create_dataset_yaml(output_dir)
