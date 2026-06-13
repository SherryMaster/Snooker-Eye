"""
Snooker Eye - Dataset Split Script
Creates stratified train/val/test splits.
"""

import os
import shutil
import random
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict
import argparse


def get_image_label_pairs(images_dir: Path, labels_dir: Path) -> List[Tuple[Path, Path]]:
    """Get matching image-label pairs."""
    pairs = []
    for image_file in images_dir.glob("*"):
        if image_file.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp"]:
            continue

        label_file = labels_dir / f"{image_file.stem}.txt"
        if label_file.exists():
            pairs.append((image_file, label_file))

    return pairs


def get_primary_class(label_file: Path) -> str:
    """Get the primary class from a label file (first annotation)."""
    with open(label_file, "r") as f:
        first_line = f.readline().strip()
        if first_line:
            return first_line.split()[0]
    return "unknown"


def stratified_split(
    pairs: List[Tuple[Path, Path]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Tuple[Path, Path]]]:
    """
    Create stratified split based on primary class.

    Args:
        pairs: List of (image, label) pairs
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed

    Returns:
        Dictionary with 'train', 'val', 'test' keys
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    random.seed(seed)

    # Group by primary class
    class_groups = defaultdict(list)
    for image_path, label_path in pairs:
        primary_class = get_primary_class(label_path)
        class_groups[primary_class].append((image_path, label_path))

    # Split each class
    splits = {"train": [], "val": [], "test": []}

    for class_name, class_pairs in class_groups.items():
        random.shuffle(class_pairs)

        n = len(class_pairs)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        splits["train"].extend(class_pairs[:n_train])
        splits["val"].extend(class_pairs[n_train : n_train + n_val])
        splits["test"].extend(class_pairs[n_train + n_val :])

    # Shuffle each split
    for split_name in splits:
        random.shuffle(splits[split_name])

    return splits


def copy_split(
    splits: Dict[str, List[Tuple[Path, Path]]],
    output_dir: str,
) -> Dict[str, int]:
    """
    Copy files to split directories.

    Args:
        splits: Dictionary of splits
        output_dir: Output directory

    Returns:
        Count of files per split
    """
    output_path = Path(output_dir)
    counts = {}

    for split_name, pairs in splits.items():
        # Create directories
        images_dir = output_path / split_name / "images"
        labels_dir = output_path / split_name / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

        # Copy files
        for image_path, label_path in pairs:
            shutil.copy2(image_path, images_dir / image_path.name)
            shutil.copy2(label_path, labels_dir / label_path.name)

        counts[split_name] = len(pairs)
        print(f"  {split_name}: {len(pairs)} images")

    return counts


def main():
    parser = argparse.ArgumentParser(description="Split dataset into train/val/test")
    parser.add_argument("--input", default="data/merged", help="Input directory")
    parser.add_argument("--output", default="data/split", help="Output directory")
    parser.add_argument("--train", type=float, default=0.7, help="Train ratio")
    parser.add_argument("--val", type=float, default=0.15, help="Val ratio")
    parser.add_argument("--test", type=float, default=0.15, help="Test ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    # Get image-label pairs
    input_path = Path(args.input)
    images_dir = input_path / "train" / "images"
    labels_dir = input_path / "train" / "labels"

    if not images_dir.exists() or not labels_dir.exists():
        print(f"Error: Expected {images_dir} and {labels_dir} to exist")
        return

    pairs = get_image_label_pairs(images_dir, labels_dir)
    print(f"Found {len(pairs)} image-label pairs")

    # Create splits
    print(f"\nCreating splits (train={args.train}, val={args.val}, test={args.test})...")
    splits = stratified_split(
        pairs,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        seed=args.seed,
    )

    # Copy files
    print(f"\nCopying files to {args.output}...")
    counts = copy_split(splits, args.output)

    # Summary
    print(f"\nSplit complete:")
    total = sum(counts.values())
    for split_name, count in counts.items():
        print(f"  {split_name}: {count} ({count/total*100:.1f}%)")


if __name__ == "__main__":
    main()
