# Snooker Eye - Dataset Documentation

## Dataset: Snooker Ball Detection

| Field | Value |
|-------|-------|
| **URL** | https://universe.roboflow.com/snooker-acvs8/snooker-ball-detection-rnhxo |
| **Platform** | Roboflow Universe |
| **License** | CC BY 4.0 |
| **Total Images** | 6,280 |
| **Train** | 5,796 images |
| **Valid** | 242 images |
| **Test** | 242 images |
| **Total Annotations** | 118,233 |
| **Classes** | 8 (all snooker ball colors) |
| **Format** | YOLO bounding boxes |
| **Image Size** | 640x640 pixels |

## Classes

| Class ID | Name | Color | Annotations | Notes |
|----------|------|-------|-------------|-------|
| 0 | black-ball | Black | 5,010 | High contrast; easy to detect |
| 1 | blue-ball | Blue | 5,629 | Distinct color |
| 2 | brown-ball | Brown | 5,589 | Similar to yellow |
| 3 | green-ball | Green | 5,587 | Similar to table cloth |
| 4 | pink-ball | Pink | 5,207 | Similar to red |
| 5 | red-ball | Red | 60,432 | 15 per game; dominates dataset |
| 6 | white-ball | White | 5,034 | Cue ball |
| 7 | yellow-ball | Yellow | 5,745 | Similar to brown |

## Class Distribution

```
Red:    ████████████████████████████████████████████████ 60,432 (51.2%)
Yellow: █████ 5,745 (4.9%)
Blue:   █████ 5,629 (4.8%)
Brown:  █████ 5,589 (4.7%)
Green:  █████ 5,587 (4.7%)
Pink:   ████ 5,207 (4.4%)
White:  ████ 5,034 (4.3%)
Black:  ████ 5,010 (4.2%)
```

## Data Splits

Already provided by Roboflow:
- **Train:** 5,796 images (92.3%)
- **Valid:** 242 images (3.9%)
- **Test:** 242 images (3.9%)

## Directory Structure

```
data/raw/snooker_ball_detection/
├── train/
│   ├── images/     (5,796 .jpg files)
│   └── labels/     (5,796 .txt files)
├── valid/
│   ├── images/     (242 .jpg files)
│   └── labels/     (242 .txt files)
├── test/
│   ├── images/     (242 .jpg files)
│   └── labels/     (242 .txt files)
└── data.yaml
```

## Label Format (YOLO)

Each `.txt` file contains one line per annotation:
```
class_id x_center y_center width height
```
All values are normalized (0-1).

Example:
```
5 0.4046875 0.15390625 0.02109375 0.034375
```
This means: class 5 (red ball) at position (40.5%, 15.4%) with size (2.1% x 3.4%) of image.

## Training Config

```yaml
# data/snooker.yaml
path: /home/sherry/Documents/UCP/Sem 6/CV/Project/data/raw/snooker_ball_detection
train: train/images
val: valid/images
test: test/images

nc: 8
names:
  - black-ball
  - blue-ball
  - brown-ball
  - green-ball
  - pink-ball
  - red-ball
  - white-ball
  - yellow-ball
```
