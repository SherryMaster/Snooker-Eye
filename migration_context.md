# Migration Context: Snooker Eye Training Pipeline

## 1. Project Architecture

### Directory Tree (3 levels deep)

```
snooker-eye/
├── .gitignore
├── README.md
├── TRAINING_COMMANDS.md
├── requirements.txt
├── yolov8n.pt                        # Pretrained YOLOv8n weights
├── configs/
│   └── experiment.yaml               # Master experiment config
├── data/
│   ├── DATASETS.md
│   ├── snooker.yaml                  # PRIMARY dataset config (used for training)
│   ├── raw/
│   │   ├── snooker_ball_detection/   # Main dataset (6,280 images)
│   │   │   ├── data.yaml
│   │   │   ├── train/images/ & labels/
│   │   │   ├── valid/images/ & labels/
│   │   │   └── test/images/ & labels/
│   │   └── ... (other raw datasets)
│   └── merged/
│       └── dataset.yaml              # Merged dataset config (not used for primary training)
├── docs/
│   ├── PHASE1_RESEARCH.md
│   ├── PHASE1_SUMMARY.md
│   └── LITERATURE_MATRIX.md
├── notebooks/                        # Empty
├── results/                          # Sample result images
├── runs/                             # YOLO training output (gitignored)
├── src/
│   ├── run_experiment.py             # Main experiment runner (inference/tracking)
│   ├── data/
│   │   ├── download.py               # Roboflow API dataset downloader
│   │   ├── merge.py                  # Dataset merger with class normalization
│   │   ├── split.py                  # Stratified train/val/test splitter
│   │   └── visualize.py
│   ├── models/
│   │   ├── color_detector.py         # HSV color-based ball detector
│   │   └── yolo_detector.py          # YOLOv8 wrapper + fine-tune function
│   ├── tracking/
│   │   └── deep_sort.py              # Deep SORT + ByteTrack wrappers
│   └── evaluation/
│       └── metrics.py                # Custom detection & tracking metrics
└── venv/                             # Python virtual environment (gitignored)
```

### Main Training Entry Point

There is **no custom training loop script**. Training is performed via the **Ultralytics CLI** (`yolo detect train ...`). The commands are documented in `TRAINING_COMMANDS.md`.

The Python entry point `src/run_experiment.py` is for **inference and evaluation**, not for training. It accepts `--video`, `--experiment`, `--model`, and `--tracker` arguments and runs detection/tracking on video files.

The programmatic training function is `fine_tune_yolo()` in `src/models/yolo_detector.py:174-216`.

---

## 2. Local Execution & Environment

### Environment Setup (NixOS)

The project uses a **standard Python virtual environment** (`venv/`), NOT a NixOS nix-shell or flake. There are no `shell.nix` or `flake.nix` files in this project (though sibling projects in the same directory tree do use nix).

**Critical NixOS workaround** documented in `TRAINING_COMMANDS.md`:

```bash
# Required on NixOS before running training (sets LD_LIBRARY_PATH for CUDA)
export LD_LIBRARY_PATH=/nix/store/pqcyw2k3c7bfarh2p5s1dwxhhc5pak9v-steam-run-1.0.0.85-fhsenv-rootfs/usr/lib64:$LD_LIBRARY_PATH
```

This workaround is **NixOS-specific** and **NOT needed on Ubuntu/cloud environments**. The `LD_LIBRARY_PATH` manipulation is to resolve NixOS's non-standard library paths for CUDA/GPU libraries.

### How Training Is Invoked Locally

```bash
# 1. Activate virtual environment
source venv/bin/activate

# 2. (NixOS-only) Set LD_LIBRARY_PATH
export LD_LIBRARY_PATH=/nix/store/...:$LD_LIBRARY_PATH

# 3. Run training via Ultralytics CLI
yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 seed=42 project=runs/detect name=snooker_n
```

### Local Software Versions (from experiment.yaml)

| Component   | Local Version       |
|-------------|---------------------|
| Python      | 3.10.12             |
| PyTorch     | 2.1.0               |
| Ultralytics | 8.0.196             |
| OpenCV      | 4.8.1               |
| CUDA        | 12.1                |

### Local Hardware

| Component   | Spec                      |
|-------------|---------------------------|
| GPU         | NVIDIA RTX 3060 (12GB)    |
| CPU         | AMD Ryzen 5 5600X         |
| RAM         | 16GB DDR4                 |
| Storage     | 512GB NVMe SSD            |

### ML Dependencies (from requirements.txt)

```
torch>=2.0.0
torchvision>=0.15.0
ultralytics>=8.0.0
opencv-python>=4.8.0
numpy>=1.24.0
Pillow>=9.0.0
pandas>=1.5.0
scikit-learn>=1.2.0
tqdm>=4.64.0
roboflow>=1.0.0
requests>=2.28.0
deep-sort-realtime>=1.3.0
matplotlib>=3.6.0
seaborn>=0.12.0
pyyaml>=6.0
python-dotenv>=0.20.0
jupyter>=1.0.0
ipykernel>=6.0.0
```

---

## 3. Training Configuration & Hyperparameters

### Primary Training Command (from TRAINING_COMMANDS.md)

```bash
yolo detect train \
  data=data/snooker.yaml \
  model=yolov8n.pt \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  seed=42 \
  project=runs/detect \
  name=snooker_n
```

### Quick Test Command (for validation)

```bash
yolo detect train \
  data=data/snooker.yaml \
  model=yolov8n.pt \
  epochs=5 \
  imgsz=640 \
  batch=16 \
  seed=42 \
  project=runs/detect \
  name=quick_test
```

### Alternative Training (YOLOv8s - better accuracy)

```bash
yolo detect train \
  data=data/snooker.yaml \
  model=yolov8s.pt \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  seed=42 \
  project=runs/detect \
  name=snooker_s
```

### Hyperparameter Summary

| Parameter    | Value  | Notes                        |
|--------------|--------|------------------------------|
| epochs       | 100    | Full training                |
| imgsz        | 640    | Standard YOLO input size     |
| batch        | 16     | Suitable for 12GB VRAM       |
| seed         | 42     | For reproducibility          |
| lr0          | 0.01   | Initial learning rate        |
| lrf          | 0.01   | Final learning rate factor   |
| momentum     | 0.937  | SGD momentum                 |
| weight_decay | 0.0005 | L2 regularization            |
| warmup_epochs| 3      | Warmup before full training  |

### Programmatic Training Function

From `src/models/yolo_detector.py:174-216`:

```python
def fine_tune_yolo(dataset_yaml, epochs=100, batch_size=16, imgsz=640, model_size="n", seed=42):
    model = YOLO(f"yolov8{model_size}.pt")
    results = model.train(
        data=dataset_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        seed=seed,
        project="runs/detect",
        name="snooker_eye",
    )
    best_model_path = Path("runs/detect/snooker_eye/weights/best.pt")
    return str(best_model_path)
```

### Model Base Configurations

From `configs/experiment.yaml`:

```yaml
models:
  yolo:
    yolov8n:
      model: "yolov8n.pt"
      imgsz: 640
      conf_threshold: 0.5
    yolov8s:
      model: "yolov8s.pt"
      imgsz: 640
      conf_threshold: 0.5
```

---

## 4. Dataset Configuration & Path Mapping

### Primary Dataset Config: `data/snooker.yaml`

**THIS IS THE CRITICAL FILE THAT NEEDS PATH REWRITING.**

```yaml
path: /home/sherry/Documents/UCP/Sem 6/CV/Project/data/raw/snooker_ball_detection
train: train/images
val: valid/images
test: test/images

nc: 8
names:
  - ball-black
  - ball-blue
  - ball-brown
  - ball-green
  - ball-pink
  - ball-red
  - ball-white
  - ball-yellow
```

**Path Analysis:**
- `path` uses an **absolute path** pointing to the local NixOS machine: `/home/sherry/Documents/UCP/Sem 6/CV/Project/data/raw/snooker_ball_detection`
- `train`, `val`, `test` are **relative paths** under the `path` directory
- This is the standard Ultralytics YOLO format where `path` is the root and the splits are relative to it

### Path Mapping for Cloud Environments

| Local (NixOS) | Google Colab | Kaggle |
|---------------|-------------|--------|
| `/home/sherry/Documents/UCP/Sem 6/CV/Project/data/raw/snooker_ball_detection` | `/content/snooker-eye/data/raw/snooker_ball_detection` | `/kaggle/working/snooker-eye/data/raw/snooker_ball_detection` |

**To fix for cloud**: Edit `data/snooker.yaml` line 4:
```yaml
# For Google Colab:
path: /content/snooker-eye/data/raw/snooker_ball_detection

# For Kaggle:
path: /kaggle/working/snooker-eye/data/raw/snooker_ball_detection
```

Or use a **relative path** (works anywhere if the project structure is preserved):
```yaml
path: data/raw/snooker_ball_detection
```

### Roboflow Raw Dataset Config: `data/raw/snooker_ball_detection/data.yaml`

```yaml
train: ../train/images
val: ../valid/images
test: ../test/images

nc: 8
names: ['black-ball', 'blue-ball', 'brown-ball', 'green-ball', 'pink-ball', 'red-ball', 'white-ball', 'yellow-ball']
```

**Note**: This uses **relative paths** (`../train/images` relative to the `data.yaml` location), so it does NOT need path rewriting. However, the class names differ slightly from `snooker.yaml` (`black-ball` vs `ball-black`). The `snooker.yaml` version with `ball-` prefix is the one used for training.

### Merged Dataset Config: `data/merged/dataset.yaml`

```yaml
path: data/merged
train: train/images
val: val/images
test: test/images

nc: 8
names: ['ball-black', 'ball-blue', 'ball-brown', 'ball-green', 'ball-pink', 'ball-red', 'ball-white', 'ball-yellow']
```

Uses **relative path** — no rewriting needed. This config is for the merged dataset (not the primary training target).

### Dataset Statistics

| Split  | Images | Notes                   |
|--------|--------|-------------------------|
| Train  | 5,796  | 92.3% of total          |
| Valid  | 242    | 3.9%                    |
| Test   | 242    | 3.9%                    |
| Total  | 6,280  | 118,233 annotations     |

### Class Distribution

| Class       | Annotations | % of Total |
|-------------|-------------|------------|
| ball-red    | 60,432      | 51.2%      |
| ball-yellow | 5,745       | 4.9%       |
| ball-blue   | 5,629       | 4.8%       |
| ball-brown  | 5,589       | 4.7%       |
| ball-green  | 5,587       | 4.7%       |
| ball-pink   | 5,207       | 4.4%       |
| ball-white  | 5,034       | 4.3%       |
| ball-black  | 5,010       | 4.2%       |

### Dataset Source

- **Roboflow Universe**: `snooker-acvs8/snooker-ball-detection-rnhxo` (version 1)
- **License**: CC BY 4.0
- **Format**: YOLO bounding box annotations (`class_id x_center y_center width height` normalized 0-1)

### Dataset Download (for cloud)

The dataset can be re-downloaded via `src/data/download.py` which uses the Roboflow API:

```bash
export ROBOFLOW_API_KEY="your-api-key"
python src/data/download.py
```

Or manually from: https://universe.roboflow.com/snooker-acvs8/snooker-ball-detection-rnhxo/dataset/1

---

## 5. Migration Checklist for Cloud

1. **Copy project files** to cloud (excluding `venv/`, `runs/`, `data/raw/`, `yolov8n.pt` — these can be regenerated or downloaded)
2. **Install dependencies**: `pip install -r requirements.txt`
3. **Download dataset**: Either use Roboflow API or upload `data/raw/snooker_ball_detection/` as a zip
4. **Fix `data/snooker.yaml`**: Change `path:` from absolute NixOS path to relative or cloud-appropriate path
5. **Remove NixOS LD_LIBRARY_PATH export** — not needed on Ubuntu
6. **Run training**: `yolo detect train data=data/snooker.yaml model=yolov8n.pt epochs=100 imgsz=640 batch=16 seed=42`
7. **Verify GPU access**: `python -c "import torch; print(torch.cuda.is_available())"`

### Expected Training Duration (cloud GPU)

| GPU               | epochs=5  | epochs=100 |
|-------------------|-----------|------------|
| T4 (16GB)         | ~5 min    | ~1-2 hrs   |
| V100 (16GB)       | ~3 min    | ~45-90 min |
| A100 (40GB)       | ~2 min    | ~30-60 min |

### Output Structure

Training results will be saved to `runs/detect/snooker_n/` with:
- `weights/best.pt` — Best model checkpoint
- `weights/last.pt` — Last epoch checkpoint
- `results.csv` — Training metrics per epoch
- Various `.png` plots (confusion matrix, PR curve, etc.)
