# Slide Auto-Crop & YOLO Detection

Automatically detect and crop PowerPoint slide canvases from full-screen screenshots, with optional YOLO model training for faster/more robust detection.

## Overview

Two detection approaches are available:

| Approach | Script | Speed | Accuracy | Setup |
|----------|--------|-------|----------|-------|
| **Classical CV** | `auto_crop_slide.py` | ~50 ms/img | ~90% on clean screenshots | Zero — just OpenCV |
| **YOLO** | `train_yolo.py` → inference | ~5 ms/img | ~98% after fine-tuning | Requires training once |

The classical CV pipeline (Canny + contour) works well for standard PowerPoint editing-view screenshots. YOLO fine-tuning provides better generalisation to varied backgrounds, zoom levels, and edge cases.

## Prerequisites

- Python 3.10+
- macOS with Apple Silicon (M1/M2/M3/M4) recommended — MPS acceleration works out of the box
- NVIDIA GPU with CUDA also supported

## Setup

```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

`ultralytics` automatically pulls in PyTorch, torchvision, and other dependencies.

## Workflow

### 1. Collect screenshots

Place PowerPoint editing-view screenshots in a directory (e.g. `test/`).

### 2. Generate YOLO dataset

Use the classical CV detector to auto-label images:

```bash
python auto_crop_slide.py yolo test/ test/yolo_dataset --split 0.9 --seed 42
```

This creates:
```
test/yolo_dataset/
  dataset.yaml
  images/
    train/   (symlinks to source images)
    val/
  labels/
    train/   (YOLO-format .txt files)
    val/
```

### 3. Curate labels

Review the generated labels. Remove any images where the CV detector produced false positives (wrong bounding box or no actual slide visible). The cleaner the labels, the better the model.

### 4. Train

```bash
# Default: YOLOv8n, 100 epochs, batch 16, auto device (MPS on Apple Silicon)
python train_yolo.py

# Custom parameters
python train_yolo.py --model yolov8s.pt --epochs 150 --batch 32
python train_yolo.py --device cpu --workers 0
python train_yolo.py --data path/to/dataset.yaml --imgsz 640
```

All arguments are optional:

| Argument | Default | Description |
|----------|---------|-------------|
| `--data` | `test/yolo_dataset/dataset.yaml` | Path to dataset YAML |
| `--model` | `yolov8n.pt` | Pretrained model (nano — right size for ~1,300 images) |
| `--epochs` | `100` | Training epochs |
| `--batch` | `16` | Batch size (fits M4 unified memory) |
| `--imgsz` | `640` | Image size (slides are large objects, 640 is plenty) |
| `--device` | `auto` | `auto` detects MPS → CUDA → CPU |
| `--workers` | `4` | Data-loader workers; use `0` if macOS fork crashes |
| `--patience` | `20` | Early-stopping patience (epochs without improvement) |
| `--project` | `runs/detect` | Output parent directory |
| `--name` | `slide_detect` | Run name |

Training output goes to `runs/detect/slide_detect/`.

### 5. Evaluate

Training prints final metrics automatically. You can also check:

```bash
# TensorBoard
tensorboard --logdir runs/detect/slide_detect

# Or just look at the results
ls runs/detect/slide_detect/
# weights/best.pt  weights/last.pt  results.csv  confusion_matrix.png  ...
```

### 6. Inference

**Python API:**

```python
from ultralytics import YOLO

model = YOLO("runs/detect/slide_detect/weights/best.pt")
results = model("screenshot.png")

for r in results:
    for box in r.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        confidence = box.conf[0].item()
        print(f"Slide at ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})  conf={confidence:.2f}")
```

**CLI:**

```bash
yolo detect predict model=runs/detect/slide_detect/weights/best.pt source=screenshot.png
```

## Expected Results

With ~1,200 training images (single class "slide"):

| Metric | Expected range |
|--------|---------------|
| mAP50 | 0.95 – 0.99 |
| mAP50-95 | 0.85 – 0.95 |
| Precision | 0.95+ |
| Recall | 0.95+ |

Training takes approximately 15–30 minutes on an Apple M4 with MPS acceleration.

## Troubleshooting

**MPS out-of-memory**
Reduce batch size: `--batch 8` or `--batch 4`.

**Data loader crashes on macOS**
macOS `fork()` restrictions can cause multiprocessing errors. Use `--workers 0` to disable parallel data loading.

**Low mAP (<0.90)**
- Check label quality — remove images with incorrect bounding boxes
- Ensure labels are in the correct YOLO format: `class_id x_center y_center width height` (normalised 0–1)
- Try more epochs: `--epochs 200 --patience 30`
- Try a larger model: `--model yolov8s.pt`

**PyTorch MPS warnings**
Warnings like "MPS: no support for int64 reduction ops" are harmless — PyTorch falls back to CPU for those operations.

**"ultralytics is not installed"**
Run `pip install -r requirements.txt` inside your virtual environment.

## Project Structure

```
.
├── auto_crop_slide.py       # Classical CV detection + YOLO dataset generation
├── train_yolo.py            # YOLO fine-tuning script
├── requirements.txt         # Python dependencies
├── README.md                # This file
├── test/
│   ├── *.png                # Source screenshots
│   └── yolo_dataset/
│       ├── dataset.yaml     # Dataset config
│       ├── images/
│       │   ├── train/       # Training images (symlinks)
│       │   └── val/         # Validation images (symlinks)
│       └── labels/
│           ├── train/       # YOLO-format labels
│           └── val/
└── runs/
    └── detect/
        └── slide_detect/    # Training output
            └── weights/
                ├── best.pt  # Best model checkpoint
                └── last.pt  # Last epoch checkpoint
```
