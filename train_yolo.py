"""
train_yolo.py
=============
Fine-tune a YOLOv8 model on the slide-detection dataset.

Usage
-----
    python train_yolo.py
    python train_yolo.py --model yolov8s.pt --epochs 150 --batch 32
    python train_yolo.py --data path/to/dataset.yaml --device cpu
"""

import argparse
import sys
from pathlib import Path


def resolve_device(requested: str) -> str:
    """Return the best available device: mps → cuda → cpu."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 on the slide-detection dataset.",
    )
    parser.add_argument("--data", type=str, default="test/yolo_dataset/dataset.yaml",
                        help="Path to dataset YAML (default: test/yolo_dataset/dataset.yaml)")
    parser.add_argument("--model", type=str, default="yolov8n.pt",
                        help="Pretrained model checkpoint (default: yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Training epochs (default: 100)")
    parser.add_argument("--batch", type=int, default=16,
                        help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Image size (default: 640)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: auto, mps, cuda, cpu (default: auto)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Data-loader workers; use 0 if macOS fork crashes (default: 4)")
    parser.add_argument("--patience", type=int, default=20,
                        help="Early-stopping patience in epochs (default: 20)")
    parser.add_argument("--project", type=str, default="runs/detect",
                        help="Output parent directory (default: runs/detect)")
    parser.add_argument("--name", type=str, default="slide_detect",
                        help="Run name (default: slide_detect)")
    args = parser.parse_args()

    # -- Resolve and validate dataset path ------------------------------------
    data_path = Path(args.data).resolve()
    if not data_path.exists():
        print(f"Error: dataset YAML not found: {data_path}")
        sys.exit(1)

    # -- Device selection -----------------------------------------------------
    device = resolve_device(args.device)

    # -- Import ultralytics (lazy, with helpful error) ------------------------
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Error: ultralytics is not installed.")
        print("  pip install ultralytics")
        sys.exit(1)

    # -- Config banner --------------------------------------------------------
    print("=" * 60)
    print("  YOLO Slide-Detection Training")
    print("=" * 60)
    print(f"  Dataset : {data_path}")
    print(f"  Model   : {args.model}")
    print(f"  Device  : {device}")
    print(f"  Epochs  : {args.epochs}  (patience={args.patience})")
    print(f"  Batch   : {args.batch}")
    print(f"  Imgsz   : {args.imgsz}")
    print(f"  Workers : {args.workers}")
    print(f"  Output  : {args.project}/{args.name}")
    print("=" * 60)

    # -- Load model and train -------------------------------------------------
    model = YOLO(args.model)

    model.train(
        data=str(data_path),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        pretrained=True,
    )

    # -- Final validation -----------------------------------------------------
    metrics = model.val()

    print()
    print("=" * 60)
    print("  Training complete")
    print("=" * 60)
    print(f"  mAP50      : {metrics.box.map50:.4f}")
    print(f"  mAP50-95   : {metrics.box.map:.4f}")
    print(f"  Precision   : {metrics.box.mp:.4f}")
    print(f"  Recall      : {metrics.box.mr:.4f}")
    best = Path(args.project) / args.name / "weights" / "best.pt"
    print(f"  Best model  : {best}")
    print("=" * 60)


if __name__ == "__main__":
    main()
