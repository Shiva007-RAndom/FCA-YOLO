"""
train_fca_yolo.py
=================
Complete training script for FCA-YOLO on VisDrone2019.

Usage
-----
  # Default (VisDrone, 300 epochs, auto-detects GPU)
  python train_fca_yolo.py

  # Custom
  python train_fca_yolo.py --data path/to/data.yaml --epochs 150 --batch 32

Dataset preparation
-------------------
  VisDrone2019 can be downloaded from:
    https://github.com/VisDrone/VisDrone-Dataset

  After downloading, set VISDRONE_ROOT below (or in the YAML) to point
  to the directory containing:
    VisDrone2019-DET-train/
    VisDrone2019-DET-val/
    VisDrone2019-DET-test-dev/
"""

import argparse
import sys
from pathlib import Path
import torch

# Make sure our modules directory is on the path
sys.path.insert(0, str(Path(__file__).parent))

from fca_model import FCA_YOLO   # registers custom modules automatically


def parse_args():
    p = argparse.ArgumentParser(description="Train FCA-YOLO")
    p.add_argument("--data",    default="VisDrone.yaml",
                   help="Path to dataset YAML")
    p.add_argument("--cfg",     default=None,
                   help="Model YAML (default: fca_yolo.yaml)")
    p.add_argument("--weights", default=None,
                   help="Pre-trained weights (.pt) to fine-tune from")
    p.add_argument("--epochs",  type=int,   default=300)
    p.add_argument("--batch",   type=int,   default=16)
    p.add_argument("--imgsz",   type=int,   default=640)
    p.add_argument("--device",  default="",
                   help="'0' for GPU 0, '' for auto, 'cpu' for CPU")
    p.add_argument("--workers", type=int,   default=8)
    p.add_argument("--project", default="runs/fca_yolo")
    p.add_argument("--name",    default="exp")
    p.add_argument("--resume",  action="store_true",
                   help="Resume from last checkpoint")
    return p.parse_args()


def main():
    args = parse_args()

    # Auto device
    if args.device == "":
        device = 0 if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print("\n" + "─" * 60)
    print("  FCA-YOLO Training")
    print("─" * 60)
    print(f"  Dataset  : {args.data}")
    print(f"  Epochs   : {args.epochs}")
    print(f"  Batch    : {args.batch}")
    print(f"  Img size : {args.imgsz}")
    print(f"  Device   : {device}")
    print("─" * 60 + "\n")

    model = FCA_YOLO(cfg=args.cfg, weights=args.weights)

    model.train(
        data         = args.data,
        epochs       = args.epochs,
        batch        = args.batch,
        imgsz        = args.imgsz,
        device       = device,
        workers      = args.workers,
        project      = args.project,
        name         = args.name,
        resume       = args.resume,
        # Optimizer: paper uses SGD with momentum
        optimizer    = "SGD",
        lr0          = 0.01,
        lrf          = 0.01,
        momentum     = 0.937,
        weight_decay = 0.0005,
        warmup_epochs = 3,
        # Augmentation (as described in paper's experimental setup)
        mosaic       = 1.0,
        close_mosaic = 10,
        hsv_h        = 0.015,
        hsv_s        = 0.7,
        hsv_v        = 0.4,
        degrees      = 0.0,
        translate    = 0.1,
        scale        = 0.9,
        fliplr       = 0.5,
        # Logging
        plots        = True,
        save         = True,
        save_period  = 10,
        # Validation
        val          = True,
    )

    print("\n[FCA-YOLO] Training complete.")
    print(f"  Results saved to: {args.project}/{args.name}")


if __name__ == "__main__":
    main()
