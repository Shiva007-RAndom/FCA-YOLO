# FCA-YOLO — Implementation on YOLOv11

PyTorch / Ultralytics implementation of:

> **"FCA-YOLO: A small object detection method based on feature attention fusion
> for UAV remote sensing images"**  
> Qiming Li, Yonghui Yan, Shaohui Lan  
> *AIMS Mathematics*, 2026, 11(2): 5172–5191  
> DOI: [10.3934/math.2026211](https://doi.org/10.3934/math.2026211)

---

## What Is FCA-YOLO?

FCA-YOLO extends YOLOv11 with **three targeted innovations** for detecting
small objects in UAV / drone imagery:

| # | Innovation | Where in Architecture | What It Solves |
|---|---|---|---|
| 1 | **RCF-IB** – Redundant Compression Feature + Inverted Bottleneck Downsampler | Backbone (replaces stride-2 Conv) | Prevents fine-grained spatial info from being destroyed during downsampling |
| 2 | **CSFA** – Cross-Scale Feature Attention | Neck (replaces standard concat+conv) | Aligns and weights multi-scale features using both channel and spatial attention |
| 3 | **SmallObjHead** – Dedicated P2 detection branch | Head (4th scale at stride-4) | Adds ultra-high-resolution detection stream with skip connections |

**Results on VisDrone2019** (vs YOLOv11 baseline):

| Metric | Baseline | FCA-YOLO | Improvement |
|---|---|---|---|
| Precision | — | +3.1 % | ↑ |
| Recall | — | +4.7 % | ↑ |
| mAP@0.5 | — | +5.0 % | ↑ |
| Params | baseline | −30 % | ↓ |

---

## File Structure

```
fca_yolo/
├── modules.py          # All custom PyTorch modules (RCF_IB, CSFA, SmallObjHead, FCA_Neck)
├── fca_model.py        # Registers modules with Ultralytics + FCA_YOLO wrapper class
├── fca_yolo.yaml       # Model architecture YAML (used by Ultralytics YOLO())
├── train_fca_yolo.py   # Training script with full hyperparameter setup
├── VisDrone.yaml       # VisDrone2019-DET dataset config
└── README.md           # This file
```

---

## Module Deep-Dive

### 1. `RCF_IB` — Redundant Compression Feature + Inverted Bottleneck

```
input
  └─► GhostConv       (cheap feature expansion via primary + depth-wise branch)
       └─► InvertedBottleneck  (expand→DW→project with residual skip)
            └─► stride-2 Conv  (downsampling)
```

- `GhostConv` generates ~2× features at half the FLOPs of a standard conv, acting as the "redundant compression feature transformation" described in the paper.
- `InvertedBottleneck` uses an expand ratio of 2× (MobileNetV2-style) for efficient feature refinement with a residual connection.
- Together they replace every stride-2 `Conv` in the backbone, reducing parameter count while preserving small-object spatial detail.

### 2. `CSFA` — Cross-Scale Feature Attention

```
(deep, shallow)
  └─► upsample deep → match shallow resolution
       └─► concat → Conv 1×1 (compress to c_out)
            └─► ECA  (efficient channel attention, 1-D conv over channels)
                 └─► SpatialAttention  (avg+max pool → 7×7 conv → sigmoid gate)
                      └─► + skip(shallow)  (residual from shallow branch)
```

- `ECA` (Wang et al., CVPR 2020) — avoids fully-connected layers; uses a 1-D conv of adaptive kernel size to model channel interactions.
- `SpatialAttention` — highlights the spatial locations where small objects are likely to appear.
- The skip connection from the shallow branch ensures fine-grained detail is not lost.

### 3. `SmallObjHead` — Small Object Detection Head

```
(x_small [P2], x_context [P3])
  └─► upsample context → P2 resolution
       └─► align channels via Conv 1×1
            └─► concat + Conv 1×1
                 └─► 2× InvertedBottleneck (refinement)
                      └─► ECA gate
                           └─► feature map fed to Detect head
```

- Operates at stride-4 (the highest resolution), giving 4× more spatial resolution than the standard smallest YOLO head (stride-8).
- Skip connections bring P3-level semantic context into the P2 stream without losing detail.

---

## Installation

```bash
pip install ultralytics torch torchvision
```

---

## Quick Start

```python
from fca_model import FCA_YOLO

# Build model from scratch
model = FCA_YOLO()

# Or load pretrained YOLOv11 weights as starting point
# model = FCA_YOLO(weights="yolo11s.pt")

# Train on VisDrone
model.train(
    data   = "VisDrone.yaml",
    epochs = 300,
    imgsz  = 640,
    batch  = 16,
)

# Inference
results = model.predict("uav_image.jpg", conf=0.25)
```

Or via the training script:

```bash
python train_fca_yolo.py --data VisDrone.yaml --epochs 300 --batch 16
```

---

## Test Custom Modules (No GPU / Dataset Required)

```bash
python fca_model.py
```

This runs a CPU forward-pass test of every custom module and prints pass/fail.

---

## Recommended Hyperparameters

| Hyperparameter | Value | Source |
|---|---|---|
| Optimizer | SGD (momentum=0.937) | Paper |
| Initial LR | 0.01 | Paper |
| Weight decay | 0.0005 | Paper |
| Epochs | 300 | Paper |
| Image size | 640 | Paper |
| Augmentation | Mosaic, HSV, Flip | Ultralytics defaults |
| Warmup epochs | 3 | Ultralytics defaults |

---

## Architecture Diagram

```
Image (640×640)
    │
    ▼ Backbone (YOLOv11 + RCF-IB downsampling)
  ┌──────────────────────────────────────────┐
  │  Conv → RCF-IB → C3k2 → RCF-IB → ...   │
  │  Outputs: P2(80×80) P3(40×40)           │
  │           P4(20×20) P5(10×10)            │
  └──────────────────────────────────────────┘
    │       │       │       │
    ▼       ▼       ▼       ▼
  P2      P3      P4      P5
    │
    ▼ Neck (FCA-YOLO CSFA neck)
  ┌──────────────────────────────────────────────────┐
  │  Top-down:  P5→CSFA→P4  →  CSFA→P3              │
  │  Small obj: P3→SmallObjHead←P2  → P2_out         │
  │  Bottom-up: P2↓RCF-IB→CSFA←P3 → P3_out          │
  │             P3↓RCF-IB→CSFA←P4 → P4_out          │
  │             P4↓RCF-IB→CSFA←P5 → P5_out          │
  └──────────────────────────────────────────────────┘
    │       │       │       │
    ▼       ▼       ▼       ▼
  P2_out  P3_out  P4_out  P5_out
  (80×80)(40×40)(20×20) (10×10)
    │       │       │       │
    └───────┴───────┴───────┘
                │
          Detect Head (4-scale)
                │
          Predictions (bbox + cls)
```

---

## Citation

```bibtex
@article{li2026fca,
  title   = {{FCA-YOLO}: A small object detection method based on feature
             attention fusion for {UAV} remote sensing images},
  author  = {Li, Qiming and Yan, Yonghui and Lan, Shaohui},
  journal = {AIMS Mathematics},
  volume  = {11},
  number  = {2},
  pages   = {5172--5191},
  year    = {2026},
  doi     = {10.3934/math.2026211}
}

@software{yolo11_ultralytics,
  author  = {Glenn Jocher and Jing Qiu},
  title   = {Ultralytics YOLO11},
  version = {11.0.0},
  year    = {2024},
  url     = {https://github.com/ultralytics/ultralytics},
  license = {AGPL-3.0}
}
```
