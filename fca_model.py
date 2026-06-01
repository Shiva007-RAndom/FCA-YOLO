"""
fca_model.py
============
Entry point for FCA-YOLO.

This script:
  1. Registers the custom FCA-YOLO modules with Ultralytics so the YAML config
     can reference them by name.
  2. Provides a ready-to-use FCA_YOLO class that wraps ultralytics.YOLO.
  3. Provides a training helper and an inference helper.

Quick start
-----------
  from fca_model import FCA_YOLO

  model = FCA_YOLO()
  model.train(data="VisDrone.yaml", epochs=300, imgsz=640, batch=16)
  results = model.predict("uav_image.jpg")
"""

import torch
from pathlib import Path

# ── Register custom modules with Ultralytics ──────────────────────────────
# Ultralytics looks up module names in a global registry.
# We import our modules and add them before YOLO() is called.

from modules import (   # noqa: E402
    Conv,
    DWConv,
    GhostConv,
    InvertedBottleneck,
    RCF_IB,
    ECA,
    SpatialAttention,
    CSFA,
    SmallObjHead,
    FCA_Neck,
)

try:
    from ultralytics.nn.tasks import attempt_load_weights
    from ultralytics.nn import modules as ult_modules

    # Inject our custom classes into the Ultralytics module namespace so the
    # YAML parser can find them by string name.
    _CUSTOM = {
        "RCF_IB":       RCF_IB,
        "CSFA":         CSFA,
        "SmallObjHead": SmallObjHead,
        "FCA_Neck":     FCA_Neck,
        "GhostConv":    GhostConv,
        "ECA":          ECA,
    }
    for name, cls in _CUSTOM.items():
        setattr(ult_modules, name, cls)

    print("[FCA-YOLO] Custom modules registered with Ultralytics ✓")

except ImportError as e:
    print(f"[FCA-YOLO] Warning: ultralytics not found ({e}). "
          "Modules are still importable for standalone use.")


# ── FCA_YOLO wrapper class ────────────────────────────────────────────────

class FCA_YOLO:
    """
    Thin wrapper around ultralytics.YOLO that loads the FCA-YOLO architecture.

    Args:
        cfg   : path to YAML config (defaults to fca_yolo.yaml in this directory)
        weights: optional pretrained weights (.pt) to load after building model
    """

    _YAML = Path(__file__).parent / "fca_yolo.yaml"

    def __init__(self, cfg: str = None, weights: str = None):
        try:
            from ultralytics import YOLO as _YOLO
        except ImportError:
            raise ImportError(
                "ultralytics is required. Install with: pip install ultralytics"
            )

        cfg = cfg or str(self._YAML)
        self._model = _YOLO(cfg)

        if weights:
            self._model = _YOLO(weights)
            print(f"[FCA-YOLO] Loaded weights from {weights}")

    # ── Delegate common YOLO methods ────────────────────────────────────

    def train(self, **kwargs):
        """Train FCA-YOLO. Passes all kwargs to ultralytics YOLO.train()."""
        defaults = dict(
            data    = "VisDrone.yaml",
            epochs  = 300,
            imgsz   = 640,
            batch   = 16,
            workers = 8,
            device  = 0 if torch.cuda.is_available() else "cpu",
            optimizer = "AdamW",
            lr0     = 0.001,
            weight_decay = 0.0005,
            mosaic  = 1.0,
            close_mosaic = 10,
            # Extra augmentations helpful for small UAV objects
            degrees = 0.0,
            translate = 0.1,
            scale   = 0.9,
            fliplr  = 0.5,
            hsv_h   = 0.015,
            hsv_s   = 0.7,
            hsv_v   = 0.4,
        )
        defaults.update(kwargs)
        return self._model.train(**defaults)

    def predict(self, source, **kwargs):
        """Run inference."""
        return self._model.predict(source, **kwargs)

    def val(self, **kwargs):
        """Run validation."""
        return self._model.val(**kwargs)

    def export(self, **kwargs):
        """Export model."""
        return self._model.export(**kwargs)

    def info(self):
        """Print model summary."""
        return self._model.info()

    @property
    def model(self):
        return self._model


# ── Standalone test (no GPU needed) ──────────────────────────────────────

def _test_modules():
    """
    Quick forward-pass test of all custom modules.
    Runs on CPU with dummy tensors — no dataset or GPU required.
    """
    print("\n" + "=" * 60)
    print("FCA-YOLO Module Forward-Pass Tests")
    print("=" * 60)

    device = "cpu"
    B = 2   # batch size

    # ── 1. RCF-IB ─────────────────────────────────────────────────────
    print("\n[1] RCF_IB (downsampling block)")
    x = torch.randn(B, 128, 80, 80)
    m = RCF_IB(128, 256)
    y = m(x)
    print(f"    Input : {tuple(x.shape)}")
    print(f"    Output: {tuple(y.shape)}   (expected: [{B}, 256, 40, 40])")
    assert y.shape == (B, 256, 40, 40), "RCF_IB shape mismatch"
    print("    ✓ Pass")

    # ── 2. CSFA ───────────────────────────────────────────────────────
    print("\n[2] CSFA (cross-scale feature attention)")
    deep    = torch.randn(B, 512, 20, 20)
    shallow = torch.randn(B, 256, 40, 40)
    m = CSFA(c_deep=512, c_shallow=256, c_out=256)
    y = m(deep, shallow)
    print(f"    Deep   : {tuple(deep.shape)}")
    print(f"    Shallow: {tuple(shallow.shape)}")
    print(f"    Output : {tuple(y.shape)}   (expected: [{B}, 256, 40, 40])")
    assert y.shape == (B, 256, 40, 40), "CSFA shape mismatch"
    print("    ✓ Pass")

    # ── 3. SmallObjHead ───────────────────────────────────────────────
    print("\n[3] SmallObjHead (small object detection feature prep)")
    x_small   = torch.randn(B, 128, 80, 80)
    x_context = torch.randn(B, 256, 40, 40)
    m = SmallObjHead(c_small=128, c_context=256, c_out=128)
    y = m(x_small, x_context)
    print(f"    x_small  : {tuple(x_small.shape)}")
    print(f"    x_context: {tuple(x_context.shape)}")
    print(f"    Output   : {tuple(y.shape)}   (expected: [{B}, 128, 80, 80])")
    assert y.shape == (B, 128, 80, 80), "SmallObjHead shape mismatch"
    print("    ✓ Pass")

    # ── 4. FCA_Neck (end-to-end neck) ────────────────────────────────
    print("\n[4] FCA_Neck (complete neck forward pass)")
    in_ch  = (128, 256, 512, 1024)
    out_ch = (128, 256, 512, 1024)
    feats  = [
        torch.randn(B, in_ch[0], 80, 80),   # P2 / stride 4
        torch.randn(B, in_ch[1], 40, 40),   # P3 / stride 8
        torch.randn(B, in_ch[2], 20, 20),   # P4 / stride 16
        torch.randn(B, in_ch[3], 10, 10),   # P5 / stride 32
    ]
    neck = FCA_Neck(in_channels=in_ch, out_channels=out_ch)
    outs = neck(feats)
    print(f"    Outputs: {[tuple(o.shape) for o in outs]}")
    assert outs[0].shape == (B, out_ch[0], 80, 80)
    assert outs[1].shape == (B, out_ch[1], 40, 40)
    assert outs[2].shape == (B, out_ch[2], 20, 20)
    print("    ✓ Pass")

    # ── 5. Parameter count ────────────────────────────────────────────
    print("\n[5] Parameter counts")
    neck   = FCA_Neck()
    params = sum(p.numel() for p in neck.parameters() if p.requires_grad)
    print(f"    FCA_Neck params: {params:,}")

    print("\n" + "=" * 60)
    print("All tests passed ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    _test_modules()
