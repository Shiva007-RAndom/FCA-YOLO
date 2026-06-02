"""
FCA-YOLO Custom Modules (Ultralytics-compatible)
=================================================
All modules follow Ultralytics parse_model convention:
  - First arg is always c1 (input channels, injected automatically by parse_model)
  - Remaining args come from the YAML args list

Modules:
  1. RCF_IB        – Redundant Compression Feature + Inverted Bottleneck downsampler
  2. CSFA          – Cross-Scale Feature Attention (concat input, single c1)
  3. SmallObjHead  – Small object detection head (concat input, single c1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def autopad(k, p=None):
    if p is not None:
        return p
    return k // 2 if isinstance(k, int) else [x // 2 for x in k]


class Conv(nn.Module):
    """Standard Conv-BN-SiLU (mirrors Ultralytics Conv)."""
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn   = nn.BatchNorm2d(c2)
        self.act  = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class GhostConv(nn.Module):
    """Ghost module — cheap feature expansion."""
    def __init__(self, c1, c2, k=1, s=1, ratio=2):
        super().__init__()
        c_ = c2 // ratio
        self.primary = Conv(c1, c_, k, s)
        self.cheap   = Conv(c_, c2 - c_, 3, 1, g=c_)

    def forward(self, x):
        y = self.primary(x)
        return torch.cat([y, self.cheap(y)], dim=1)


class InvertedBottleneck(nn.Module):
    """Inverted Bottleneck (MobileNetV2-style)."""
    def __init__(self, c1, c2, expand=2):
        super().__init__()
        c_mid = c1 * expand
        self.expand  = Conv(c1, c_mid, 1)
        self.dw      = Conv(c_mid, c_mid, 3, g=c_mid)
        self.project = Conv(c_mid, c2, 1, act=False)
        self.skip    = c1 == c2
        self.bn      = nn.BatchNorm2d(c2)

    def forward(self, x):
        out = self.project(self.dw(self.expand(x)))
        return self.bn(out + x) if self.skip else self.bn(out)


# ---------------------------------------------------------------------------
# Module 1: RCF_IB
# parse_model call:  RCF_IB(c1, c2)
#   c1 = injected automatically from previous layer output channels
#   c2 = from YAML args, e.g. [256]
# ---------------------------------------------------------------------------

class RCF_IB(nn.Module):
    """
    Redundant Compression Feature + Inverted Bottleneck Downsampler.
    Replaces standard stride-2 Conv in backbone to preserve small-object detail.

    YAML usage:
      - [-1, 1, RCF_IB, [256]]   # c2=256; c1 injected by parse_model
    """
    def __init__(self, c1, c2):
        super().__init__()
        c_mid = max(c1, c2 // 2)
        self.ghost = GhostConv(c1, c_mid)
        self.ib    = InvertedBottleneck(c_mid, c_mid, expand=2)
        self.down  = Conv(c_mid, c2, 3, s=2)

    def forward(self, x):
        return self.down(self.ib(self.ghost(x)))


# ---------------------------------------------------------------------------
# Module 2: CSFA
# parse_model passes c1 = sum of input channels when from=[a,b] (concat).
# So c1 here = c_deep + c_shallow (already concatenated by Ultralytics).
# We only need c_out from YAML args.
#
# YAML usage:
#   - [[-1, 6], 1, CSFA, [512]]   # c1 = ch[-1]+ch[6] auto; c_out=512
# ---------------------------------------------------------------------------

class ECA(nn.Module):
    """Efficient Channel Attention (1-D conv, no FC layers)."""
    def __init__(self, channels):
        super().__init__()
        t = int(abs(math.log2(channels) / 2 + 1 / 2))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d   = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv1d(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)


class SpatialAttention(nn.Module):
    """Spatial attention gate (CBAM-style)."""
    def __init__(self, k=7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx  = torch.amax(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CSFA(nn.Module):
    """
    Cross-Scale Feature Attention.
    Receives already-concatenated [deep_upsampled, shallow] tensor from
    Ultralytics (when from=[a,b], Ultralytics cats them before calling forward).

    c1   = total concatenated channels (auto-computed by parse_model)
    c_out = desired output channels (from YAML args)

    YAML usage:
      - [[-1, 6], 1, CSFA, [512]]
    """
    def __init__(self, c1, c_out):
        super().__init__()
        self.fuse = Conv(c1, c_out, 1)
        self.eca  = ECA(c_out)
        self.sa   = SpatialAttention(k=7)
        # Lightweight skip: project c1 → c_out and pool to match spatial
        self.skip = Conv(c1, c_out, 1)

    def forward(self, x):
        # x is already the concatenated tensor [deep_up || shallow]
        out = self.fuse(x)
        out = self.eca(out)
        out = self.sa(out)
        return out + self.skip(x)


# ---------------------------------------------------------------------------
# Module 3: SmallObjHead
# Same convention: c1 = sum of concatenated inputs, c_out from YAML.
#
# YAML usage:
#   - [[-1, 2], 1, SmallObjHead, [128]]
# ---------------------------------------------------------------------------

class SmallObjHead(nn.Module):
    """
    Small Object Detection Head.
    Receives concatenated [context_upsampled, p2_shallow] from Ultralytics.

    c1    = total concatenated channels (auto)
    c_out = output channels (from YAML args)

    YAML usage:
      - [[-1, 2], 1, SmallObjHead, [128]]
    """
    def __init__(self, c1, c_out, num_bottlenecks=2):
        super().__init__()
        self.fuse   = Conv(c1, c_out, 1)
        self.refine = nn.Sequential(
            *[InvertedBottleneck(c_out, c_out, expand=2)
              for _ in range(num_bottlenecks)]
        )
        self.eca  = ECA(c_out)
        self.skip = Conv(c1, c_out, 1)

    def forward(self, x):
        out = self.fuse(x)
        out = self.refine(out)
        out = self.eca(out)
        return out + self.skip(x)