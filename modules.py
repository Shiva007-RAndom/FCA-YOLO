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

def autopad(k, p=None):
    if p is not None:
        return p
    return k // 2 if isinstance(k, int) else [x // 2 for x in k]

class Conv(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn   = nn.BatchNorm2d(c2)
        self.act  = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class GhostConv(nn.Module):
    def __init__(self, c1, c2=None, k=1, s=1, ratio=2):
        super().__init__()
        c2 = c2 if c2 is not None else c1 * 2
        c_ = c2 // ratio
        self.primary = Conv(c1, c_, k, s)
        self.cheap   = Conv(c_, c2 - c_, 3, 1, g=c_)
    def forward(self, x):
        y = self.primary(x)
        return torch.cat([y, self.cheap(y)], dim=1)

class InvertedBottleneck(nn.Module):
    def __init__(self, c1, c2=None, expand=2):
        super().__init__()
        c2 = c2 if c2 is not None else c1
        c_mid = c1 * expand
        self.expand  = Conv(c1, c_mid, 1)
        self.dw      = Conv(c_mid, c_mid, 3, g=c_mid)
        self.project = Conv(c_mid, c2, 1, act=False)
        self.skip    = c1 == c2
        self.bn      = nn.BatchNorm2d(c2)
    def forward(self, x):
        out = self.project(self.dw(self.expand(x)))
        return self.bn(out + x) if self.skip else self.bn(out)

class RCF_IB(nn.Module):
    def __init__(self, c1, c2=None):
        super().__init__()
        c2 = c2 if c2 is not None else c1 * 2   # ← safe default
        c_mid = max(c1, c2 // 2)
        self.ghost = GhostConv(c1, c_mid)
        self.ib    = InvertedBottleneck(c_mid, c_mid, expand=2)
        self.down  = Conv(c_mid, c2, 3, s=2)
    def forward(self, x):
        return self.down(self.ib(self.ghost(x)))

class ECA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        t = int(abs(math.log2(channels) / 2 + 0.5))
        k = t if t % 2 else t + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv1d   = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)
        self.sigmoid  = nn.Sigmoid()
    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv1d(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sigmoid(y)

class SpatialAttention(nn.Module):
    def __init__(self, k=7):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx  = torch.amax(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class CSFA(nn.Module):
    def __init__(self, c1, c_out=None):
        super().__init__()
        c_out = c_out if c_out is not None else c1 // 2   # ← safe default
        self.fuse = Conv(c1, c_out, 1)
        self.eca  = ECA(c_out)
        self.sa   = SpatialAttention(k=7)
        self.skip = Conv(c1, c_out, 1)
    def forward(self, x):
        out = self.fuse(x)
        out = self.eca(out)
        out = self.sa(out)
        return out + self.skip(x)

class SmallObjHead(nn.Module):
    def __init__(self, c1, c_out=None, num_bottlenecks=2):
        super().__init__()
        c_out = c_out if c_out is not None else c1 // 2   # ← safe default
        self.fuse   = Conv(c1, c_out, 1)
        self.refine = nn.Sequential(
            *[InvertedBottleneck(c_out, c_out, expand=2) for _ in range(num_bottlenecks)]
        )
        self.eca  = ECA(c_out)
        self.skip = Conv(c1, c_out, 1)
    def forward(self, x):
        out = self.fuse(x)
        out = self.refine(out)
        out = self.eca(out)
        return out + self.skip(x)