"""Convolutional blocks for the v1 backbone.

GroupNorm replaces BatchNorm so a future batch of one or two images does not
depend on running statistics. Stochastic depth scales the residual branch and
is an identity at evaluation.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.v1.config import norm_groups


class DropPath(nn.Module):
    def __init__(self, rate: float) -> None:
        super().__init__()
        self.rate = float(rate)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.rate == 0.0 or not self.training:
            return features
        keep = 1.0 - self.rate
        mask = features.new_empty(features.shape[0], 1, 1, 1).bernoulli_(keep)
        return features * mask / keep


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel: int = 3,
        stride: int = 1,
        groups: int = 1,
        affine: bool = True,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel, stride, kernel // 2, groups=groups, bias=False)
        self.norm = nn.GroupNorm(norm_groups(out_channels), out_channels, affine=affine)
        self.act = nn.SiLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(features)))


class SqueezeExcitation(nn.Module):
    """Channel recalibration. The spatial map is pooled, not attended."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = features.mean(dim=(2, 3), keepdim=True)
        scale = self.expand(torch.nn.functional.silu(self.reduce(pooled))).sigmoid()
        return features * scale


class LargeKernelBlock(nn.Module):
    """Pointwise expand, depthwise large kernel, channel gate, pointwise project."""

    def __init__(self, channels: int, kernel: int, expansion: int, drop_rate: float) -> None:
        super().__init__()
        mid = channels * expansion
        self.expand = ConvNormAct(channels, mid, kernel=1)
        self.depthwise = ConvNormAct(mid, mid, kernel=kernel, groups=mid)
        self.gate = SqueezeExcitation(mid)
        self.project = nn.Conv2d(mid, channels, 1, bias=False)
        self.out_norm = nn.GroupNorm(norm_groups(channels), channels)
        self.drop = DropPath(drop_rate)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.out_norm(self.project(self.gate(self.depthwise(self.expand(features)))))
        return features + self.drop(residual)
