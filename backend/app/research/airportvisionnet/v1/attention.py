"""Spatial context at coarse feature levels.

P2 is a high-resolution map. A global attention matrix there is quadratic in
the pixel count and is not used. Context at P4 and P5 is a depthwise large
kernel plus a pointwise mix, which stays linear in the number of cells.
This module does not predict box coordinates.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.v1.config import norm_groups


class SpatialContext(nn.Module):
    def __init__(self, channels: int, kernel: int = 7) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel, padding=kernel // 2, groups=channels, bias=False)
        self.pointwise = nn.Conv2d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(norm_groups(channels), channels)
        self.act = nn.SiLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        context = self.act(self.norm(self.pointwise(self.depthwise(features))))
        return features + context
