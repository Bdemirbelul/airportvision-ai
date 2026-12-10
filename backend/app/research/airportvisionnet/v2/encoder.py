"""Shared visual encoder for AirportVisionNet v0.2.

The topology matches v0.1: stride-2 stem, three residual stages, and the same
FPN-style sum. Batch norm is not used. A batch of one image made v0.1's
running statistics disagree with the features the optimizer saw. Group norm
uses the same affine scale and shift without those running statistics.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.model import FeaturePyramid

_GROUPS = 8


class ConvNorm(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        if out_channels % _GROUPS:
            raise ValueError(f"{out_channels} channels is not divisible by {_GROUPS} groups.")
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm = nn.GroupNorm(_GROUPS, out_channels)
        self.act = nn.SiLU()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(images)))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = ConvNorm(channels, channels)
        self.second = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.norm = nn.GroupNorm(_GROUPS, channels)
        self.act = nn.SiLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.norm(self.second(self.first(features)))
        return self.act(features + residual)


class Stage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int) -> None:
        super().__init__()
        self.down = ConvNorm(in_channels, out_channels, stride=2)
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(depth)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(features))


class VisualEncoder(nn.Module):
    """Return stride-4/8/16/32 maps. Detection reads 8, 16, and 32."""

    def __init__(
        self,
        stem_channels: int = 16,
        stage_channels: tuple[int, int, int] = (32, 64, 96),
        residual_depth: int = 1,
        fused_channels: int = 32,
    ) -> None:
        super().__init__()
        c3, c4, c5 = stage_channels
        self.stride2 = ConvNorm(3, stem_channels, stride=2)
        self.stride4 = ConvNorm(stem_channels, stem_channels, stride=2)
        self.stride8 = Stage(stem_channels, c3, residual_depth)
        self.stride16 = Stage(c3, c4, residual_depth)
        self.stride32 = Stage(c4, c5, residual_depth)
        self.pyramid = FeaturePyramid((stem_channels, c3, c4, c5), fused_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        level4 = self.stride4(self.stride2(images))
        level8 = self.stride8(level4)
        level16 = self.stride16(level8)
        level32 = self.stride32(level16)
        fused4, fused8, fused16, fused32 = self.pyramid((level4, level8, level16, level32))
        return {"stride4": fused4, "stride8": fused8, "stride16": fused16, "stride32": fused32}
