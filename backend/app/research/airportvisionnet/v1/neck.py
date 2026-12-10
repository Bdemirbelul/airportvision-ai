"""Bidirectional fusion with non-negative normalized weights.

Each node computes

    F = sum_i softplus(w_i) F_i / (eps + sum_i softplus(w_i))

and adds the level's own projected map back, so fusion cannot erase it.
Spatial sizes are aligned explicitly before the sum. Context runs only on
P4 and P5.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.v1.attention import SpatialContext
from app.research.airportvisionnet.v1.blocks import ConvNormAct
from app.research.airportvisionnet.v1.config import ModelConfig


def normalized_weighted_sum(features: list[torch.Tensor], raw_weights: torch.Tensor, eps: float) -> torch.Tensor:
    if len(features) != int(raw_weights.shape[0]):
        raise ValueError("Each fused map needs one weight.")
    weights = F.softplus(raw_weights)
    mixed = features[0] * 0
    for weight, feature in zip(weights, features, strict=True):
        mixed = mixed + weight * feature
    return mixed / (eps + weights.sum())


class FusionNode(nn.Module):
    def __init__(self, channels: int, inputs: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.raw = nn.Parameter(torch.ones(inputs))
        self.mix = ConvNormAct(channels, channels, kernel=3)

    def forward(self, native: torch.Tensor, neighbors: list[torch.Tensor]) -> torch.Tensor:
        aligned = [native]
        for neighbor in neighbors:
            if neighbor.shape[-2:] != native.shape[-2:]:
                neighbor = F.interpolate(neighbor, size=native.shape[-2:], mode="nearest")
            aligned.append(neighbor)
        mixed = normalized_weighted_sum(aligned, self.raw, self.eps)
        return native + self.mix(mixed)


class BidirectionalNeck(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        fused = config.fused_channels
        self.project = nn.ModuleList(ConvNormAct(channels, fused, kernel=1) for channels in config.stage_channels)
        self.top_down = nn.ModuleList(FusionNode(fused, 2, config.fusion_eps) for _ in range(config.fusion_depth * 3))
        self.bottom_up = nn.ModuleList(FusionNode(fused, 2, config.fusion_eps) for _ in range(config.fusion_depth * 3))
        self.downsample = nn.ModuleList(ConvNormAct(fused, fused, kernel=3, stride=2) for _ in range(config.fusion_depth * 3))
        self.context_p4 = SpatialContext(fused, config.kernel_size)
        self.context_p5 = SpatialContext(fused, config.kernel_size)
        self.fusion_depth = config.fusion_depth

    def forward(self, features: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, ...]:
        current = [project(level) for project, level in zip(self.project, features, strict=True)]
        projected = tuple(current)
        for repeat in range(self.fusion_depth):
            top = [current[0], current[1], current[2], current[3]]
            for level in (2, 1, 0):
                node = self.top_down[repeat * 3 + (2 - level)]
                top[level] = node(current[level], [top[level + 1]])
            bottom = [top[0], top[1], top[2], top[3]]
            for level in (1, 2, 3):
                node = self.bottom_up[repeat * 3 + (level - 1)]
                reduced = self.downsample[repeat * 3 + (level - 1)](bottom[level - 1])
                bottom[level] = node(top[level], [reduced])
            current = bottom
        outputs = [level + skip for level, skip in zip(current, projected, strict=True)]
        outputs[2] = self.context_p4(outputs[2])
        outputs[3] = self.context_p5(outputs[3])
        return tuple(outputs)
