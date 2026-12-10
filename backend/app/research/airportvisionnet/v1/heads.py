"""Shared detection towers.

Classification logits are the quality-aware score. There is no second quality
head, so inference cannot multiply two estimates of the same localization quality.
The box head emits a categorical distribution per side plus a half-cell offset.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.v1.blocks import ConvNormAct
from app.research.airportvisionnet.v1.config import STRIDES, ModelConfig


class DetectionHeads(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.fused_channels
        self.strides = STRIDES
        self.reg_max = config.reg_max
        self.num_classes = config.num_classes
        self.cls_tower = nn.Sequential(ConvNormAct(width, width), ConvNormAct(width, width))
        self.box_tower = nn.Sequential(ConvNormAct(width, width), ConvNormAct(width, width))
        self.cls = nn.Conv2d(width, config.num_classes, 3, padding=1)
        self.dist = nn.Conv2d(width, 4 * (config.reg_max + 1), 3, padding=1)
        self.offset = nn.Conv2d(width, 2, 3, padding=1)

    def forward(self, features: tuple[torch.Tensor, ...]) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        if len(features) != 4:
            raise ValueError("Detection expects P2, P3, P4, and P5.")
        classes: list[torch.Tensor] = []
        distances: list[torch.Tensor] = []
        offsets: list[torch.Tensor] = []
        for level in features:
            classes.append(self.cls(self.cls_tower(level)))
            localized = self.box_tower(level)
            distances.append(self.dist(localized))
            offsets.append(self.offset(localized))
        return {
            "strides": torch.tensor(self.strides),
            "cls_logits": classes,
            "distance_logits": distances,
            "offset_logits": offsets,
        }
