"""Hierarchical backbone. The stem downsamples once, to stride 2.

P2, P3, P4, and P5 are strides 4, 8, 16, and 32. Early layers are not pooled
away before P2. Activation checkpointing is optional and off unless the
config asks for it.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from app.research.airportvisionnet.v1.blocks import ConvNormAct, LargeKernelBlock
from app.research.airportvisionnet.v1.config import ModelConfig


class Stage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int, kernel: int, expansion: int, drop_rates: list[float]) -> None:
        super().__init__()
        if len(drop_rates) != depth:
            raise ValueError("Each block needs its own stochastic-depth rate.")
        self.down = ConvNormAct(in_channels, out_channels, kernel=3, stride=2)
        self.blocks = nn.ModuleList(LargeKernelBlock(out_channels, kernel, expansion, rate) for rate in drop_rates)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.down(features)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden


def drop_schedule(depths: tuple[int, ...], rate: float) -> list[list[float]]:
    total = sum(depths)
    if total == 0:
        return [[] for _ in depths]
    schedule = torch.linspace(0, rate, total).tolist()
    groups: list[list[float]] = []
    cursor = 0
    for depth in depths:
        groups.append([float(value) for value in schedule[cursor : cursor + depth]])
        cursor += depth
    return groups


class Backbone(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.checkpoint_stages = config.checkpoint_stages
        self.stem = nn.Sequential(
            ConvNormAct(3, config.stem_channels, kernel=3, stride=2),
            ConvNormAct(config.stem_channels, config.stem_channels, kernel=3, stride=1),
        )
        rates = drop_schedule(config.stage_depths, config.drop_path_rate)
        channels = (config.stem_channels, *config.stage_channels[:-1])
        self.stages = nn.ModuleList(
            Stage(in_channels, out_channels, depth, config.kernel_size, config.expansion, drop)
            for in_channels, out_channels, depth, drop in zip(channels, config.stage_channels, config.stage_depths, rates, strict=True)
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.stem(images)
        outputs: list[torch.Tensor] = []
        for stage in self.stages:
            if self.checkpoint_stages and self.training:
                hidden = checkpoint(stage, hidden, use_reentrant=False)
            else:
                hidden = stage(hidden)
            outputs.append(hidden)
        return outputs[0], outputs[1], outputs[2], outputs[3]
