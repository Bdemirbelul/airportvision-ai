"""Logit priors.

Classification starts near the foreground prior, so an untrained network does
not decode a detection at an operational threshold of 0.05. Each side's
distance distribution starts peaked on one bin. Weights stay small so
gradients still reach the towers.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from app.research.airportvisionnet.v1.config import ModelConfig


def initialize(module: nn.Module, config: ModelConfig) -> None:
    prior = config.foreground_prior
    class_bias = math.log(prior / (1.0 - prior))
    if not hasattr(module, "heads"):
        raise TypeError("Initialization expects the v1 detector.")
    heads = module.heads
    nn.init.normal_(heads.cls.weight, std=1e-4)
    nn.init.constant_(heads.cls.bias, class_bias)
    quality = getattr(heads, "quality", None)
    if isinstance(quality, nn.Conv2d):
        nn.init.normal_(quality.weight, std=1e-4)
        nn.init.zeros_(quality.bias)
    nn.init.normal_(heads.dist.weight, std=1e-4)
    nn.init.zeros_(heads.dist.bias)
    bins = config.reg_max + 1
    with torch.no_grad():
        for side in range(4):
            heads.dist.bias[side * bins + config.distance_prior_bin] = 6.0
    nn.init.normal_(heads.offset.weight, std=1e-4)
    nn.init.zeros_(heads.offset.bias)
    level_bias = getattr(heads, "level_distance_bias", None)
    if isinstance(level_bias, nn.Parameter):
        nn.init.zeros_(level_bias)
