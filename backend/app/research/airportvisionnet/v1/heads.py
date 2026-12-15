"""Shared detection towers.

The historical head emits one class logit. Its sigmoid is the detection score,
and the training target of that logit is a detached IoU. The factorized
candidate keeps that head available and, when selected, adds one quality logit
read from the classification tower. The box tower is a separate stack.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.v1.blocks import ConvNormAct
from app.research.airportvisionnet.v1.config import STRIDES, ModelConfig
from app.research.airportvisionnet.v1.scale import distance_unit


class DetectionHeads(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.fused_channels
        self.strides = STRIDES
        self.reg_max = config.reg_max
        self.num_classes = config.num_classes
        self.score_mode = str(getattr(config, "score_mode", "joint"))
        self.quality_exponent = float(getattr(config, "quality_exponent", 1.0))
        # The second classification norm drops its learned scale and shift only
        # in the factorized candidate. Those 2*width parameters pay for the
        # quality convolution. The joint head keeps both affine norms.
        self.cls_tower = nn.Sequential(
            ConvNormAct(width, width),
            ConvNormAct(width, width, affine=self.score_mode == "joint"),
        )
        self.box_tower = nn.Sequential(ConvNormAct(width, width), ConvNormAct(width, width))
        self.cls = nn.Conv2d(width, config.num_classes, 3, padding=1)
        self.quality = nn.Conv2d(width, 1, kernel_size=1) if self.score_mode == "factorized" else None
        self.dist = nn.Conv2d(width, 4 * (config.reg_max + 1), 3, padding=1)
        self.offset = nn.Conv2d(width, 2, 3, padding=1)
        self.distance_frame = config.distance_frame
        self.reference_canvas = int(config.reference_canvas)
        # One bias per level. The towers are shared, so P2 and P5 would otherwise
        # be forced to the same distance prior. Zeros leave the shared prior unchanged.
        if config.level_distance_bias:
            self.level_distance_bias = nn.Parameter(torch.zeros(len(STRIDES), 4 * (config.reg_max + 1)))
        else:
            self.level_distance_bias = None

    def forward(self, features: tuple[torch.Tensor, ...]) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        if len(features) != 4:
            raise ValueError("Detection expects P2, P3, P4, and P5.")
        classes: list[torch.Tensor] = []
        qualities: list[torch.Tensor] = []
        distances: list[torch.Tensor] = []
        offsets: list[torch.Tensor] = []
        canvas_h = int(features[0].shape[-2]) * int(self.strides[0])
        canvas_w = int(features[0].shape[-1]) * int(self.strides[0])
        if self.distance_frame == "reference" and canvas_h != canvas_w:
            raise ValueError("Reference-frame distances expect a square canvas.")
        unit_scale = distance_unit(self.distance_frame, canvas_h, self.reference_canvas)
        for index, level in enumerate(features):
            classified = self.cls_tower(level)
            classes.append(self.cls(classified))
            if self.quality is not None:
                qualities.append(self.quality(classified))
            localized = self.box_tower(level)
            distance = self.dist(localized)
            if self.level_distance_bias is not None:
                distance = distance + self.level_distance_bias[index].view(1, -1, 1, 1)
            distances.append(distance)
            offsets.append(self.offset(localized))
        result: dict[str, list[torch.Tensor] | torch.Tensor] = {
            "strides": torch.tensor(self.strides),
            "cls_logits": classes,
            "distance_logits": distances,
            "offset_logits": offsets,
            "distance_unit_scale": distances[0].new_tensor([unit_scale]),
        }
        if self.quality is not None:
            result["quality_logits"] = qualities
            result["quality_exponent"] = classes[0].new_tensor([self.quality_exponent])
        return result
