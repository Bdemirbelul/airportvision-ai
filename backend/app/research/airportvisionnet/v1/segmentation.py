"""Semantic segmentation on the shared v1 pyramid.

The classes are the verified AirportVisionNet segmentation names: aircraft,
tug, worker, safety-vest, and cone. Runway, taxiway, and apron are not
segmentation classes. Those surfaces stay in the configured zone geometry.

Logits are not trained here. An untrained head is not a segmentation result.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.v1.blocks import ConvNormAct
from app.research.airportvisionnet.vocabulary import SEGMENTATION_CLASSES

IGNORE_INDEX = 255
SEGMENTATION_NAMES: tuple[str, ...] = tuple(name for _canonical, name in SEGMENTATION_CLASSES)
NUM_SEGMENTATION_CLASSES = len(SEGMENTATION_NAMES)


class SegmentationDecoder(nn.Module):
    """Top-down decoder with skip additions, optional boundary logits, and auxiliary heads.

    ``width`` and ``depth`` set the decoder, not the RGB detector. The finest
    fused map is stride 4. Logits are bilinearly refined to ``output_size``.
    """

    def __init__(self, in_channels: int, num_classes: int = NUM_SEGMENTATION_CLASSES, width: int = 32, depth: int = 1, auxiliary: bool = True, boundary: bool = True) -> None:
        super().__init__()
        if num_classes != NUM_SEGMENTATION_CLASSES:
            raise ValueError(f"Segmentation supports the {NUM_SEGMENTATION_CLASSES} verified classes, not {num_classes}.")
        if width < 8 or depth < 1:
            raise ValueError("Decoder width must be at least 8 and depth at least 1.")
        self.num_classes = num_classes
        self.project = nn.ModuleList(nn.Conv2d(in_channels, width, kernel_size=1) for _ in range(4))
        self.refine = nn.ModuleList(nn.Sequential(*(ConvNormAct(width, width) for _ in range(depth))) for _ in range(4))
        self.logits = nn.Conv2d(width, num_classes, kernel_size=1)
        self.boundary_head = nn.Conv2d(width, 1, kernel_size=1) if boundary else None
        if self.boundary_head is not None:
            nn.init.zeros_(self.boundary_head.weight)
            nn.init.zeros_(self.boundary_head.bias)
        self.aux_heads = nn.ModuleList(nn.Conv2d(width, num_classes, kernel_size=1) for _ in range(2)) if auxiliary else None

    def forward(self, features: tuple[torch.Tensor, ...], output_size: tuple[int, int]) -> dict[str, torch.Tensor | list[torch.Tensor] | None]:
        if len(features) != 4:
            raise ValueError("Segmentation expects the four fused levels.")
        hidden = self.refine[3](self.project[3](features[3]))
        auxiliary: list[torch.Tensor] = []
        for index in (2, 1, 0):
            hidden = F.interpolate(hidden, size=features[index].shape[-2:], mode="bilinear", align_corners=True)
            hidden = self.refine[index](hidden + self.project[index](features[index]))
            if self.aux_heads is not None and index in (2, 1):
                auxiliary.append(self.aux_heads[0 if index == 2 else 1](hidden))
        refined = F.interpolate(hidden, size=output_size, mode="bilinear", align_corners=True)
        boundary = self.boundary_head(refined) if self.boundary_head is not None else None
        return {"logits": self.logits(refined), "boundary": boundary, "auxiliary": auxiliary}


@dataclass(frozen=True)
class SegmentationLossWeights:
    cross_entropy: float = 1.0
    dice: float = 1.0
    boundary: float = 0.5


def _dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> tuple[torch.Tensor, int]:
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0, 0
    probability = logits.float().softmax(dim=1)
    total = logits.new_zeros(())
    used = 0
    for class_id in range(logits.shape[1]):
        positive = (target == class_id) & valid
        if not bool(positive.any()):
            continue
        prediction = probability[:, class_id][valid]
        truth = positive[valid].float()
        intersection = (prediction * truth).sum()
        denom = prediction.sum() + truth.sum()
        total = total + (1.0 - (2.0 * intersection + 1.0) / (denom + 1.0))
        used += 1
    if used == 0:
        return logits.sum() * 0.0, 0
    return total / used, used


def _boundary_target(target: torch.Tensor, ignore_index: int) -> torch.Tensor:
    """A pixel is a boundary when a 4-neighbor has another valid class."""
    valid = target != ignore_index
    shifted = [
        F.pad(target[:, 1:, :], (0, 0, 0, 1), value=ignore_index),
        F.pad(target[:, :-1, :], (0, 0, 1, 0), value=ignore_index),
        F.pad(target[:, :, 1:], (0, 1, 0, 0), value=ignore_index),
        F.pad(target[:, :, :-1], (1, 0, 0, 0), value=ignore_index),
    ]
    edge = torch.zeros_like(target, dtype=torch.bool)
    for neighbor in shifted:
        neighbor_valid = neighbor != ignore_index
        edge = edge | (valid & neighbor_valid & (neighbor != target))
    return edge.float()


def segmentation_loss(
    outputs: dict[str, torch.Tensor | list[torch.Tensor] | None],
    target: torch.Tensor,
    *,
    weights: SegmentationLossWeights | None = None,
    ignore_index: int = IGNORE_INDEX,
    supervise: bool = True,
) -> dict[str, torch.Tensor | int]:
    """``L_seg = λ_ce L_ce + λ_dice L_dice + λ_boundary L_boundary``.

    Ignored pixels and a ``supervise=False`` sample contribute a connected zero.
    Classes with no positive pixels are left out of the Dice mean.
    """
    weights = weights or SegmentationLossWeights()
    logits = outputs["logits"]
    assert isinstance(logits, torch.Tensor)
    if not supervise:
        zero = logits.sum() * 0.0
        return {"total": zero, "cross_entropy": zero.detach(), "dice": zero.detach(), "boundary": zero.detach(), "valid_pixels": 0}
    if logits.shape[-2:] != target.shape[-2:]:
        raise ValueError("Segmentation logits and the mask must share a spatial size.")
    valid = target != ignore_index
    if bool(valid.any()):
        cross = F.cross_entropy(logits.float(), target.long(), ignore_index=ignore_index, reduction="mean")
    else:
        cross = logits.sum() * 0.0
    dice, _used = _dice_loss(logits, target, ignore_index)
    boundary_term = logits.sum() * 0.0
    boundary_logits = outputs.get("boundary")
    if isinstance(boundary_logits, torch.Tensor) and weights.boundary != 0.0 and bool(valid.any()):
        edge = _boundary_target(target, ignore_index)
        boundary_term = F.binary_cross_entropy_with_logits(boundary_logits.float()[:, 0][valid], edge[valid])
    auxiliary = logits.sum() * 0.0
    extra = outputs.get("auxiliary")
    if isinstance(extra, list):
        for head in extra:
            auxiliary = auxiliary + head.float().sum() * 0.0
    total = weights.cross_entropy * cross + weights.dice * dice + weights.boundary * boundary_term + auxiliary
    return {
        "total": total,
        "cross_entropy": cross.detach(),
        "dice": dice.detach(),
        "boundary": boundary_term.detach(),
        "valid_pixels": int(valid.sum()),
    }
