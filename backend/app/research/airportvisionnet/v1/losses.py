"""Unified detection loss.

The classification target on an assigned cell is the detached IoU of the
decoded box. Verified background targets are 0. Ignored, padded, and
unsupervised regions contribute nothing. The auxiliary term aligns the
predicted half-cell reference with the reference used to build distance
targets, so inference and the distribution share one geometry. It is not a
second quality score.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.v1.assignment import LevelTarget
from app.research.airportvisionnet.v1.config import ModelConfig
from app.research.airportvisionnet.v1.geometry import box_iou, giou_loss, level_boxes


def quality_focal(logits: torch.Tensor, target: torch.Tensor, gamma: float) -> torch.Tensor:
    """Quality focal loss. ``target`` is in ``[0, 1]`` and may be a soft IoU."""
    probability = logits.sigmoid()
    modulating = (target - probability).abs().pow(gamma)
    return modulating * F.binary_cross_entropy_with_logits(logits, target, reduction="none")


def distribution_focal(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``logits`` is ``(N, bins)`` and ``target`` is in ``[0, reg_max]`` without clamping."""
    bins = logits.shape[-1]
    reg_max = bins - 1
    if target.numel() and (float(target.min()) < -1e-4 or float(target.max()) > reg_max + 1e-4):
        raise ValueError("Distribution focal loss received a target outside the bins. It was not clamped.")
    left = target.floor().long().clamp(0, reg_max)
    right = (left + 1).clamp(max=reg_max)
    right_weight = (target - left.to(target.dtype)).clamp(0, 1)
    left_weight = 1.0 - right_weight
    log_prob = logits.log_softmax(dim=-1)
    left_term = left_weight * log_prob.gather(-1, left.unsqueeze(-1)).squeeze(-1)
    right_term = right_weight * log_prob.gather(-1, right.unsqueeze(-1)).squeeze(-1)
    return -(left_term + right_term)


def detection_loss(
    outputs: dict[str, list[torch.Tensor] | torch.Tensor],
    targets: list[list[LevelTarget]],
    config: ModelConfig,
) -> dict[str, torch.Tensor | int]:
    device = outputs["cls_logits"][0].device
    cls_pos = torch.zeros((), device=device)
    cls_neg = torch.zeros((), device=device)
    localization = torch.zeros((), device=device)
    distribution = torch.zeros((), device=device)
    reference = torch.zeros((), device=device)
    positives = 0
    negatives = 0
    for batch_index, levels in enumerate(targets):
        for level_index, target in enumerate(levels):
            cls_logits = outputs["cls_logits"][level_index][batch_index]
            boxes, offset, _distances = level_boxes(
                outputs["distance_logits"][level_index][batch_index : batch_index + 1],
                outputs["offset_logits"][level_index][batch_index : batch_index + 1],
                target.stride,
                config.reg_max,
            )
            boxes = boxes[0]
            offset = offset[0]
            positive = target.positive
            ignore = target.ignore & ~positive
            supervised = target.supervised.to(device=device, dtype=torch.bool)
            soft = torch.zeros_like(cls_logits)
            if int(positive.sum()) > 0:
                rows, cols = positive.nonzero(as_tuple=True)
                predicted = boxes[:, rows, cols].transpose(0, 1)
                truth = target.box[:, rows, cols].transpose(0, 1)
                overlap = box_iou(predicted, truth).diag().detach()
                soft[target.label[rows, cols], rows, cols] = overlap
                localization = localization + giou_loss(predicted, truth).sum()
                distance_logits = outputs["distance_logits"][level_index][batch_index]
                bins = config.reg_max + 1
                side_logits = distance_logits.view(4, bins, *distance_logits.shape[-2:])[:, :, rows, cols]
                side_logits = side_logits.permute(2, 0, 1).reshape(-1, bins)
                side_target = target.distance[:, rows, cols].transpose(0, 1).reshape(-1)
                distribution = distribution + distribution_focal(side_logits, side_target).sum()
                reference = reference + (offset[:, rows, cols] - target.offset[:, rows, cols]).abs().sum()
            focal = quality_focal(cls_logits, soft, config.focal_gamma)
            positive_channel = torch.zeros_like(focal, dtype=torch.bool)
            if int(positive.sum()) > 0:
                rows, cols = positive.nonzero(as_tuple=True)
                positive_channel[target.label[rows, cols], rows, cols] = True
            positive_channel = positive_channel & supervised.view(-1, 1, 1)
            negative_channel = supervised.view(-1, 1, 1) & ~ignore.unsqueeze(0) & ~positive_channel
            if int(positive_channel.sum()) > 0:
                cls_pos = cls_pos + focal[positive_channel].sum()
                positives += int(positive_channel.sum())
            if int(negative_channel.sum()) > 0:
                cls_neg = cls_neg + focal[negative_channel].sum()
                negatives += int(negative_channel.sum())
    if positives == 0 and negatives == 0:
        classification = cls_pos
    elif positives == 0:
        classification = cls_neg / negatives
    else:
        classification = cls_pos / positives + (cls_neg / negatives if negatives else cls_neg)
    normalizer = max(positives, 1)
    total = (
        config.loss_cls * classification
        + config.loss_iou * localization / normalizer
        + config.loss_dfl * distribution / normalizer / 4.0
        + config.loss_aux * reference / normalizer / 2.0
    )
    return {
        "total": total,
        "classification": classification.detach(),
        "localization": (localization.detach() / normalizer),
        "distribution": (distribution.detach() / normalizer / 4.0),
        "reference": (reference.detach() / normalizer / 2.0),
        "positives": positives,
        "negatives": negatives,
    }
