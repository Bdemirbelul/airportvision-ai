"""Partial-supervision segmentation objectives.

Ignored pixels are excluded from cross-entropy and Dice. Unlabeled pixels are
not background. A class with no valid pixels in the batch contributes no Dice term.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.unified import IGNORE_INDEX


def class_weights_from_counts(counts: torch.Tensor, cap: float = 10.0) -> torch.Tensor:
    """Inverse frequency, mean-normalized, with an upper cap. Zeros stay zero."""
    total = counts.sum().clamp(min=1)
    frequency = counts / total
    present = frequency > 0
    weights = torch.zeros_like(frequency)
    raw = torch.zeros_like(frequency)
    raw[present] = torch.clamp(1.0 / frequency[present], max=cap)
    if bool(present.any()):
        raw[present] = raw[present] / raw[present].mean()
    weights[present] = raw[present]
    return weights


def masked_cross_entropy(
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    loss = nn.functional.cross_entropy(logits, target.long(), weight=weights, ignore_index=ignore_index, reduction="none")
    return loss[valid].sum() / valid.sum()


def masked_dice(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    probabilities = logits.softmax(dim=1).permute(0, 2, 3, 1)[valid]
    labels = target[valid].long()
    one_hot = nn.functional.one_hot(labels, logits.shape[1]).to(dtype=probabilities.dtype)
    present = one_hot.sum(dim=0) > 0
    intersection = (probabilities * one_hot).sum(dim=0)
    denominator = probabilities.sum(dim=0) + one_hot.sum(dim=0)
    dice = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    return dice[present].mean()


def segmentation_objective(
    logits: torch.Tensor,
    target: torch.Tensor,
    mode: str,
    weights: torch.Tensor | None = None,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    if mode == "cross-entropy":
        return masked_cross_entropy(logits, target, ignore_index)
    if mode == "balanced-cross-entropy":
        return masked_cross_entropy(logits, target, ignore_index, weights)
    if mode == "balanced-cross-entropy-dice":
        return masked_cross_entropy(logits, target, ignore_index, weights) + masked_dice(logits, target, ignore_index)
    raise ValueError(f"Unknown segmentation objective {mode}.")


def partial_iou(prediction: torch.Tensor, target: torch.Tensor, classes: int, ignore_index: int = IGNORE_INDEX) -> dict[int, float | None]:
    """IoU on supervised pixels only. A class with no supervised pixels is None."""
    valid = target != ignore_index
    scores: dict[int, float | None] = {}
    for class_index in range(classes):
        truth = (target == class_index) & valid
        if not bool(truth.any()):
            scores[class_index] = None
            continue
        guess = (prediction == class_index) & valid
        intersection = (truth & guess).sum()
        union = (truth | guess).sum()
        scores[class_index] = float(intersection / union.clamp(min=1))
    return scores
