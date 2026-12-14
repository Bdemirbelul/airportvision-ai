"""Unified detection loss.

The classification target on an assigned cell is the detached IoU of the
decoded box. Verified background targets are 0. Ignored, padded, and
unsupervised regions contribute nothing.

``M(i, c)`` is the class-supervision bit copied from the dataset onto
``LevelTarget.supervised``. Positive and negative quality-focal terms are
normalized separately:

``Z+`` is the number of supervised positive class-cells.
``Z-`` is the number of supervised negative class-cells.
``L_cls = sum(M * QFL on positives) / Z+ + sum(M * QFL on negatives) / Z-``.

Optional positive class weights replace the positive denominator with the sum
of those weights, so the positive term stays a weighted mean. Weights of 1
reproduce the unweighted mean. ``hard_negative_per_class`` keeps quality focal
loss and mines a separate background budget for every supervised class, so a
rare class is not dropped because another class has larger background logits.

A missing ``Z`` is omitted, so an unsupervised class adds neither term. The
auxiliary term aligns the predicted half-cell reference with the reference
used to build distance targets, so inference and the distribution share one
geometry. It is not a second quality score.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.v1.assignment import LevelTarget
from app.research.airportvisionnet.v1.config import ModelConfig
from app.research.airportvisionnet.v1.geometry import box_iou, giou_loss, level_boxes
from app.research.airportvisionnet.v1.scale import distance_unit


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


def _connected_zero(outputs: dict[str, list[torch.Tensor] | torch.Tensor]) -> torch.Tensor:
    """A zero that still reaches the heads, for a batch with nothing to supervise."""
    return (
        outputs["cls_logits"][0].float().sum()
        + outputs["distance_logits"][0].float().sum()
        + outputs["offset_logits"][0].float().sum()
    ) * 0.0


def detection_loss(
    outputs: dict[str, list[torch.Tensor] | torch.Tensor],
    targets: list[list[LevelTarget]],
    config: ModelConfig,
) -> dict[str, torch.Tensor | int]:
    """One background strategy is active. The default is quality focal loss.

    ``balanced`` uses plain BCE with separate positive and negative means.
    ``hard_negative`` keeps quality focal loss and limits background to the
    hardest cells across all classes. ``hard_negative_per_class`` uses the
    same ratio inside each class. ``focal_background`` applies focal modulation
    only on verified background. Object interiors, ignore regions, and
    unsupervised classes never enter the negative set.
    """
    device = outputs["cls_logits"][0].device
    strategy = config.background_strategy
    canvas = int(outputs["cls_logits"][0].shape[-2]) * int(outputs["strides"][0])
    unit_scale = distance_unit(getattr(config, "distance_frame", "stride"), canvas, int(getattr(config, "reference_canvas", 640)))
    stored_scale = outputs.get("distance_unit_scale")
    if isinstance(stored_scale, torch.Tensor) and stored_scale.numel():
        if abs(float(stored_scale.detach().reshape(-1)[0]) - unit_scale) > 1.0e-5:
            raise RuntimeError("The head distance unit does not match the loss config.")
    class_weights = None
    if config.positive_class_weights is not None:
        class_weights = torch.tensor(config.positive_class_weights, device=device, dtype=torch.float32)
        if int(class_weights.numel()) != int(outputs["cls_logits"][0].shape[1]):
            raise ValueError("Positive class weights do not match the classification head.")
    cls_pos = torch.zeros((), device=device, dtype=torch.float32)
    cls_neg = torch.zeros((), device=device, dtype=torch.float32)
    positive_mass = torch.zeros((), device=device, dtype=torch.float32)
    localization = torch.zeros((), device=device, dtype=torch.float32)
    distribution = torch.zeros((), device=device, dtype=torch.float32)
    reference = torch.zeros((), device=device, dtype=torch.float32)
    positives = 0
    negatives = 0
    positive_iou_sum = torch.zeros((), device=device, dtype=torch.float32)
    class_iou_sum = torch.zeros(int(config.num_classes), device=device, dtype=torch.float32)
    offset_abs_sum = torch.zeros((), device=device, dtype=torch.float32)
    saturated_sides = 0
    hard_negatives: list[torch.Tensor] = []
    class_hard: list[torch.Tensor] = []
    for batch_index, levels in enumerate(targets):
        for level_index, target in enumerate(levels):
            cls_logits = outputs["cls_logits"][level_index][batch_index].float()
            boxes, offset, _distances = level_boxes(
                outputs["distance_logits"][level_index][batch_index : batch_index + 1],
                outputs["offset_logits"][level_index][batch_index : batch_index + 1],
                target.stride,
                config.reg_max,
                unit_scale,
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
                positive_iou_sum = positive_iou_sum + overlap.sum()
                class_ids = target.label[rows, cols].detach().long().reshape(-1)
                iou_values = overlap.reshape(-1)
                if class_ids.numel() == iou_values.numel():
                    for class_id in class_ids.unique().tolist():
                        class_index = int(class_id)
                        if 0 <= class_index < int(class_iou_sum.numel()):
                            class_iou_sum[class_index] = class_iou_sum[class_index] + iou_values[class_ids == class_index].sum()
                soft[target.label[rows, cols], rows, cols] = overlap
                localization = localization + giou_loss(predicted, truth).sum()
                distance_logits = outputs["distance_logits"][level_index][batch_index].float()
                bins = config.reg_max + 1
                side_logits = distance_logits.view(4, bins, *distance_logits.shape[-2:])[:, :, rows, cols]
                side_logits = side_logits.permute(2, 0, 1).reshape(-1, bins)
                side_target = target.distance[:, rows, cols].transpose(0, 1).reshape(-1)
                saturated_sides += int((side_target >= float(config.reg_max) - 1.0).sum())
                distribution = distribution + distribution_focal(side_logits, side_target).sum()
                offset_error = (offset[:, rows, cols] - target.offset[:, rows, cols]).abs()
                offset_abs_sum = offset_abs_sum + offset_error.sum()
                reference = reference + offset_error.sum()
            if strategy == "balanced":
                positive_point = F.binary_cross_entropy_with_logits(cls_logits, soft, reduction="none")
                negative_point = positive_point
            elif strategy == "focal_background":
                positive_point = F.binary_cross_entropy_with_logits(cls_logits, soft, reduction="none")
                negative_point = quality_focal(cls_logits, torch.zeros_like(soft), config.focal_gamma)
            else:
                positive_point = quality_focal(cls_logits, soft, config.focal_gamma)
                negative_point = positive_point
            positive_channel = torch.zeros_like(positive_point, dtype=torch.bool)
            if int(positive.sum()) > 0:
                rows, cols = positive.nonzero(as_tuple=True)
                positive_channel[target.label[rows, cols], rows, cols] = True
            positive_channel = positive_channel & supervised.view(-1, 1, 1)
            negative_channel = supervised.view(-1, 1, 1) & ~ignore.unsqueeze(0) & ~positive_channel
            if int(positive_channel.sum()) > 0:
                if class_weights is None:
                    cls_pos = cls_pos + positive_point[positive_channel].sum()
                    positive_mass = positive_mass + float(int(positive_channel.sum()))
                else:
                    weight_map = class_weights.view(-1, 1, 1).expand_as(positive_point)
                    cls_pos = cls_pos + (positive_point * weight_map)[positive_channel].sum()
                    positive_mass = positive_mass + weight_map[positive_channel].sum()
                positives += int(positive_channel.sum())
            if int(negative_channel.sum()) > 0 and strategy == "hard_negative":
                hard_negatives.append(negative_point[negative_channel])
            elif int(negative_channel.sum()) > 0 and strategy == "hard_negative_per_class":
                for class_index in range(int(negative_channel.shape[0])):
                    mask = negative_channel[class_index]
                    available = int(mask.sum())
                    if available == 0:
                        continue
                    values = negative_point[class_index][mask]
                    class_positives = int(positive_channel[class_index].sum())
                    limit = min(available, max(config.hard_negative_ratio * max(class_positives, 1), 1))
                    chosen = torch.topk(values.detach(), limit).indices
                    class_hard.append(values[chosen])
            elif int(negative_channel.sum()) > 0:
                cls_neg = cls_neg + negative_point[negative_channel].sum()
                negatives += int(negative_channel.sum())
    if hard_negatives:
        stacked = torch.cat(hard_negatives)
        limit = min(int(stacked.numel()), max(config.hard_negative_ratio * max(positives, 1), 1))
        chosen = torch.topk(stacked.detach(), limit).indices
        cls_neg = stacked[chosen].sum()
        negatives = limit
    if class_hard:
        stacked = torch.cat(class_hard)
        cls_neg = cls_neg + stacked.sum()
        negatives += int(stacked.numel())
    if positives == 0 and negatives == 0:
        classification = _connected_zero(outputs)
        positive_term = classification
        negative_term = classification
    elif positives == 0:
        negative_term = cls_neg / negatives
        positive_term = cls_pos
        classification = negative_term
    else:
        positive_term = cls_pos / positive_mass
        negative_term = cls_neg / negatives if negatives else cls_neg
        classification = positive_term + negative_term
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
        "classification_positive": positive_term.detach(),
        "classification_negative": negative_term.detach(),
        "localization": (localization.detach() / normalizer),
        "distribution": (distribution.detach() / normalizer / 4.0),
        "reference": (reference.detach() / normalizer / 2.0),
        "positives": positives,
        "negatives": negatives,
        "positive_iou_sum": positive_iou_sum.detach(),
        "quality_target_sum": positive_iou_sum.detach(),
        "offset_abs_sum": offset_abs_sum.detach(),
        "saturated_sides": saturated_sides,
        "strategy": strategy,
        **{f"positive_iou_class_{index}": class_iou_sum[index].detach() for index in range(int(class_iou_sum.numel()))},
    }
