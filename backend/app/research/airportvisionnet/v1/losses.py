"""Unified detection loss.

The classification target on an assigned cell is the detached IoU of the
decoded box. Verified background targets are 0. Ignored, padded, and
unsupervised regions contribute nothing.

``M(i, c)`` is the class-supervision bit copied from the dataset onto
``LevelTarget.supervised``. Positive and negative quality-focal terms are
normalized separately:

``Z+`` is the number of supervised positive class-cells, or the sum of the
positive class weights when those weights are set. ``Z-`` is the number of
negative class-cells that the active strategy actually supervises.

``L_cls = sum(QFL on positives) / Z+ + sum(QFL on the supervised negatives) / Z-``.

For ``quality_focal``, ``balanced``, and ``focal_background``, every verified
background class-cell enters ``Z-``. For ``hard_negative`` and
``hard_negative_per_class``, ``Z-`` is the selected budget, with the historical
per-level rule left unchanged. For ``hybrid_background``, the budget is
the larger of the positive-relative count and ``background_floor``, then
capped by ``background_cap``. Half of that budget is the hardest cells and
the rest is a deterministic stride. For ``positive_relative`` and
``class_balanced_hard_negative``, ``Z-`` is the per-image budget from
``negative_supervision.py``. No extra coefficient is applied.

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
from app.research.airportvisionnet.v1.geometry import box_iou, ciou_loss, giou_loss, level_boxes
from app.research.airportvisionnet.v1.negative_supervision import (
    POSITIVE_BUDGET_STRATEGIES,
    hybrid_negative_indices,
    image_negative_budget,
    select_hard_negatives,
)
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
    *,
    retain_classification: bool = False,
) -> dict[str, object]:
    """One background strategy is active. The default is quality focal loss.

    ``balanced`` uses plain BCE with separate positive and negative means.
    ``hard_negative`` keeps quality focal loss and limits background to the
    hardest cells across all classes. ``hard_negative_per_class`` uses the
    same ratio inside each class, once per pyramid level, which is the B1 rule.
    ``focal_background`` applies focal modulation only on verified background.
    ``positive_relative`` and ``class_balanced_hard_negative`` use one budget
    per class per image. Object interiors, ignore regions, and unsupervised
    classes never enter the negative set.

    ``retain_classification`` keeps the live positive and negative means for a
    diagnostic backward. Training leaves it false, and the returned logged
    terms stay detached either way.
    """
    device = outputs["cls_logits"][0].device
    strategy = config.background_strategy
    score_mode = str(getattr(config, "score_mode", "joint"))
    box_loss = ciou_loss if str(getattr(config, "localization_loss", "giou")) == "ciou" else giou_loss
    supervise_negative_quality = score_mode == "factorized" and bool(getattr(config, "quality_on_selected_negatives", False))
    ranking_mode = str(getattr(config, "ranking_loss", "none"))
    quality_exponent = float(getattr(config, "quality_exponent", 1.0))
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
    quality_sum = torch.zeros((), device=device, dtype=torch.float32)
    negative_quality_count = 0
    rank_sum = torch.zeros((), device=device, dtype=torch.float32)
    rank_count = 0
    positive_iou_sum = torch.zeros((), device=device, dtype=torch.float32)
    class_iou_sum = torch.zeros(int(config.num_classes), device=device, dtype=torch.float32)
    offset_abs_sum = torch.zeros((), device=device, dtype=torch.float32)
    saturated_sides = 0
    hard_negatives: list[torch.Tensor] = []
    hard_negative_classes: list[torch.Tensor] = []
    class_hard: list[torch.Tensor] = []
    num_classes = int(outputs["cls_logits"][0].shape[1])
    positives_per_class = [0] * num_classes
    selected_negatives_per_class = [0] * num_classes
    ignored_locations = 0
    verified_background_locations = 0
    overlap_locations = 0
    quality_values: list[torch.Tensor] = []
    per_class_negative_live: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
    for batch_index, levels in enumerate(targets):
        image_positives = [0] * num_classes
        image_negative_values: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
        image_negative_quality: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
        image_positive_scores: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
        image_negative_scores: list[list[torch.Tensor]] = [[] for _ in range(num_classes)]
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
                if retain_classification:
                    quality_values.append(overlap.detach().reshape(-1))
                semantic_target = overlap if score_mode == "joint" else torch.ones_like(overlap)
                soft[target.label[rows, cols], rows, cols] = semantic_target
                if score_mode == "factorized":
                    quality_levels = outputs.get("quality_logits")
                    if not isinstance(quality_levels, list):
                        raise RuntimeError("Factorized score mode requires quality logits. The joint head does not emit them.")
                    quality_map = quality_levels[level_index][batch_index].float()
                    quality_map = quality_map.reshape(quality_map.shape[-2], quality_map.shape[-1])
                    quality_sum = quality_sum + F.binary_cross_entropy_with_logits(
                        quality_map[rows, cols], overlap, reduction="sum"
                    )
                localization = localization + box_loss(predicted, truth).sum()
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
            ignored_locations += int(ignore.sum())
            verified_background_locations += int(negative_channel.sum())
            overlap_locations += int((positive_channel & negative_channel).sum())
            if int(positive_channel.sum()) > 0:
                if class_weights is None:
                    cls_pos = cls_pos + positive_point[positive_channel].sum()
                    positive_mass = positive_mass + float(int(positive_channel.sum()))
                else:
                    weight_map = class_weights.view(-1, 1, 1).expand_as(positive_point)
                    cls_pos = cls_pos + (positive_point * weight_map)[positive_channel].sum()
                    positive_mass = positive_mass + weight_map[positive_channel].sum()
                positives += int(positive_channel.sum())
                for class_index in range(num_classes):
                    count = int(positive_channel[class_index].sum())
                    positives_per_class[class_index] += count
                    image_positives[class_index] += count
            if ranking_mode == "pairwise_capped" and int(positive.sum()) > 0:
                rank_scores = cls_logits.sigmoid()
                if score_mode == "factorized":
                    quality_levels = outputs.get("quality_logits")
                    if isinstance(quality_levels, list):
                        quality = quality_levels[level_index][batch_index].float()
                        quality = quality.reshape(quality.shape[-2], quality.shape[-1])
                        quality = quality.sigmoid().clamp(1.0e-6, 1.0).pow(quality_exponent)
                        rank_scores = rank_scores * quality.unsqueeze(0)
                rows, cols = positive.nonzero(as_tuple=True)
                labels = target.label[rows, cols].detach().long().reshape(-1)
                for class_index in range(num_classes):
                    chosen = labels == class_index
                    if int(chosen.sum()) > 0:
                        image_positive_scores[class_index].append(rank_scores[class_index, rows, cols][chosen])
            if int(negative_channel.sum()) > 0 and strategy == "hard_negative":
                hard_negatives.append(negative_point[negative_channel])
                class_index_map = torch.arange(num_classes, device=device).view(-1, 1, 1).expand_as(negative_channel)
                hard_negative_classes.append(class_index_map[negative_channel])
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
                    selected_negatives_per_class[class_index] += int(class_hard[-1].numel())
                    if retain_classification:
                        per_class_negative_live[class_index].append(class_hard[-1])
            elif strategy in POSITIVE_BUDGET_STRATEGIES:
                quality_map = None
                if supervise_negative_quality:
                    quality_levels = outputs.get("quality_logits")
                    if not isinstance(quality_levels, list):
                        raise RuntimeError("Quality on selected negatives requires quality logits.")
                    quality_map = quality_levels[level_index][batch_index].float()
                    quality_map = quality_map.reshape(quality_map.shape[-2], quality_map.shape[-1])
                for class_index in range(num_classes):
                    mask = negative_channel[class_index]
                    if int(mask.sum()) > 0:
                        image_negative_values[class_index].append(negative_point[class_index][mask])
                        if quality_map is not None:
                            image_negative_quality[class_index].append(quality_map[mask])
                        if ranking_mode == "pairwise_capped":
                            rank_scores = cls_logits.sigmoid()
                            if score_mode == "factorized":
                                quality_levels = outputs.get("quality_logits")
                                if isinstance(quality_levels, list):
                                    quality = quality_levels[level_index][batch_index].float()
                                    quality = quality.reshape(quality.shape[-2], quality.shape[-1])
                                    quality = quality.sigmoid().clamp(1.0e-6, 1.0).pow(quality_exponent)
                                    rank_scores = rank_scores * quality.unsqueeze(0)
                            image_negative_scores[class_index].append(rank_scores[class_index][mask])
            elif int(negative_channel.sum()) > 0:
                cls_neg = cls_neg + negative_point[negative_channel].sum()
                negatives += int(negative_channel.sum())
                for class_index in range(num_classes):
                    selected_negatives_per_class[class_index] += int(negative_channel[class_index].sum())
                if retain_classification:
                    for class_index in range(num_classes):
                        mask = negative_channel[class_index]
                        if int(mask.sum()) > 0:
                            per_class_negative_live[class_index].append(negative_point[class_index][mask])
        if strategy in POSITIVE_BUDGET_STRATEGIES:
            available = [sum(int(part.numel()) for part in parts) for parts in image_negative_values]
            limits = image_negative_budget(
                strategy,
                image_positives,
                available,
                int(config.hard_negative_ratio),
                floor=int(getattr(config, "background_floor", 32)),
                cap=int(getattr(config, "background_cap", 64)) if strategy == "hybrid_background" else None,
            )
            for class_index, limit in enumerate(limits):
                parts = image_negative_values[class_index]
                if not parts or limit <= 0:
                    continue
                stacked = torch.cat(parts)
                if strategy == "hybrid_background":
                    chosen_index = hybrid_negative_indices(stacked, limit)
                    chosen_values = stacked.index_select(0, chosen_index)
                else:
                    chosen_index = None
                    chosen_values = select_hard_negatives(stacked, limit)
                if supervise_negative_quality and image_negative_quality[class_index]:
                    quality_stacked = torch.cat(image_negative_quality[class_index])
                    if chosen_index is None:
                        chosen_index = torch.topk(stacked.detach(), int(chosen_values.numel())).indices
                    quality_chosen = quality_stacked.index_select(0, chosen_index)
                    quality_sum = quality_sum + F.binary_cross_entropy_with_logits(
                        quality_chosen, torch.zeros_like(quality_chosen), reduction="sum"
                    )
                    negative_quality_count += int(quality_chosen.numel())
                class_hard.append(chosen_values)
                selected_negatives_per_class[class_index] += int(chosen_values.numel())
                if ranking_mode == "pairwise_capped" and image_positive_scores[class_index] and image_negative_scores[class_index]:
                    positive_scores = torch.cat(image_positive_scores[class_index])
                    negative_scores = torch.cat(image_negative_scores[class_index])
                    if chosen_index is None:
                        chosen_index = torch.topk(stacked.detach(), int(chosen_values.numel())).indices
                    paired_negatives = negative_scores.index_select(0, chosen_index)
                    pair_count = min(int(positive_scores.numel()), int(paired_negatives.numel()))
                    if pair_count > 0:
                        gap = paired_negatives[:pair_count] - positive_scores[:pair_count]
                        rank_sum = rank_sum + gap.clamp(0.0, 1.0).sum()
                        rank_count += pair_count
                if retain_classification and chosen_values.numel():
                    per_class_negative_live[class_index].append(chosen_values)
    if hard_negatives:
        stacked = torch.cat(hard_negatives)
        limit = min(int(stacked.numel()), max(config.hard_negative_ratio * max(positives, 1), 1))
        chosen = torch.topk(stacked.detach(), limit).indices
        cls_neg = stacked[chosen].sum()
        negatives = limit
        chosen_ids = torch.cat(hard_negative_classes)[chosen]
        for class_index, count in enumerate(torch.bincount(chosen_ids.to(torch.long), minlength=num_classes).tolist()):
            selected_negatives_per_class[class_index] += int(count)
        if retain_classification:
            chosen_values = stacked[chosen]
            for class_index in range(num_classes):
                picked = chosen_values[chosen_ids == class_index]
                if int(picked.numel()) > 0:
                    per_class_negative_live[class_index].append(picked)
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
    quality_term = quality_sum.detach() * 0.0
    quality_cells = positives + negative_quality_count if supervise_negative_quality else positives
    if score_mode == "factorized" and quality_cells > 0:
        quality_term = quality_sum / quality_cells
        classification = classification + quality_term
    ranking_term = rank_sum.detach() * 0.0
    if rank_count > 0:
        ranking_term = rank_sum / rank_count
        classification = classification + ranking_term
    normalizer = max(positives, 1)
    total = (
        config.loss_cls * classification
        + config.loss_iou * localization / normalizer
        + config.loss_dfl * distribution / normalizer / 4.0
        + config.loss_aux * reference / normalizer / 2.0
    )
    report: dict[str, object] = {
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
        "score_mode": score_mode,
        "quality": quality_term.detach(),
        "ranking": ranking_term.detach(),
        "positives_per_class": positives_per_class,
        "selected_negatives_per_class": selected_negatives_per_class,
        "ignored_locations": ignored_locations,
        "verified_background_locations": verified_background_locations,
        "positive_negative_overlap": overlap_locations,
        **{f"positive_iou_class_{index}": class_iou_sum[index].detach() for index in range(int(class_iou_sum.numel()))},
    }
    if retain_classification:
        report["classification_positive_live"] = positive_term
        report["classification_negative_live"] = negative_term
        live: list[torch.Tensor] = []
        for terms in per_class_negative_live:
            if not terms:
                live.append(cls_neg.detach() * 0.0)
                continue
            reduced = terms[0].reshape(-1).sum()
            for term in terms[1:]:
                reduced = reduced + term.reshape(-1).sum()
            live.append(reduced)
        report["per_class_negative_live"] = live
        report["quality_target_values"] = (
            torch.cat(quality_values) if quality_values else positive_iou_sum.detach().reshape(0)
        )
    return report
