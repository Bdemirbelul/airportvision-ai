"""Set criterion for AirportVisionNet v0.2.

A matched query is trained with cross-entropy, normalized L1, and GIoU.
An unmatched query receives the no-object class only when its center lies
outside every ignore region. Classes the source does not annotate are removed
from the softmax, so they are neither positives nor negatives. An ignore-region
query is left out of the loss entirely: the source has marked that place as
unresolved, and a no-object target there would invent a negative. When
``attention_weight`` is positive, each matched query also matches its
cross-attention to a Gaussian at the ground-truth center. That term limits
the spread of the map. The box loss only sees the centroid.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.metrics import box_iou, center_inside
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from app.research.airportvisionnet.v2.matcher import match_queries
from app.research.airportvisionnet.v2.precision import relative_center_huber

_MASK = -1.0e4


@dataclass
class SetLoss:
    total: torch.Tensor
    classification: torch.Tensor
    box_l1: torch.Tensor
    giou: torch.Tensor
    attention: torch.Tensor
    relative: torch.Tensor
    log_size: torch.Tensor
    matched: int
    eligible: int
    ignored_queries: int


def attention_target_nll(
    weights: torch.Tensor,
    coordinates: torch.Tensor,
    centers: torch.Tensor,
    *,
    sigma: float,
) -> torch.Tensor:
    """Cross-entropy of a normalized Gaussian at each center.

    ``weights`` is ``(queries, tokens)`` and sums to one over tokens.
    ``centers`` is ``(queries, 2)`` in the same normalized coordinates.
    The box loss only constrains the mean of this distribution, so a wide
    symmetric map can sit on the object and still pay no extra penalty.
    Matching the map to a Gaussian also limits that spread. Sigma is in
    normalized image units.
    """
    if centers.numel() == 0:
        return weights.new_zeros(())
    if sigma <= 0:
        raise ValueError("Attention sigma must be positive.")
    if weights.ndim != 2 or coordinates.ndim not in (2, 3) or centers.ndim != 2:
        raise ValueError("Attention target expects (queries, tokens), coordinates, and (queries, 2).")
    if weights.shape[0] != centers.shape[0] or weights.shape[1] != coordinates.shape[-2]:
        raise ValueError("Attention target shapes do not describe the same queries and tokens.")
    if coordinates.ndim == 2:
        delta = coordinates.unsqueeze(0) - centers.unsqueeze(1)
    elif coordinates.ndim == 3 and coordinates.shape[0] == weights.shape[0] and coordinates.shape[-1] == 2:
        # One coordinate table per query. Local stride-4 windows are not a shared token list.
        delta = coordinates - centers.unsqueeze(1)
    else:
        raise ValueError("Attention coordinates must be (tokens, 2) or (queries, tokens, 2).")
    log_target = -0.5 * delta.square().sum(-1) / (sigma * sigma)
    log_target = log_target - torch.logsumexp(log_target, dim=-1, keepdim=True)
    return -(log_target.exp() * weights.clamp(min=1.0e-8).log()).sum(-1).mean()


def _log_probabilities(logits: torch.Tensor, supervised: torch.Tensor) -> torch.Tensor:
    """Log-softmax over the supervised classes and the no-object logit."""
    allowed = torch.cat((supervised, supervised.new_ones(1))).to(device=logits.device)
    if not bool(allowed.any()):
        raise ValueError("Partial-label supervision removed every class, including no-object.")
    masked = logits.masked_fill(~allowed, _MASK)
    return masked.log_softmax(dim=-1)


def _cost(
    log_probability: torch.Tensor,
    prediction: torch.Tensor,
    target_boxes: torch.Tensor,
    target_labels: torch.Tensor,
    *,
    l1_weight: float,
    giou_weight: float,
) -> torch.Tensor:
    class_cost = -log_probability[:, target_labels]
    l1 = (prediction.unsqueeze(1) - target_boxes.unsqueeze(0)).abs().sum(-1)
    pred_xyxy = cxcywh_to_xyxy(prediction, 1, 1)
    target_xyxy = cxcywh_to_xyxy(target_boxes, 1, 1)
    overlap = giou_loss(pred_xyxy.unsqueeze(1), target_xyxy.unsqueeze(0))
    return class_cost + l1_weight * l1 + giou_weight * overlap


def supervision_roles(
    logits: torch.Tensor,
    boxes: torch.Tensor,
    target: dict[str, torch.Tensor],
    image_size: tuple[int, int],
    *,
    l1_weight: float = 5.0,
    giou_weight: float = 2.0,
) -> dict[str, torch.Tensor]:
    """Classify one image's queries without building a loss.

    A matched query is a supervised positive. An unmatched query whose center
    lies in an ignore box is unresolved. Every other unmatched query is
    verified background, and only those receive the no-object target. The
    ignore decision reads the predicted center, so it can change when the box
    moves. Matched queries are removed before that test.
    """
    labels = target["labels"]
    gt_boxes = target["boxes"]
    supervised = target["supervised"]
    ignore = target["ignore_boxes"]
    assert isinstance(labels, torch.Tensor)
    assert isinstance(gt_boxes, torch.Tensor)
    assert isinstance(supervised, torch.Tensor)
    assert isinstance(ignore, torch.Tensor)
    if gt_boxes.numel() and bool((~supervised.to(device=labels.device))[labels].any()):
        raise ValueError("A ground-truth class is outside the source supervision mask.")
    height, width = image_size
    log_probability = _log_probabilities(logits, supervised)
    prediction = boxes
    if gt_boxes.numel():
        normalized = xyxy_to_cxcywh(gt_boxes, height, width).clamp(0.0, 1.0)
        cost = _cost(
            log_probability.detach(),
            prediction.detach(),
            normalized.detach(),
            labels,
            l1_weight=l1_weight,
            giou_weight=giou_weight,
        )
        query_index, target_index = match_queries(cost)
        matched = torch.zeros(prediction.shape[0], dtype=torch.bool, device=prediction.device)
        matched[query_index] = True
    else:
        normalized = prediction.new_zeros((0, 4))
        query_index = torch.zeros(0, dtype=torch.long, device=prediction.device)
        target_index = torch.zeros(0, dtype=torch.long, device=prediction.device)
        matched = torch.zeros(prediction.shape[0], dtype=torch.bool, device=prediction.device)
        cost = prediction.new_zeros((prediction.shape[0], 0))
    pixels = cxcywh_to_xyxy(prediction, height, width)
    inside_ignore = center_inside(pixels, ignore) if ignore.numel() else torch.zeros(
        prediction.shape[0], dtype=torch.bool, device=prediction.device
    )
    background = ~matched & ~inside_ignore
    return {
        "log_probability": log_probability,
        "normalized": normalized,
        "query_index": query_index,
        "target_index": target_index,
        "matched": matched,
        "inside_ignore": inside_ignore,
        "background": background,
        "cost": cost,
    }


def set_criterion(
    outputs: dict[str, torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    image_size: tuple[int, int],
    *,
    l1_weight: float = 5.0,
    giou_weight: float = 2.0,
    no_object_weight: float = 0.1,
    background_norm: str = "mean",
    attention_weight: float = 0.0,
    attention_sigma: float = 0.02,
    relative_center_weight: float = 0.0,
    size_objective: str = "absolute",
    auxiliary_log_size_weight: float = 0.0,
    class_weights: torch.Tensor | None = None,
) -> SetLoss:
    """Match and score one batch. ``image_size`` is ``(height, width)``."""
    logits = outputs["logits"].float()
    boxes = outputs["boxes"].float()
    if logits.shape[0] != len(targets):
        raise ValueError("Each image needs one target dictionary.")
    height, width = image_size
    no_object = logits.shape[-1] - 1
    classification = boxes.new_zeros(())
    box_l1 = boxes.new_zeros(())
    giou = boxes.new_zeros(())
    attention = boxes.new_zeros(())
    relative = boxes.new_zeros(())
    log_size = boxes.new_zeros(())
    if size_objective not in {"absolute", "log"}:
        raise ValueError(f"Unknown size objective {size_objective!r}.")
    if relative_center_weight < 0 or auxiliary_log_size_weight < 0:
        raise ValueError("Auxiliary geometry weights cannot be negative.")
    matched = 0
    eligible = 0
    ignored_queries = 0
    images = 0
    for index, target in enumerate(targets):
        images += 1
        labels = target["labels"]
        supervised = target["supervised"]
        assert isinstance(labels, torch.Tensor)
        assert isinstance(supervised, torch.Tensor)
        roles = supervision_roles(
            logits[index],
            boxes[index],
            target,
            image_size,
            l1_weight=l1_weight,
            giou_weight=giou_weight,
        )
        log_probability = roles["log_probability"]
        prediction = boxes[index]
        query_index = roles["query_index"]
        target_index = roles["target_index"]
        if int(labels.shape[0]) and int(target_index.numel()) != int(labels.shape[0]):
            raise RuntimeError("Hungarian matching dropped an eligible ground-truth box.")
        if query_index.numel():
            chosen_logits = log_probability[query_index]
            chosen_boxes = prediction[query_index]
            chosen_targets = roles["normalized"][target_index]
            chosen_labels = labels[target_index]
            if class_weights is None:
                classification = classification + nn.functional.nll_loss(chosen_logits, chosen_labels, reduction="mean")
            else:
                if class_weights.ndim != 1 or int(class_weights.shape[0]) != int(chosen_logits.shape[-1]):
                    raise ValueError("Class weights must cover every logit, including the no-object class.")
                # Foreground only. The no-object term below keeps its own unweighted reduction.
                classification = classification + nn.functional.nll_loss(
                    chosen_logits,
                    chosen_labels,
                    weight=class_weights.to(device=chosen_logits.device, dtype=chosen_logits.dtype),
                    reduction="mean",
                )
            if size_objective == "absolute":
                box_term = (chosen_boxes - chosen_targets).abs().sum(-1)
            else:
                # Log size gives a small box the same penalty for a fractional
                # error that a large box receives. The one-pixel floor keeps a
                # subpixel annotation from sending the log to infinity.
                center_term = (chosen_boxes[:, :2] - chosen_targets[:, :2]).abs().sum(-1)
                floor_x = chosen_boxes.new_tensor(1.0 / width)
                floor_y = chosen_boxes.new_tensor(1.0 / height)
                log_w = (chosen_boxes[:, 2].clamp(min=floor_x).log() - chosen_targets[:, 2].clamp(min=floor_x).log()).abs()
                log_h = (chosen_boxes[:, 3].clamp(min=floor_y).log() - chosen_targets[:, 3].clamp(min=floor_y).log()).abs()
                box_term = center_term + log_w + log_h
            box_l1 = box_l1 + box_term.mean()
            if relative_center_weight:
                relative = relative + relative_center_huber(
                    chosen_boxes,
                    chosen_targets,
                    1.0 / width,
                    1.0 / height,
                ).mean()
            if auxiliary_log_size_weight:
                floor_x = chosen_boxes.new_tensor(1.0 / width)
                floor_y = chosen_boxes.new_tensor(1.0 / height)
                log_w = (chosen_boxes[:, 2].clamp(min=floor_x).log() - chosen_targets[:, 2].clamp(min=floor_x).log()).abs()
                log_h = (chosen_boxes[:, 3].clamp(min=floor_y).log() - chosen_targets[:, 3].clamp(min=floor_y).log()).abs()
                log_size = log_size + (log_w + log_h).mean()
            giou = giou + giou_loss(
                cxcywh_to_xyxy(chosen_boxes, 1, 1),
                cxcywh_to_xyxy(chosen_targets, 1, 1),
            ).mean()
            matched += int(labels.shape[0])
            eligible += int(labels.shape[0])
        background = roles["background"]
        ignored_queries += int((~roles["matched"] & roles["inside_ignore"]).sum())
        if bool(background.any()) and bool(supervised.any()):
            background_target = torch.full(
                (int(background.sum()),),
                no_object,
                dtype=torch.long,
                device=logits.device,
            )
            if background_norm == "mean":
                background_loss = nn.functional.nll_loss(log_probability[background], background_target, reduction="mean")
            elif background_norm == "matched":
                # Divide by the matched-object count. A mean over unused queries
                # shrinks the no-object gradient as the query budget grows.
                background_loss = nn.functional.nll_loss(
                    log_probability[background],
                    background_target,
                    reduction="sum",
                ) / max(int(query_index.numel()), 1)
            else:
                raise ValueError(f"Unknown background normalization {background_norm!r}.")
            classification = classification + no_object_weight * background_loss
        if attention_weight and query_index.numel():
            if "weights" not in outputs or "coordinates" not in outputs:
                raise ValueError("The attention target needs decoder weights and token coordinates.")
            distribution = outputs["weights"][index].float().mean(dim=0)
            chosen_centers = roles["normalized"][target_index, :2]
            coordinates = outputs["coordinates"].float()
            chosen_weights = distribution[query_index]
            if coordinates.ndim == 4:
                coordinates = coordinates[index].index_select(0, query_index)
            attention = attention + attention_target_nll(
                chosen_weights,
                coordinates,
                chosen_centers,
                sigma=attention_sigma,
            )
    scale = max(images, 1)
    classification = classification / scale
    box_l1 = box_l1 / scale
    giou = giou / scale
    attention = attention / scale
    relative = relative / scale
    log_size = log_size / scale
    total = (
        classification
        + l1_weight * box_l1
        + giou_weight * giou
        + attention_weight * attention
        + relative_center_weight * relative
        + auxiliary_log_size_weight * log_size
    )
    return SetLoss(
        total=total,
        classification=classification,
        box_l1=box_l1,
        giou=giou,
        attention=attention,
        relative=relative,
        log_size=log_size,
        matched=matched,
        eligible=eligible,
        ignored_queries=ignored_queries,
    )
