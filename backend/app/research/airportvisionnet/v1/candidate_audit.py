"""Pre-NMS and post-NMS candidate stages for one image.

Top-k and NMS run in the network canvas. This module reports, for each
ground-truth box, the best same-class overlap before top-k, after top-k, and
after NMS. It does not change ``decode_detections``. A later phase can call it
on a handful of images without a full validation pass.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.decode import DecodeConfig, _resolve_unit_scale, _retain, authoritative_score, suppress_overlaps
from app.research.airportvisionnet.v1.geometry import box_iou, level_boxes
from app.research.airportvisionnet.v1.preprocessing import pad_rectangles
from app.research.airportvisionnet.v1.supervision import centers_inside


def classify_detection(pre_topk_iou: float, post_topk_iou: float, post_nms_iou: float, post_nms_score: float) -> str:
    """One mutually exclusive reason a ground-truth box is or is not a detection.

    The IoU cuts match the cone census. A positive AP50 only requires some
    post-NMS box at IoU 0.50, at any score. ``ranked_below_0.50`` is that case.
    """
    if pre_topk_iou < 0.10:
        return "no_candidate"
    if pre_topk_iou < 0.50:
        return "weak_localization"
    if post_topk_iou < 0.50:
        return "removed_by_topk"
    if post_nms_iou < 0.50:
        return "removed_by_nms"
    if post_nms_score < 0.05:
        return "localized_below_0.05"
    if post_nms_score < 0.50:
        return "ranked_below_0.50"
    return "ranked_at_or_above_0.50"


def audit_candidates(
    outputs: dict[str, list[torch.Tensor] | torch.Tensor],
    truth_boxes: torch.Tensor,
    truth_labels: torch.Tensor,
    *,
    reg_max: int,
    config: DecodeConfig,
    batch_index: int = 0,
    letterbox: object | None = None,
    unit_scale: float | None = None,
) -> dict[str, object]:
    """Best same-class canvas overlap at each retention stage.

    ``truth_boxes`` are xyxy in the network canvas, the frame where top-k and
    NMS decide. When ``letterbox`` is set, cell centers that fall in the
    padding are dropped before top-k, matching ``decode_detections``. An empty
    truth list returns empty stage rows.
    """
    truth_boxes = truth_boxes.detach().float().cpu()
    truth_labels = truth_labels.detach().long().cpu()
    if truth_boxes.ndim != 2 or truth_boxes.shape[-1] != 4:
        raise ValueError("Truth boxes are xyxy with shape (N, 4).")
    if truth_labels.ndim != 1 or int(truth_labels.shape[0]) != int(truth_boxes.shape[0]):
        raise ValueError("Each truth box needs one label.")
    per_class = int(config.candidates_per_class)
    resolved_scale = _resolve_unit_scale(outputs, unit_scale)
    stages = {
        "pre_topk": _blank(truth_boxes.shape[0]),
        "post_topk": _blank(truth_boxes.shape[0]),
        "post_nms": _blank(truth_boxes.shape[0]),
    }
    level_counts: list[dict[str, int]] = []
    kept_boxes: list[torch.Tensor] = []
    kept_scores: list[torch.Tensor] = []
    kept_labels: list[torch.Tensor] = []
    cls_levels = outputs["cls_logits"]
    assert isinstance(cls_levels, list)
    for level, stride_tensor in enumerate(outputs["strides"]):
        stride = int(stride_tensor.item())
        boxes, _offset, _distance = level_boxes(
            outputs["distance_logits"][level][batch_index : batch_index + 1],
            outputs["offset_logits"][level][batch_index : batch_index + 1],
            stride,
            reg_max,
            resolved_scale,
        )
        scores = authoritative_score(cls_levels[level][batch_index])
        classes, rows, cols = scores.shape
        flat_scores = scores.permute(1, 2, 0).reshape(-1)
        flat_boxes = boxes[0].permute(1, 2, 0).reshape(rows * cols, 1, 4).expand(rows * cols, classes, 4).reshape(-1, 4)
        labels = torch.arange(classes, device=scores.device).view(1, 1, classes).expand(rows, cols, classes).reshape(-1)
        valid = (
            torch.isfinite(flat_boxes).all(dim=1)
            & torch.isfinite(flat_scores)
            & (flat_boxes[:, 2] > flat_boxes[:, 0])
            & (flat_boxes[:, 3] > flat_boxes[:, 1])
        )
        if letterbox is not None:
            pads = pad_rectangles(letterbox)
            if pads.numel():
                centers = torch.stack(((flat_boxes[:, 0] + flat_boxes[:, 2]) * 0.5, (flat_boxes[:, 1] + flat_boxes[:, 3]) * 0.5), dim=1)
                valid = valid & ~centers_inside(centers, pads.to(device=centers.device))
        _consider(stages["pre_topk"], flat_boxes[valid].detach().cpu(), flat_scores[valid].detach().cpu(), labels[valid].detach().cpu(), truth_boxes, truth_labels)
        chosen_boxes = flat_boxes[valid]
        chosen_scores = flat_scores[valid]
        chosen_labels = labels[valid]
        if chosen_scores.numel():
            chosen = _retain(chosen_scores, chosen_labels, per_class, config.class_aware)
            chosen_boxes = chosen_boxes[chosen]
            chosen_scores = chosen_scores[chosen]
            chosen_labels = chosen_labels[chosen]
        level_counts.append(
            {
                "stride": stride,
                "cells": int(rows * cols),
                "valid": int(valid.sum()),
                "retained": int(chosen_scores.numel()),
            }
        )
        _consider(
            stages["post_topk"],
            chosen_boxes.detach().cpu(),
            chosen_scores.detach().cpu(),
            chosen_labels.detach().cpu(),
            truth_boxes,
            truth_labels,
        )
        kept_boxes.append(chosen_boxes.detach().cpu())
        kept_scores.append(chosen_scores.detach().cpu())
        kept_labels.append(chosen_labels.detach().cpu())
    if kept_boxes:
        boxes = torch.cat(kept_boxes, dim=0)
        scores = torch.cat(kept_scores, dim=0)
        labels = torch.cat(kept_labels, dim=0)
    else:
        boxes = torch.zeros((0, 4))
        scores = torch.zeros(0)
        labels = torch.zeros(0, dtype=torch.long)
    if labels.numel() and config.class_aware:
        parts_boxes: list[torch.Tensor] = []
        parts_scores: list[torch.Tensor] = []
        parts_labels: list[torch.Tensor] = []
        for class_id in labels.unique(sorted=True):
            selected = labels == class_id
            keep = suppress_overlaps(boxes[selected], scores[selected], config.nms_iou, config.max_detections)
            parts_boxes.append(boxes[selected][keep])
            parts_scores.append(scores[selected][keep])
            parts_labels.append(labels[selected][keep])
        boxes = torch.cat(parts_boxes, dim=0) if parts_boxes else boxes[:0]
        scores = torch.cat(parts_scores, dim=0) if parts_scores else scores[:0]
        labels = torch.cat(parts_labels, dim=0) if parts_labels else labels[:0]
    _consider(stages["post_nms"], boxes, scores, labels, truth_boxes, truth_labels)
    reasons = [
        classify_detection(
            float(stages["pre_topk"]["iou"][index]),
            float(stages["post_topk"]["iou"][index]),
            float(stages["post_nms"]["iou"][index]),
            float(stages["post_nms"]["score"][index]),
        )
        for index in range(int(truth_boxes.shape[0]))
    ]
    return {"levels": level_counts, "stages": stages, "reasons": reasons}


def summarize_stage_recall(audits: list[dict[str, object]], label_rows: list[torch.Tensor]) -> dict[str, object]:
    """Pre-topk, post-topk, and post-NMS localization recall.

    This is a candidate diagnostic. It is not average precision. The primary
    ranked AP keeps the official decoder and a null confidence floor.
    """
    if len(audits) != len(label_rows):
        raise ValueError("Each audit needs the labels of the same image.")
    totals = {"objects": 0, "pre_topk": 0, "post_topk": 0, "post_nms": 0}
    for audit, labels in zip(audits, label_rows, strict=True):
        stages = audit.get("stages")
        if not isinstance(stages, dict):
            raise ValueError("An audit is missing its stage overlaps.")
        count = int(labels.shape[0])
        totals["objects"] += count
        for stage in ("pre_topk", "post_topk", "post_nms"):
            recorded = stages.get(stage)
            if not isinstance(recorded, dict):
                raise ValueError(f"An audit is missing the {stage} stage.")
            overlaps = recorded.get("iou")
            if not isinstance(overlaps, list) or len(overlaps) != count:
                raise ValueError(f"The {stage} overlaps do not match the labels.")
            totals[stage] += sum(1 for value in overlaps if float(value) >= 0.5)
    objects = int(totals["objects"])
    return {
        "role": "candidate-diagnostic",
        "replaces_primary_ap": False,
        "objects": objects,
        "pre_topk": 0.0 if objects == 0 else totals["pre_topk"] / objects,
        "post_topk": 0.0 if objects == 0 else totals["post_topk"] / objects,
        "post_nms": 0.0 if objects == 0 else totals["post_nms"] / objects,
    }


def _blank(count: int) -> dict[str, list[float]]:
    return {"iou": [0.0] * count, "score": [0.0] * count}


def _consider(
    stage: dict[str, list[float]],
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    truth_boxes: torch.Tensor,
    truth_labels: torch.Tensor,
) -> None:
    if truth_boxes.numel() == 0 or boxes.numel() == 0:
        return
    for class_id in truth_labels.unique(sorted=True):
        truth_index = torch.nonzero(truth_labels == class_id, as_tuple=False).flatten()
        pred_index = torch.nonzero(labels == class_id, as_tuple=False).flatten()
        if pred_index.numel() == 0:
            continue
        overlap = box_iou(boxes[pred_index], truth_boxes[truth_index])
        best_iou, best_pred = overlap.max(dim=0)
        for cursor, gt_i in enumerate(truth_index.tolist()):
            iou = float(best_iou[cursor])
            if iou > stage["iou"][int(gt_i)]:
                stage["iou"][int(gt_i)] = iou
                stage["score"][int(gt_i)] = float(scores[pred_index[int(best_pred[cursor])]])
