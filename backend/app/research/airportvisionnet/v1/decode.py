"""Inference decoding.

The authoritative score is the sigmoid of the classification logit. Candidate
retention is per class, then class-aware NMS. An operational confidence
threshold is a separate configuration from evaluation, which leaves the
threshold unset so low-score boxes remain available for ranking.

When letterbox metadata is provided, padding strips are removed before
candidate selection. Boxes are clipped only when the selected configuration
asks for a canvas-bounded output.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.geometry import level_boxes
from app.research.airportvisionnet.v1.preprocessing import Letterbox, invert_letterbox, pad_rectangles
from app.research.airportvisionnet.v1.supervision import centers_inside


@dataclass(frozen=True)
class DecodeConfig:
    name: str
    confidence_threshold: float | None
    candidates_per_class: int
    max_detections: int
    nms_iou: float
    class_aware: bool
    clip_to_canvas: bool
    # ``flat`` is the locked per-class top-k. ``area_reserved`` is a diagnostic
    # allocator. It is not the official AP protocol.
    selection: str = "flat"


def operational_decode_config() -> DecodeConfig:
    """Fixed operating point used by a deployed reader. Not the AP protocol."""
    return DecodeConfig("operational", 0.05, 100, 100, 0.5, True, True)


def evaluation_decode_config() -> DecodeConfig:
    """Rank every finite candidate. The threshold stays unset on purpose."""
    return DecodeConfig("evaluation", None, 300, 300, 0.5, True, False, "flat")


def diagnostic_area_reserved_config() -> DecodeConfig:
    """Same budgets as the locked decoder, with a different allocator.

    A quarter of each class budget is reserved for boxes whose area is at most
    32² pixels. Small-box NMS uses IoU 0.70 so neighboring small objects are
    not suppressed by the large-object threshold. This is not ``evaluation_decode_config``
    and it must not be reported as locked-protocol AP50.
    """
    return DecodeConfig("diagnostic-area-reserved", None, 300, 300, 0.5, True, False, "area_reserved")


def candidate_budget_sensitivity_config(candidates_per_class: int) -> DecodeConfig:
    """A labeled pre-NMS budget that is not the primary AP protocol.

    The confidence floor stays unset. ``max_detections`` stays 300, so the
    change is only how many boxes reach NMS. Ranked AP keeps
    ``evaluation_decode_config``.
    """
    if candidates_per_class < 1 or candidates_per_class == 300:
        raise ValueError("The sensitivity cap must be a positive count other than the primary 300.")
    return DecodeConfig("candidate-budget-sensitivity", None, int(candidates_per_class), 300, 0.5, True, False)


def _resolve_unit_scale(outputs: dict[str, list[torch.Tensor] | torch.Tensor], unit_scale: float | None) -> float:
    if unit_scale is not None:
        if unit_scale <= 0:
            raise ValueError("Distance unit scale must be positive.")
        return float(unit_scale)
    stored = outputs.get("distance_unit_scale")
    if isinstance(stored, torch.Tensor) and stored.numel():
        value = float(stored.detach().float().reshape(-1)[0])
        if value <= 0:
            raise ValueError("Distance unit scale must be positive.")
        return value
    return 1.0


def authoritative_score(cls_logits: torch.Tensor) -> torch.Tensor:
    """Historical detection score: the sigmoid of the class logit."""
    return cls_logits.float().sigmoid()


def composed_detection_score(
    cls_logits: torch.Tensor,
    quality_logits: torch.Tensor | None = None,
    exponent: float = 1.0,
) -> torch.Tensor:
    """Detection score. Joint mode is ``p(c)``. Factorized mode is ``p(c) * q ** exponent``.

    ``q`` is clamped away from 0 before the power so a saturated quality logit
    stays finite. Ground truth is not an input.
    """
    semantic = cls_logits.float().sigmoid()
    if quality_logits is None:
        return semantic
    if exponent < 0:
        raise ValueError("The quality exponent must be at least 0.")
    quality = quality_logits.float().reshape(1, *semantic.shape[-2:]).sigmoid().clamp(1.0e-6, 1.0)
    if exponent == 0.0:
        return semantic
    return semantic * quality.pow(float(exponent))


def reference_nms(boxes: torch.Tensor, scores: torch.Tensor, limit: float, maximum: int) -> torch.Tensor:
    """Greedy NMS used when torchvision is unavailable and as the correctness reference."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() and len(keep) < maximum:
        current = int(order[0].item())
        keep.append(current)
        if order.numel() == 1:
            break
        left = torch.maximum(boxes[current, 0], boxes[order[1:], 0])
        top = torch.maximum(boxes[current, 1], boxes[order[1:], 1])
        right = torch.minimum(boxes[current, 2], boxes[order[1:], 2])
        bottom = torch.minimum(boxes[current, 3], boxes[order[1:], 3])
        inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
        area_c = (boxes[current, 2] - boxes[current, 0]).clamp(min=0) * (boxes[current, 3] - boxes[current, 1]).clamp(min=0)
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]).clamp(min=0) * (boxes[order[1:], 3] - boxes[order[1:], 1]).clamp(min=0)
        iou = inter / (area_c + area_o - inter).clamp(min=1e-6)
        order = order[1:][iou <= limit]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def suppress_overlaps(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    limit: float,
    maximum: int,
    implementation: str = "auto",
) -> torch.Tensor:
    """Class-agnostic NMS. ``auto`` uses torchvision and falls back to the reference."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    if implementation != "reference":
        try:
            from torchvision.ops import nms

            keep = nms(boxes.float().contiguous(), scores.float().contiguous(), float(limit))
            return keep[:maximum]
        except Exception:
            if implementation == "torchvision":
                raise
    return reference_nms(boxes.float(), scores.float(), limit, maximum)


def _stable_first(scores: torch.Tensor, indices: torch.Tensor, keep: int) -> torch.Tensor:
    """Highest score first. Equal scores keep the earlier index."""
    if int(indices.numel()) <= keep:
        return indices
    chosen = scores[indices]
    order = torch.argsort(chosen, descending=True, stable=True)
    return indices[order[:keep]]


def _retain_area_reserved(scores: torch.Tensor, labels: torch.Tensor, boxes: torch.Tensor, per_class: int) -> torch.Tensor:
    """Per-class budget with a reserved slice for small boxes.

    The total stays ``per_class``. Small means area at most 32². Ties break
    toward the earlier index. The leftover budget is the highest remaining
    scores, small or large.
    """
    if scores.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=scores.device)
    pieces: list[torch.Tensor] = []
    small_area = 32.0 * 32.0
    for class_id in labels.unique(sorted=True):
        selected = torch.nonzero(labels == class_id, as_tuple=False).flatten()
        if int(selected.numel()) <= per_class:
            pieces.append(selected)
            continue
        widths = (boxes[selected, 2] - boxes[selected, 0]).clamp(min=0)
        heights = (boxes[selected, 3] - boxes[selected, 1]).clamp(min=0)
        small = widths * heights <= small_area
        reserve = max(1, int(per_class) // 4)
        kept_small = _stable_first(scores, selected[small], min(reserve, int(small.sum())))
        used = torch.zeros(int(scores.numel()), dtype=torch.bool, device=scores.device)
        used[kept_small] = True
        rest = selected[~used[selected]]
        kept_rest = _stable_first(scores, rest, int(per_class) - int(kept_small.numel()))
        pieces.append(torch.cat((kept_small, kept_rest)))
    return torch.cat(pieces) if pieces else torch.zeros(0, dtype=torch.long, device=scores.device)


def reference_nms_size_aware(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    limit_large: float,
    limit_small: float,
    maximum: int,
    small_area: float = 1024.0,
) -> torch.Tensor:
    """Greedy NMS. A small current box suppresses only above ``limit_small``."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = torch.argsort(scores, descending=True, stable=True)
    keep: list[int] = []
    while order.numel() and len(keep) < maximum:
        current = int(order[0].item())
        keep.append(current)
        if order.numel() == 1:
            break
        width = (boxes[current, 2] - boxes[current, 0]).clamp(min=0)
        height = (boxes[current, 3] - boxes[current, 1]).clamp(min=0)
        limit = limit_small if float(width * height) <= small_area else limit_large
        left = torch.maximum(boxes[current, 0], boxes[order[1:], 0])
        top = torch.maximum(boxes[current, 1], boxes[order[1:], 1])
        right = torch.minimum(boxes[current, 2], boxes[order[1:], 2])
        bottom = torch.minimum(boxes[current, 3], boxes[order[1:], 3])
        inter = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
        area_c = width * height
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]).clamp(min=0) * (boxes[order[1:], 3] - boxes[order[1:], 1]).clamp(min=0)
        iou = inter / (area_c + area_o - inter).clamp(min=1e-6)
        order = order[1:][iou <= limit]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def _retain(scores: torch.Tensor, labels: torch.Tensor, per_class: int, class_aware: bool) -> torch.Tensor:
    if scores.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=scores.device)
    if not class_aware:
        if scores.numel() <= per_class:
            return torch.arange(scores.numel(), device=scores.device)
        return torch.topk(scores, per_class).indices
    pieces: list[torch.Tensor] = []
    for class_id in labels.unique(sorted=True):
        selected = torch.nonzero(labels == class_id, as_tuple=False).flatten()
        if selected.numel() > per_class:
            chosen = torch.topk(scores[selected], per_class).indices
            selected = selected[chosen]
        pieces.append(selected)
    return torch.cat(pieces) if pieces else torch.zeros(0, dtype=torch.long, device=scores.device)


def _frame_for_image(
    batch_index: int,
    batch: int,
    letterbox: Letterbox | None,
    letterboxes: Sequence[Letterbox | None] | None,
) -> Letterbox | None:
    if letterboxes is None:
        return letterbox
    if len(letterboxes) != batch:
        raise ValueError("Letterbox metadata must contain one entry per image.")
    return letterboxes[batch_index]


def decode_detections(
    outputs: dict[str, list[torch.Tensor] | torch.Tensor],
    *,
    image_size: tuple[int, int],
    reg_max: int,
    confidence_threshold: float | None = None,
    candidates_per_level: int = 1000,
    candidates_per_class: int | None = None,
    max_detections: int = 300,
    nms_iou: float = 0.5,
    class_aware: bool = True,
    ignore_regions: torch.Tensor | None = None,
    letterbox: Letterbox | None = None,
    letterboxes: Sequence[Letterbox | None] | None = None,
    clip_to_canvas: bool = False,
    config: DecodeConfig | None = None,
    unit_scale: float | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Decode a batch. ``max_detections`` is applied per class after NMS, not as a global pre-NMS cap.

    ``unit_scale`` overrides the head. Passing ``canvas / reference`` on a
    stride-unit model is the frozen-head diagnostic. A reference-frame head
    already stores that factor in ``distance_unit_scale``.
    """
    if config is not None:
        confidence_threshold = config.confidence_threshold
        candidates_per_class = config.candidates_per_class
        max_detections = config.max_detections
        nms_iou = config.nms_iou
        class_aware = config.class_aware
        clip_to_canvas = config.clip_to_canvas
    per_class = candidates_per_level if candidates_per_class is None else candidates_per_class
    resolved_scale = _resolve_unit_scale(outputs, unit_scale)
    cls_levels = outputs["cls_logits"]
    batch = int(cls_levels[0].shape[0])
    height, width = image_size
    decoded: list[dict[str, torch.Tensor]] = []
    for batch_index in range(batch):
        frame = _frame_for_image(batch_index, batch, letterbox, letterboxes)
        regions: list[torch.Tensor] = []
        if ignore_regions is not None and ignore_regions.numel():
            regions.append(ignore_regions.to(dtype=torch.float32))
        if frame is not None:
            pads = pad_rectangles(frame)
            if pads.numel():
                regions.append(pads)
        region_tensor = torch.cat(regions, dim=0) if regions else None
        pieces_boxes: list[torch.Tensor] = []
        pieces_scores: list[torch.Tensor] = []
        pieces_labels: list[torch.Tensor] = []
        for level, stride_tensor in enumerate(outputs["strides"]):
            stride = int(stride_tensor.item())
            boxes, _offset, _distance = level_boxes(
                outputs["distance_logits"][level][batch_index : batch_index + 1],
                outputs["offset_logits"][level][batch_index : batch_index + 1],
                stride,
                reg_max,
                resolved_scale,
            )
            quality_levels = outputs.get("quality_logits")
            quality = None
            if isinstance(quality_levels, list):
                quality = quality_levels[level][batch_index]
            exponent_tensor = outputs.get("quality_exponent")
            exponent = 1.0
            if isinstance(exponent_tensor, torch.Tensor) and exponent_tensor.numel():
                exponent = float(exponent_tensor.detach().reshape(-1)[0])
            scores = composed_detection_score(outputs["cls_logits"][level][batch_index], quality, exponent)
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
            if confidence_threshold is not None:
                valid = valid & (flat_scores >= confidence_threshold)
            if region_tensor is not None and region_tensor.numel():
                centers = torch.stack(((flat_boxes[:, 0] + flat_boxes[:, 2]) * 0.5, (flat_boxes[:, 1] + flat_boxes[:, 3]) * 0.5), dim=1)
                valid = valid & ~centers_inside(centers, region_tensor.to(device=centers.device))
            flat_boxes = flat_boxes[valid]
            flat_scores = flat_scores[valid]
            labels = labels[valid]
            if flat_scores.numel():
                if config is not None and config.selection == "area_reserved":
                    chosen = _retain_area_reserved(flat_scores, labels, flat_boxes, per_class)
                else:
                    chosen = _retain(flat_scores, labels, per_class, class_aware)
                flat_boxes = flat_boxes[chosen]
                flat_scores = flat_scores[chosen]
                labels = labels[chosen]
            pieces_boxes.append(flat_boxes)
            pieces_scores.append(flat_scores)
            pieces_labels.append(labels)
        if pieces_boxes:
            boxes = torch.cat(pieces_boxes, dim=0)
            scores = torch.cat(pieces_scores, dim=0)
            labels = torch.cat(pieces_labels, dim=0)
        else:
            boxes = torch.zeros((0, 4))
            scores = torch.zeros(0)
            labels = torch.zeros(0, dtype=torch.long)
        if labels.numel() and class_aware:
            kept_boxes = []
            kept_scores = []
            kept_labels = []
            for class_id in labels.unique(sorted=True):
                selected = labels == class_id
                if config is not None and config.selection == "area_reserved":
                    keep = reference_nms_size_aware(boxes[selected], scores[selected], nms_iou, 0.70, max_detections)
                else:
                    keep = suppress_overlaps(boxes[selected], scores[selected], nms_iou, max_detections)
                kept_boxes.append(boxes[selected][keep])
                kept_scores.append(scores[selected][keep])
                kept_labels.append(labels[selected][keep])
            boxes = torch.cat(kept_boxes, dim=0) if kept_boxes else boxes[:0]
            scores = torch.cat(kept_scores, dim=0) if kept_scores else scores[:0]
            labels = torch.cat(kept_labels, dim=0) if kept_labels else labels[:0]
            order = scores.argsort(descending=True)
            boxes, scores, labels = boxes[order], scores[order], labels[order]
        elif labels.numel():
            keep = suppress_overlaps(boxes, scores, nms_iou, max_detections)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if clip_to_canvas and boxes.numel():
            boxes = boxes.clone()
            boxes[:, 0].clamp_(0, width)
            boxes[:, 2].clamp_(0, width)
            boxes[:, 1].clamp_(0, height)
            boxes[:, 3].clamp_(0, height)
        coordinate = "canvas"
        if frame is not None and boxes.numel():
            boxes = invert_letterbox(boxes, frame)
            coordinate = "source"
        decoded.append(
            {
                "boxes": boxes,
                "scores": scores,
                "labels": labels,
                "canvas": torch.tensor([height, width]),
                "coordinate_system": torch.tensor(0 if coordinate == "canvas" else 1),
            }
        )
    return decoded
