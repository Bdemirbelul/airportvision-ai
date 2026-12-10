"""Inference decoding.

The score is the sigmoid of the classification logit. That is the same
quantity the quality-aware focal loss trains. Candidate retention (top-k per
level, then NMS) is separate from an operational confidence threshold. The
threshold defaults to unset so a future AP calculation can rank low-scoring
boxes instead of dropping them first.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.geometry import level_boxes
from app.research.airportvisionnet.v1.preprocessing import Letterbox, invert_letterbox
from app.research.airportvisionnet.v1.supervision import centers_inside


def authoritative_score(cls_logits: torch.Tensor) -> torch.Tensor:
    """Object presence, class identity, and localization quality in one probability."""
    return cls_logits.sigmoid()


def _nms(boxes: torch.Tensor, scores: torch.Tensor, limit: float, maximum: int) -> torch.Tensor:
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


def decode_detections(
    outputs: dict[str, list[torch.Tensor] | torch.Tensor],
    *,
    image_size: tuple[int, int],
    reg_max: int,
    confidence_threshold: float | None = None,
    candidates_per_level: int = 1000,
    max_detections: int = 300,
    nms_iou: float = 0.5,
    class_aware: bool = True,
    ignore_regions: torch.Tensor | None = None,
    letterbox: Letterbox | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Decode a batch. Boxes are on the network canvas unless ``letterbox`` is set."""
    cls_levels = outputs["cls_logits"]
    batch = int(cls_levels[0].shape[0])
    height, width = image_size
    decoded: list[dict[str, torch.Tensor]] = []
    for batch_index in range(batch):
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
            )
            scores = authoritative_score(outputs["cls_logits"][level][batch_index])
            classes, rows, cols = scores.shape
            flat_scores = scores.permute(1, 2, 0).reshape(-1)
            flat_boxes = boxes[0].permute(1, 2, 0).reshape(rows * cols, 1, 4).expand(rows * cols, classes, 4).reshape(-1, 4)
            labels = torch.arange(classes, device=scores.device).view(1, 1, classes).expand(rows, cols, classes).reshape(-1)
            valid = torch.isfinite(flat_boxes).all(dim=1) & (flat_boxes[:, 2] > flat_boxes[:, 0]) & (flat_boxes[:, 3] > flat_boxes[:, 1])
            if confidence_threshold is not None:
                valid = valid & (flat_scores >= confidence_threshold)
            if ignore_regions is not None and ignore_regions.numel():
                centers = torch.stack(((flat_boxes[:, 0] + flat_boxes[:, 2]) * 0.5, (flat_boxes[:, 1] + flat_boxes[:, 3]) * 0.5), dim=1)
                valid = valid & ~centers_inside(centers, ignore_regions.to(device=centers.device))
            flat_boxes = flat_boxes[valid]
            flat_scores = flat_scores[valid]
            labels = labels[valid]
            if flat_scores.numel() > candidates_per_level:
                chosen = torch.topk(flat_scores, candidates_per_level).indices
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
        if class_aware and labels.numel():
            kept_boxes = []
            kept_scores = []
            kept_labels = []
            for class_id in labels.unique():
                selected = labels == class_id
                keep = _nms(boxes[selected], scores[selected], nms_iou, max_detections)
                kept_boxes.append(boxes[selected][keep])
                kept_scores.append(scores[selected][keep])
                kept_labels.append(labels[selected][keep])
            boxes = torch.cat(kept_boxes, dim=0)
            scores = torch.cat(kept_scores, dim=0)
            labels = torch.cat(kept_labels, dim=0)
            order = scores.argsort(descending=True)[:max_detections]
            boxes, scores, labels = boxes[order], scores[order], labels[order]
        else:
            keep = _nms(boxes, scores, nms_iou, max_detections)
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if letterbox is not None and boxes.numel():
            boxes = invert_letterbox(boxes, letterbox)
        decoded.append({"boxes": boxes, "scores": scores, "labels": labels, "canvas": torch.tensor([height, width])})
    return decoded
