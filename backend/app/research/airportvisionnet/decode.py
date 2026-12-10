"""Decode AirportVisionNet detections and apply class-wise NMS."""

from __future__ import annotations

import torch
from torchvision.ops import nms


def decode_detections(
    outputs: dict[str, object],
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    max_detections: int = 100,
    max_candidates: int = 1000,
) -> list[torch.Tensor]:
    """Return one ``(K, 6)`` tensor per image: x1, y1, x2, y2, score, class.

    Each class keeps its ``max_candidates`` highest scores before NMS. NMS then
    keeps the higher score when two boxes of that class overlap by more than
    ``iou_threshold``. The image result is the top ``max_detections`` scores.
    """
    levels = outputs["detection"]
    strides = outputs["strides"]
    if not isinstance(levels, list) or not isinstance(strides, tuple):
        raise ValueError("The detection output is missing.")
    batch = levels[0]["objectness"].shape[0]
    collected: list[list[torch.Tensor]] = [[] for _ in range(batch)]
    for level, stride in zip(levels, strides, strict=True):
        for box, objectness, logits in _slot_views(level):
            boxes = _level_boxes(box, int(stride), str(outputs.get("box_encoding", "ltrb")))
            scores = objectness.sigmoid()
            classes = logits.sigmoid()
            for image_index in range(batch):
                image_objectness = scores[image_index, 0]
                keep = image_objectness > score_threshold
                if not bool(keep.any()):
                    continue
                class_score, class_index = classes[image_index].max(dim=0)
                selected = keep & (class_score > score_threshold)
                if not bool(selected.any()):
                    continue
                chosen_boxes = boxes[image_index][:, selected].permute(1, 0)
                chosen_scores = (image_objectness[selected] * class_score[selected]).unsqueeze(1)
                chosen_class = class_index[selected].to(dtype=torch.float32).unsqueeze(1)
                collected[image_index].append(torch.cat((chosen_boxes, chosen_scores, chosen_class), dim=1))
    decoded: list[torch.Tensor] = []
    for image_boxes in collected:
        if not image_boxes:
            decoded.append(torch.zeros((0, 6), device=levels[0]["box"].device))
            continue
        merged = torch.cat(image_boxes, dim=0)
        kept: list[torch.Tensor] = []
        for class_id in merged[:, 5].unique():
            rows = merged[merged[:, 5] == class_id]
            if rows.shape[0] > max_candidates:
                rows = rows[torch.topk(rows[:, 4], max_candidates).indices]
            order = nms(rows[:, :4], rows[:, 4], iou_threshold)
            kept.append(rows[order])
        if not kept:
            decoded.append(torch.zeros((0, 6), device=merged.device))
            continue
        result = torch.cat(kept, dim=0)
        result = result[result[:, 4].argsort(descending=True)][:max_detections]
        decoded.append(result)
    return decoded


def _slot_views(level: dict[str, torch.Tensor]):
    """Yield ``(box, objectness, logits)`` with one slot and the single-slot ranks."""
    box = level["box"]
    objectness = level["objectness"]
    logits = level["logits"]
    if box.ndim == 4:
        yield box, objectness, logits
        return
    for slot in range(box.shape[1]):
        yield box[:, slot], objectness[:, slot : slot + 1], logits[:, slot]


def _level_boxes(prediction: torch.Tensor, stride: int, encoding: str = "ltrb") -> torch.Tensor:
    _batch, _channels, height, width = prediction.shape
    device = prediction.device
    ys = (torch.arange(height, device=device) + 0.5) * stride
    xs = (torch.arange(width, device=device) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    if encoding == "center":
        center_x = grid_x + prediction[:, 0] * stride
        center_y = grid_y + prediction[:, 1] * stride
        half_w = prediction[:, 2] * stride * 0.5
        half_h = prediction[:, 3] * stride * 0.5
        return torch.stack((center_x - half_w, center_y - half_h, center_x + half_w, center_y + half_h), dim=1)
    if encoding != "ltrb":
        raise ValueError(f"Unknown box encoding {encoding}.")
    left = grid_x - prediction[:, 0] * stride
    top = grid_y - prediction[:, 1] * stride
    right = grid_x + prediction[:, 2] * stride
    bottom = grid_y + prediction[:, 3] * stride
    return torch.stack((left, top, right, bottom), dim=1)
