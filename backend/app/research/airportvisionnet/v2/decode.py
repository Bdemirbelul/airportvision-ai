"""Turn query predictions into the evaluator's box list.

A query is kept when its highest foreground probability is at least the score
threshold and is at least the no-object probability. Class-wise NMS uses the
same 0.5 overlap as the v0.1 decoder. The threshold is the research gate of
0.05, not a value selected to force a pass.
"""

from __future__ import annotations

import torch
from torchvision.ops import nms

from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy


def decode_queries(
    outputs: dict[str, object],
    image_size: tuple[int, int],
    *,
    score_threshold: float = 0.05,
    iou_threshold: float = 0.5,
    max_detections: int = 100,
) -> list[torch.Tensor]:
    """Return one ``(K, 6)`` tensor per image: x1, y1, x2, y2, score, class."""
    logits = outputs["logits"]
    boxes = outputs["boxes"]
    if not isinstance(logits, torch.Tensor) or not isinstance(boxes, torch.Tensor):
        raise ValueError("Query logits and boxes are required.")
    height, width = image_size
    probability = torch.softmax(logits.float(), dim=-1)
    foreground = probability[..., :-1]
    no_object = probability[..., -1]
    score, class_index = foreground.max(dim=-1)
    keep = (score >= score_threshold) & (score >= no_object)
    pixels = cxcywh_to_xyxy(boxes.float(), height, width)
    decoded: list[torch.Tensor] = []
    for image in range(logits.shape[0]):
        selected = keep[image]
        if not bool(selected.any()):
            decoded.append(torch.zeros((0, 6), device=logits.device))
            continue
        rows = torch.cat(
            (
                pixels[image, selected],
                score[image, selected].unsqueeze(1),
                class_index[image, selected].to(dtype=torch.float32).unsqueeze(1),
            ),
            dim=1,
        )
        kept: list[torch.Tensor] = []
        for class_id in rows[:, 5].unique():
            group = rows[rows[:, 5] == class_id]
            order = nms(group[:, :4], group[:, 4], iou_threshold)
            kept.append(group[order])
        merged = torch.cat(kept, dim=0)
        merged = merged[merged[:, 4].argsort(descending=True)][:max_detections]
        decoded.append(merged)
    return decoded
