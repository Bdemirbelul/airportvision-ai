"""Anchor-free assignment.

A location inside a supervised box is a positive. Overlaps take the smaller box.
A location inside a quarantined box, and not inside a supervised box, is ignored.
Every other location is a negative for the classes that source actually annotates.
A class absent from the source label set is not a negative.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AssignedTargets:
    class_index: torch.Tensor
    box: torch.Tensor
    objectness: torch.Tensor
    class_weights: torch.Tensor
    objectness_weights: torch.Tensor
    positives: int


def assign_level(
    height: int,
    width: int,
    stride: int,
    boxes: torch.Tensor,
    class_index: torch.Tensor,
    ignore_boxes: torch.Tensor,
    supervised: torch.Tensor,
    device: torch.device,
) -> AssignedTargets:
    """Build one feature level's targets.

    ``boxes`` and ``ignore_boxes`` are xyxy in input pixels. ``supervised`` is a
    boolean vector over the compact detection classes.
    """
    boxes = boxes.to(device)
    class_index = class_index.to(device)
    ignore_boxes = ignore_boxes.to(device)
    supervised = supervised.to(device)
    classes = int(supervised.shape[0])
    ys = (torch.arange(height, device=device) + 0.5) * stride
    xs = (torch.arange(width, device=device) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    assigned = torch.full((height, width), -1, device=device, dtype=torch.long)
    area = torch.full((height, width), float("inf"), device=device)
    chosen = torch.zeros((height, width, 4), device=device)
    if boxes.numel():
        for box, label in zip(boxes, class_index, strict=True):
            x1, y1, x2, y2 = box
            inside = (grid_x > x1) & (grid_x < x2) & (grid_y > y1) & (grid_y < y2)
            if not bool(inside.any()):
                distance = (grid_x - (x1 + x2) * 0.5).abs() + (grid_y - (y1 + y2) * 0.5).abs()
                inside = distance <= stride * 1.5
                inside = inside & (distance == distance.min())
            box_area = float((x2 - x1) * (y2 - y1))
            replace = inside & (box_area < area)
            assigned = torch.where(replace, label.to(dtype=torch.long), assigned)
            area = torch.where(replace, torch.tensor(box_area, device=device), area)
            chosen[replace] = box
    ignored = torch.zeros((height, width), dtype=torch.bool, device=device)
    if ignore_boxes.numel():
        for box in ignore_boxes:
            x1, y1, x2, y2 = box
            ignored = ignored | ((grid_x > x1) & (grid_x < x2) & (grid_y > y1) & (grid_y < y2))
    positive = assigned >= 0
    ignored = ignored & ~positive
    negative = ~positive & ~ignored
    class_weights = supervised.view(1, 1, classes).expand(height, width, classes).clone()
    class_weights[ignored] = False
    objectness = positive.to(dtype=torch.float32)
    objectness_weights = (positive | negative).to(dtype=torch.float32)
    left = (grid_x - chosen[..., 0]).clamp(min=0) / stride
    top = (grid_y - chosen[..., 1]).clamp(min=0) / stride
    right = (chosen[..., 2] - grid_x).clamp(min=0) / stride
    bottom = (chosen[..., 3] - grid_y).clamp(min=0) / stride
    return AssignedTargets(
        class_index=assigned,
        box=torch.stack((left, top, right, bottom), dim=-1),
        objectness=objectness,
        class_weights=class_weights,
        objectness_weights=objectness_weights,
        positives=int(positive.sum()),
    )
