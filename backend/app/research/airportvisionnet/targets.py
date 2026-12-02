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


def _claim_mask(grid_x: torch.Tensor, grid_y: torch.Tensor, boxes: torch.Tensor, stride: int) -> torch.Tensor:
    """Mark cells inside each box. A box with no interior cell claims its nearest cell within 1.5 strides."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    inside = (
        (grid_x > x1[:, None, None])
        & (grid_x < x2[:, None, None])
        & (grid_y > y1[:, None, None])
        & (grid_y < y2[:, None, None])
    )
    missing = ~inside.flatten(1).any(dim=1)
    if bool(missing.any()):
        center_x = (x1 + x2) * 0.5
        center_y = (y1 + y2) * 0.5
        distance = (grid_x - center_x[:, None, None]).abs() + (grid_y - center_y[:, None, None]).abs()
        nearest = distance == distance.flatten(1).min(dim=1).values[:, None, None]
        inside = inside | (missing[:, None, None] & nearest & (distance <= stride * 1.5))
    return inside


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
    chosen = torch.zeros((height, width, 4), device=device)
    if boxes.numel():
        claim = _claim_mask(grid_x, grid_y, boxes, stride)
        box_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ranked_area = torch.where(claim, box_area[:, None, None], torch.tensor(float("inf"), device=device))
        best = ranked_area.argmin(dim=0)
        positive_cells = claim.any(dim=0)
        chosen = boxes[best]
        chosen = torch.where(positive_cells.unsqueeze(-1), chosen, torch.zeros_like(chosen))
        assigned = torch.where(positive_cells, class_index.to(dtype=torch.long)[best], assigned)
    ignored = torch.zeros((height, width), dtype=torch.bool, device=device)
    if ignore_boxes.numel():
        x1, y1, x2, y2 = ignore_boxes.unbind(-1)
        ignored = (
            (grid_x > x1[:, None, None])
            & (grid_x < x2[:, None, None])
            & (grid_y > y1[:, None, None])
            & (grid_y < y2[:, None, None])
        ).any(dim=0)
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
