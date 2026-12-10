"""Masks that separate verified objects, verified background, and unknown regions.

An unsupervised class is not background. Its boxes are ignore regions.
Letterbox padding is ignore. A positive cell is never turned into a negative.
"""

from __future__ import annotations

import torch


def centers_inside(centers_xy: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    """``centers_xy`` is ``(N, 2)``. Returns a bool mask of length N."""
    if centers_xy.numel() == 0:
        return torch.zeros(centers_xy.shape[0], dtype=torch.bool, device=centers_xy.device)
    if regions.numel() == 0:
        return torch.zeros(centers_xy.shape[0], dtype=torch.bool, device=centers_xy.device)
    x = centers_xy[:, 0]
    y = centers_xy[:, 1]
    hit = (
        (x[:, None] >= regions[None, :, 0])
        & (y[:, None] >= regions[None, :, 1])
        & (x[:, None] < regions[None, :, 2])
        & (y[:, None] < regions[None, :, 3])
    )
    return hit.any(dim=1)


def compose_ignore(ignore_boxes: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor, supervised: torch.Tensor) -> torch.Tensor:
    """Union of explicit ignore regions and boxes whose class is not supervised."""
    if supervised.ndim != 1:
        raise ValueError("The supervised mask is one boolean per class.")
    if boxes.numel() == 0:
        return ignore_boxes.reshape(-1, 4).to(dtype=torch.float32)
    if labels.shape[0] != boxes.shape[0]:
        raise ValueError("Each box needs one label.")
    known = supervised.to(device=labels.device)
    if int(labels.max()) >= known.numel() or int(labels.min()) < 0:
        raise ValueError("A label is outside the class mask.")
    keep = ~known[labels]
    hidden = boxes[keep]
    parts = [ignore_boxes.reshape(-1, 4)]
    if hidden.numel():
        parts.append(hidden)
    return torch.cat(parts, dim=0).to(dtype=torch.float32)
