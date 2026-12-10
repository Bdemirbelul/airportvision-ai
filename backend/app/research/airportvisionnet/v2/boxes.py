"""Normalized box coordinates for set prediction.

Center, width, and height are fractions of the network input. Sigmoid keeps
each coordinate in (0, 1). There is no exponential clamp and no half-cell
offset limit. The derivative of sigmoid is nonzero for every finite logit.
"""

from __future__ import annotations

import torch


def cxcywh_to_xyxy(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Convert normalized center boxes to pixel xyxy."""
    cx, cy, bw, bh = boxes.unbind(-1)
    return torch.stack(
        (
            (cx - bw * 0.5) * width,
            (cy - bh * 0.5) * height,
            (cx + bw * 0.5) * width,
            (cy + bh * 0.5) * height,
        ),
        dim=-1,
    )


def xyxy_to_cxcywh(boxes: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Convert pixel xyxy to normalized center boxes."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack(
        (
            (x1 + x2) * 0.5 / width,
            (y1 + y2) * 0.5 / height,
            (x2 - x1).clamp(min=0) / width,
            (y2 - y1).clamp(min=0) / height,
        ),
        dim=-1,
    )
