"""Flow coordinate conversions.

Lucas-Kanade in this package returns a forward displacement: the vector that
carries a point from the previous frame to the current frame. Feature warping
samples the previous map at ``current - forward``. That negation is exact for
a pure translation and is only a small-motion approximation for a general
field. A backward sampling field is the offset added to the current coordinate
to read the previous coordinate, and it is not stored as forward flow.

Resizing from ``(H, W)`` to ``(H', W')`` scales the x component by ``W' / W``
and the y component by ``H' / H``, then resamples the field. Letterbox padding
is an invalid flow region. The pad offset is not added to the displacement.
"""

from __future__ import annotations

from enum import Enum

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.v1.preprocessing import Letterbox


class FlowConvention(Enum):
    FORWARD = "forward"
    BACKWARD_SAMPLE = "backward_sample"


def as_batched(flow: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if flow.ndim == 3:
        return flow.unsqueeze(0), True
    if flow.ndim == 4:
        return flow, False
    raise ValueError("Flow is (2, H, W) or (B, 2, H, W).")


def to_backward_sample(flow: torch.Tensor, convention: FlowConvention) -> torch.Tensor:
    """Return the offset added to a current pixel to reach the previous pixel.

    Negating a forward field is exact for translation. It is not an inverse of
    an arbitrary forward field.
    """
    if convention is FlowConvention.BACKWARD_SAMPLE:
        return flow
    return -flow


def resize_flow(flow: torch.Tensor, destination_hw: tuple[int, int], convention: FlowConvention = FlowConvention.FORWARD) -> torch.Tensor:
    """Resize a flow field and scale its displacements by the resolution ratio."""
    values, squeezed = as_batched(flow.float())
    source_h, source_w = values.shape[-2:]
    dest_h, dest_w = destination_hw
    if (source_h, source_w) == (dest_h, dest_w):
        return flow
    scale_x = dest_w / source_w
    scale_y = dest_h / source_h
    resized = F.interpolate(values, size=(dest_h, dest_w), mode="bilinear", align_corners=True)
    resized = torch.stack((resized[:, 0] * scale_x, resized[:, 1] * scale_y), dim=1)
    del convention
    return resized[0] if squeezed else resized


def letterbox_flow(flow: torch.Tensor, frame: Letterbox) -> tuple[torch.Tensor, torch.Tensor]:
    """Place source flow on the network canvas. Padding is marked invalid."""
    values, squeezed = as_batched(flow.float())
    if values.shape[-2:] != (frame.source_height, frame.source_width):
        raise ValueError("Letterbox flow must start on the source resolution.")
    scale_x = frame.resized_width / frame.source_width
    scale_y = frame.resized_height / frame.source_height
    content = F.interpolate(values, size=(frame.resized_height, frame.resized_width), mode="bilinear", align_corners=True)
    content = torch.stack((content[:, 0] * scale_x, content[:, 1] * scale_y), dim=1)
    canvas = content.new_zeros(content.shape[0], 2, frame.size, frame.size)
    valid = torch.zeros(frame.size, frame.size, dtype=torch.bool)
    y0, x0 = frame.pad_y, frame.pad_x
    y1, x1 = y0 + frame.resized_height, x0 + frame.resized_width
    canvas[:, :, y0:y1, x0:x1] = content
    valid[y0:y1, x0:x1] = True
    if squeezed:
        return canvas[0], valid
    return canvas, valid


def flow_valid_mask(flow: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """True where a backward sample of a forward field lands inside the image."""
    values, _squeezed = as_batched(flow.float())
    height, width = values.shape[-2:]
    ys = torch.arange(height, device=values.device, dtype=torch.float32)
    xs = torch.arange(width, device=values.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    source_x = grid_x - values[:, 0]
    source_y = grid_y - values[:, 1]
    return (source_x >= margin) & (source_x <= width - 1 - margin) & (source_y >= margin) & (source_y <= height - 1 - margin)
