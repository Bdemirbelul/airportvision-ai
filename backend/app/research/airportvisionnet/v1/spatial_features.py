"""Spatial evidence and coordinate maps.

The bundle can hold appearance, edges, texture, and motion. Nothing here is
concatenated into AirportVisionNet. ``FeatureAdapter`` is an explicit 1x1
projection, zero-initialized, and the detector does not call it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.v1.imaging.color import rgb_to_gray
from app.research.airportvisionnet.v1.imaging.edges import sobel
from app.research.airportvisionnet.v1.imaging.filters import gaussian_filter
from app.research.airportvisionnet.v1.motion.difference import MotionMask, frame_difference
from app.research.airportvisionnet.v1.preprocessing import Letterbox


@dataclass
class SpatialEvidence:
    rgb: torch.Tensor | None
    gray: torch.Tensor
    edge_magnitude: torch.Tensor
    edge_orientation: torch.Tensor
    local_contrast: torch.Tensor
    texture: torch.Tensor
    motion_magnitude: torch.Tensor | None
    motion_direction: torch.Tensor | None
    motion_confidence: torch.Tensor | None
    coordinate_system: str
    timestamp: float | None


class FeatureAdapter(nn.Module):
    """Project a chosen evidence stack. Zero weights leave a residual path unchanged."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.proj(features.float())


def _local_stats(gray: torch.Tensor, window: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    values = gray.float()
    squeezed = values.ndim == 2
    if squeezed:
        values = values.view(1, 1, *values.shape)
    pad = window // 2
    padded = F.pad(values, (pad, pad, pad, pad), mode="reflect")
    mean = F.avg_pool2d(padded, window, stride=1)
    second = F.avg_pool2d(padded * padded, window, stride=1)
    variance = (second - mean * mean).clamp(min=0)
    contrast = (values - mean).abs()
    if squeezed:
        return contrast[0, 0], variance.sqrt()[0, 0]
    return contrast, variance.sqrt()


def source_to_letterbox(points: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    """Map source xy points onto the network canvas."""
    scale = points.new_tensor((frame.resized_width / frame.source_width, frame.resized_height / frame.source_height))
    offset = points.new_tensor((frame.pad_x, frame.pad_y))
    return points.float() * scale + offset


def letterbox_to_source(points: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    scale = points.new_tensor((frame.resized_width / frame.source_width, frame.resized_height / frame.source_height))
    offset = points.new_tensor((frame.pad_x, frame.pad_y))
    return (points.float() - offset) / scale


def canvas_to_level(points: torch.Tensor, stride: int) -> torch.Tensor:
    """Canvas xy to integer feature-cell row, column. Returns ``(N, 2)`` as row, col."""
    col = torch.div(points[:, 0], stride, rounding_mode="floor")
    row = torch.div(points[:, 1], stride, rounding_mode="floor")
    return torch.stack((row, col), dim=1)


def level_to_canvas(cells: torch.Tensor, stride: int) -> torch.Tensor:
    """Feature-cell row, column to the cell-center xy on the canvas."""
    row = cells[:, 0].float()
    col = cells[:, 1].float()
    return torch.stack(((col + 0.5) * stride, (row + 0.5) * stride), dim=1)


def resize_field(field: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize a HW or CHW field onto a feature map or motion map."""
    values = field.float()
    if values.ndim == 2:
        values = values.view(1, 1, *values.shape)
        resized = F.interpolate(values, size=(height, width), mode="bilinear", align_corners=True)
        return resized[0, 0]
    if values.ndim == 3:
        resized = F.interpolate(values.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=True)
        return resized[0]
    raise ValueError("A spatial field is HW or CHW.")


def build_spatial_evidence(
    frame: torch.Tensor,
    *,
    previous: torch.Tensor | None = None,
    timestamp: float | None = None,
    previous_timestamp: float | None = None,
    coordinate_system: str = "source",
    motion: MotionMask | None = None,
) -> SpatialEvidence:
    """Assemble aligned maps. Motion fields stay empty until a previous frame exists."""
    gray = rgb_to_gray(frame)
    if gray.ndim == 3 and gray.shape[0] == 1:
        gray = gray[0]
    if gray.ndim != 2:
        raise ValueError("Spatial evidence is built from one RGB or grayscale frame.")
    edges = sobel(gray)
    contrast, texture = _local_stats(gray)
    magnitude = None
    direction = None
    confidence = None
    if motion is None and previous is not None and timestamp is not None:
        motion = frame_difference(frame, previous, timestamp=timestamp, previous_timestamp=previous_timestamp, coordinate_system=coordinate_system, cleanup=False)
    if motion is not None:
        smooth = gaussian_filter(motion.difference, sigma=1.0)
        grad = sobel(smooth)
        magnitude = grad["magnitude"]
        direction = grad["orientation"]
        confidence = motion.mask.float()
    return SpatialEvidence(
        rgb=frame if frame.ndim >= 3 else None,
        gray=gray if gray.ndim == 2 else gray[0],
        edge_magnitude=edges["magnitude"],
        edge_orientation=edges["orientation"],
        local_contrast=contrast,
        texture=texture,
        motion_magnitude=magnitude,
        motion_direction=direction,
        motion_confidence=confidence,
        coordinate_system=coordinate_system,
        timestamp=timestamp,
    )
