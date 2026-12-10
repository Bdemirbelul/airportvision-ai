"""Frame differencing.

``G_t`` is the grayscale frame. Consecutive difference is
``D_t = |G_t - G_{t-1}|`` and the mask is ``D_t > threshold``. Three-frame
difference uses a future frame and is therefore not a causal inference mode.
Masks keep the timestamp and the coordinate system they were computed in.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.imaging.color import rgb_to_gray
from app.research.airportvisionnet.v1.imaging.morphology import closing, opening


@dataclass
class MotionMask:
    mask: torch.Tensor
    difference: torch.Tensor
    timestamp: float
    previous_timestamp: float | None
    coordinate_system: str
    threshold: float
    causal: bool


@dataclass
class MotionHistory:
    """Decaying accumulation of motion masks in one coordinate system."""

    decay: float = 0.8
    coordinate_system: str = "source"
    field: torch.Tensor | None = None
    timestamp: float | None = None
    samples: int = 0

    def update(self, mask: MotionMask) -> torch.Tensor:
        if mask.coordinate_system != self.coordinate_system:
            raise ValueError("Motion history cannot mix coordinate systems.")
        current = mask.mask.float()
        if self.field is None or self.field.shape != current.shape:
            self.field = current.clone()
        else:
            self.field = self.field * self.decay + current
        self.timestamp = mask.timestamp
        self.samples += 1
        return self.field


def _adaptive_threshold(difference: torch.Tensor, threshold: float | None, sigma: float) -> float:
    if threshold is not None:
        return threshold
    mean = float(difference.mean())
    std = float(difference.std(unbiased=False))
    return mean + sigma * std


def frame_difference(
    current: torch.Tensor,
    previous: torch.Tensor,
    *,
    timestamp: float,
    previous_timestamp: float | None = None,
    threshold: float | None = 0.05,
    adaptive_sigma: float = 3.0,
    coordinate_system: str = "source",
    cleanup: bool = True,
) -> MotionMask:
    """Causal difference of two frames. ``threshold=None`` uses mean + sigma * std."""
    current_gray = rgb_to_gray(current)
    previous_gray = rgb_to_gray(previous)
    if current_gray.shape != previous_gray.shape:
        raise ValueError("Consecutive frames must share a spatial shape.")
    difference = (current_gray - previous_gray).abs()
    level = _adaptive_threshold(difference, threshold, adaptive_sigma)
    mask = difference > level
    if cleanup and mask.ndim == 2:
        mask = closing(opening(mask.float(), 3), 3) > 0
    return MotionMask(mask, difference, timestamp, previous_timestamp, coordinate_system, level, True)


def three_frame_difference(
    previous: torch.Tensor,
    current: torch.Tensor,
    following: torch.Tensor,
    *,
    timestamp: float,
    threshold: float = 0.05,
    coordinate_system: str = "source",
) -> MotionMask:
    """Non-causal mask. Both the past and the following frame must move at this pixel."""
    past = (rgb_to_gray(current) - rgb_to_gray(previous)).abs()
    future = (rgb_to_gray(following) - rgb_to_gray(current)).abs()
    difference = torch.minimum(past, future)
    mask = (past > threshold) & (future > threshold)
    return MotionMask(mask, difference, timestamp, None, coordinate_system, threshold, False)


def extract_motion_regions(mask: MotionMask) -> list[dict[str, object]]:
    """Connected foreground regions of a motion mask. They are not detections."""
    from app.research.airportvisionnet.v1.imaging.components import connected_components

    regions = []
    for component in connected_components(mask.mask):
        regions.append(
            {
                "area": component.area,
                "centroid_xy": component.centroid_xy,
                "bbox_xyxy": component.bbox_xyxy,
                "timestamp": mask.timestamp,
                "coordinate_system": mask.coordinate_system,
            }
        )
    return regions
