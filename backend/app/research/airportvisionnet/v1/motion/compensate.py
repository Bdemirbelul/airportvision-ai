"""Camera-compensated frame difference.

An accepted affine map is applied. A rejected map does not fall back to a raw
difference that would look like reliable object motion. The overlap mask marks
pixels whose source sample stayed inside the previous frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.imaging.color import rgb_to_gray
from app.research.airportvisionnet.v1.motion.camera import CameraMotion, warp_pixels
from app.research.airportvisionnet.v1.motion.difference import MotionMask


@dataclass
class CompensatedMotion:
    mask: torch.Tensor
    difference: torch.Tensor | None
    overlap: torch.Tensor
    reliable: bool
    confidence: float
    reason: str
    timestamp: float


def compensated_difference(
    current: torch.Tensor,
    previous: torch.Tensor,
    motion: CameraMotion,
    *,
    timestamp: float,
    threshold: float = 0.05,
) -> CompensatedMotion:
    empty = torch.zeros(current.shape[-2:], dtype=torch.bool)
    if not motion.accepted or motion.uncertain or motion.matrix is None:
        return CompensatedMotion(empty, None, empty, False, motion.confidence, motion.reason or "compensation rejected", timestamp)
    warped, overlap = warp_pixels(previous if previous.ndim == current.ndim else previous, motion.matrix)
    if warped is None or int(overlap.sum()) == 0:
        return CompensatedMotion(empty, None, empty, False, 0.0, "registration produced no overlap", timestamp)
    difference = (rgb_to_gray(current) - rgb_to_gray(warped)).abs()
    difference = torch.where(overlap, difference, torch.zeros_like(difference))
    mask = (difference > threshold) & overlap
    return CompensatedMotion(mask, difference, overlap, True, motion.confidence, "compensated residual", timestamp)


def as_motion_mask(result: CompensatedMotion, coordinate_system: str = "source") -> MotionMask | None:
    """Return a mask only when compensation succeeded. Failure stays ``None``."""
    if not result.reliable or result.difference is None:
        return None
    return MotionMask(result.mask, result.difference, result.timestamp, None, coordinate_system, 0.0, True)

