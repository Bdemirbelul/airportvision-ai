"""Letterbox geometry for the network canvas.

The detector consumes RGB. Grayscale conversion and frame differencing live in
``imaging`` and ``motion`` and are not called from this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Letterbox:
    source_width: int
    source_height: int
    resized_width: int
    resized_height: int
    pad_x: int
    pad_y: int
    size: int


def letterbox_params(width: int, height: int, size: int) -> Letterbox:
    if width <= 0 or height <= 0 or size <= 0:
        raise ValueError("Letterbox dimensions must be positive.")
    if size % 32 != 0:
        raise ValueError("The network canvas must be a multiple of 32.")
    scale = min(size / width, size / height)
    resized_width = min(size, max(1, int(round(width * scale))))
    resized_height = min(size, max(1, int(round(height * scale))))
    return Letterbox(width, height, resized_width, resized_height, (size - resized_width) // 2, (size - resized_height) // 2, size)


def apply_letterbox(boxes: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.clone()
    scale = boxes.new_tensor((frame.resized_width / frame.source_width, frame.resized_height / frame.source_height) * 2)
    offset = boxes.new_tensor((frame.pad_x, frame.pad_y, frame.pad_x, frame.pad_y))
    return boxes * scale + offset


def invert_letterbox(boxes: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    """Map network-canvas xyxy boxes back to the source image. Does not clip.

    The decoder is the only caller on the inference path. A second inversion
    in the predictor would send boxes into the wrong coordinate space.
    """
    if boxes.numel() == 0:
        return boxes.clone()
    scale = boxes.new_tensor((frame.resized_width / frame.source_width, frame.resized_height / frame.source_height) * 2)
    offset = boxes.new_tensor((frame.pad_x, frame.pad_y, frame.pad_x, frame.pad_y))
    return (boxes - offset) / scale


def restore_segmentation(mask: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    """Crop the letterbox padding, then nearest-resize the labels to the source image."""
    single = mask.ndim == 2
    values = mask.unsqueeze(0) if single else mask
    y1 = frame.pad_y
    x1 = frame.pad_x
    cropped = values[:, y1 : y1 + frame.resized_height, x1 : x1 + frame.resized_width]
    if cropped.shape[-2] < 1 or cropped.shape[-1] < 1:
        raise ValueError("The letterbox content rectangle is empty.")
    restored = F.interpolate(cropped.float().unsqueeze(1), size=(frame.source_height, frame.source_width), mode="nearest")
    restored = restored.squeeze(1).to(dtype=torch.long)
    return restored[0] if single else restored


def pad_rectangles(frame: Letterbox) -> torch.Tensor:
    """Axis-aligned padding strips. Empty when the image already fills the canvas."""
    regions: list[list[float]] = []
    size = frame.size
    if frame.pad_x > 0:
        regions.append([0.0, 0.0, float(frame.pad_x), float(size)])
        regions.append([float(frame.pad_x + frame.resized_width), 0.0, float(size), float(size)])
    if frame.pad_y > 0:
        regions.append([0.0, 0.0, float(size), float(frame.pad_y)])
        regions.append([0.0, float(frame.pad_y + frame.resized_height), float(size), float(size)])
    if not regions:
        return torch.zeros((0, 4))
    return torch.tensor(regions, dtype=torch.float32)
