"""Image and box coordinate transforms.

Stretch scales each axis independently. Letterbox preserves aspect ratio and
records the pad. Neither operation decides which file is an original.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Letterbox:
    source_width: int
    source_height: int
    resized_width: int
    resized_height: int
    pad_x: int
    pad_y: int
    size: int


def stretch_boxes(boxes: torch.Tensor, width: int, height: int, size: int) -> torch.Tensor:
    if width <= 0 or height <= 0 or size <= 0:
        raise ValueError("Stretch dimensions must be positive.")
    if boxes.numel() == 0:
        return boxes.clone()
    scale = boxes.new_tensor((size / width, size / height, size / width, size / height))
    return boxes * scale


def inverse_stretch_boxes(boxes: torch.Tensor, width: int, height: int, size: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.clone()
    scale = boxes.new_tensor((width / size, height / size, width / size, height / size))
    return boxes * scale


def letterbox_params(width: int, height: int, size: int) -> Letterbox:
    if width <= 0 or height <= 0 or size <= 0:
        raise ValueError("Letterbox dimensions must be positive.")
    scale = min(size / width, size / height)
    resized_width = min(size, max(1, int(round(width * scale))))
    resized_height = min(size, max(1, int(round(height * scale))))
    return Letterbox(width, height, resized_width, resized_height, (size - resized_width) // 2, (size - resized_height) // 2, size)


def apply_letterbox(boxes: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.clone()
    scale_x = frame.resized_width / frame.source_width
    scale_y = frame.resized_height / frame.source_height
    scale = boxes.new_tensor((scale_x, scale_y, scale_x, scale_y))
    offset = boxes.new_tensor((frame.pad_x, frame.pad_y, frame.pad_x, frame.pad_y))
    return boxes * scale + offset


def invert_letterbox(boxes: torch.Tensor, frame: Letterbox) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.clone()
    scale_x = frame.resized_width / frame.source_width
    scale_y = frame.resized_height / frame.source_height
    scale = boxes.new_tensor((scale_x, scale_y, scale_x, scale_y))
    offset = boxes.new_tensor((frame.pad_x, frame.pad_y, frame.pad_x, frame.pad_y))
    return (boxes - offset) / scale


def encode_ltrb(box: torch.Tensor, center_x: float, center_y: float, stride: int) -> torch.Tensor:
    """Distances from a feature-cell center to the box edges, in stride units."""
    if stride <= 0:
        raise ValueError("Stride must be positive.")
    x1, y1, x2, y2 = box.unbind(-1)
    return torch.stack(
        ((center_x - x1) / stride, (center_y - y1) / stride, (x2 - center_x) / stride, (y2 - center_y) / stride),
        dim=-1,
    )


def decode_ltrb_point(distances: torch.Tensor, center_x: float, center_y: float, stride: int) -> torch.Tensor:
    left, top, right, bottom = distances.unbind(-1)
    return torch.stack(
        (center_x - left * stride, center_y - top * stride, center_x + right * stride, center_y + bottom * stride),
        dim=-1,
    )
