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


def encode_center(box: torch.Tensor, center_x: float, center_y: float, stride: int) -> torch.Tensor:
    """Offset of the box center from a cell, plus width and height, in stride units.

    The offset is representable by ``tanh`` scaled to half a cell when its absolute
    value is at most one half. Width and height stay positive.
    """
    if stride <= 0:
        raise ValueError("Stride must be positive.")
    x1, y1, x2, y2 = (float(value) for value in box)
    return torch.stack(
        (
            torch.tensor((x1 + x2) * 0.5 - center_x) / stride,
            torch.tensor((y1 + y2) * 0.5 - center_y) / stride,
            torch.tensor(x2 - x1) / stride,
            torch.tensor(y2 - y1) / stride,
        )
    )


def decode_center_point(values: torch.Tensor, center_x: float, center_y: float, stride: int) -> torch.Tensor:
    dx, dy, width, height = (float(value) for value in values)
    cx = center_x + dx * stride
    cy = center_y + dy * stride
    return torch.tensor((cx - width * stride * 0.5, cy - height * stride * 0.5, cx + width * stride * 0.5, cy + height * stride * 0.5))


# The exp head saturates at exp(4) stride units. At 320 px that is larger than
# any box the image can contain (320 / 8 = 40, log(40) ≈ 3.69). The lower
# bound is not required for that coverage: exp(clamp(raw, -4, 4)) has a zero
# derivative for every raw < -4, so a size that crosses the floor stays there.
SIZE_LOG_LIMIT = 4.0
SIZE_TRANSFORMS = ("exp_clamp", "exp_upper", "softplus")


def decode_size(raw: torch.Tensor, transform: str = "exp_clamp") -> torch.Tensor:
    """Map a raw size logit to a positive stride-unit side.

    ``exp_clamp`` is the historical head. ``exp_upper`` matches it on
    [-4, 4] and keeps a nonzero derivative below -4. ``softplus`` is a
    different positive map and is not the training correction.
    """
    if transform == "exp_clamp":
        return raw.clamp(-SIZE_LOG_LIMIT, SIZE_LOG_LIMIT).exp()
    if transform == "exp_upper":
        return raw.clamp(max=SIZE_LOG_LIMIT).exp()
    if transform == "softplus":
        return torch.nn.functional.softplus(raw)
    raise ValueError(f"Unknown size transform {transform}.")


def encode_size_logit(size: torch.Tensor, transform: str = "exp_clamp") -> torch.Tensor:
    """Inverse of ``decode_size`` where the transform can represent ``size``."""
    if transform not in SIZE_TRANSFORMS:
        raise ValueError(f"Unknown size transform {transform}.")
    if not torch.is_tensor(size):
        size = torch.tensor(size, dtype=torch.float32)
    if size.numel() and not bool((size > 0).all()):
        raise ValueError("Size must be positive.")
    if transform == "softplus":
        large = size > 20
        return torch.where(large, size, torch.log(torch.expm1(size.clamp(min=1.0e-12))))
    log_size = size.log()
    if transform == "exp_clamp":
        return log_size.clamp(-SIZE_LOG_LIMIT, SIZE_LOG_LIMIT)
    return log_size.clamp(max=SIZE_LOG_LIMIT)
