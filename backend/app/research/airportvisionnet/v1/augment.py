"""Synchronized augmentation for one sample or one temporal pair.

Geometry is shared by the image, boxes, mask, flow, ignore mask, and validity
mask. Categorical masks use nearest-neighbor sampling. Continuous fields use
bilinear sampling. Photometric changes touch only the RGB image. Aggressive
blur, noise, and perspective stay off unless the caller sets them.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class AugmentConfig:
    horizontal_flip: bool = False
    scale: float = 1.0
    translation_xy: tuple[float, float] = (0.0, 0.0)
    brightness: float = 0.0
    contrast: float = 1.0
    color_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    blur_kernel: int = 0
    noise_std: float = 0.0
    perspective: torch.Tensor | None = None
    zoom_attempts: int = 0
    zoom_accepted: int = 0
    aircraft_guard_refusals: int = 0

    def geometric_key(self) -> tuple[object, ...]:
        perspective = None if self.perspective is None else tuple(float(value) for value in self.perspective.detach().flatten())
        return (self.horizontal_flip, self.scale, self.translation_xy, perspective)


def apply_synchronized(
    image: torch.Tensor,
    boxes: torch.Tensor,
    config: AugmentConfig,
    *,
    mask: torch.Tensor | None = None,
    flow: torch.Tensor | None = None,
    ignore_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor | None]:
    """Apply one config. A sequence caller uses the same config on every frame."""
    if config.scale <= 0:
        raise ValueError("Scale must be positive.")
    working = image.float()
    boxes = boxes.float().clone() if boxes.numel() else boxes.float().reshape(0, 4)
    height, width = int(working.shape[-2]), int(working.shape[-1])
    if config.horizontal_flip:
        working = torch.flip(working, dims=(-1,))
        boxes = _flip_boxes(boxes, width)
        mask = _flip_last(mask)
        ignore_mask = _flip_last(ignore_mask)
        valid_mask = _flip_last(valid_mask)
        flow = _flip_flow(flow)
    working, boxes, mask, flow, ignore_mask, valid_mask = _affine(
        working, boxes, mask, flow, ignore_mask, valid_mask, config.scale, config.translation_xy, config.perspective
    )
    working = (working - working.mean(dim=(-2, -1), keepdim=True)) * config.contrast + working.mean(dim=(-2, -1), keepdim=True)
    working = working + config.brightness
    if working.shape[-3] == 3:
        scale = working.new_tensor(config.color_scale).view(3, 1, 1)
        working = working * scale
    if config.blur_kernel >= 3 and config.blur_kernel % 2 == 1:
        pad = config.blur_kernel // 2
        weight = working.new_full((working.shape[-3], 1, config.blur_kernel, config.blur_kernel), 1.0 / (config.blur_kernel**2))
        working = F.conv2d(working.unsqueeze(0) if working.ndim == 3 else working, weight, padding=pad, groups=working.shape[-3])
        if image.ndim == 3:
            working = working[0]
    if config.noise_std > 0:
        noise = torch.randn(working.shape, generator=generator, dtype=working.dtype)
        working = working + noise * config.noise_std
    height, width = int(working.shape[-2]), int(working.shape[-1])
    cropped = config.scale != 1.0 or config.translation_xy != (0.0, 0.0)
    boxes, box_keep, truncated = _box_fate(boxes, height, width, truncate=cropped)
    return {
        "image": working,
        "boxes": boxes,
        "box_keep": box_keep,
        "truncated_boxes": truncated,
        "mask": mask,
        "flow": flow,
        "ignore_mask": ignore_mask,
        "valid_mask": valid_mask,
    }


def transform_boxes(boxes: torch.Tensor, config: AugmentConfig, width: int, height: int) -> torch.Tensor:
    """Apply the same flip, scale, and translation used for the image. Photometry is not involved."""
    boxes = boxes.float().clone() if boxes.numel() else boxes.float().reshape(0, 4)
    if config.horizontal_flip:
        boxes = _flip_boxes(boxes, width)
    if config.scale != 1.0 or config.translation_xy != (0.0, 0.0):
        center_x = (width - 1) * 0.5
        center_y = (height - 1) * 0.5
        moved = boxes.clone()
        moved[:, [0, 2]] = center_x + (boxes[:, [0, 2]] - center_x) * config.scale + config.translation_xy[0]
        moved[:, [1, 3]] = center_y + (boxes[:, [1, 3]] - center_y) * config.scale + config.translation_xy[1]
        boxes = moved
    kept, _ignored = _valid_boxes(boxes, height, width)
    return kept


def _flip_last(mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    return torch.flip(mask, dims=(-1,))


def _flip_boxes(boxes: torch.Tensor, width: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes
    x1 = width - boxes[:, 2]
    x2 = width - boxes[:, 0]
    return torch.stack((x1, boxes[:, 1], x2, boxes[:, 3]), dim=1)


def _flip_flow(flow: torch.Tensor | None) -> torch.Tensor | None:
    if flow is None:
        return None
    flipped = torch.flip(flow, dims=(-1,)).clone()
    if flipped.ndim == 3:
        flipped[0] = -flipped[0]
    else:
        flipped[:, 0] = -flipped[:, 0]
    return flipped


def _sampling_grid(height: int, width: int, scale: float, translation: tuple[float, float], like: torch.Tensor) -> torch.Tensor:
    ys = torch.arange(height, device=like.device, dtype=torch.float32)
    xs = torch.arange(width, device=like.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    center_x = (width - 1) * 0.5
    center_y = (height - 1) * 0.5
    source_x = center_x + (grid_x - translation[0] - center_x) / scale
    source_y = center_y + (grid_y - translation[1] - center_y) / scale
    gx = 2.0 * source_x / max(width - 1, 1) - 1.0
    gy = 2.0 * source_y / max(height - 1, 1) - 1.0
    return torch.stack((gx, gy), dim=-1).unsqueeze(0)


def _affine(image, boxes, mask, flow, ignore_mask, valid_mask, scale, translation, perspective):
    height, width = int(image.shape[-2]), int(image.shape[-1])
    if perspective is not None:
        if perspective.shape != (3, 3):
            raise ValueError("Perspective is a 3×3 matrix.")
        if float(torch.det(perspective.float())) == 0.0:
            raise ValueError("The perspective matrix is singular.")
    if scale == 1.0 and translation == (0.0, 0.0) and perspective is None:
        return image, boxes, mask, flow, ignore_mask, valid_mask
    grid = _sampling_grid(height, width, scale, translation, image)
    image = _sample(image, grid, "bilinear")
    mask = None if mask is None else _sample(mask, grid, "nearest")
    ignore_mask = None if ignore_mask is None else _sample(ignore_mask, grid, "nearest")
    valid_mask = None if valid_mask is None else _sample(valid_mask, grid, "nearest")
    if flow is not None:
        warped = _sample(flow, grid, "bilinear")
        warped = warped.clone()
        warped[0] = warped[0] * scale
        warped[1] = warped[1] * scale
        flow = warped
    if boxes.numel():
        center_x = (width - 1) * 0.5
        center_y = (height - 1) * 0.5
        moved = boxes.clone()
        moved[:, [0, 2]] = center_x + (boxes[:, [0, 2]] - center_x) * scale + translation[0]
        moved[:, [1, 3]] = center_y + (boxes[:, [1, 3]] - center_y) * scale + translation[1]
        boxes = moved
    return image, boxes, mask, flow, ignore_mask, valid_mask


def _sample(field: torch.Tensor, grid: torch.Tensor, mode: str) -> torch.Tensor:
    added = 0
    values = field.float()
    while values.ndim < 4:
        values = values.unsqueeze(0)
        added += 1
    if values.shape[1] != grid.shape[0] and values.shape[0] == 1:
        sampled = F.grid_sample(values, grid.expand(values.shape[0], -1, -1, -1), mode=mode, padding_mode="zeros", align_corners=True)
    else:
        sampled = F.grid_sample(values, grid, mode=mode, padding_mode="zeros", align_corners=True)
    for _ in range(added):
        sampled = sampled[0]
    if mode == "nearest" and field.dtype in {torch.int32, torch.int64, torch.uint8, torch.long}:
        return sampled.round().to(dtype=field.dtype)
    return sampled


def synthesized_ignore(width: int, height: int, scale: float, translation: tuple[float, float]) -> torch.Tensor:
    """Rectangles filled by sampling outside the source canvas.

    A zoom that translates a window off the image writes zeros there. Those
    pixels are not background.
    """
    if scale == 1.0 and translation == (0.0, 0.0):
        return torch.zeros((0, 4), dtype=torch.float32)
    center_x = (width - 1) * 0.5
    center_y = (height - 1) * 0.5
    x_lo = translation[0] + center_x * (1.0 - scale)
    x_hi = x_lo + (width - 1) * scale
    y_lo = translation[1] + center_y * (1.0 - scale)
    y_hi = y_lo + (height - 1) * scale
    regions: list[list[float]] = []
    if x_lo > 0.5:
        regions.append([0.0, 0.0, float(x_lo), float(height)])
    if x_hi < width - 1.5:
        regions.append([float(x_hi), 0.0, float(width), float(height)])
    if y_lo > 0.5:
        regions.append([0.0, 0.0, float(width), float(y_lo)])
    if y_hi < height - 1.5:
        regions.append([0.0, float(y_hi), float(width), float(height)])
    if not regions:
        return torch.zeros((0, 4), dtype=torch.float32)
    return torch.tensor(regions, dtype=torch.float32)


def _valid_boxes(boxes: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Clamp boxes to the canvas and drop those whose area is one pixel or less."""
    kept, keep, _truncated = _box_fate(boxes, height, width, truncate=False)
    return kept, keep


def _box_fate(
    boxes: torch.Tensor,
    height: int,
    width: int,
    *,
    truncate: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split transformed boxes into kept targets and visible remnants.

    A crop keeps a box when more than one pixel and at least half of its
    transformed area remain on the canvas. A visible remnant below that line
    becomes an ignore region, so the cropped object is neither a positive nor
    verified background. Flip-only augmentation does not use the half-area rule.
    """
    if boxes.numel() == 0:
        empty = boxes.reshape(0, 4)
        return empty, torch.zeros((0,), dtype=torch.bool), empty
    full = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    x1 = boxes[:, 0].clamp(0, width)
    y1 = boxes[:, 1].clamp(0, height)
    x2 = boxes[:, 2].clamp(0, width)
    y2 = boxes[:, 3].clamp(0, height)
    clamped = torch.stack((torch.minimum(x1, x2), torch.minimum(y1, y2), torch.maximum(x1, x2), torch.maximum(y1, y2)), dim=1)
    visible = (clamped[:, 2] - clamped[:, 0]) * (clamped[:, 3] - clamped[:, 1])
    keep = visible > 1.0
    if truncate:
        keep = keep & (visible >= 0.5 * full.clamp(min=1.0e-6))
    remnant = (visible > 0) & ~keep
    return clamped[keep], keep, clamped[remnant]
