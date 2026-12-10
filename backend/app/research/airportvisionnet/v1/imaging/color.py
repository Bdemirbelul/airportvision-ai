"""Color and intensity transforms.

``rgb_to_gray`` uses a configurable luminance dot product. The default
coefficients are the Rec. 601 weights ``(0.299, 0.587, 0.114)`` in RGB order.
Histogram bins cover ``[0, 1]``. A value of 1 lands in the last bin.
"""

from __future__ import annotations

import torch


def rgb_to_gray(image: torch.Tensor, coefficients: tuple[float, float, float] = (0.299, 0.587, 0.114)) -> torch.Tensor:
    """Convert RGB to one luminance channel. Grayscale input is returned unchanged."""
    weights = image.new_tensor(coefficients, dtype=torch.float32)
    if image.ndim >= 3 and image.shape[-3] == 3:
        view = (1,) * (image.ndim - 3) + (3, 1, 1)
        return (image.float() * weights.view(view)).sum(dim=-3)
    if image.ndim >= 3 and image.shape[-1] == 3:
        view = (1,) * (image.ndim - 1) + (3,)
        return (image.float() * weights.view(view)).sum(dim=-1)
    return image.float()


def normalize_intensity(image: torch.Tensor, eps: float = 1.0e-6) -> torch.Tensor:
    """Affine map of the finite range onto ``[0, 1]``."""
    values = image.float()
    low = values.amin()
    high = values.amax()
    return (values - low) / (high - low).clamp(min=eps)


def histogram(image: torch.Tensor, bins: int = 256, value_range: tuple[float, float] = (0.0, 1.0)) -> torch.Tensor:
    """Counts of intensity. The result is a 1-D FP32 tensor of length ``bins``."""
    if bins < 2:
        raise ValueError("A histogram needs at least two bins.")
    return torch.histc(image.detach().float(), bins=bins, min=value_range[0], max=value_range[1])


def equalize_histogram(image: torch.Tensor, bins: int = 256) -> torch.Tensor:
    """Global histogram equalization on intensities in ``[0, 1]``."""
    values = image.float().clamp(0, 1)
    counts = histogram(values, bins=bins)
    cdf = counts.cumsum(dim=0)
    occupied = cdf > 0
    cdf_min = cdf[occupied][0] if bool(occupied.any()) else cdf.new_zeros(())
    mapping = ((cdf - cdf_min) / (values.numel() - cdf_min).clamp(min=1.0)).clamp(0, 1)
    index = (values * bins).long().clamp(0, bins - 1)
    flat = mapping[index.reshape(-1)].reshape(values.shape)
    return flat


def local_contrast(image: torch.Tensor, tile: int = 8, clip_limit: float = 2.0) -> torch.Tensor:
    """Tile histogram equalization with a clip limit.

    Each tile is equalized on its own. Bins above ``clip_limit`` times the mean
    bin are redistributed uniformly. Tile borders are not blended; a later
    caller that needs a seamless field can filter the result.
    """
    values = rgb_to_gray(image).float().clamp(0, 1)
    squeezed = values.ndim == 2
    if squeezed:
        values = values.unsqueeze(0)
    if values.ndim != 3:
        raise ValueError("Local contrast expects gray ``(H, W)`` or ``(B, H, W)``.")
    _batch, height, width = values.shape
    tile = max(2, int(tile))
    tiles_y = max(1, int(torch.div(torch.tensor(height), tile, rounding_mode="floor")))
    tiles_x = max(1, int(torch.div(torch.tensor(width), tile, rounding_mode="floor")))
    tile_h = max(1, height // tiles_y)
    tile_w = max(1, width // tiles_x)
    output = torch.empty_like(values)
    for batch in range(values.shape[0]):
        mappings: list[list[torch.Tensor]] = []
        for ty in range(tiles_y):
            row_maps: list[torch.Tensor] = []
            y0 = ty * tile_h
            y1 = height if ty == tiles_y - 1 else (ty + 1) * tile_h
            for tx in range(tiles_x):
                x0 = tx * tile_w
                x1 = width if tx == tiles_x - 1 else (tx + 1) * tile_w
                patch = values[batch, y0:y1, x0:x1]
                row_maps.append(_clipped_mapping(patch, clip_limit))
            mappings.append(row_maps)
        for ty in range(tiles_y):
            y0 = ty * tile_h
            y1 = height if ty == tiles_y - 1 else (ty + 1) * tile_h
            for tx in range(tiles_x):
                x0 = tx * tile_w
                x1 = width if tx == tiles_x - 1 else (tx + 1) * tile_w
                patch = values[batch, y0:y1, x0:x1]
                mapped = _apply_mapping(patch, mappings[ty][tx])
                output[batch, y0:y1, x0:x1] = mapped
    return output[0] if squeezed else output


def _clipped_mapping(patch: torch.Tensor, clip_limit: float, bins: int = 256) -> torch.Tensor:
    counts = histogram(patch, bins=bins)
    if clip_limit > 0 and counts.numel():
        limit = max(float(counts.mean()) * clip_limit, 1.0)
        excess = (counts - limit).clamp(min=0)
        counts = torch.minimum(counts, counts.new_full(counts.shape, limit))
        counts = counts + excess.sum() / bins
    cdf = counts.cumsum(dim=0)
    occupied = cdf > 0
    cdf_min = cdf[occupied][0] if bool(occupied.any()) else cdf.new_zeros(())
    return ((cdf - cdf_min) / (patch.numel() - cdf_min).clamp(min=1.0)).clamp(0, 1)


def _apply_mapping(patch: torch.Tensor, mapping: torch.Tensor) -> torch.Tensor:
    bins = mapping.numel()
    index = (patch.clamp(0, 1) * bins).long().clamp(0, bins - 1)
    return mapping[index]


def intensity_stats(image: torch.Tensor) -> dict[str, float]:
    """Brightness is the mean luminance. Contrast is the population standard deviation."""
    values = rgb_to_gray(image).float()
    return {"brightness": float(values.mean()), "contrast": float(values.std(unbiased=False))}
