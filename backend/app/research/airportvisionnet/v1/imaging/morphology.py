"""Thresholds and square-element morphology.

Erosion is a minimum filter and dilation is a maximum filter. Opening is
erosion followed by dilation. Closing is dilation followed by erosion. The
morphological gradient is their difference. The structuring element is a
filled square of the given odd size. These operators do not label aircraft.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.v1.imaging.color import histogram, rgb_to_gray


def _nchw(image: torch.Tensor) -> tuple[torch.Tensor, bool]:
    values = image.float()
    if values.ndim == 2:
        return values.view(1, 1, *values.shape), True
    if values.ndim == 3:
        return values.unsqueeze(0), False
    return values, False


def _restore(values: torch.Tensor, flat: bool, rank: int) -> torch.Tensor:
    if flat:
        return values[0, 0]
    if rank == 3:
        return values[0]
    return values


def threshold_fixed(image: torch.Tensor, threshold: float) -> torch.Tensor:
    """Boolean mask of intensities greater than or equal to ``threshold``."""
    return rgb_to_gray(image) >= threshold


def threshold_adaptive(image: torch.Tensor, window: int = 15, offset: float = 0.0) -> torch.Tensor:
    """Foreground where the pixel exceeds the local mean by ``offset``."""
    if window < 1 or window % 2 == 0:
        raise ValueError("The adaptive window must be a positive odd integer.")
    gray = rgb_to_gray(image)
    values, flat = _nchw(gray)
    pad = window // 2
    padded = F.pad(values, (pad, pad, pad, pad), mode="reflect")
    local = F.avg_pool2d(padded, kernel_size=window, stride=1)
    return _restore(values >= local + offset, flat, gray.ndim)


def threshold_otsu(image: torch.Tensor, bins: int = 256) -> tuple[torch.Tensor, float]:
    """Otsu's threshold on ``[0, 1]`` intensities, plus the threshold value."""
    gray = rgb_to_gray(image).float().clamp(0, 1)
    counts = histogram(gray, bins=bins)
    probability = counts / counts.sum().clamp(min=1.0)
    omega = probability.cumsum(dim=0)
    centers = (torch.arange(bins, dtype=torch.float32, device=gray.device) + 0.5) / bins
    mu = (probability * centers).cumsum(dim=0)
    total = mu[-1]
    between = (total * omega - mu) ** 2 / (omega * (1.0 - omega)).clamp(min=1.0e-12)
    index = int(torch.argmax(between))
    value = float(centers[index])
    return gray >= value, value


def erode(image: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("The structuring element must be a positive odd integer.")
    values, flat = _nchw(image)
    pad = kernel // 2
    response = -F.max_pool2d(-values, kernel_size=kernel, stride=1, padding=pad)
    return _restore(response, flat, image.ndim)


def dilate(image: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("The structuring element must be a positive odd integer.")
    values, flat = _nchw(image)
    pad = kernel // 2
    response = F.max_pool2d(values, kernel_size=kernel, stride=1, padding=pad)
    return _restore(response, flat, image.ndim)


def opening(image: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    return dilate(erode(image, kernel), kernel)


def closing(image: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    return erode(dilate(image, kernel), kernel)


def morphological_gradient(image: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    return dilate(image, kernel) - erode(image, kernel)
