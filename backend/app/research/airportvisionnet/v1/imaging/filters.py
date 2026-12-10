"""Linear, order-statistic, and edge-preserving filters.

The Gaussian kernel is ``exp(-0.5 (x / sigma)^2)`` normalized to sum to one.
Reflect padding is the default boundary condition. The bilateral filter is

``w(p, q) = exp(-||p-q||^2 / (2 sigma_s^2)) exp(-(I(p)-I(q))^2 / (2 sigma_r^2))``.

Median filtering uses a square odd window and the same padding mode.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F


def gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> torch.Tensor:
    if sigma <= 0:
        raise ValueError("Gaussian sigma must be positive.")
    radius = max(1, int(truncate * sigma + 0.5))
    axis = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (axis / sigma) ** 2)
    return kernel / kernel.sum()


def _as_nchw(image: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    values = image.float()
    if values.ndim == 2:
        return values.view(1, 1, *values.shape), values.shape
    if values.ndim == 3:
        return values.unsqueeze(0), values.shape
    if values.ndim == 4:
        return values, values.shape
    raise ValueError("Filters expect HW, CHW, or NCHW.")


def gaussian_filter(image: torch.Tensor, sigma: float = 1.0, boundary: str = "reflect") -> torch.Tensor:
    """Separable Gaussian convolution. ``boundary`` is a ``torch.nn.functional.pad`` mode."""
    kernel = gaussian_kernel1d(sigma).to(dtype=torch.float32, device=image.device)
    values, shape = _as_nchw(image)
    radius = kernel.numel() // 2
    padded = F.pad(values, (radius, radius, radius, radius), mode=boundary)
    horizontal = F.conv2d(padded, kernel.view(1, 1, 1, -1).expand(values.shape[1], 1, 1, -1), groups=values.shape[1])
    vertical = F.conv2d(horizontal, kernel.view(1, 1, -1, 1).expand(values.shape[1], 1, -1, 1), groups=values.shape[1])
    return vertical.reshape(shape)


def median_filter(image: torch.Tensor, kernel: int = 3, boundary: str = "reflect") -> torch.Tensor:
    """Odd-window median. The window is flattened and the middle order statistic is kept."""
    if kernel < 1 or kernel % 2 == 0:
        raise ValueError("The median window must be a positive odd integer.")
    values, shape = _as_nchw(image)
    pad = kernel // 2
    padded = F.pad(values, (pad, pad, pad, pad), mode=boundary)
    patches = F.unfold(padded, kernel_size=kernel)
    median = patches.median(dim=1).values
    restored = median.view(values.shape[0], 1, values.shape[-2], values.shape[-1]) if values.shape[1] == 1 else None
    if values.shape[1] != 1:
        channels = []
        for channel in range(values.shape[1]):
            channel_patches = F.unfold(padded[:, channel : channel + 1], kernel_size=kernel)
            channels.append(channel_patches.median(dim=1).values)
        restored = torch.stack(channels, dim=1).view(values.shape)
    return restored.reshape(shape)


def bilateral_filter(
    image: torch.Tensor,
    sigma_spatial: float = 1.0,
    sigma_range: float = 0.1,
    radius: int = 2,
    boundary: str = "reflect",
) -> torch.Tensor:
    """Edge-preserving bilateral filter on a grayscale image."""
    if sigma_spatial <= 0 or sigma_range <= 0 or radius < 1:
        raise ValueError("Bilateral sigmas and radius must be positive.")
    values = image.float()
    squeezed = values.ndim == 2
    if squeezed:
        values = values.unsqueeze(0).unsqueeze(0)
    elif values.ndim == 3:
        values = values.unsqueeze(0)
    pad = radius
    padded = F.pad(values, (pad, pad, pad, pad), mode=boundary)
    weighted = torch.zeros_like(values)
    normalizer = torch.zeros_like(values)
    center = padded[:, :, pad:-pad, pad:-pad]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[:, :, pad + dy : pad + dy + values.shape[-2], pad + dx : pad + dx + values.shape[-1]]
            spatial = torch.exp(shifted.new_tensor(-(dx * dx + dy * dy) / (2.0 * sigma_spatial * sigma_spatial)))
            weight = spatial * torch.exp(-((shifted - center) ** 2) / (2.0 * sigma_range * sigma_range))
            weighted = weighted + weight * shifted
            normalizer = normalizer + weight
    filtered = weighted / normalizer.clamp(min=1.0e-8)
    if squeezed:
        return filtered[0, 0]
    if image.ndim == 3:
        return filtered[0]
    return filtered


def temporal_smooth(frames: torch.Tensor, alpha: float = 0.5) -> torch.Tensor:
    """Causal exponential smooth along time. ``frames`` is ``(T, ...)`` and ``alpha`` weights the new frame."""
    if frames.ndim < 1 or frames.shape[0] == 0:
        raise ValueError("Temporal smoothing needs a time axis.")
    if not 0 < alpha <= 1:
        raise ValueError("The temporal weight must lie in (0, 1].")
    output = torch.empty_like(frames, dtype=torch.float32)
    acc = frames[0].float()
    output[0] = acc
    for index in range(1, frames.shape[0]):
        acc = (1.0 - alpha) * acc + alpha * frames[index].float()
        output[index] = acc
    return output
