"""Spatial derivatives.

For an intensity image ``I`` the Sobel responses are ``Gx = I * Sx`` and
``Gy = I * Sy``, with

``Sx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]`` and
``Sy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]``.

Magnitude is ``sqrt(Gx^2 + Gy^2)`` and orientation is ``atan2(Gy, Gx)``.
The Laplacian kernel is ``[[0, 1, 0], [1, -4, 1], [0, 1, 0]]``.
Canny uses a Gaussian, the Sobel pair, quantized non-maximum suppression,
and hysteresis from the high threshold through weak neighbors.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.v1.imaging.color import rgb_to_gray
from app.research.airportvisionnet.v1.imaging.filters import gaussian_filter
from app.research.airportvisionnet.v1.imaging.morphology import dilate


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
_SOBEL_Y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
_LAPLACIAN = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


def _conv3(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    values = image.float()
    squeezed = values.ndim == 2
    if squeezed:
        values = values.view(1, 1, *values.shape)
    elif values.ndim == 3:
        values = values.unsqueeze(0)
    weight = kernel.to(device=values.device, dtype=values.dtype).view(1, 1, 3, 3)
    channels = []
    for channel in range(values.shape[1]):
        padded = F.pad(values[:, channel : channel + 1], (1, 1, 1, 1), mode="reflect")
        channels.append(F.conv2d(padded, weight))
    response = torch.cat(channels, dim=1)
    if squeezed:
        return response[0, 0]
    if image.ndim == 3:
        return response[0]
    return response


def sobel(image: torch.Tensor) -> dict[str, torch.Tensor]:
    """Horizontal derivative, vertical derivative, magnitude, and orientation."""
    gray = rgb_to_gray(image)
    gx = _conv3(gray, _SOBEL_X)
    gy = _conv3(gray, _SOBEL_Y)
    magnitude = torch.sqrt(gx * gx + gy * gy)
    orientation = torch.atan2(gy, gx)
    return {"gx": gx, "gy": gy, "magnitude": magnitude, "orientation": orientation}


def laplacian(image: torch.Tensor) -> torch.Tensor:
    return _conv3(rgb_to_gray(image), _LAPLACIAN)


def _shift(image: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    shifted = torch.zeros_like(image)
    src_y0, src_y1 = max(0, -dy), image.shape[-2] - max(0, dy)
    src_x0, src_x1 = max(0, -dx), image.shape[-1] - max(0, dx)
    dst_y0, dst_x0 = max(0, dy), max(0, dx)
    shifted[..., dst_y0 : dst_y0 + (src_y1 - src_y0), dst_x0 : dst_x0 + (src_x1 - src_x0)] = image[..., src_y0:src_y1, src_x0:src_x1]
    return shifted


def non_maximum_suppression(magnitude: torch.Tensor, orientation: torch.Tensor) -> torch.Tensor:
    """Keep ridge pixels that are maximal along the quantized gradient."""
    angle = orientation * (180.0 / math.pi)
    angle = torch.remainder(angle, 180.0)
    neighbors = {
        "horizontal": (0, 1),
        "diagonal": (1, 1),
        "vertical": (1, 0),
        "antidiagonal": (1, -1),
    }
    masks = {
        "horizontal": (angle < 22.5) | (angle >= 157.5),
        "diagonal": (angle >= 22.5) & (angle < 67.5),
        "vertical": (angle >= 67.5) & (angle < 112.5),
        "antidiagonal": (angle >= 112.5) & (angle < 157.5),
    }
    kept = torch.zeros_like(magnitude)
    for name, (dy, dx) in neighbors.items():
        forward = _shift(magnitude, dy, dx)
        backward = _shift(magnitude, -dy, -dx)
        ridge = (magnitude >= forward) & (magnitude >= backward) & masks[name]
        kept = torch.where(ridge, magnitude, kept)
    return kept


def canny(image: torch.Tensor, low: float, high: float, sigma: float = 1.0) -> torch.Tensor:
    """Binary edges after hysteresis. ``low`` and ``high`` are magnitude thresholds."""
    if low < 0 or high < low:
        raise ValueError("Canny thresholds must satisfy 0 <= low <= high.")
    smooth = gaussian_filter(rgb_to_gray(image), sigma=sigma)
    edges = sobel(smooth)
    thin = non_maximum_suppression(edges["magnitude"], edges["orientation"])
    strong = thin >= high
    weak = (thin >= low) & ~strong
    result = strong.clone()
    limit = int(thin.shape[-2] + thin.shape[-1])
    allowed = strong | weak
    for _ in range(limit):
        grown = dilate(result.float(), kernel=3) > 0
        updated = grown & allowed
        if torch.equal(updated, result):
            break
        result = updated
    return result
