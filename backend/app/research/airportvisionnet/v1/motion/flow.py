"""Classical optical flow.

Sparse flow solves the Lucas-Kanade normal equations inside a window:

``[[sum Ix^2, sum Ix Iy], [sum Ix Iy, sum Iy^2]] [u, v]^T = -[sum Ix It, sum Iy It]^T``.

Pyramidal flow estimates the residual on a Gaussian pyramid and upsamples the
displacement by two at each finer level. Dense flow samples that solver on a
grid. Forward-backward consistency rejects vectors whose reverse estimate does
not return to the start. No pretrained neural flow weights are used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.imaging.color import rgb_to_gray
from app.research.airportvisionnet.v1.imaging.edges import sobel
from app.research.airportvisionnet.v1.imaging.filters import gaussian_filter


@dataclass
class FlowField:
    vectors: torch.Tensor
    confidence: torch.Tensor
    consistent: torch.Tensor
    method: str


def _structure(window_x: torch.Tensor, window_y: torch.Tensor, window_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    ix2 = float((window_x * window_x).sum())
    iy2 = float((window_y * window_y).sum())
    ixy = float((window_x * window_y).sum())
    ixt = float((window_x * window_t).sum())
    iyt = float((window_y * window_t).sum())
    matrix = torch.tensor([[ix2, ixy], [ixy, iy2]], dtype=torch.float32)
    rhs = torch.tensor([-ixt, -iyt], dtype=torch.float32)
    trace = ix2 + iy2
    det = ix2 * iy2 - ixy * ixy
    smaller = 0.5 * trace - (max((0.5 * trace) ** 2 - det, 0.0) ** 0.5)
    return matrix, rhs, smaller


def lucas_kanade(previous: torch.Tensor, current: torch.Tensor, points: torch.Tensor, window: int = 7) -> FlowField:
    """Sparse flow at ``points`` of shape ``(N, 2)`` in x, y order."""
    if window < 3 or window % 2 == 0:
        raise ValueError("The Lucas-Kanade window must be an odd integer of at least 3.")
    prev = rgb_to_gray(previous)
    curr = rgb_to_gray(current)
    gradients = sobel(prev)
    temporal = curr - prev
    radius = window // 2
    height, width = prev.shape[-2], prev.shape[-1]
    vectors = []
    confidence = []
    for point in points.detach().float().cpu():
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if x - radius < 0 or y - radius < 0 or x + radius >= width or y + radius >= height:
            vectors.append(torch.zeros(2))
            confidence.append(0.0)
            continue
        patch_x = gradients["gx"][y - radius : y + radius + 1, x - radius : x + radius + 1]
        patch_y = gradients["gy"][y - radius : y + radius + 1, x - radius : x + radius + 1]
        patch_t = temporal[y - radius : y + radius + 1, x - radius : x + radius + 1]
        matrix, rhs, smaller = _structure(patch_x, patch_y, patch_t)
        try:
            solved = torch.linalg.solve(matrix, rhs)
        except RuntimeError:
            solved = torch.zeros(2)
            smaller = 0.0
        if not torch.isfinite(solved).all():
            solved = torch.zeros(2)
            smaller = 0.0
        vectors.append(solved)
        confidence.append(max(smaller, 0.0))
    vector_tensor = torch.stack(vectors) if vectors else torch.zeros((0, 2))
    confidence_tensor = torch.tensor(confidence, dtype=torch.float32)
    return FlowField(vector_tensor, confidence_tensor, torch.ones(vector_tensor.shape[0], dtype=torch.bool), "lucas-kanade")


def _pyramid(image: torch.Tensor, levels: int) -> list[torch.Tensor]:
    layers = [image.float()]
    current = image.float()
    for _ in range(levels - 1):
        current = gaussian_filter(current, sigma=1.0)
        current = current[..., ::2, ::2]
        layers.append(current)
    return layers


def pyramidal_lucas_kanade(
    previous: torch.Tensor,
    current: torch.Tensor,
    points: torch.Tensor,
    *,
    levels: int = 3,
    window: int = 7,
) -> FlowField:
    """Coarse-to-fine Lucas-Kanade. The returned vectors are in the fine image."""
    prev = _pyramid(rgb_to_gray(previous), levels)
    curr = _pyramid(rgb_to_gray(current), levels)
    guess = torch.zeros(points.shape[0], 2)
    confidence = torch.zeros(points.shape[0])
    for level in reversed(range(levels)):
        scale = 2**level
        located = points.float() / scale + guess
        residual = lucas_kanade(prev[level], curr[level], located, window)
        guess = guess + residual.vectors
        confidence = residual.confidence
        if level > 0:
            guess = guess * 2
    reverse_points = points.float() + guess
    backward = lucas_kanade(current, previous, reverse_points, window)
    gap = (guess + backward.vectors).norm(dim=-1)
    consistent = gap <= 1.5
    confidence = torch.where(consistent, confidence, torch.zeros_like(confidence))
    return FlowField(guess, confidence, consistent, "pyramidal-lucas-kanade")


def dense_flow(previous: torch.Tensor, current: torch.Tensor, stride: int = 8, window: int = 7) -> FlowField:
    """Pyramidal Lucas-Kanade on a grid, scattered into a full-resolution field."""
    gray = rgb_to_gray(previous)
    height, width = gray.shape[-2], gray.shape[-1]
    ys = torch.arange(stride // 2, height, stride, dtype=torch.float32)
    xs = torch.arange(stride // 2, width, stride, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    points = torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=1)
    sparse = pyramidal_lucas_kanade(previous, current, points, levels=2, window=window)
    vectors = torch.zeros(2, height, width)
    confidence = torch.zeros(height, width)
    consistent = torch.zeros(height, width, dtype=torch.bool)
    rows = grid_y.reshape(-1).long()
    cols = grid_x.reshape(-1).long()
    vectors[0, rows, cols] = sparse.vectors[:, 0]
    vectors[1, rows, cols] = sparse.vectors[:, 1]
    confidence[rows, cols] = sparse.confidence
    consistent[rows, cols] = sparse.consistent
    return FlowField(vectors, confidence, consistent, "dense-pyramidal-lucas-kanade")
