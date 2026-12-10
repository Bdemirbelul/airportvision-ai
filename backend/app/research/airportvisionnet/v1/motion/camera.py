"""Camera-motion estimation.

Correspondences are image points ``(N, 2)`` in x, y order. The model is an
affine map ``dst = src @ A^T + t``. RANSAC rejects unstable fits. A rejected
fit is uncertain: the caller must not treat the residual as aircraft motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class CameraMotion:
    matrix: torch.Tensor | None
    confidence: float
    accepted: bool
    inliers: int
    correspondences: int
    reason: str
    uncertain: bool


def estimate_affine(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor | None:
    """Least-squares affine matrix with shape ``(2, 3)``. ``None`` when the fit is singular."""
    if src.ndim != 2 or src.shape[1] != 2 or src.shape != dst.shape or src.shape[0] < 3:
        return None
    ones = torch.ones(src.shape[0], 1, dtype=torch.float32, device=src.device)
    design = torch.cat((src.float(), ones), dim=1)
    try:
        solution = torch.linalg.lstsq(design, dst.float()).solution
    except RuntimeError:
        return None
    if not torch.isfinite(solution).all():
        return None
    return solution.transpose(0, 1).contiguous()


def apply_affine(matrix: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    ones = torch.ones(points.shape[0], 1, dtype=torch.float32, device=points.device)
    return torch.cat((points.float(), ones), dim=1) @ matrix.float().transpose(0, 1)


def estimate_camera_motion(
    src: torch.Tensor,
    dst: torch.Tensor,
    *,
    iterations: int = 64,
    threshold: float = 2.0,
    min_inlier_ratio: float = 0.6,
    seed: int = 0,
) -> CameraMotion:
    """Robust affine fit. Failure sets ``accepted`` false and ``uncertain`` true."""
    count = int(src.shape[0]) if src.ndim == 2 else 0
    if count < 3:
        return CameraMotion(None, 0.0, False, 0, count, "fewer than 3 correspondences", True)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    best_inliers: torch.Tensor | None = None
    best_count = 0
    src_f = src.detach().float().cpu()
    dst_f = dst.detach().float().cpu()
    for _ in range(iterations):
        choice = torch.randint(0, count, (3,), generator=generator)
        model = estimate_affine(src_f[choice], dst_f[choice])
        if model is None:
            continue
        error = (apply_affine(model, src_f) - dst_f).norm(dim=-1)
        inliers = error <= threshold
        inlier_count = int(inliers.sum())
        if inlier_count > best_count:
            best_count = inlier_count
            best_inliers = inliers
    if best_inliers is None or best_count < 3:
        return CameraMotion(None, 0.0, False, best_count, count, "no stable affine consensus", True)
    confidence = best_count / count
    matrix = estimate_affine(src_f[best_inliers], dst_f[best_inliers])
    if matrix is None or confidence < min_inlier_ratio:
        return CameraMotion(matrix, confidence, False, best_count, count, "inlier ratio below the acceptance threshold", True)
    return CameraMotion(matrix, confidence, True, best_count, count, "affine consensus", False)


def invert_affine(matrix: torch.Tensor) -> torch.Tensor | None:
    """Inverse of a ``(2, 3)`` map. ``None`` when the linear part is singular."""
    linear = matrix.float()[:, :2]
    translation = matrix.float()[:, 2]
    try:
        inverse_linear = torch.linalg.inv(linear)
    except RuntimeError:
        return None
    if not torch.isfinite(inverse_linear).all():
        return None
    inverse_translation = -(inverse_linear @ translation)
    return torch.cat((inverse_linear, inverse_translation.view(2, 1)), dim=1)


def warp_pixels(frame: torch.Tensor, matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample ``frame`` onto the destination grid.

    ``matrix`` maps source pixel ``(x, y)`` to destination pixel ``(x, y)``.
    The sample location is the inverse, so this is a backward lookup. The
    boolean mask is true where that source location lies inside the frame.
    """
    inverse = invert_affine(matrix)
    values = frame.float()
    squeezed = values.ndim == 2
    if squeezed:
        values = values.view(1, 1, *values.shape)
    elif values.ndim == 3:
        values = values.unsqueeze(0)
    if inverse is None:
        return torch.zeros_like(values if not squeezed else frame), torch.zeros(frame.shape[-2:], dtype=torch.bool)
    height, width = values.shape[-2:]
    ys = torch.arange(height, device=values.device, dtype=torch.float32)
    xs = torch.arange(width, device=values.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    source_x = inverse[0, 0] * grid_x + inverse[0, 1] * grid_y + inverse[0, 2]
    source_y = inverse[1, 0] * grid_x + inverse[1, 1] * grid_y + inverse[1, 2]
    valid = (source_x >= 0) & (source_x <= width - 1) & (source_y >= 0) & (source_y <= height - 1)
    gx = 2.0 * source_x / max(width - 1, 1) - 1.0
    gy = 2.0 * source_y / max(height - 1, 1) - 1.0
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(values.shape[0], height, width, 2)
    warped = F.grid_sample(values, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    if squeezed:
        return warped[0, 0], valid
    if frame.ndim == 3:
        return warped[0], valid
    return warped, valid


def register_frame(frame: torch.Tensor, motion: CameraMotion) -> tuple[torch.Tensor | None, bool]:
    """Warp a source frame onto the destination. ``(None, True)`` when the fit is uncertain."""
    if not motion.accepted or motion.matrix is None or motion.uncertain:
        return None, True
    warped, valid = warp_pixels(frame, motion.matrix)
    if int(valid.sum()) == 0:
        return None, True
    return warped, False
