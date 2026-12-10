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


def register_frame(frame: torch.Tensor, motion: CameraMotion) -> tuple[torch.Tensor | None, bool]:
    """Warp ``frame`` by the inverse affine. Returns ``(None, True)`` when the fit is uncertain."""
    if not motion.accepted or motion.matrix is None or motion.uncertain:
        return None, True
    matrix = motion.matrix.float()
    linear = matrix[:, :2]
    translation = matrix[:, 2]
    try:
        inverse_linear = torch.linalg.inv(linear)
    except RuntimeError:
        return None, True
    inverse_translation = -inverse_linear @ translation
    inverse = torch.cat((inverse_linear, inverse_translation.view(2, 1)), dim=1)
    theta = inverse.view(1, 2, 3)
    values = frame.float()
    if values.ndim == 2:
        values = values.view(1, 1, *values.shape)
    elif values.ndim == 3:
        values = values.unsqueeze(0)
    grid = F.affine_grid(theta.to(device=values.device), values.shape, align_corners=False)
    warped = F.grid_sample(values, grid, align_corners=False, padding_mode="zeros")
    if frame.ndim == 2:
        return warped[0, 0], False
    if frame.ndim == 3:
        return warped[0], False
    return warped, False
