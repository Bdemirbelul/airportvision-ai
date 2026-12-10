"""Optional temporal feature fusion.

The RGB detector does not call this module. A missing previous frame, an
invalid motion estimate, or an explicit reset returns the current features
unchanged. The fusion is causal: it has no argument for a future frame.

``F_fused = F_current + gate * TemporalResidual(warp(F_previous, flow))``.

The gate bias is initialized at -4 so the gate starts near 0.02, and the
residual convolution is initialized at 0. At initialization the fused map
equals the current map, including for a stationary aircraft.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class TemporalState:
    features: torch.Tensor | None
    timestamp: float | None
    valid: bool


def warp_features(features: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Sample ``features`` at ``current - flow``. ``flow`` is ``(B, 2, H, W)`` in x, y pixels."""
    flow = flow.float()
    if flow.shape[-2:] != features.shape[-2:]:
        flow = F.interpolate(flow, size=features.shape[-2:], mode="bilinear", align_corners=True)
    batch, _channels, height, width = features.shape
    ys = torch.arange(height, device=features.device, dtype=torch.float32)
    xs = torch.arange(width, device=features.device, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    sample_x = grid_x.view(1, height, width) - flow[:, 0]
    sample_y = grid_y.view(1, height, width) - flow[:, 1]
    gx = 2.0 * sample_x / max(width - 1, 1) - 1.0
    gy = 2.0 * sample_y / max(height - 1, 1) - 1.0
    grid = torch.stack((gx, gy), dim=-1).expand(batch, height, width, 2)
    return F.grid_sample(features.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True)


class TemporalFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("Temporal fusion needs a positive channel count.")
        self.residual = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.gate = nn.Conv2d(channels, channels, kernel_size=1)
        self.motion = nn.Conv2d(3, channels, kernel_size=1)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -4.0)
        nn.init.zeros_(self.motion.weight)
        nn.init.zeros_(self.motion.bias)

    def forward(
        self,
        current: torch.Tensor,
        previous: torch.Tensor | None = None,
        flow: torch.Tensor | None = None,
        motion: torch.Tensor | None = None,
        valid: bool = True,
    ) -> torch.Tensor:
        if previous is None or flow is None or not valid:
            return current
        if previous.shape != current.shape:
            raise ValueError("Temporal fusion requires the previous map to match the current map.")
        warped = warp_features(previous, flow)
        extra = warped
        if motion is not None:
            motion_map = motion.float()
            if motion_map.shape[-2:] != current.shape[-2:]:
                motion_map = F.interpolate(motion_map, size=current.shape[-2:], mode="bilinear", align_corners=True)
            extra = extra + self.motion(motion_map)
        residual = self.residual(extra)
        gate = torch.sigmoid(self.gate(current.float()))
        return current + gate * residual.to(dtype=current.dtype)


class CausalTemporal(nn.Module):
    """Holds the previous RGB feature map. ``reset`` marks the stream invalid."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.fusion = TemporalFusion(channels)

    def reset(self) -> TemporalState:
        return TemporalState(None, None, False)

    def forward(
        self,
        current: torch.Tensor,
        state: TemporalState | None,
        flow: torch.Tensor | None = None,
        motion: torch.Tensor | None = None,
        timestamp: float | None = None,
    ) -> tuple[torch.Tensor, TemporalState]:
        if state is None or not state.valid or state.features is None:
            return current, TemporalState(current.detach(), timestamp, True)
        fused = self.fusion(current, state.features, flow, motion, valid=True)
        return fused, TemporalState(current.detach(), timestamp, True)


def temporal_parameter_count(channels: int) -> int:
    return sum(parameter.numel() for parameter in TemporalFusion(channels).parameters())
