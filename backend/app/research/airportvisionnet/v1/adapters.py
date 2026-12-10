"""Residual injection of classical evidence into fused RGB features.

``F_enhanced = F_rgb + g * Adapter(E)``. ``g`` and the adapter weights start
at zero, so the RGB map is unchanged at initialization. Each evidence channel
can be omitted. This module is not inside the RGB profiles.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

EVIDENCE_CHANNELS: tuple[str, ...] = (
    "gray",
    "edge_magnitude",
    "edge_orientation",
    "local_contrast",
    "texture",
    "motion_mask",
    "flow_direction",
    "flow_magnitude",
    "motion_confidence",
)


def normalize_evidence(field: torch.Tensor) -> torch.Tensor:
    """Per-image centering. Statistics are detached from the RGB gradient."""
    values = field.float()
    mean = values.mean(dim=(-2, -1), keepdim=True).detach()
    std = values.std(dim=(-2, -1), keepdim=True, unbiased=False).detach().clamp(min=1.0e-3)
    return (values - mean) / std


class EvidenceAdapter(nn.Module):
    def __init__(self, channels: int, enabled: tuple[str, ...] = ("gray", "edge_magnitude")) -> None:
        super().__init__()
        unknown = [name for name in enabled if name not in EVIDENCE_CHANNELS]
        if unknown:
            raise ValueError(f"Unknown evidence channels: {unknown}.")
        self.enabled = tuple(enabled)
        self.proj = nn.Conv2d(max(len(self.enabled), 1), channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.gain = nn.Parameter(torch.zeros(1))

    def forward(self, rgb_features: torch.Tensor, evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.enabled:
            return rgb_features
        height, width = rgb_features.shape[-2:]
        planes = []
        for name in self.enabled:
            field = evidence.get(name)
            if field is None:
                planes.append(rgb_features.new_zeros(rgb_features.shape[0], 1, height, width))
                continue
            values = field.float()
            if values.ndim == 2:
                values = values.view(1, 1, *values.shape).expand(rgb_features.shape[0], 1, *values.shape[-2:])
            elif values.ndim == 3:
                values = values.unsqueeze(1)
            if values.shape[-2:] != (height, width):
                values = F.interpolate(values, size=(height, width), mode="bilinear", align_corners=True)
            planes.append(normalize_evidence(values))
        stacked = torch.cat(planes, dim=1)
        return rgb_features + self.gain * self.proj(stacked)
