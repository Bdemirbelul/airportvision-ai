"""Residual injection of classical evidence into fused RGB features.

``F_enhanced = F_rgb + g × (W E + b)``.

``W`` and ``b`` start at zero and ``g`` starts at one. The product is zero, so
the RGB map is unchanged at initialization. ``W`` and ``b`` still receive a
gradient from a non-degenerate ``E`` because ``g`` is not zero. The gradient
of ``g`` itself is zero until ``W`` or ``b`` moves; that delay is not a dead
parameter.

Channels are not normalized the same way. Intensity maps are standardized.
Angles become sine and cosine. Masks and confidences stay in ``[0, 1]`` and
use nearest-neighbor resizing. Flow channels are multiplied by motion
confidence when that map is present, so an invalid measurement contributes
zeros instead of a standardized direction.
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
INTENSITY_CHANNELS = frozenset({"gray", "edge_magnitude", "local_contrast", "texture", "flow_magnitude"})
ANGULAR_CHANNELS = frozenset({"edge_orientation", "flow_direction"})
BINARY_CHANNELS = frozenset({"motion_mask"})
CONFIDENCE_CHANNELS = frozenset({"motion_confidence"})
FLOW_CHANNELS = frozenset({"flow_direction", "flow_magnitude"})


def channel_width(name: str) -> int:
    if name not in EVIDENCE_CHANNELS:
        raise ValueError(f"Unknown evidence channel {name!r}.")
    return 2 if name in ANGULAR_CHANNELS else 1


def enabled_width(enabled: tuple[str, ...]) -> int:
    return max(sum(channel_width(name) for name in enabled), 1)


def normalize_evidence(field: torch.Tensor) -> torch.Tensor:
    """Per-image centering for intensity. Statistics are detached."""
    values = field.float()
    mean = values.mean(dim=(-2, -1), keepdim=True).detach()
    std = values.std(dim=(-2, -1), keepdim=True, unbiased=False).detach().clamp(min=1.0e-3)
    return (values - mean) / std


def _as_nchw(field: torch.Tensor, batch: int) -> torch.Tensor:
    values = field.float()
    if values.ndim == 2:
        return values.view(1, 1, *values.shape).expand(batch, 1, *values.shape)
    if values.ndim == 3:
        return values.unsqueeze(1)
    if values.ndim == 4:
        return values
    raise ValueError("Evidence maps are HW, CHW, or NCHW.")


def _resize(values: torch.Tensor, size: tuple[int, int], mode: str) -> torch.Tensor:
    if values.shape[-2:] == size:
        return values
    if mode == "nearest":
        return F.interpolate(values, size=size, mode="nearest")
    return F.interpolate(values, size=size, mode="bilinear", align_corners=True)


class EvidenceAdapter(nn.Module):
    def __init__(self, channels: int, enabled: tuple[str, ...] = ("gray", "edge_magnitude")) -> None:
        super().__init__()
        unknown = [name for name in enabled if name not in EVIDENCE_CHANNELS]
        if unknown:
            raise ValueError(f"Unknown evidence channels: {unknown}.")
        self.enabled = tuple(enabled)
        self.proj = nn.Conv2d(enabled_width(self.enabled), channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.gain = nn.Parameter(torch.ones(1))

    def forward(self, rgb_features: torch.Tensor, evidence: dict[str, torch.Tensor]) -> torch.Tensor:
        if not self.enabled:
            return rgb_features
        stacked = encode_evidence(self.enabled, evidence, rgb_features)
        return rgb_features + self.gain * self.proj(stacked)


def encode_evidence(enabled: tuple[str, ...], evidence: dict[str, torch.Tensor], like: torch.Tensor) -> torch.Tensor:
    """Stack enabled channels in feature resolution. Missing channels are zeros."""
    batch, _channels, height, width = like.shape
    size = (height, width)
    confidence = evidence.get("motion_confidence")
    confidence_map = None if confidence is None else _resize(_as_nchw(confidence, batch).clamp(0.0, 1.0), size, "nearest")
    planes: list[torch.Tensor] = []
    for name in enabled:
        field = evidence.get(name)
        width_out = channel_width(name)
        if field is None:
            planes.append(like.new_zeros(batch, width_out, height, width))
            continue
        values = _as_nchw(field, batch)
        if name in BINARY_CHANNELS or name in CONFIDENCE_CHANNELS:
            values = _resize(values.clamp(0.0, 1.0), size, "nearest")
        elif name in ANGULAR_CHANNELS:
            angle = _resize(values, size, "bilinear")
            encoded = torch.cat((torch.sin(angle), torch.cos(angle)), dim=1)
            if name in FLOW_CHANNELS and confidence_map is not None:
                encoded = encoded * confidence_map
            planes.append(encoded)
            continue
        else:
            values = normalize_evidence(_resize(values, size, "bilinear"))
        if name in FLOW_CHANNELS and confidence_map is not None:
            values = values * confidence_map
        planes.append(values)
    return torch.cat(planes, dim=1)
