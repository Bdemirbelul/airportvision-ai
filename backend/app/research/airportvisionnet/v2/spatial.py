"""AirportVisionNet v0.4.0 spatial decoder.

Three changes can be switched independently. The Nano and Medium decoders are
not modified.

A. Stride-4 access is a 7 by 7 bilinear window, spaced 16 px apart, around one
   anchor per query. That is 49 samples, not attention over the 160 by 160 map.
   The local center is the attention expectation of those sample coordinates.

B. Image-conditioned queries add a learned objectness logit to a query-key
   score on the stride-8 map. The reference point is that softmax expectation.
   Query content is the learned embedding plus the feature bilinearly sampled
   at the reference. Both the objectness and the reference receive gradients
   through the sampler.

C. The box center is ``sigmoid(inverse_sigmoid(base) + residual)``. The base
   is a learned grid when the query init is image-independent, and the local
   stride-4 expectation when that path is on. Width and height stay sigmoid
   outputs. The global attention expectation is no longer the only center.

The combined spatial model uses all three. Large keeps the same decoder width
and makes the convolutional backbone deeper and wider.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.v2.decoder import Attention, DecoderLayer, sine_position, spatial_centers, token_coordinates
from app.research.airportvisionnet.v2.encoder import VisualEncoder
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

LOCAL_RADIUS = 3
LOCAL_SPACING_PX = 16.0
_EPS = 1.0e-4


def inverse_sigmoid(value: torch.Tensor, eps: float = _EPS) -> torch.Tensor:
    value = value.clamp(eps, 1.0 - eps)
    return (value / (1.0 - value)).log()


def reference_residual_center(base: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """Normalized center. A zero residual leaves the base point unchanged."""
    if base.shape != residual.shape or base.shape[-1] != 2:
        raise ValueError("The reference residual expects matching (..., 2) tensors.")
    return torch.sigmoid(inverse_sigmoid(base) + residual)


def reference_grid(queries: int) -> torch.Tensor:
    side = int(math.sqrt(queries))
    if side * side != queries:
        raise ValueError("Reference grids are defined for a square query count.")
    axis = (torch.arange(side, dtype=torch.float32) + 0.5) / side
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(queries, 2)


def local_offsets(dtype: torch.dtype, device: torch.device, *, image_size: float) -> torch.Tensor:
    """Return ``(1, 1, 49, 2)`` normalized offsets. The window is not the full map."""
    spacing = LOCAL_SPACING_PX / image_size
    axis = torch.arange(-LOCAL_RADIUS, LOCAL_RADIUS + 1, device=device, dtype=dtype) * spacing
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(1, 1, -1, 2)


def sample_features(features: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinear sample. ``points`` is ``(batch, queries, samples, 2)`` in ``[0, 1]``."""
    grid = points * 2.0 - 1.0
    sampled = F.grid_sample(features, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.permute(0, 2, 3, 1)


@dataclass(frozen=True)
class SpatialSpec:
    name: str
    stride4: bool
    conditioned: bool
    residual: bool
    stem_channels: int = 48
    stage_channels: tuple[int, int, int] = (96, 160, 256)
    residual_depth: int = 1
    fused_channels: int = 96
    decoder_dim: int = 256
    decoder_heads: int = 8
    decoder_layers: int = 3
    decoder_ffn: int = 512
    queries: int = 64

    @property
    def classes(self) -> int:
        return len(DETECTION_CLASSES)


def medium_spatial_spec(name: str, *, stride4: bool, conditioned: bool, residual: bool) -> SpatialSpec:
    return SpatialSpec(name=name, stride4=stride4, conditioned=conditioned, residual=residual)


def large_spec() -> SpatialSpec:
    """Wider residual backbone. The decoder width stays at the Medium setting."""
    return SpatialSpec(
        name="large",
        stride4=True,
        conditioned=True,
        residual=True,
        stem_channels=64,
        stage_channels=(128, 192, 320),
        residual_depth=2,
        fused_channels=128,
    )


SPECS = {
    "stride4": medium_spatial_spec("stride4", stride4=True, conditioned=False, residual=False),
    "queries": medium_spatial_spec("queries", stride4=False, conditioned=True, residual=False),
    "reference": medium_spatial_spec("reference", stride4=False, conditioned=False, residual=True),
    "spatial": medium_spatial_spec("spatial", stride4=True, conditioned=True, residual=True),
    "large": large_spec(),
}


class SpatialDecoder(nn.Module):
    def __init__(self, spec: SpatialSpec) -> None:
        super().__init__()
        if spec.decoder_dim % spec.decoder_heads or spec.decoder_dim % 4:
            raise ValueError("The decoder dimension must be divisible by the head count and by 4.")
        self.spec = spec
        self.dim = spec.decoder_dim
        self.queries = spec.queries
        self.project = nn.ModuleList(nn.Conv2d(spec.fused_channels, spec.decoder_dim, 1) for _ in range(3))
        self.scale_embed = nn.Embedding(3, spec.decoder_dim)
        self.query_embed = nn.Embedding(spec.queries, spec.decoder_dim)
        self.layers = nn.ModuleList(
            DecoderLayer(spec.decoder_dim, spec.decoder_heads, spec.decoder_ffn) for _ in range(spec.decoder_layers)
        )
        self.final_norm = nn.LayerNorm(spec.decoder_dim)
        self.class_head = nn.Linear(spec.decoder_dim, spec.classes + 1)
        self.box_head = nn.Sequential(
            nn.Linear(spec.decoder_dim, spec.decoder_dim),
            nn.GELU(),
            nn.Linear(spec.decoder_dim, 4),
        )
        nn.init.normal_(self.query_embed.weight, std=0.02)
        nn.init.zeros_(self.box_head[-1].bias)
        nn.init.constant_(self.class_head.bias, 0.0)
        self.class_head.bias.data[: spec.classes] = -2.0
        if spec.conditioned:
            self.objectness = nn.Conv2d(spec.fused_channels, 1, 1)
            self.query_in = nn.Linear(spec.fused_channels, spec.decoder_dim)
            nn.init.zeros_(self.objectness.weight)
            nn.init.zeros_(self.objectness.bias)
        if spec.residual and not spec.conditioned:
            grid = reference_grid(spec.queries)
            self.reference = nn.Parameter(inverse_sigmoid(grid))
        if spec.stride4:
            self.local_in = nn.Linear(spec.fused_channels, spec.decoder_dim)
            self.local_attn = Attention(spec.decoder_dim, spec.decoder_heads)

    def _banks(self, features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        keys = []
        values = []
        coordinates = []
        for index, name in enumerate(("stride8", "stride16", "stride32")):
            level = features[name]
            projected = self.project[index](level)
            content = F.layer_norm(projected.flatten(2).transpose(1, 2), (self.dim,))
            position = sine_position(level.shape[-2], level.shape[-1], self.dim, content.device, content.dtype)
            scale = self.scale_embed.weight[index].view(1, 1, -1)
            values.append(content)
            keys.append(content + position.flatten(2).transpose(1, 2) + scale)
            coordinates.append(token_coordinates(level.shape[-2], level.shape[-1], content.device, content.dtype))
        return torch.cat(keys, dim=1), torch.cat(values, dim=1), torch.cat(coordinates, dim=0)

    def _conditioned(self, features: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        level = features["stride8"]
        batch = level.shape[0]
        with torch.autocast(device_type=level.device.type, enabled=False):
            # The encoder activations may be fp16. These convolutions keep fp32 parameters.
            level_f = level.float()
            coordinates = token_coordinates(level_f.shape[-2], level_f.shape[-1], level_f.device, torch.float32)
            content = F.layer_norm(self.project[0](level_f).flatten(2).transpose(1, 2), (self.dim,))
            objectness = self.objectness(level_f).flatten(2).transpose(1, 2)
            scores = torch.matmul(content, self.query_embed.weight.float().transpose(0, 1)) + objectness
            weights = torch.softmax(scores, dim=1)
            references = torch.matmul(weights.transpose(1, 2), coordinates)
            sampled = sample_features(level_f, references.unsqueeze(2)).squeeze(2)
            added = F.linear(sampled, self.query_in.weight.float(), self.query_in.bias.float())
        initial = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1) + added.to(dtype=self.query_embed.weight.dtype)
        return initial, references, weights

    def _local(
        self,
        features: torch.Tensor,
        hidden: torch.Tensor,
        anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, queries, _dim = hidden.shape
        with torch.autocast(device_type=features.device.type, enabled=False):
            # The stride-4 map is one quarter of the image on each side.
            offsets = local_offsets(torch.float32, hidden.device, image_size=float(features.shape[-1] * 4))
            points = (anchor.float().unsqueeze(2) + offsets).clamp(0.0, 1.0)
            sampled = sample_features(features.float(), points)
        tokens = self.local_in(sampled.to(dtype=hidden.dtype)).reshape(batch * queries, points.shape[2], self.dim)
        query = hidden.reshape(batch * queries, 1, self.dim)
        mixed, weights = self.local_attn(query, tokens, tokens)
        mixed = mixed.reshape(batch, queries, self.dim)
        heads = weights.shape[1]
        samples = points.shape[2]
        weights = weights.reshape(batch, queries, heads, samples).permute(0, 2, 1, 3)
        distribution = weights.float().mean(dim=1)
        center = torch.einsum("bqk,bqkc->bqc", distribution, points)
        return hidden + mixed, weights, points, center

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        keys, values, coordinates = self._banks(features)
        batch = keys.shape[0]
        image_references = None
        if self.spec.conditioned:
            initial, image_references, _init_weights = self._conditioned(features)
            identity = F.layer_norm(initial, (self.dim,))
            queries = initial
        else:
            queries = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1).contiguous()
            identity = F.layer_norm(self.query_embed.weight, (self.dim,)).unsqueeze(0)
        weights = None
        for layer in self.layers:
            queries, weights = layer(queries, keys, values, identity)
        if weights is None:
            raise RuntimeError("The spatial decoder has no cross-attention layer.")
        hidden = self.final_norm(queries)
        coarse = spatial_centers(weights, coordinates)
        local_weights = None
        local_points = None
        local_center = None
        if self.spec.stride4:
            anchor = image_references if image_references is not None else coarse
            hidden, local_weights, local_points, local_center = self._local(features["stride4"], hidden, anchor)
        raw = self.box_head(hidden)
        if self.spec.residual:
            if local_center is not None:
                base = local_center
            elif image_references is not None:
                base = image_references
            else:
                base = torch.sigmoid(self.reference).unsqueeze(0).expand(batch, -1, -1)
            center = reference_residual_center(base, raw[..., :2].float())
        elif local_center is not None:
            center = local_center
        else:
            center = coarse
        size = raw[..., 2:].sigmoid()
        boxes = torch.cat((center.to(dtype=size.dtype), size), dim=-1)
        reported_weights = local_weights if local_weights is not None else weights
        reported_coordinates = local_points if local_points is not None else coordinates
        references = image_references
        if references is None and self.spec.residual and not self.spec.conditioned:
            references = torch.sigmoid(self.reference).unsqueeze(0).expand(batch, -1, -1)
        return {
            "logits": self.class_head(hidden),
            "boxes": boxes,
            "weights": reported_weights,
            "coordinates": reported_coordinates,
            "coarseCenter": coarse,
            "references": references if references is not None else coarse,
            "localCenter": local_center if local_center is not None else coarse,
        }


class SpatialAirportVision(nn.Module):
    def __init__(self, spec: SpatialSpec) -> None:
        super().__init__()
        self.spec = spec
        self.encoder = VisualEncoder(
            spec.stem_channels,
            spec.stage_channels,
            spec.residual_depth,
            spec.fused_channels,
        )
        self.decoder = SpatialDecoder(spec)

    def forward(self, images: torch.Tensor) -> dict[str, object]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("Spatial AirportVisionNet expects NCHW images with 3 channels.")
        if images.shape[-1] % 32 or images.shape[-2] % 32:
            raise ValueError("The input height and width must be multiples of 32.")
        features = self.encoder(images)
        detected = self.decoder(features)
        return {
            "version": "0.4.0",
            "variant": self.spec.name,
            "logits": detected["logits"],
            "boxes": detected["boxes"],
            "features": features,
            "weights": detected["weights"],
            "coordinates": detected["coordinates"],
            "coarseCenter": detected["coarseCenter"],
            "references": detected["references"],
            "localCenter": detected["localCenter"],
            "queries": self.spec.queries,
            "classes": self.spec.classes,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_spatial(name: str) -> SpatialAirportVision:
    if name not in SPECS:
        raise KeyError(f"Unknown spatial variant {name}.")
    return SpatialAirportVision(SPECS[name])


def local_sample_count() -> int:
    return (LOCAL_RADIUS * 2 + 1) ** 2
