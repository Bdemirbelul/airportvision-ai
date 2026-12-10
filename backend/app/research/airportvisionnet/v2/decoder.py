"""Compact query decoder.

Each layer is self-attention among the object queries, cross-attention onto
multi-scale visual tokens, and a position-wise feed-forward. Residual
connections sit around layer norm. The query embedding is added again, after
layer norm, at every cross-attention, so a shared visual residual cannot erase
query identity.

Visual values are the layer-normalized projected features. Sine position and
the scale embedding are added to the keys only. The box center is the
attention-weighted token coordinate, so a uniform pool cannot store a location
in the query table. Width and height still come from the sigmoid box head.
Stride-4 is computed by the encoder and is not tokenized: adding those tokens
regressed the one-image gate.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def sine_position(height: int, width: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a ``(1, dim, height, width)`` sine-cosine table."""
    if dim % 4:
        raise ValueError("The decoder dimension must be divisible by 4.")
    quarter = dim // 4
    frequencies = torch.arange(quarter, device=device, dtype=dtype)
    scale = -math.log(10000.0) / max(quarter - 1, 1)
    divider = torch.exp(frequencies * scale)
    vertical = torch.arange(height, device=device, dtype=dtype).unsqueeze(1) * divider
    horizontal = torch.arange(width, device=device, dtype=dtype).unsqueeze(1) * divider
    y_terms = torch.cat((vertical.sin(), vertical.cos()), dim=1)
    x_terms = torch.cat((horizontal.sin(), horizontal.cos()), dim=1)
    grid = torch.cat(
        (
            y_terms[:, None, :].expand(height, width, dim // 2),
            x_terms[None, :, :].expand(height, width, dim // 2),
        ),
        dim=-1,
    )
    return grid.permute(2, 0, 1).unsqueeze(0)


def token_coordinates(height: int, width: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized ``(x, y)`` center of every cell, row-major, matching ``flatten(2)``."""
    y = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((gx, gy), dim=-1).reshape(-1, 2)


def spatial_centers(weights: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Expected coordinate under the cross-attention distribution.

    ``weights`` has shape ``(batch, heads, queries, tokens)`` and already sums
    to one over tokens. Heads are averaged. The result is ``(batch, queries, 2)``
    in normalized ``(x, y)``.
    """
    if weights.ndim != 4 or coordinates.ndim != 2 or coordinates.shape[-1] != 2:
        raise ValueError("Spatial centers expect attention weights and (token, 2) coordinates.")
    if weights.shape[-1] != coordinates.shape[0]:
        raise ValueError("Attention weights and coordinates describe different tokens.")
    return torch.matmul(weights.mean(dim=1), coordinates.to(dtype=weights.dtype))


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError(f"Dimension {dim} is not divisible by {heads} heads.")
        self.heads = heads
        self.head_dim = dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor | None,
        value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the mixed tokens and the weights ``(batch, heads, queries, keys)``.

        Self-attention passes ``memory=None`` and both key and value are the
        queries. Cross-attention can pass a separate value so position lives
        on the keys and image content lives on the values.
        """
        key_source = query if memory is None else memory
        value_source = key_source if value is None else value
        batch, queries, _dim = query.shape

        def split(projected: torch.Tensor, length: int) -> torch.Tensor:
            return projected.view(batch, length, self.heads, self.head_dim).permute(0, 2, 1, 3)

        q = split(self.query(query), queries)
        k = split(self.key(key_source), key_source.shape[1])
        v = split(self.value(value_source), value_source.shape[1])
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        mixed = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, queries, -1)
        return self.out(mixed), weights


class DecoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int) -> None:
        super().__init__()
        self.self_norm = nn.LayerNorm(dim)
        self.self_attn = Attention(dim, heads)
        self.cross_norm = nn.LayerNorm(dim)
        self.cross_attn = Attention(dim, heads)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn), nn.GELU(), nn.Linear(ffn, dim))

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        identity: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self_out, _self_weights = self.self_attn(self.self_norm(queries), None)
        queries = queries + self_out
        # Identity is added after the norm. Normalizing the residual first
        # would shrink the query embedding back into the shared visual vector.
        cross_out, weights = self.cross_attn(self.cross_norm(queries) + identity, keys, values)
        queries = queries + cross_out
        return queries + self.ffn(self.ffn_norm(queries)), weights


class QueryDecoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        classes: int,
        dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        ffn: int = 256,
        queries: int = 64,
    ) -> None:
        super().__init__()
        if queries < 1:
            raise ValueError("The decoder needs at least one query.")
        self.queries = queries
        self.classes = classes
        self.dim = dim
        self.project = nn.ModuleList(nn.Conv2d(in_channels, dim, 1) for _ in range(3))
        self.scale_embed = nn.Embedding(3, dim)
        self.query_embed = nn.Embedding(queries, dim)
        self.layers = nn.ModuleList(DecoderLayer(dim, heads, ffn) for _ in range(layers))
        self.final_norm = nn.LayerNorm(dim)
        self.class_head = nn.Linear(dim, classes + 1)
        self.box_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 4))
        nn.init.normal_(self.query_embed.weight, std=0.02)
        nn.init.constant_(self.class_head.bias, 0.0)
        self.class_head.bias.data[:classes] = -2.0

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

    def forward(self, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        keys, values, coordinates = self._banks(features)
        batch = keys.shape[0]
        queries = self.query_embed.weight.unsqueeze(0).expand(batch, -1, -1).contiguous()
        identity = F.layer_norm(self.query_embed.weight, (self.dim,)).unsqueeze(0)
        weights = None
        for layer in self.layers:
            queries, weights = layer(queries, keys, values, identity)
        if weights is None:
            raise RuntimeError("The decoder has no cross-attention layer.")
        hidden = self.final_norm(queries)
        size = self.box_head(hidden).sigmoid()[..., 2:]
        center = spatial_centers(weights, coordinates)
        return {
            "logits": self.class_head(hidden),
            "boxes": torch.cat((center, size), dim=-1),
            "weights": weights,
            "coordinates": coordinates,
        }
