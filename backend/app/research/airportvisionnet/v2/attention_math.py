"""Localization mathematics for the v0.2.1 query decoder.

The library forward is unchanged. These functions describe the center that
``spatial_centers`` already returns, the gradient of that center, and
training-free readouts of an existing attention map.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.v2.decoder import QueryDecoder, spatial_centers

# Stride-8, stride-16, and stride-32 banks on a 640 input, in decoder order.
LEVEL_SHAPES = ((80, 80), (40, 40), (20, 20))
LEVEL_NAMES = ("stride8", "stride16", "stride32")
# Diagnostic temperature set. It is not a search.
TEMPERATURES = (0.5, 1.0, 2.0)
# Neighborhood used by the local readout. Chosen before the v0.3.7 scores
# because v0.2.7 already measured this radius. It is not re-tuned here.
LOCAL_RADIUS_PX = 16.0


def softmax_center(logits: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Expected coordinate of ``softmax(logits)``. ``logits`` ends in tokens."""
    if coordinates.ndim != 2 or coordinates.shape[-1] != 2:
        raise ValueError("Coordinates are (tokens, 2).")
    if logits.shape[-1] != coordinates.shape[0]:
        raise ValueError("Logits and coordinates describe different tokens.")
    return torch.matmul(torch.softmax(logits, dim=-1), coordinates)


def softmax_center_gradient(logits: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Analytical ``d center / d logit`` for one softmax expectation.

    For ``p = softmax(s)`` and ``c = sum_j p_j position_j``,

        d c / d s_j = p_j * (position_j - c).

    ``logits`` is ``(..., tokens)``. The result is ``(..., tokens, 2)``.
    """
    if logits.shape[-1] != coordinates.shape[0]:
        raise ValueError("Logits and coordinates describe different tokens.")
    probability = torch.softmax(logits, dim=-1)
    center = torch.matmul(probability, coordinates)
    return probability.unsqueeze(-1) * (coordinates - center.unsqueeze(-2))


def head_averaged_center_gradient(logits: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Gradient of the decoder center with respect to per-head logits.

    The decoder averages the head probabilities, then takes the expectation.
    That average equals the mean of the per-head expectations. ``logits`` is
    ``(..., heads, tokens)``. Each head's own center is ``c_h``, and

        d c / d s_{h,j} = p_{h,j} * (position_j - c_h) / heads.

    A saturated head has ``c_h`` on its peak, so this factor is near zero.
    A token with tiny probability also receives a tiny factor from ``p_{h,j}``.
    """
    if logits.ndim < 2:
        raise ValueError("Head-averaged logits need a head dimension.")
    heads = logits.shape[-2]
    if heads < 1:
        raise ValueError("At least one head is required.")
    per_head = softmax_center_gradient(logits, coordinates)
    return per_head / heads


def expectation_center(weights: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Center under an already-normalized distribution. ``weights`` ends in tokens."""
    if weights.shape[-1] != coordinates.shape[0]:
        raise ValueError("Weights and coordinates describe different tokens.")
    return torch.matmul(weights, coordinates)


def peak_center(weights: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    """Coordinate of the highest-probability token. Ties take the first index."""
    if weights.shape[-1] != coordinates.shape[0]:
        raise ValueError("Weights and coordinates describe different tokens.")
    return coordinates[weights.argmax(dim=-1)]


def local_expectation(
    weights: torch.Tensor,
    coordinates: torch.Tensor,
    radius_px: float,
    image_size: int,
) -> torch.Tensor:
    """Renormalized expectation inside a hard radius around the attention peak.

    The peak index is a discrete selection. Probability inside the radius still
    carries gradient. No ground-truth coordinate enters the mask.
    """
    if radius_px <= 0 or image_size <= 0:
        raise ValueError("The local readout needs a positive radius and image size.")
    if weights.shape[-1] != coordinates.shape[0]:
        raise ValueError("Weights and coordinates describe different tokens.")
    mode = peak_center(weights, coordinates)
    distance = (coordinates - mode.unsqueeze(-2)).norm(dim=-1) * image_size
    masked = weights * (distance <= radius_px).to(weights.dtype)
    return torch.matmul(masked / masked.sum(dim=-1, keepdim=True).clamp(min=1.0e-12), coordinates)


def temperature_center(logits: torch.Tensor, coordinates: torch.Tensor, temperature: float) -> torch.Tensor:
    """Expectation of ``softmax(logits / temperature)``, averaged over heads.

    ``logits`` is ``(..., heads, tokens)``. Temperature 1 is the decoder center
    when those logits are the cross-attention scores.
    """
    if temperature <= 0:
        raise ValueError("Temperature must be positive.")
    weights = torch.softmax(logits / temperature, dim=-1).mean(dim=-2)
    return expectation_center(weights, coordinates)


def level_slices(shapes: tuple[tuple[int, int], ...] = LEVEL_SHAPES) -> list[tuple[str, int, int, float, float]]:
    """Name, start, stop, and normalized cell half-width/height for each bank."""
    rows = []
    start = 0
    for name, (height, width) in zip(LEVEL_NAMES, shapes, strict=True):
        count = height * width
        rows.append((name, start, start + count, 0.5 / width, 0.5 / height))
        start += count
    return rows


def level_expectation(weights: torch.Tensor, coordinates: torch.Tensor) -> dict[str, torch.Tensor]:
    """Conditional expectation of the existing attention inside each feature level."""
    centers = {}
    for name, start, stop, _half_x, _half_y in level_slices():
        part = weights[..., start:stop]
        renorm = part / part.sum(dim=-1, keepdim=True).clamp(min=1.0e-12)
        centers[name] = expectation_center(renorm, coordinates[start:stop])
    return centers


def token_inside_box(coordinates: torch.Tensor, box_cxcywh: torch.Tensor) -> torch.Tensor:
    """True where a token center lies inside a normalized cxcywh box."""
    cx, cy, width, height = box_cxcywh.unbind(-1)
    x1, x2 = cx - width * 0.5, cx + width * 0.5
    y1, y2 = cy - height * 0.5, cy + height * 0.5
    return (
        (coordinates[:, 0] >= x1)
        & (coordinates[:, 0] <= x2)
        & (coordinates[:, 1] >= y1)
        & (coordinates[:, 1] <= y2)
    )


def cell_overlaps_box(coordinates: torch.Tensor, box_cxcywh: torch.Tensor) -> torch.Tensor:
    """True where the token's cell rectangle overlaps a normalized cxcywh box.

    Cell size follows the decoder banks. A box narrower than the cell can
    overlap that cell while containing no token center.
    """
    cx, cy, width, height = box_cxcywh.unbind(-1)
    box_x1, box_x2 = cx - width * 0.5, cx + width * 0.5
    box_y1, box_y2 = cy - height * 0.5, cy + height * 0.5
    overlap = torch.zeros(coordinates.shape[0], dtype=torch.bool, device=coordinates.device)
    for _name, start, stop, half_x, half_y in level_slices():
        cell = coordinates[start:stop]
        cell_x1, cell_x2 = cell[:, 0] - half_x, cell[:, 0] + half_x
        cell_y1, cell_y2 = cell[:, 1] - half_y, cell[:, 1] + half_y
        hit = (cell_x1 < box_x2) & (cell_x2 > box_x1) & (cell_y1 < box_y2) & (cell_y2 > box_y1)
        overlap[start:stop] = hit
    return overlap


def attention_entropy(weights: torch.Tensor) -> torch.Tensor:
    """Shannon entropy in nats over the last dimension."""
    probability = weights.clamp(min=1.0e-12)
    return -(probability * probability.log()).sum(dim=-1)


def competing_mode(weights: torch.Tensor, coordinates: torch.Tensor, radius_px: float, image_size: int) -> dict[str, torch.Tensor]:
    """A second peak outside ``radius_px`` of the primary peak.

    Multimodal means that second peak is at least half the primary height.
    This is the v0.2.7 definition, applied per query.
    """
    if weights.ndim != 2:
        raise ValueError("Mode separation expects (queries, tokens).")
    peak_index = weights.argmax(dim=-1)
    peak_value = weights.gather(1, peak_index.unsqueeze(1)).squeeze(1)
    mode = coordinates[peak_index]
    distance = (coordinates.unsqueeze(0) - mode.unsqueeze(1)).norm(dim=-1) * image_size
    outside = weights.masked_fill(distance <= radius_px, 0)
    second_value, second_index = outside.max(dim=-1)
    return {
        "peakValue": peak_value,
        "secondValue": second_value,
        "secondIndex": second_index,
        "multimodal": second_value >= 0.5 * peak_value,
        "separationPx": (coordinates[second_index] - mode).norm(dim=-1) * image_size,
    }


def fused_receptive_fields() -> dict[str, int]:
    """Analytical kernel support, in input pixels, of each fused Nano map.

    Each 3×3 grows the field by ``(kernel - 1) * jump``. A residual block is
    two stride-1 convolutions. The FPN adds the coarser field, then a 3×3
    smooths at that level's stride. This is the kernel support, not a measured
    sensitivity map.
    """

    def grow(field: int, jump: int, stride: int = 1) -> tuple[int, int]:
        return field + 2 * jump, jump * stride

    field, jump = 1, 1
    field, jump = grow(field, jump, stride=2)
    field, jump = grow(field, jump, stride=2)
    raw = {"stride4": field}
    field, jump = grow(field, jump, stride=2)
    field, jump = grow(field, jump)
    field, jump = grow(field, jump)
    raw["stride8"] = field
    field, jump = grow(field, jump, stride=2)
    field, jump = grow(field, jump)
    field, jump = grow(field, jump)
    raw["stride16"] = field
    field, jump = grow(field, jump, stride=2)
    field, jump = grow(field, jump)
    field, jump = grow(field, jump)
    raw["stride32"] = field
    # The 3×3 smooth is the output convolution. Upsampling reads the map
    # before that convolution, so the coarser field is not smoothed again
    # as it moves up the pyramid.
    carry = raw["stride32"]
    output = {"stride32": raw["stride32"] + 2 * 32}
    for name, stride in (("stride16", 16), ("stride8", 8), ("stride4", 4)):
        internal = max(raw[name], carry)
        output[name] = internal + 2 * stride
        carry = internal
    return output


def cross_attention_components(attention, query: torch.Tensor, memory: torch.Tensor, value: torch.Tensor):
    """Repeat ``Attention.forward`` and also return the pre-softmax scores."""
    batch, queries, _dim = query.shape

    def split(projected: torch.Tensor, length: int) -> torch.Tensor:
        return projected.view(batch, length, attention.heads, attention.head_dim).permute(0, 2, 1, 3)

    q = split(attention.query(query), queries)
    k = split(attention.key(memory), memory.shape[1])
    v = split(attention.value(value), value.shape[1])
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(attention.head_dim)
    weights = torch.softmax(scores, dim=-1)
    mixed = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, queries, -1)
    return attention.out(mixed), weights, scores


def trace_decoder(decoder: QueryDecoder, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Replay the decoder and keep every layer's weights and the last logits.

    The returned boxes match ``QueryDecoder.forward``. The extra tensors are
    diagnostic. They are not part of the checkpointed module.
    """
    keys, values, coordinates = decoder._banks(features)
    batch = keys.shape[0]
    queries = decoder.query_embed.weight.unsqueeze(0).expand(batch, -1, -1).contiguous()
    identity = F.layer_norm(decoder.query_embed.weight, (decoder.dim,)).unsqueeze(0)
    layer_weights = []
    last_logits = None
    for layer in decoder.layers:
        self_out, _self_weights = layer.self_attn(layer.self_norm(queries), None)
        queries = queries + self_out
        cross_out, weights, logits = cross_attention_components(
            layer.cross_attn,
            layer.cross_norm(queries) + identity,
            keys,
            values,
        )
        queries = queries + cross_out
        queries = queries + layer.ffn(layer.ffn_norm(queries))
        layer_weights.append(weights)
        last_logits = logits
    if last_logits is None:
        raise RuntimeError("The decoder has no cross-attention layer.")
    hidden = decoder.final_norm(queries)
    size = decoder.box_head(hidden).sigmoid()[..., 2:]
    center = spatial_centers(layer_weights[-1], coordinates)
    return {
        "logits": decoder.class_head(hidden),
        "boxes": torch.cat((center, size), dim=-1),
        "weights": layer_weights[-1],
        "layer_weights": layer_weights,
        "attention_logits": last_logits,
        "coordinates": coordinates,
    }
