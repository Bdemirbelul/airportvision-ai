"""Visual-path measurements for AirportVisionNet v0.2.

The script traces one cone image through the encoder, the token projection,
positional encoding, cross-attention, and the box head. It records activation
scale, perturbation sensitivity, attention shape, and localization gradients.
Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.visual_path
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from app.research.airportvisionnet.v2.decoder import sine_position
from app.research.airportvisionnet.v2.matcher import match_queries
from app.research.airportvisionnet.v2.model import AirportVisionNetV2

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2-visual-path.json"


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _moment(tensor: torch.Tensor) -> dict[str, float]:
    values = tensor.detach().float()
    return {
        "mean": _num(float(values.mean())),
        "std": _num(float(values.std(unbiased=False))),
        "rms": _num(float(values.pow(2).mean().sqrt())),
        "l2": _num(float(values.norm())),
    }


def _mean_abs(left: torch.Tensor, right: torch.Tensor) -> float:
    return _num(float((left.detach().float() - right.detach().float()).abs().mean()))


def _relative_l2(left: torch.Tensor, right: torch.Tensor) -> float:
    delta = (left.detach().float() - right.detach().float()).norm()
    base = left.detach().float().norm().clamp(min=1e-8)
    return _num(float(delta / base))


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    a = left.detach().float().reshape(-1)
    b = right.detach().float().reshape(-1)
    return _num(float(torch.nn.functional.cosine_similarity(a, b, dim=0)))


def _query_diversity(states: torch.Tensor) -> float:
    """One minus the mean pairwise cosine. A shared vector scores near zero."""
    vectors = states.detach().float()[0]
    normal = vectors / vectors.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cosine = normal @ normal.transpose(0, 1)
    mask = ~torch.eye(cosine.shape[0], dtype=torch.bool, device=cosine.device)
    return _num(float(1.0 - cosine[mask].mean()))


def _paired_l1(left: torch.Tensor, right: torch.Tensor) -> float:
    """Mean absolute coordinate error after the optimal query permutation."""
    cost = (left[:, None, :] - right[None, :, :]).abs().sum(-1)
    query_index, other_index = match_queries(cost)
    return _num(float((left[query_index] - right[other_index]).abs().mean()))


def _split(module, projected: torch.Tensor, length: int) -> torch.Tensor:
    batch = projected.shape[0]
    return projected.view(batch, length, module.heads, module.head_dim).permute(0, 2, 1, 3)


def attention_parts(module, query: torch.Tensor, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return weights, mixed values, and the projected output. Weights are ``(B, H, Q, K)``."""
    batch, queries, _dim = query.shape
    keys = source.shape[1]
    q = _split(module, module.query(query), queries)
    k = _split(module, module.key(source), keys)
    v = _split(module, module.value(source), keys)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(module.head_dim)
    weights = torch.softmax(scores, dim=-1)
    mixed = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, queries, -1)
    return weights, mixed, module.out(mixed)


def _attention_matches_module(decoder, features: dict[str, torch.Tensor]) -> bool:
    """The traced weights must reproduce ``Attention.forward`` exactly."""
    keys, _values, _coordinates = decoder._banks(features)
    queries = decoder.query_embed.weight.unsqueeze(0).expand(keys.shape[0], -1, -1)
    layer = decoder.layers[0]
    query = layer.cross_norm(queries)
    _weights, _mixed, output = attention_parts(layer.cross_attn, query, keys)
    reference, module_weights = layer.cross_attn(query, keys)
    if not torch.allclose(output, reference, atol=1e-5, rtol=1e-4):
        return False
    # A one-hot attention row must select that value token before the output projection.
    index = min(3, keys.shape[1] - 1)
    manual = layer.cross_attn.value(keys[:, index, :])
    picked = _split(layer.cross_attn, layer.cross_attn.value(keys), keys.shape[1])
    same_token = torch.allclose(
        picked[:, :, index, :],
        _split(layer.cross_attn, manual.unsqueeze(1), 1)[:, :, 0, :],
        atol=1e-4,
        rtol=1e-4,
    )
    return bool(same_token and torch.allclose(module_weights.sum(-1), torch.ones_like(module_weights[:, :, :, 0])))


def _position_axes_are_separated(dim: int = 128) -> dict[str, bool]:
    position = sine_position(8, 10, dim, torch.device("cpu"), torch.float32)[0]
    vertical = position[: dim // 2]
    horizontal = position[dim // 2 :]
    return {
        "verticalChangesWithRow": bool(not torch.allclose(vertical[:, 0, :], vertical[:, 1, :])),
        "verticalConstantAcrossColumns": bool(torch.allclose(vertical[:, :, 0], vertical[:, :, 1])),
        "horizontalChangesWithColumn": bool(not torch.allclose(horizontal[:, :, 0], horizontal[:, :, 1])),
        "horizontalConstantAcrossRows": bool(torch.allclose(horizontal[:, 0, :], horizontal[:, 1, :])),
    }


def _token_layouts(decoder, level: torch.Tensor, index: int) -> dict[str, torch.Tensor]:
    projected = decoder.project[index](level)
    position = sine_position(projected.shape[-2], projected.shape[-1], decoder.dim, projected.device, projected.dtype)
    scale = decoder.scale_embed.weight[index].view(1, -1, 1, 1)
    content = projected
    tokens = (projected + position + scale).flatten(2).transpose(1, 2)
    return {
        "projected": content,
        "position": position,
        "scale": scale.expand_as(content),
        "tokens": tokens,
    }


def _decompose(decoder, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    levels = ("stride8", "stride16", "stride32")
    projected = []
    position = []
    scale = []
    tokens = []
    for index, name in enumerate(levels):
        parts = _token_layouts(decoder, features[name], index)
        projected.append(parts["projected"])
        position.append(parts["position"])
        scale.append(parts["scale"])
        tokens.append(parts["tokens"])
    return {
        "projected": projected,
        "position": position,
        "scale": scale,
        "memory": torch.cat(tokens, dim=1),
    }


def _run_decoder(decoder, memory: torch.Tensor) -> dict[str, object]:
    queries = decoder.query_embed.weight.unsqueeze(0).expand(memory.shape[0], -1, -1).contiguous()
    layers = []
    for layer in decoder.layers:
        self_in = layer.self_norm(queries)
        self_out, _self_weights = layer.self_attn(self_in, None)
        queries = queries + self_out
        cross_in = layer.cross_norm(queries)
        weights, _mixed, cross_out = attention_parts(layer.cross_attn, cross_in, memory)
        queries = queries + cross_out
        ffn_in = layer.ffn_norm(queries)
        ffn_out = layer.ffn(ffn_in)
        queries = queries + ffn_out
        layers.append(
            {
                "selfOut": self_out,
                "crossIn": cross_in,
                "crossOut": cross_out,
                "weights": weights,
                "ffnOut": ffn_out,
                "state": queries,
            }
        )
    hidden = decoder.final_norm(queries)
    boxes = decoder.box_head(hidden).sigmoid()
    return {"layers": layers, "hidden": hidden, "boxes": boxes, "logits": decoder.class_head(hidden)}


def _attention_summary(weights: torch.Tensor, tokens: int) -> dict[str, float]:
    distribution = weights.detach().float()
    entropy = -(distribution * distribution.clamp(min=1e-12).log()).sum(-1)
    uniform = math.log(tokens)
    peak = distribution.max(dim=-1).values
    top = distribution.topk(min(10, tokens), dim=-1).values.sum(-1)
    flat = distribution[0].mean(0)  # heads, queries, keys -> average later
    # Mean cosine between query attention maps, averaged over heads.
    maps = distribution[0].reshape(-1, tokens)
    normal = maps / maps.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cosine = normal @ normal.transpose(0, 1)
    mask = ~torch.eye(cosine.shape[0], dtype=torch.bool)
    return {
        "entropy": _num(float(entropy.mean())),
        "uniformEntropy": _num(uniform),
        "entropyFraction": _num(float(entropy.mean() / uniform)),
        "maxWeight": _num(float(peak.mean())),
        "top10Mass": _num(float(top.mean())),
        "queryMapDiversity": _num(float(1.0 - cosine[mask].mean())),
    }


def _blank_like(images: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(images)


def _translate(images: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    out = torch.zeros_like(images)
    height, width = images.shape[-2:]
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    out[..., src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] = images[..., src_y0:src_y1, src_x0:src_x1]
    return out


def _shuffle_features(features: dict[str, torch.Tensor], generator: torch.Generator) -> dict[str, torch.Tensor]:
    shuffled = {}
    for name, value in features.items():
        flat = value.flatten(2)
        order = torch.randperm(flat.shape[-1], generator=generator, device="cpu").to(value.device)
        shuffled[name] = flat[:, :, order].reshape_as(value)
    return shuffled


def _score_variation(decoder, features: dict[str, torch.Tensor]) -> dict[str, float]:
    """How much of the cross-attention logit variation comes from content versus position."""
    parts = _decompose(decoder, features)
    layer = decoder.layers[0]
    queries = decoder.query_embed.weight.unsqueeze(0).expand(parts["memory"].shape[0], -1, -1)
    self_out, _self_weights = layer.self_attn(layer.self_norm(queries), None)
    query = layer.cross_norm(self_out + queries)
    q = _split(layer.cross_attn, layer.cross_attn.query(query), query.shape[1])

    def scores(source: torch.Tensor) -> torch.Tensor:
        k = _split(layer.cross_attn, layer.cross_attn.key(source), source.shape[1])
        return torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(layer.cross_attn.head_dim)

    full = _decompose(decoder, features)["memory"]
    content_only = []
    position_only = []
    for index, _name in enumerate(("stride8", "stride16", "stride32")):
        content_only.append(parts["projected"][index].flatten(2).transpose(1, 2))
        position_only.append((parts["position"][index] + parts["scale"][index]).flatten(2).transpose(1, 2))
    content = torch.cat(content_only, dim=1)
    position = torch.cat(position_only, dim=1)
    full_scores = scores(full)
    content_scores = scores(content)
    position_scores = scores(position)
    return {
        "fullStd": _num(float(full_scores.std(unbiased=False))),
        "contentStd": _num(float(content_scores.std(unbiased=False))),
        "positionStd": _num(float(position_scores.std(unbiased=False))),
        "contentOverPosition": _num(float(content_scores.std(unbiased=False) / position_scores.std(unbiased=False).clamp(min=1e-8))),
    }


def _forward_bundle(model: AirportVisionNetV2, images: torch.Tensor) -> dict[str, object]:
    features = model.encoder(images)
    parts = _decompose(model.decoder, features)
    decoded = _run_decoder(model.decoder, parts["memory"])
    return {"features": features, "parts": parts, "decoded": decoded}


def _stage_report(real: dict[str, object], other: dict[str, object]) -> dict[str, object]:
    real_features = real["features"]
    other_features = other["features"]
    real_decoded = real["decoded"]
    other_decoded = other["decoded"]
    assert isinstance(real_features, dict)
    assert isinstance(other_features, dict)
    assert isinstance(real_decoded, dict)
    assert isinstance(other_decoded, dict)
    feature_rows = {}
    for name in ("stride8", "stride16", "stride32"):
        feature_rows[name] = {
            "activation": _moment(real_features[name]),
            "meanAbsDelta": _mean_abs(real_features[name], other_features[name]),
            "relativeL2": _relative_l2(real_features[name], other_features[name]),
        }
    real_parts = real["parts"]
    other_parts = other["parts"]
    assert isinstance(real_parts, dict)
    assert isinstance(other_parts, dict)
    projection = {
        "activation": _moment(real_parts["projected"][0]),
        "position": _moment(real_parts["position"][0]),
        "scale": _moment(real_parts["scale"][0]),
        "meanAbsDelta": _mean_abs(real_parts["projected"][0], other_parts["projected"][0]),
        "positionMeanAbs": _mean_abs(real_parts["position"][0], other_parts["position"][0]),
    }
    layers = []
    for real_layer, other_layer in zip(real_decoded["layers"], other_decoded["layers"], strict=True):
        weights = real_layer["weights"]
        layers.append(
            {
                "crossOut": _moment(real_layer["crossOut"]),
                "crossOutMeanAbsDelta": _mean_abs(real_layer["crossOut"], other_layer["crossOut"]),
                "crossOutCosine": _cosine(real_layer["crossOut"], other_layer["crossOut"]),
                "stateDiversity": _query_diversity(real_layer["state"]),
                "stateMeanAbsDelta": _mean_abs(real_layer["state"], other_layer["state"]),
                "stateCosine": _cosine(real_layer["state"], other_layer["state"]),
                "attention": _attention_summary(weights, weights.shape[-1]),
                "attentionCosine": _cosine(real_layer["weights"], other_layer["weights"]),
            }
        )
    boxes = real_decoded["boxes"][0]
    other_boxes = other_decoded["boxes"][0]
    return {
        "features": feature_rows,
        "stride8Projection": projection,
        "queryEmbedStd": _num(float(real_decoded["layers"][0]["state"].new_zeros(()).new_tensor(0))),
        "layers": layers,
        "hidden": {
            "activation": _moment(real_decoded["hidden"]),
            "diversity": _query_diversity(real_decoded["hidden"]),
            "meanAbsDelta": _mean_abs(real_decoded["hidden"], other_decoded["hidden"]),
            "cosine": _cosine(real_decoded["hidden"], other_decoded["hidden"]),
        },
        "logitsMeanAbsDelta": _mean_abs(real_decoded["logits"], other_decoded["logits"]),
        "boxes": {
            "std": _num(float(boxes.float().std(unbiased=False))),
            "alignedMeanAbs": _mean_abs(boxes, other_boxes),
            "permutationMeanAbs": _paired_l1(boxes, other_boxes),
        },
    }


def _common_mode_fraction(states: torch.Tensor, delta: torch.Tensor) -> float:
    """Fraction of the image delta that lies in the shared across-query direction."""
    shared = states.detach().float()[0].mean(0)
    change = delta.detach().float()[0].mean(0)
    shared_norm = shared.norm().clamp(min=1e-8)
    parallel = torch.dot(change, shared / shared_norm)
    return _num(float(parallel.abs() / change.norm().clamp(min=1e-8)))


def _grad_report(model: AirportVisionNetV2, images: torch.Tensor, target: dict) -> dict[str, object]:
    model.zero_grad(set_to_none=True)
    features = model.encoder(images)
    for value in features.values():
        value.retain_grad()
    parts = _decompose(model.decoder, features)
    memory = parts["memory"]
    memory.retain_grad()
    decoded = _run_decoder(model.decoder, memory)
    boxes = decoded["boxes"][0]
    truth = xyxy_to_cxcywh(target["boxes"], int(images.shape[-2]), int(images.shape[-1])).clamp(0, 1)
    cost = (boxes.unsqueeze(1) - truth.unsqueeze(0)).abs().sum(-1).detach()
    query_index, target_index = match_queries(cost)
    chosen = boxes[query_index]
    matched = truth[target_index]
    loss = 5.0 * (chosen - matched).abs().sum(-1).mean()
    loss = loss + 2.0 * giou_loss(cxcywh_to_xyxy(chosen, 1, 1), cxcywh_to_xyxy(matched, 1, 1)).mean()
    loss.backward()

    def parameter_norm(module: nn.Module) -> float | None:
        grads = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
        if not grads:
            return None
        return _num(float(torch.stack([grad.float().norm() for grad in grads]).norm()))

    encoder_grads = {
        name: parameter_norm(module)
        for name, module in (
            ("stem", model.encoder.stride2),
            ("stride8", model.encoder.stride8),
            ("stride32", model.encoder.stride32),
            ("pyramid", model.encoder.pyramid),
        )
    }
    return {
        "loss": _num(float(loss.detach())),
        "encoder": encoder_grads,
        "featureGradL2": {name: _num(float(value.grad.float().norm())) for name, value in features.items() if value.grad is not None},
        "memoryGradL2": _num(float(memory.grad.float().norm())) if memory.grad is not None else None,
        "projection": [parameter_norm(layer) for layer in model.decoder.project],
        "crossAttention": [parameter_norm(layer.cross_attn) for layer in model.decoder.layers],
        "selfAttention": [parameter_norm(layer.self_attn) for layer in model.decoder.layers],
        "boxHead": parameter_norm(model.decoder.box_head),
        "queryEmbed": parameter_norm(model.decoder.query_embed),
        "classHead": parameter_norm(model.decoder.class_head),
    }


def _build(seed: int, device: torch.device) -> AirportVisionNetV2:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return AirportVisionNetV2().to(device)


def audit(device: torch.device) -> dict[str, object]:
    image, target = _cone_sample(device)
    images = image.unsqueeze(0)
    other_image = _four_samples(device)[0][1][0].unsqueeze(0)
    if other_image.shape != images.shape:
        other_image = images
    model = _build(4101, device)
    model.eval()
    real = _forward_bundle(model, images)
    blank = _forward_bundle(model, _blank_like(images))
    flipped = _forward_bundle(model, images.flip(-1))
    shifted = _forward_bundle(model, _translate(images, 24, -32))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(4101)
    shuffled_features = _shuffle_features(real["features"], generator)
    shuffled_parts = _decompose(model.decoder, shuffled_features)
    shuffled = {
        "features": shuffled_features,
        "parts": shuffled_parts,
        "decoded": _run_decoder(model.decoder, shuffled_parts["memory"]),
    }
    different = _forward_bundle(model, other_image.to(device))
    boxes = real["decoded"]["boxes"][0]
    hidden = real["decoded"]["hidden"]
    blank_hidden = blank["decoded"]["hidden"]
    # Replace the residual stream by its across-query mean and by the query table alone.
    memory = real["parts"]["memory"]
    query_only = _run_decoder(model.decoder, torch.zeros_like(memory))
    position_memory = []
    content_memory = []
    parts = real["parts"]
    for index in range(3):
        position_memory.append((parts["position"][index] + parts["scale"][index]).flatten(2).transpose(1, 2))
        content_memory.append(parts["projected"][index].flatten(2).transpose(1, 2))
    position_only = _run_decoder(model.decoder, torch.cat(position_memory, dim=1))
    content_only = _run_decoder(model.decoder, torch.cat(content_memory, dim=1))
    truth = xyxy_to_cxcywh(target["boxes"], int(images.shape[-2]), int(images.shape[-1]))
    report = {
        "device": device.type,
        "image": list(images.shape),
        "groundTruth": {
            "count": int(truth.shape[0]),
            "cxcywh": [[_num(float(value)) for value in row] for row in truth.detach().cpu()],
        },
        "checks": {
            "attentionMatchesModule": _attention_matches_module(model.decoder, real["features"]),
            "positionAxes": _position_axes_are_separated(),
        },
        "queryEmbed": _moment(model.decoder.query_embed.weight),
        "scoreVariation": _score_variation(model.decoder, real["features"]),
        "blank": _stage_report(real, blank),
        "flip": _stage_report(real, flipped),
        "shift": _stage_report(real, shifted),
        "shuffle": _stage_report(real, shuffled),
        "differentImage": _stage_report(real, different),
        "contributions": {
            "fullVersusQueryOnlyBoxes": _paired_l1(boxes, query_only["boxes"][0]),
            "fullVersusPositionOnlyBoxes": _paired_l1(boxes, position_only["boxes"][0]),
            "fullVersusContentOnlyBoxes": _paired_l1(boxes, content_only["boxes"][0]),
            "hiddenCommonModeFractionOfBlankDelta": _common_mode_fraction(hidden, hidden - blank_hidden),
            "crossOutCommonModeFractionOfBlankDelta": _common_mode_fraction(
                real["decoded"]["layers"][-1]["crossOut"],
                real["decoded"]["layers"][-1]["crossOut"] - blank["decoded"]["layers"][-1]["crossOut"],
            ),
        },
    }
    model.train()
    report["gradients"] = _grad_report(model, images, target)
    return report


def _coordinates(features: dict[str, torch.Tensor]) -> torch.Tensor:
    banks = []
    for name in ("stride8", "stride16", "stride32"):
        height, width = features[name].shape[-2:]
        y = (torch.arange(height, device=features[name].device, dtype=torch.float32) + 0.5) / height
        x = (torch.arange(width, device=features[name].device, dtype=torch.float32) + 0.5) / width
        gy, gx = torch.meshgrid(y, x, indexing="ij")
        banks.append(torch.stack((gx, gy), dim=-1).reshape(-1, 2))
    return torch.cat(banks, dim=0)


def _content_banks(
    decoder,
    features: dict[str, torch.Tensor],
    *,
    balanced: bool,
    spatial_mean: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = []
    values = []
    for index, name in enumerate(("stride8", "stride16", "stride32")):
        projected = decoder.project[index](features[name])
        flat = projected.flatten(2).transpose(1, 2)
        if spatial_mean:
            flat = flat.mean(dim=1, keepdim=True).expand_as(flat)
        content = F.layer_norm(flat, (decoder.dim,))
        values.append(content)
        if balanced:
            position = sine_position(projected.shape[-2], projected.shape[-1], decoder.dim, projected.device, projected.dtype)
            scale = decoder.scale_embed.weight[index].view(1, 1, -1)
            keys.append(content + position.flatten(2).transpose(1, 2) + scale)
        else:
            keys.append(content)
    return torch.cat(keys, dim=1), torch.cat(values, dim=1)


def _attention_kv(module, query: torch.Tensor, key_source: torch.Tensor, value_source: torch.Tensor):
    batch, queries, _dim = query.shape
    q = _split(module, module.query(query), queries)
    k = _split(module, module.key(key_source), key_source.shape[1])
    v = _split(module, module.value(value_source), value_source.shape[1])
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(module.head_dim)
    weights = torch.softmax(scores, dim=-1)
    mixed = torch.matmul(weights, v).permute(0, 2, 1, 3).reshape(batch, queries, -1)
    return weights, module.out(mixed)


def _variant_boxes(decoder, features: dict[str, torch.Tensor], mode: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Box predictions for one structural variant. The weights are the unmodified v0.2 parameters."""
    if mode == "baseline":
        return decoder(features)["boxes"], None
    balanced = mode == "readout-balanced"
    spatial_mean = mode == "readout-mean"
    content = mode in {"content-mlp", "readout", "readout-balanced", "readout-mean", "readout-no-identity"}
    reinject = mode in {"identity", "readout", "readout-balanced", "readout-mean"}
    centroid = mode in {"centroid", "readout", "readout-balanced", "readout-mean", "readout-no-identity"}
    if content:
        keys, values = _content_banks(decoder, features, balanced=balanced, spatial_mean=spatial_mean)
    else:
        memory = _decompose(decoder, features)["memory"]
        keys = values = memory
    stream = decoder.query_embed.weight.unsqueeze(0).expand(keys.shape[0], -1, -1).contiguous()
    identity = F.layer_norm(decoder.query_embed.weight, (decoder.dim,)).unsqueeze(0) if reinject else None
    weights = None
    for layer in decoder.layers:
        self_out, _self_weights = layer.self_attn(layer.self_norm(stream), None)
        stream = stream + self_out
        cross_query = layer.cross_norm(stream) if identity is None else layer.cross_norm(stream) + identity
        weights, cross_out = _attention_kv(layer.cross_attn, cross_query, keys, values)
        stream = stream + cross_out
        stream = stream + layer.ffn(layer.ffn_norm(stream))
    raw = decoder.box_head(decoder.final_norm(stream)).sigmoid()
    if not centroid:
        return raw, weights
    center = torch.matmul(weights.mean(1), _coordinates(features).to(dtype=weights.dtype))
    return torch.cat((center, raw[..., 2:]), dim=-1), weights


def _localization(boxes: torch.Tensor, target: dict, height: int, width: int) -> dict[str, float]:
    truth = xyxy_to_cxcywh(target["boxes"], height, width).clamp(0, 1)
    prediction = boxes[0]
    distance = (prediction.unsqueeze(1) - truth.unsqueeze(0)).abs().sum(-1)
    overlap_loss = giou_loss(
        cxcywh_to_xyxy(prediction, 1, 1).unsqueeze(1),
        cxcywh_to_xyxy(truth, 1, 1).unsqueeze(0),
    )
    query_index, target_index = match_queries((5.0 * distance + 2.0 * overlap_loss).detach())
    chosen = prediction[query_index]
    matched = truth[target_index]
    pixels = torch.stack(((chosen[:, 0] - matched[:, 0]) * width, (chosen[:, 1] - matched[:, 1]) * height), dim=-1)
    iou = box_iou(cxcywh_to_xyxy(prediction, height, width), target["boxes"])
    return {
        "centerPixels": _num(float(pixels.norm(dim=-1).mean())),
        "matchedIou": _num(float(iou[query_index, target_index].mean())),
        "bestIou": _num(float(iou.max(dim=0).values.mean())),
        "meanSize": _num(float(chosen[:, 2:].mean())),
        "loss": _num(float((5.0 * distance[query_index, target_index].mean() + 2.0 * overlap_loss[query_index, target_index].mean()).detach())),
    }


def _box_loss(boxes: torch.Tensor, target: dict, height: int, width: int) -> torch.Tensor:
    truth = xyxy_to_cxcywh(target["boxes"], height, width).clamp(0, 1)
    prediction = boxes[0]
    distance = (prediction.unsqueeze(1) - truth.unsqueeze(0)).abs().sum(-1)
    overlap_loss = giou_loss(
        cxcywh_to_xyxy(prediction, 1, 1).unsqueeze(1),
        cxcywh_to_xyxy(truth, 1, 1).unsqueeze(0),
    )
    query_index, target_index = match_queries((5.0 * distance + 2.0 * overlap_loss).detach())
    return 5.0 * distance[query_index, target_index].mean() + 2.0 * overlap_loss[query_index, target_index].mean()


def _flip_boxes(boxes: torch.Tensor) -> torch.Tensor:
    flipped = boxes.clone()
    flipped[..., 0] = 1.0 - flipped[..., 0]
    return flipped


def _move_boxes(boxes: torch.Tensor, dy: int, dx: int, height: int, width: int) -> torch.Tensor:
    moved = boxes.clone()
    moved[..., 0] = moved[..., 0] + dx / width
    moved[..., 1] = moved[..., 1] + dy / height
    return moved


def _move_target(target: dict, dy: int, dx: int, height: int, width: int) -> dict | None:
    boxes = target["boxes"].detach().clone()
    boxes[:, [0, 2]] += dx
    boxes[:, [1, 3]] += dy
    keep = (boxes[:, 0] >= 0) & (boxes[:, 1] >= 0) & (boxes[:, 2] <= width) & (boxes[:, 3] <= height)
    if int(keep.sum()) != int(boxes.shape[0]):
        return None
    return {**target, "boxes": boxes}


def _flip_target(target: dict, width: int) -> dict:
    boxes = target["boxes"].detach().clone()
    x1 = width - boxes[:, 2]
    x2 = width - boxes[:, 0]
    boxes[:, 0] = x1
    boxes[:, 2] = x2
    return {**target, "boxes": boxes}


def screen(device: torch.device) -> dict[str, object]:
    """Short box-only runs that separate readout, token content, and query identity."""
    image, target = _cone_sample(device)
    images = image.unsqueeze(0)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    shift = (-12, 16)
    modes = ("baseline", "centroid", "identity", "content-mlp", "readout-no-identity", "readout", "readout-balanced", "readout-mean")
    rows = []
    for mode in modes:
        model = _build(4101, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
        trace = []
        for step in range(160):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            features = model.encoder(images)
            boxes, _weights = _variant_boxes(model.decoder, features, mode)
            loss = _box_loss(boxes, target, height, width)
            if not torch.isfinite(loss):
                trace.append({"step": step, "finite": False})
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % 40 == 0 or step == 159:
                model.eval()
                with torch.no_grad():
                    metrics = _localization(_variant_boxes(model.decoder, model.encoder(images), mode)[0], target, height, width)
                row = {"step": step, **metrics}
                trace.append(row)
                print(json.dumps({"mode": mode, **row}), flush=True)
        model.eval()
        with torch.no_grad():
            features = model.encoder(images)
            boxes, weights = _variant_boxes(model.decoder, features, mode)
            blank_boxes = _variant_boxes(model.decoder, model.encoder(torch.zeros_like(images)), mode)[0]
            flipped_boxes = _variant_boxes(model.decoder, model.encoder(images.flip(-1)), mode)[0]
            shifted_images = _translate(images, shift[0], shift[1])
            shifted_boxes = _variant_boxes(model.decoder, model.encoder(shifted_images), mode)[0]
            moved = _move_target(target, shift[0], shift[1], height, width)
            flipped_truth = _flip_target(target, width)
            attention = None if weights is None else _attention_summary(weights, weights.shape[-1])
            sensitivity = {
                "blankPermutationL1": _paired_l1(boxes[0], blank_boxes[0]),
                "flipFollowL1": _paired_l1(_flip_boxes(flipped_boxes[0]), boxes[0]),
                "flipRawL1": _paired_l1(flipped_boxes[0], boxes[0]),
                "shiftFollowL1": _paired_l1(shifted_boxes[0], _move_boxes(boxes[0], shift[0], shift[1], height, width)),
                "shiftRawL1": _paired_l1(shifted_boxes[0], boxes[0]),
                "shiftedCenterPixels": None if moved is None else _localization(shifted_boxes, moved, height, width)["centerPixels"],
                "flippedCenterPixels": _localization(flipped_boxes, flipped_truth, height, width)["centerPixels"],
                "attention": attention,
            }
        rows.append({"mode": mode, "trace": trace, "sensitivity": sensitivity})
    report = {"steps": 160, "seed": 4101, "shift": {"dy": shift[0], "dx": shift[1]}, "modes": rows}
    path = _DOCS / "airportvisionnet-v0.2-visual-path-screen.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(path), "final": [{k: row[k] for k in ("mode", "sensitivity")} | {"last": row["trace"][-1]} for row in rows]}, indent=2), flush=True)
    return report


def main() -> None:
    device = _device()
    if len(sys.argv) > 1 and sys.argv[1] == "screen":
        screen(device)
        return
    report = audit(device)
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    _RECORD.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(_RECORD), "blankBoxes": report["blank"]["boxes"], "gradients": report["gradients"], "scores": report["scoreVariation"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
