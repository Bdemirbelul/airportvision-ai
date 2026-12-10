"""Diagnostics for the frozen v0.3.6 epoch-20 Nano checkpoint.

The script measures attention geometry, training-free readouts, frozen-feature
probes, and gradient interference. It does not train a detector. Run from
``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.attention_audit
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.attention_math import (
    LOCAL_RADIUS_PX,
    TEMPERATURES,
    attention_entropy,
    cell_overlaps_box,
    competing_mode,
    expectation_center,
    fused_receptive_fields,
    level_expectation,
    local_expectation,
    peak_center,
    temperature_center,
    token_inside_box,
    trace_decoder,
)
from app.research.airportvisionnet.v2.boxes import xyxy_to_cxcywh
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decoder import token_coordinates
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.flip import draw_flip
from app.research.airportvisionnet.v2.generalization import _percentile
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint
from app.research.airportvisionnet.v2.scale import _cache_training, score_samples
from app.research.airportvisionnet.v2.sixteen import _ROOT, _SIZE, _num
from app.research.airportvisionnet.v2.stability import _write_attention
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "attention-localization-redesign"
_A1 = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "spatial-equivariance-augmentation"
_A0_MANIFEST = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "generalization-recovery" / "manifest.json"
_CHECKPOINT = _A1 / "seed-4101-epoch-20.pt"
_FINGERPRINT = "8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843"
_PUBLISHED = {
    "ap50": 0.0118219,
    "ap50To95": 0.00220839,
    "precisionAt50": 0.112934,
    "recallAt50": 0.118478,
    "medianCenterPx": 79.871,
    "centerP90Px": 260.8,
    "aircraftAp50": 0.19899,
    "falsePositive": 6920,
}
_SCREENING = {
    "ap50Gain": 0.02,
    "ap50To95Gain": 0.005,
    "centerErrorReduction": 0.20,
    "recallDropLimit": 0.02,
    "precisionDropLimit": 0.02,
    "aircraftDropLimit": 0.03,
    "p90DoesNotRegress": True,
    "baseline": _PUBLISHED,
}


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return _num(ordered[len(ordered) // 2])


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return _num(sum(values) / len(values))


def _rate(hits: int, total: int) -> float | None:
    if total == 0:
        return None
    return _num(hits / total)


def _probe(samples: list[dict], count: int) -> list[dict]:
    return sorted(samples, key=lambda sample: str(sample["sha256"]))[:count]


def _stratified(samples: list[dict], per_source: int) -> list[dict]:
    grouped: dict[str, list[dict]] = {}
    for sample in samples:
        grouped.setdefault(str(sample["source"]), []).append(sample)
    chosen = []
    for source in sorted(grouped):
        ordered = sorted(grouped[source], key=lambda sample: str(sample["sha256"]))
        chosen.extend(ordered[:per_source])
    return chosen


def _small_images(samples: list[dict], count: int) -> list[dict]:
    """Images whose letterboxed annotation contains a box under 32² pixels."""
    chosen = []
    for sample in sorted(samples, key=lambda item: str(item["sha256"])):
        frame = letterbox_params(int(sample["width"]), int(sample["height"]), _SIZE)
        scale_x = frame.resized_width / int(sample["width"])
        scale_y = frame.resized_height / int(sample["height"])
        for box in sample.get("detection_boxes") or []:
            area = float(box["width"]) * int(sample["width"]) * scale_x * float(box["height"]) * int(sample["height"]) * scale_y
            if area < 32 * 32:
                chosen.append(sample)
                break
        if len(chosen) == count:
            break
    return chosen


def _load_model(device: torch.device) -> AirportVisionNetV2:
    model = AirportVisionNetV2().to(device)
    payload = load_research_checkpoint(_CHECKPOINT, model, policy="weights-only")
    if int(payload["globalStep"]) != 5120:
        raise RuntimeError("The augmented baseline file is not step 5120.")
    if payload["extra"].get("fingerprint") != _FINGERPRINT:
        raise RuntimeError("The augmented baseline belongs to a different manifest.")
    if float(payload["extra"].get("flipProbability", -1)) != 0.5:
        raise RuntimeError("The augmented baseline was not trained at flip probability 0.5.")
    if model.parameter_count() != 822_407:
        raise RuntimeError("The baseline checkpoint did not load into Nano.")
    model.eval()
    return model


def _distance(center: torch.Tensor, truth: torch.Tensor) -> float:
    return float(((center - truth) * _SIZE).norm())


def _object_rows(model, sample: dict, device: torch.device) -> list[dict]:
    image, target = prepare_detection(sample, _SIZE, device)
    with torch.no_grad():
        outputs = model(image.unsqueeze(0))
        features = model.encoder(image.unsqueeze(0))
        traced = trace_decoder(model.decoder, features)
    if not torch.allclose(traced["boxes"], outputs["boxes"], atol=1e-4):
        raise RuntimeError("The decoder replay does not match the forward.")
    coordinates = outputs["coordinates"].float()
    weights = outputs["weights"][0].float()
    distribution = weights.mean(0)
    logits = traced["attention_logits"][0].float().permute(1, 0, 2)
    roles = supervision_roles(outputs["logits"][0].float(), outputs["boxes"][0].float(), target, (_SIZE, _SIZE))
    probability = torch.softmax(outputs["logits"][0].float(), dim=-1)
    assigned = {int(target_index): int(query) for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True)}
    rows = []
    boxes = target["boxes"]
    normalized = xyxy_to_cxcywh(boxes, _SIZE, _SIZE) if boxes.numel() else boxes.new_zeros((0, 4))
    for target_index in range(int(boxes.shape[0])):
        truth = normalized[target_index]
        area = float((boxes[target_index, 2] - boxes[target_index, 0]) * (boxes[target_index, 3] - boxes[target_index, 1]))
        query = assigned.get(target_index)
        row: dict[str, object] = {
            "class": DETECTION_CLASSES[int(target["labels"][target_index])][1],
            "source": str(sample["source"]),
            "area": _num(area),
            "small": area < 32 * 32,
            "assigned": query is not None,
        }
        center_inside = token_inside_box(coordinates, truth)
        cell_overlap = cell_overlaps_box(coordinates, truth)
        row["tokenCenterInside"] = bool(center_inside.any())
        row["cellOverlap"] = bool(cell_overlap.any())
        row["substrideCellOnly"] = bool(cell_overlap.any()) and not bool(center_inside.any())
        if query is None:
            rows.append(row)
            continue
        mass = distribution[query]
        expectation = expectation_center(mass.unsqueeze(0), coordinates)[0]
        peak = peak_center(mass.unsqueeze(0), coordinates)[0]
        local = local_expectation(mass.unsqueeze(0), coordinates, LOCAL_RADIUS_PX, _SIZE)[0]
        levels = level_expectation(mass.unsqueeze(0), coordinates)
        row["expectationPx"] = _num(_distance(expectation, truth[:2]))
        row["peakPx"] = _num(_distance(peak, truth[:2]))
        row["localPx"] = _num(_distance(local, truth[:2]))
        row["expectationToPeakPx"] = _num(_distance(expectation, peak))
        row["massTokenCenter"] = _num(float(mass[center_inside].sum()) if bool(center_inside.any()) else 0.0)
        row["massCellOverlap"] = _num(float(mass[cell_overlap].sum()) if bool(cell_overlap.any()) else 0.0)
        offset = (coordinates - truth[:2]).norm(dim=-1) * _SIZE
        for radius in (8, 16, 32):
            row[f"massRadius{radius}"] = _num(float(mass[offset <= radius].sum()))
        competing = torch.zeros(mass.shape[0], dtype=torch.bool, device=mass.device)
        for other in range(int(normalized.shape[0])):
            if other == target_index:
                continue
            competing |= token_inside_box(coordinates, normalized[other])
        competing &= ~center_inside
        row["massCompeting"] = _num(float(mass[competing].sum()) if bool(competing.any()) else 0.0)
        entropy = float(attention_entropy(mass.unsqueeze(0))[0])
        row["entropy"] = _num(entropy)
        row["effectiveTokens"] = _num(float(torch.exp(torch.tensor(entropy))))
        modes = competing_mode(mass.unsqueeze(0), coordinates, LOCAL_RADIUS_PX, _SIZE)
        row["multimodal"] = bool(modes["multimodal"][0])
        row["modeSeparationPx"] = _num(float(modes["separationPx"][0]))
        layer_errors = []
        for layer_weights in traced["layer_weights"]:
            layer_mass = layer_weights[0, :, query].float().mean(0)
            layer_center = expectation_center(layer_mass.unsqueeze(0), coordinates)[0]
            layer_errors.append(_num(_distance(layer_center, truth[:2])))
        row["layerExpectationPx"] = layer_errors
        head_errors = []
        for head in range(int(weights.shape[0])):
            head_center = expectation_center(weights[head, query].unsqueeze(0), coordinates)[0]
            head_errors.append(_num(_distance(head_center, truth[:2])))
        row["headExpectationPx"] = head_errors
        temperatures = {}
        for temperature in TEMPERATURES:
            tempered = temperature_center(logits[query], coordinates, temperature)
            temperatures[str(temperature)] = _num(_distance(tempered, truth[:2]))
        row["temperaturePx"] = temperatures
        level_errors = {name: _num(_distance(center[0], truth[:2])) for name, center in levels.items()}
        level_mass = {}
        start = 0
        for name, height, width in (("stride8", 80, 80), ("stride16", 40, 40), ("stride32", 20, 20)):
            count = height * width
            level_mass[name] = _num(float(mass[start : start + count].sum()))
            start += count
        row["levelExpectationPx"] = level_errors
        row["levelMass"] = level_mass
        chosen = outputs["boxes"][0, query].float()
        pixels = torch.stack((chosen, truth))
        from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
        from app.research.airportvisionnet.metrics import box_iou

        overlap = float(box_iou(cxcywh_to_xyxy(pixels[:1], _SIZE, _SIZE), cxcywh_to_xyxy(pixels[1:], _SIZE, _SIZE))[0, 0])
        score = float(probability[query, :-1].amax())
        predicted = int(probability[query, :-1].argmax())
        row["iou"] = _num(overlap)
        row["score"] = _num(score)
        row["classMatch"] = predicted == int(target["labels"][target_index])
        row["decoded"] = overlap >= 0.5 and predicted == int(target["labels"][target_index]) and score >= 0.05
        rows.append(row)
    return rows, image, target, outputs


def _reduce_rows(rows: list[dict]) -> dict[str, object]:
    assigned = [row for row in rows if row.get("assigned")]
    def column(name: str) -> list[float]:
        return [float(row[name]) for row in assigned if row.get(name) is not None]

    peak_closer = [row for row in assigned if float(row["peakPx"]) + 1.0 < float(row["expectationPx"])]
    rescued = [row for row in assigned if float(row["expectationPx"]) > 16 and float(row["peakPx"]) <= 16]
    far = [row for row in assigned if float(row["expectationPx"]) > 16]
    return {
        "objects": len(rows),
        "assigned": len(assigned),
        "unassigned": len(rows) - len(assigned),
        "small": sum(1 for row in rows if row["small"]),
        "tokenCenterInside": _rate(sum(1 for row in rows if row["tokenCenterInside"]), len(rows)),
        "cellOverlap": _rate(sum(1 for row in rows if row["cellOverlap"]), len(rows)),
        "substrideCellOnly": sum(1 for row in rows if row["substrideCellOnly"]),
        "expectationPx": _median(column("expectationPx")),
        "peakPx": _median(column("peakPx")),
        "localPx": _median(column("localPx")),
        "expectationToPeakPx": _median(column("expectationToPeakPx")),
        "massTokenCenter": _median(column("massTokenCenter")),
        "massCellOverlap": _median(column("massCellOverlap")),
        "massRadius8": _median(column("massRadius8")),
        "massRadius16": _median(column("massRadius16")),
        "massRadius32": _median(column("massRadius32")),
        "massCompeting": _median(column("massCompeting")),
        "entropy": _median(column("entropy")),
        "effectiveTokens": _median(column("effectiveTokens")),
        "multimodal": _rate(sum(1 for row in assigned if row["multimodal"]), len(assigned)),
        "peakCloserThanExpectation": _rate(len(peak_closer), len(assigned)),
        "peakInside16WhenExpectationOutside": _rate(len(rescued), len(far)),
        "decoded": sum(1 for row in assigned if row.get("decoded")),
        "layerMedianPx": [
            _median([float(row["layerExpectationPx"][index]) for row in assigned])
            for index in range(len(assigned[0]["layerExpectationPx"]))
        ] if assigned else [],
        "headMedianPx": [
            _median([float(row["headExpectationPx"][index]) for row in assigned])
            for index in range(len(assigned[0]["headExpectationPx"]))
        ] if assigned else [],
        "temperatureMedianPx": {
            str(temperature): _median([float(row["temperaturePx"][str(temperature)]) for row in assigned])
            for temperature in TEMPERATURES
        } if assigned else {},
        "levelMedianPx": {
            name: _median([float(row["levelExpectationPx"][name]) for row in assigned])
            for name in ("stride8", "stride16", "stride32")
        } if assigned else {},
        "levelMassMedian": {
            name: _median([float(row["levelMass"][name]) for row in assigned])
            for name in ("stride8", "stride16", "stride32")
        } if assigned else {},
        "sources": {source: sum(1 for row in rows if row["source"] == source) for source in sorted({str(row["source"]) for row in rows})},
    }


def _attention_probe(model, samples: list[dict], device: torch.device, label: str) -> dict[str, object]:
    rows = []
    overlay_budget = 3
    for sample in samples:
        object_rows, image, target, outputs = _object_rows(model, sample, device)
        rows.extend(object_rows)
        if overlay_budget and object_rows:
            worst = max((row for row in object_rows if row.get("expectationPx") is not None), key=lambda row: float(row["expectationPx"]), default=None)
            if worst is not None:
                decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)[0]
                stem = str(sample["sha256"])[:8]
                _overlay(image, target, decoded, _RUNS / "overlays" / f"{label}-{stem}.jpg")
                _write_attention(_RUNS / "overlays" / f"{label}-{stem}-attention.jpg", image, outputs, target)
                overlay_budget -= 1
    return {"images": len(samples), "selection": label, "summary": _reduce_rows(rows)}


def _score_readouts(model, samples: list[dict], device: torch.device) -> dict[str, object]:
    """One forward per image. Centers are replaced after the forward."""
    model.eval()
    buckets = {name: {"predictions": [], "truths": [], "centers": [], "fixed": []} for name in ("expectation", "peak", "local16")}
    for start in range(0, len(samples), 4):
        chunk = samples[start : start + 4]
        images = []
        targets = []
        for sample in chunk:
            image, target = prepare_detection(sample, _SIZE, device)
            images.append(image)
            targets.append(target)
        with torch.no_grad():
            outputs = model(torch.stack(images))
        coordinates = outputs["coordinates"].float()
        for index, target in enumerate(targets):
            distribution = outputs["weights"][index].float().mean(0)
            original = outputs["boxes"][index].float()
            replacements = {
                "expectation": expectation_center(distribution, coordinates),
                "peak": peak_center(distribution, coordinates),
                "local16": local_expectation(distribution, coordinates, LOCAL_RADIUS_PX, _SIZE),
            }
            roles = supervision_roles(outputs["logits"][index].float(), original, target, (_SIZE, _SIZE))
            truth = _truth(target)
            for name, center in replacements.items():
                boxes = original.clone()
                boxes[:, :2] = center
                decoded = decode_queries(
                    {"logits": outputs["logits"][index : index + 1], "boxes": boxes.unsqueeze(0)},
                    (_SIZE, _SIZE),
                    score_threshold=0.05,
                )[0]
                buckets[name]["predictions"].append(_pack(decoded.detach().cpu()))
                buckets[name]["truths"].append(truth)
                moved = supervision_roles(outputs["logits"][index].float(), boxes, target, (_SIZE, _SIZE))
                labels = target["labels"]
                for query, target_index in zip(moved["query_index"].tolist(), moved["target_index"].tolist(), strict=True):
                    delta = (boxes[int(query), :2] - moved["normalized"][int(target_index), :2]) * _SIZE
                    buckets[name]["centers"].append(float(delta.norm()))
                for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True):
                    delta = (boxes[int(query), :2] - roles["normalized"][int(target_index), :2]) * _SIZE
                    buckets[name]["fixed"].append(float(delta.norm()))
        if start and start % 200 == 0:
            print(json.dumps({"readout": start, "images": len(samples)}), flush=True)
    scored = {}
    for name, bucket in buckets.items():
        summary = summarize_detections(bucket["predictions"], bucket["truths"], _NAMES)
        scored[name] = {
            "ap50": _num(summary["ap50"]),
            "ap50To95": _num(summary["ap50To95"]),
            "precisionAt50": _num(summary["precisionAt50"]),
            "recallAt50": _num(summary["recallAt50"]),
            "truePositive": summary["truePositive"],
            "falsePositive": summary["falsePositive"],
            "medianCenterPx": _median(bucket["centers"]),
            "fixedAssignmentCenterPx": _median(bucket["fixed"]),
            "centerP90Px": _percentile(sorted(bucket["centers"]), 0.9) if bucket["centers"] else None,
        }
    return scored


class _MapHead(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, 1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.conv(features).squeeze(1)


def _mixture_nll(logits: torch.Tensor, centers: torch.Tensor, ignore: torch.Tensor) -> torch.Tensor | None:
    if centers.numel() == 0:
        return None
    height, width = logits.shape
    coordinates = token_coordinates(height, width, logits.device, torch.float32)
    flat = logits.float().reshape(-1)
    ignore_mask = torch.zeros(flat.shape[0], dtype=torch.bool, device=flat.device)
    if ignore.numel():
        pixels = coordinates * _SIZE
        for box in ignore:
            ignore_mask |= (pixels[:, 0] >= box[0]) & (pixels[:, 0] <= box[2]) & (pixels[:, 1] >= box[1]) & (pixels[:, 1] <= box[3])
    kept = []
    for center in centers:
        delta = coordinates - center
        log_target = -0.5 * delta.square().sum(-1) / (0.01 * 0.01)
        log_target = log_target.masked_fill(ignore_mask, -1.0e4)
        if not bool(torch.isfinite(torch.logsumexp(log_target, dim=0))):
            continue
        kept.append(log_target - torch.logsumexp(log_target, dim=0))
    if not kept:
        return None
    target = torch.stack(kept).exp().mean(0)
    target = target.masked_fill(ignore_mask, 0)
    target = target / target.sum().clamp(min=1.0e-8)
    log_probability = flat.masked_fill(ignore_mask, -1.0e4).log_softmax(0)
    return -(target * log_probability).sum()


def _objectness_eval(head: nn.Module, feature: torch.Tensor, target: dict) -> dict[str, float | int]:
    logits = head(feature.unsqueeze(0))[0].detach()
    height, width = logits.shape
    coordinates = token_coordinates(height, width, logits.device, torch.float32)
    score = torch.softmax(logits.float().reshape(-1), dim=0).clone()
    if target["ignore_boxes"].numel():
        pixels = coordinates * _SIZE
        for box in target["ignore_boxes"]:
            inside = (pixels[:, 0] >= box[0]) & (pixels[:, 0] <= box[2]) & (pixels[:, 1] >= box[1]) & (pixels[:, 1] <= box[3])
            score = score.masked_fill(inside, 0)
    chosen: list[int] = []
    working = score.clone()
    for _ in range(min(100, int(working.numel()))):
        index = int(working.argmax())
        if float(working[index]) <= 0:
            break
        chosen.append(index)
        distance = (coordinates - coordinates[index]).norm(dim=-1) * _SIZE
        working = working.masked_fill(distance <= 8, 0)
    peaks = coordinates[chosen] if chosen else coordinates[:0]
    truth = xyxy_to_cxcywh(target["boxes"], _SIZE, _SIZE)[:, :2] if target["boxes"].numel() else target["boxes"].new_zeros((0, 2))
    used: set[int] = set()
    hits16 = 0
    hits32 = 0
    for peak in peaks:
        if truth.numel() == 0:
            break
        distance = (truth - peak).norm(dim=-1) * _SIZE
        order = torch.argsort(distance)
        for candidate in order.tolist():
            if candidate in used:
                continue
            if float(distance[candidate]) <= 32:
                used.add(candidate)
                hits32 += 1
                hits16 += int(float(distance[candidate]) <= 16)
            break
    nearest = []
    for center in truth:
        if peaks.numel() == 0:
            nearest.append(1.0e6)
        else:
            nearest.append(float((peaks - center).norm(dim=-1).min() * _SIZE))
    return {
        "groundTruth": int(truth.shape[0]),
        "peaks": len(chosen),
        "hits16": hits16,
        "hits32": hits32,
        "nearest": nearest,
    }


def _pool(feature: torch.Tensor, box: torch.Tensor) -> tuple[torch.Tensor, bool]:
    _channels, height, width = feature.shape
    coordinates = token_coordinates(height, width, feature.device, feature.dtype)
    pixels = coordinates * _SIZE
    inside = (pixels[:, 0] >= box[0]) & (pixels[:, 0] <= box[2]) & (pixels[:, 1] >= box[1]) & (pixels[:, 1] <= box[3])
    flat = feature.flatten(1)
    if bool(inside.any()):
        return flat[:, inside].mean(1), False
    center = torch.stack(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)) / _SIZE
    index = int((coordinates - center.to(coordinates.device)).norm(dim=-1).argmin())
    return flat[:, index], True


def _cosine_block(vectors: list[torch.Tensor], limit: int = 32) -> tuple[float | None, list[torch.Tensor]]:
    if len(vectors) < 2:
        return None, []
    stacked = nn.functional.normalize(torch.stack(vectors[:limit]).float(), dim=-1)
    similarity = stacked @ stacked.T
    values = [float(similarity[i, j]) for i in range(stacked.shape[0]) for j in range(i + 1, stacked.shape[0])]
    return _mean(values), [stacked.mean(0)]


def _feature_probes(model, manifest: dict, training: list[dict], validation: list[dict], device: torch.device) -> dict[str, object]:
    """Frozen-encoder probes. Outputs are not used by the detector."""
    torch.manual_seed(4101)
    names = ("stride4", "stride8", "stride16", "stride32")
    sample_feature = model.encoder(torch.zeros(1, 3, _SIZE, _SIZE, device=device))
    heads = {name: _MapHead(int(sample_feature[name].shape[1])).to(device) for name in names}
    optimizers = {name: torch.optim.AdamW(heads[name].parameters(), lr=1e-3, weight_decay=0.0) for name in names}
    images, targets = _cache_training(manifest, load_manifest())
    groups = manifest["batchGroups"]
    losses = {name: [] for name in names}
    train_vectors: dict[str, list[torch.Tensor]] = {}
    seen_index: set[int] = set()
    model.eval()
    for step in range(500):
        group = [int(index) for index in groups[step % len(groups)]]
        batch = images[group].to(device)
        moved = [{key: value.to(device) if torch.is_tensor(value) else value for key, value in targets[index].items()} for index in group]
        with torch.no_grad():
            features = model.encoder(batch)
        for name in names:
            optimizers[name].zero_grad(set_to_none=True)
            total = batch.new_zeros(())
            counted = 0
            logits = heads[name](features[name])
            for index, target in enumerate(moved):
                if target["boxes"].numel() == 0:
                    continue
                centers = xyxy_to_cxcywh(target["boxes"], _SIZE, _SIZE)[:, :2]
                term = _mixture_nll(logits[index], centers, target["ignore_boxes"])
                if term is None:
                    continue
                total = total + term
                counted += 1
            if counted == 0:
                continue
            (total / counted).backward()
            optimizers[name].step()
            if step % 100 == 0:
                losses[name].append(_num(float(total.detach() / counted)))
        if step < len(groups):
            for local, index in enumerate(group):
                if index in seen_index:
                    continue
                seen_index.add(index)
                level = features["stride8"][local]
                target = moved[local]
                for box, label in zip(target["boxes"], target["labels"], strict=True):
                    vector, _used = _pool(level, box)
                    train_vectors.setdefault(DETECTION_CLASSES[int(label)][1], []).append(vector.detach().cpu())
        if step % 100 == 0:
            print(json.dumps({"probeStep": step, "stride8": losses["stride8"][-1] if losses["stride8"] else None}), flush=True)
    val_samples = _probe(validation, 32) + _stratified(validation, 16)
    seen = set()
    unique = []
    for sample in val_samples:
        digest = str(sample["sha256"])
        if digest not in seen:
            seen.add(digest)
            unique.append(sample)
    retrieval = {name: {"groundTruth": 0, "peaks": 0, "hits16": 0, "hits32": 0, "nearest": []} for name in names}
    val_vectors: dict[str, list[torch.Tensor]] = {}
    nearest_cell = 0
    pooled = 0
    # Image-wide retrieval on the validation probe, then oracle-region class vectors.
    for sample in unique:
        image, target = prepare_detection(sample, _SIZE, device)
        with torch.no_grad():
            features = model.encoder(image.unsqueeze(0))
        for name in names:
            stats = _objectness_eval(heads[name], features[name][0], target)
            retrieval[name]["groundTruth"] += int(stats["groundTruth"])
            retrieval[name]["peaks"] += int(stats["peaks"])
            retrieval[name]["hits16"] += int(stats["hits16"])
            retrieval[name]["hits32"] += int(stats["hits32"])
            retrieval[name]["nearest"].extend(stats["nearest"])
        level = features["stride8"][0]
        for box, label in zip(target["boxes"], target["labels"], strict=True):
            vector, used_nearest = _pool(level, box)
            nearest_cell += int(used_nearest)
            pooled += 1
            val_vectors.setdefault(DETECTION_CLASSES[int(label)][1], []).append(vector.detach().cpu())
    within = []
    between_instances = []
    centroids = []
    centroid_names = []
    for name, vectors in val_vectors.items():
        value, means = _cosine_block(vectors)
        if value is not None:
            within.append(value)
        if means:
            centroids.append(means[0])
            centroid_names.append(name)
    names_present = [name for name, vectors in val_vectors.items() if len(vectors) >= 2]
    for left in range(len(names_present)):
        for right in range(left + 1, len(names_present)):
            a = nn.functional.normalize(torch.stack(val_vectors[names_present[left]][:32]).float(), dim=-1)
            b = nn.functional.normalize(torch.stack(val_vectors[names_present[right]][:32]).float(), dim=-1)
            between_instances.append(float((a @ b.T).mean()))
    centroid_between = []
    if len(centroids) >= 2:
        stacked = nn.functional.normalize(torch.stack(centroids), dim=-1)
        similarity = stacked @ stacked.T
        centroid_between = [float(similarity[i, j]) for i in range(len(centroids)) for j in range(i + 1, len(centroids))]
    train_bank = []
    train_labels = []
    for class_index, (_class_id, name) in enumerate(DETECTION_CLASSES):
        for vector in train_vectors.get(name, []):
            train_bank.append(vector.float())
            train_labels.append(class_index)
    neighbor_hits = {name: [0, 0] for _class_id, name in DETECTION_CLASSES}
    if train_bank:
        bank = nn.functional.normalize(torch.stack(train_bank), dim=-1)
        labels = torch.tensor(train_labels)
        for name, vectors in val_vectors.items():
            query = nn.functional.normalize(torch.stack(vectors).float(), dim=-1)
            choice = (query @ bank.T).argmax(dim=-1)
            predicted = labels[choice]
            class_index = [item[1] for item in DETECTION_CLASSES].index(name)
            neighbor_hits[name][0] = int((predicted == class_index).sum())
            neighbor_hits[name][1] = int(predicted.shape[0])
    width = int(train_bank[0].shape[0]) if train_bank else int(sample_feature["stride8"].shape[1])
    linear = nn.Linear(width, len(DETECTION_CLASSES))
    optimizer = torch.optim.AdamW(linear.parameters(), lr=1e-3, weight_decay=0.0)
    if train_bank:
        stacked_train = torch.stack(train_bank).float()
        stacked_labels = torch.tensor(train_labels)
        generator = torch.Generator().manual_seed(4101)
        for _step in range(500):
            choice = torch.randint(0, stacked_train.shape[0], (64,), generator=generator)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(linear(stacked_train[choice]), stacked_labels[choice])
            loss.backward()
            optimizer.step()
    linear_hits = {name: [0, 0] for _class_id, name in DETECTION_CLASSES}
    with torch.no_grad():
        for name, vectors in val_vectors.items():
            predicted = linear(torch.stack(vectors).float()).argmax(-1)
            class_index = [item[1] for item in DETECTION_CLASSES].index(name)
            linear_hits[name][0] = int((predicted == class_index).sum())
            linear_hits[name][1] = int(predicted.shape[0])
    def balanced(table: dict[str, list[int]]) -> float | None:
        rates = [hits / total for hits, total in table.values() if total]
        return _mean(rates)

    def accuracy(table: dict[str, list[int]]) -> float | None:
        hits = sum(value[0] for value in table.values())
        total = sum(value[1] for value in table.values())
        return _rate(hits, total)

    retrieval_summary = {}
    for name, stats in retrieval.items():
        retrieval_summary[name] = {
            "groundTruth": stats["groundTruth"],
            "peaks": stats["peaks"],
            "precision16": _rate(stats["hits16"], stats["peaks"]),
            "recall16": _rate(stats["hits16"], stats["groundTruth"]),
            "precision32": _rate(stats["hits32"], stats["peaks"]),
            "recall32": _rate(stats["hits32"], stats["groundTruth"]),
            "medianNearestPx": _median([float(value) for value in stats["nearest"] if value < 1.0e5]),
            "loss": losses[name],
        }
    return {
        "budget": 500,
        "optimizer": "AdamW",
        "learningRate": 1e-3,
        "weightDecay": 0.0,
        "supervision": "Positive Gaussian mixture at verified centers, sigma 0.01. Ignore-region cells are removed. Unannotated cells compete in the softmax and are not verified background.",
        "retrieval": "Class-agnostic peaks, 8 px suppression. A peak inside an ignore box is dropped. One-to-one greedy match.",
        "validationImages": len(unique),
        "objectness": retrieval_summary,
        "oracleRegion": {
            "note": "Class vectors are pooled inside ground-truth boxes. This is not an image-wide detector.",
            "pooledObjects": pooled,
            "nearestCellFallbacks": nearest_cell,
            "withinClassInstanceCosine": _mean(within),
            "betweenClassInstanceCosine": _mean(between_instances),
            "betweenClassCentroidCosine": _mean(centroid_between),
            "classSupport": {name: len(vectors) for name, vectors in val_vectors.items()},
            "nearestNeighborAccuracy": accuracy(neighbor_hits),
            "nearestNeighborBalancedAccuracy": balanced(neighbor_hits),
            "linearProbeAccuracy": accuracy(linear_hits),
            "linearProbeBalancedAccuracy": balanced(linear_hits),
            "linearProbeInputs": width,
            "trainObjects": len(train_bank),
        },
    }


def _parameter_groups(model: AirportVisionNetV2) -> dict[str, list[torch.nn.Parameter]]:
    groups = {name: [] for name in (
        "encoder_backbone", "pyramid", "token_projection", "query_embeddings", "self_attention",
        "cross_attention", "decoder_ffn", "classification_head", "box_head", "other",
    )}
    for name, parameter in model.named_parameters():
        if name.startswith("encoder.pyramid"):
            groups["pyramid"].append(parameter)
        elif name.startswith("encoder."):
            groups["encoder_backbone"].append(parameter)
        elif name.startswith("decoder.project") or "scale_embed" in name:
            groups["token_projection"].append(parameter)
        elif "query_embed" in name:
            groups["query_embeddings"].append(parameter)
        elif "self_attn" in name or "self_norm" in name:
            groups["self_attention"].append(parameter)
        elif "cross_attn" in name or "cross_norm" in name:
            groups["cross_attention"].append(parameter)
        elif ".ffn" in name or "ffn_norm" in name:
            groups["decoder_ffn"].append(parameter)
        elif "class_head" in name:
            groups["classification_head"].append(parameter)
        elif "box_head" in name:
            groups["box_head"].append(parameter)
        else:
            groups["other"].append(parameter)
    return groups


def _flat(parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    parts = []
    for parameter in parameters:
        if parameter.grad is None:
            parts.append(torch.zeros(parameter.numel(), device=parameter.device))
        else:
            parts.append(parameter.grad.detach().float().reshape(-1))
    if not parts:
        return torch.zeros(1)
    return torch.cat(parts)


def _gradient_audit(model, manifest: dict, device: torch.device) -> dict[str, object]:
    images, targets = _cache_training(manifest, load_manifest())
    groups_idx = manifest["batchGroups"]
    def _replay(steps: int) -> torch.Generator:
        replay = torch.Generator()
        replay.manual_seed(4101)
        for _draw in range(steps * 4):
            torch.rand((), generator=replay)
        return replay

    generator = _replay(5120)
    parameter_groups = _parameter_groups(model)
    terms = ("classification", "box", "giou", "attention", "total")
    norms = {term: {name: [] for name in parameter_groups} for term in terms}
    cosines = {f"{left}:{right}": [] for index, left in enumerate(terms[:-1]) for right in terms[index + 1 : -1]}
    total_norms = []
    scales = []
    model.train()
    for step in range(8):
        completed = 5120 + step
        group = [int(index) for index in groups_idx[completed % len(groups_idx)]]
        batch = images[group].to(device)
        moved = [{key: value.to(device) if torch.is_tensor(value) else value for key, value in targets[index].items()} for index in group]
        for row, _index in enumerate(group):
            if draw_flip(generator, 0.5):
                from app.research.airportvisionnet.v2.flip import flip_image, flip_target

                batch[row] = flip_image(batch[row])
                moved[row] = flip_target(moved[row], _SIZE)
        weighted = {}
        for term in terms:
            model.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                outputs = model(batch)
            loss = set_criterion(outputs, moved, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
            chosen = {
                "classification": loss.classification,
                "box": 5.0 * loss.box_l1,
                "giou": 2.0 * loss.giou,
                "attention": loss.attention,
                "total": loss.total,
            }[term]
            chosen.backward()
            weighted[term] = {name: _flat(parameters).cpu() for name, parameters in parameter_groups.items()}
            for name, vector in weighted[term].items():
                norms[term][name].append(float(vector.norm()))
        total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        # The clip call above ran on the total-loss gradients, which are the current grads.
        total_norms.append(total_norm)
        scales.append(1.0 if total_norm <= 1 else 1.0 / total_norm)
        for left_index, left in enumerate(("classification", "box", "giou", "attention")):
            for right in ("classification", "box", "giou", "attention")[left_index + 1 :]:
                dots = []
                for name in parameter_groups:
                    a = weighted[left][name]
                    b = weighted[right][name]
                    denom = float(a.norm() * b.norm())
                    if denom > 0:
                        dots.append(float(torch.dot(a, b) / denom))
                if dots:
                    cosines[f"{left}:{right}"].append(sum(dots) / len(dots))
        print(json.dumps({"gradientBatch": step, "gradNorm": _num(total_norm)}), flush=True)
    model.eval()
    # One real optimizer step from the saved moments, then the copy is discarded.
    snapshot = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    optimizer = new_adamw(model)
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    load_research_checkpoint(_CHECKPOINT, model, optimizer, policy="exact")
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    before = [parameter.detach().clone() for parameter in model.parameters()]
    group = [int(index) for index in groups_idx[5120 % len(groups_idx)]]
    batch = images[group].to(device)
    moved = [{key: value.to(device) if torch.is_tensor(value) else value for key, value in targets[index].items()} for index in group]
    step_generator = _replay(5120)
    for row in range(len(group)):
        if draw_flip(step_generator, 0.5):
            from app.research.airportvisionnet.v2.flip import flip_image, flip_target

            batch[row] = flip_image(batch[row])
            moved[row] = flip_target(moved[row], _SIZE)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        outputs = model(batch)
    loss = set_criterion(outputs, moved, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
    loss.total.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    update = torch.sqrt(sum((parameter.detach() - saved).float().square().sum() for parameter, saved in zip(model.parameters(), before, strict=True)))
    weight = torch.sqrt(sum(parameter.detach().float().square().sum() for parameter in model.parameters()))
    model.load_state_dict(snapshot)
    model.eval()
    return {
        "batches": 8,
        "flipReplay": "Augmentation generator fast-forwarded 5120 steps from seed 4101, then the next 8 training groups.",
        "meanGradNorm": _num(sum(total_norms) / len(total_norms)),
        "clipScale": _mean(scales),
        "clippedBatches": sum(1 for value in total_norms if value > 1),
        "groupNorms": {
            term: {name: _mean(values) for name, values in grouped.items() if values}
            for term, grouped in norms.items()
        },
        "meanGroupCosine": {name: _mean(values) for name, values in cosines.items()},
        "oneOptimizerStep": {
            "gradNorm": _num(grad_norm),
            "updateNorm": _num(float(update)),
            "weightNorm": _num(float(weight)),
            "updateToWeight": _num(float(update) / float(weight)),
        },
    }


def main() -> None:
    started = time.perf_counter()
    _RUNS.mkdir(parents=True, exist_ok=True)
    if not (_RUNS / "config.json").is_file():
        _write(
            _RUNS / "config.json",
            {
                "rule": "v0.3.7-attention-localization-v1",
                "screening": _SCREENING,
                "temperatures": list(TEMPERATURES),
                "localRadiusPx": LOCAL_RADIUS_PX,
                "probeBudget": 500,
                "receptiveFieldPx": fused_receptive_fields(),
                "selection": "Highest validation AP50-95, then AP50, then earlier step. Frozen before A1 training.",
            },
        )
    device = _device()
    manifest = json.loads(_A0_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != _FINGERPRINT:
        raise RuntimeError("The frozen manifest fingerprint changed.")
    samples = load_manifest()
    training = [sample for sample in samples if sample.get("split") == "train"]
    validation = development_samples(samples, "val", representatives_only=False)
    model = _load_model(device)
    _write(
        _RUNS / "status.json",
        {
            "phase": "v0.3.7-diagnostics",
            "pid": os.getpid(),
            "checkpoint": str(_CHECKPOINT),
            "fingerprint": _FINGERPRINT,
            "parameters": model.parameter_count(),
            "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.attention_audit",
        },
    )
    if not (_RUNS / "attention-probe.json").is_file():
        record = {
            "equations": {
                "center": "mean over heads of softmax(scores), then the expected token coordinate",
                "gradient": "d c / d s_h,j = p_h,j * (position_j - c_h) / heads",
                "levels": "stride 8, 16, 32 tokenized; stride 4 is computed and not tokenized",
                "receptiveFieldPx": fused_receptive_fields(),
            },
            "train": _attention_probe(model, _probe(training, 32), device, "train"),
            "validation": _attention_probe(model, _probe(validation, 32), device, "val"),
            "stratified": _attention_probe(model, _stratified(validation, 16), device, "stratified"),
            "small": _attention_probe(model, _small_images(validation, 32), device, "small"),
        }
        _write(_RUNS / "attention-probe.json", record)
        print(json.dumps({"probe": "attention", "valExpectation": record["validation"]["summary"]["expectationPx"], "valPeak": record["validation"]["summary"]["peakPx"]}), flush=True)
    if not (_RUNS / "baseline-reproduction.json").is_file():
        reproduced = score_samples(model, validation, device)
        delta = abs(float(reproduced["ap50"] or 0) - _PUBLISHED["ap50"])
        _write(
            _RUNS / "baseline-reproduction.json",
            {
                "checkpoint": str(_CHECKPOINT),
                "published": _PUBLISHED,
                "reproduced": {
                    "ap50": reproduced["ap50"],
                    "ap50To95": reproduced["ap50To95"],
                    "precisionAt50": reproduced["precisionAt50"],
                    "recallAt50": reproduced["recallAt50"],
                    "medianCenterPx": reproduced["medianCenterPx"],
                    "centerP90Px": reproduced["centerP90Px"],
                    "aircraftAp50": reproduced["perClass"].get("aircraft", {}).get("ap50"),
                    "falsePositive": reproduced["falsePositive"],
                    "truePositive": reproduced["truePositive"],
                },
                "ap50AbsoluteDelta": _num(delta),
                "tolerance": 0.01,
                "reproductionOk": delta <= 0.01,
            },
        )
        print(json.dumps({"reproduction": True, "ap50": reproduced["ap50"], "delta": _num(delta)}), flush=True)
    if not (_RUNS / "readout-screen.json").is_file():
        _write(_RUNS / "readout-screen.json", {"validation": _score_readouts(model, validation, device), "note": "Classification scores and box sizes stay. Only the center changes. No ground truth selects the peak."})
        print(json.dumps({"readout": "complete"}), flush=True)
    if not (_RUNS / "feature-probes.json").is_file():
        _write(_RUNS / "feature-probes.json", _feature_probes(model, manifest, training, validation, device))
        print(json.dumps({"probes": "complete"}), flush=True)
    if not (_RUNS / "gradient-interference.json").is_file():
        _write(_RUNS / "gradient-interference.json", _gradient_audit(model, manifest, device))
        print(json.dumps({"gradients": "complete"}), flush=True)
    _write(
        _RUNS / "status.json",
        {
            "phase": "v0.3.7-diagnostics-complete",
            "pid": os.getpid(),
            "fingerprint": _FINGERPRINT,
            "elapsedSeconds": _num(time.perf_counter() - started),
            "git": git_provenance(_ROOT),
            "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.attention_audit",
        },
    )
    print(json.dumps({"audit": "complete", "seconds": _num(time.perf_counter() - started)}), flush=True)


if __name__ == "__main__":
    main()
