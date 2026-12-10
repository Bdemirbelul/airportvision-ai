"""Reproduce the v0.2.5 640 px checkpoint and decompose the remaining misses.

The official loader refuses a ``0.2.5-baseline`` file. This audit checks that
refusal, then loads the state only after the tensor names and shapes match a
fresh v0.2.1 model. Oracle edits are applied to a copy of the predictions.
They are not a trained detector. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.precision_audit
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from app.research.airportvisionnet.v2.checkpoint import ARCHITECTURE, VERSION, load_checkpoint
from app.research.airportvisionnet.v2.criterion import attention_target_nll, set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.decoder import token_coordinates
from app.research.airportvisionnet.v2.geometry_audit import _apply_oracle, _rows_for_image
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _score, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.native_resolution import _load_split
from app.research.airportvisionnet.v2.precision import (
    cell_center_px,
    gaussian_target,
    lattice_bias_px,
    normalized_area,
    perfect_box_giou,
    round_trip,
)

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.6-precision-audit.json"
_PUBLISHED = _DOCS / "airportvisionnet-v0.2.5-native.json"
_CHECKPOINT = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "native" / "four-image-sigma-001-seed-4101.pt"
_SIGMA = 0.01
_SIZE = 640


def _num(value: float | None) -> float | None:
    if value is None:
        return None
    return float(f"{float(value):.6g}")


def _published() -> dict[str, object]:
    document = json.loads(_PUBLISHED.read_text(encoding="utf-8"))
    run = document["runs"]["four-image-sigma-001"]
    return {
        "ap50": run["scores"]["ap50"],
        "precisionAt50": run["scores"]["precisionAt50"],
        "recallAt50": run["scores"]["recallAt50"],
        "meanMatchedIou": run["scores"]["meanMatchedIou"],
        "coneAp50": run["scores"]["perClass"]["cone"]["ap50"],
        "counts": run["counts"],
    }


def _research_load(device: torch.device) -> tuple[AirportVisionNetV2, dict[str, object]]:
    """Load the stamped 0.2.5 baseline into the unchanged v0.2.1 module."""
    probe = AirportVisionNetV2()
    try:
        load_checkpoint(_CHECKPOINT, probe)
        refusal = None
    except ValueError as exc:
        refusal = str(exc)
    payload = torch.load(_CHECKPOINT, map_location="cpu", weights_only=False)
    if payload.get("architecture") != ARCHITECTURE or payload.get("version") != "0.2.5-baseline":
        raise RuntimeError(f"Unexpected checkpoint stamp: {payload.get('architecture')} {payload.get('version')}.")
    if payload.get("kind") != "baseline" or float(payload.get("sigma", 0)) != _SIGMA or int(payload.get("input", 0)) != _SIZE:
        raise RuntimeError("The checkpoint is not the 640 px sigma 0.01 baseline.")
    state = payload.get("state")
    if not isinstance(state, dict):
        raise RuntimeError("Checkpoint has no state.")
    fresh = AirportVisionNetV2().state_dict()
    if set(state) != set(fresh):
        raise RuntimeError("Checkpoint tensors do not match the v0.2.1 module.")
    for key, value in fresh.items():
        if tuple(state[key].shape) != tuple(value.shape):
            raise RuntimeError(f"Shape mismatch for {key}.")
    model = AirportVisionNetV2().to(device).eval()
    model.load_state_dict(state)
    return model, {
        "officialLoaderRefused": refusal is not None,
        "officialLoaderMessage": refusal,
        "libraryVersion": VERSION,
        "checkpointVersion": payload["version"],
        "parameters": model.parameter_count(),
        "sigma": payload["sigma"],
        "input": payload["input"],
    }


def _score_tensors(logits: torch.Tensor, boxes: torch.Tensor, targets: list[dict], image_size: tuple[int, int]) -> dict[str, object]:
    decoded = decode_queries({"logits": logits, "boxes": boxes}, image_size, score_threshold=0.05)
    scored = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    return {
        "ap50": _num(scored["ap50"]),
        "ap50To95": _num(scored["ap50To95"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "meanMatchedIou": _num(scored["meanMatchedIou"]),
        "decoded": int(sum(int(rows.shape[0]) for rows in decoded)),
        "perClass": {
            name: {
                "groundTruth": values["groundTruth"],
                "ap50": None if values["ap50"] is None else _num(values["ap50"]),
                "ap50To95": None if values["ap50To95"] is None else _num(values["ap50To95"]),
                "precisionAt50": None if values["precisionAt50"] is None else _num(values["precisionAt50"]),
                "recallAt50": None if values["recallAt50"] is None else _num(values["recallAt50"]),
            }
            for name, values in scored["perClass"].items()
            if values["groundTruth"]
        },
    }


def _detail_rows(
    outputs: dict[str, torch.Tensor],
    targets: list[dict],
    identities: list[dict],
    image_size: tuple[int, int],
) -> list[dict[str, object]]:
    height, width = image_size
    rows = []
    cursor = 0
    for image_index, target in enumerate(targets):
        image_rows, _pairs = _rows_for_image(outputs, target, image_index, image_size)
        count = int(target["labels"].shape[0])
        identity_rows = identities[cursor : cursor + count]
        cursor += count
        by_target = {}
        roles = supervision_roles(outputs["logits"][image_index].float(), outputs["boxes"][image_index].float(), target, image_size)
        for row_index, target_index in enumerate(roles["target_index"].tolist()):
            by_target[int(target_index)] = image_rows[row_index]
        probability = torch.softmax(outputs["logits"][image_index].float(), dim=-1)
        weights = outputs["weights"][image_index].float().mean(0)
        coordinates = outputs["coordinates"].float()
        for identity in identity_rows:
            row = by_target[int(identity["targetIndex"])]
            query = int(row["query"])
            distribution = weights[query]
            peak = int(distribution.argmax())
            peak_xy = coordinates[peak]
            truth = roles["normalized"][int(identity["targetIndex"])]
            chosen = outputs["boxes"][image_index, query].float()
            gt_cx = float(truth[0]) * width
            gt_cy = float(truth[1]) * height
            pred_cx = float(chosen[0]) * width
            pred_cy = float(chosen[1]) * height
            peak_dx = float(peak_xy[0] - truth[0]) * width
            peak_dy = float(peak_xy[1] - truth[1]) * height
            neighborhood = (coordinates - peak_xy).norm(dim=-1) > (16.0 / width)
            second = float(distribution[neighborhood].max()) if bool(neighborhood.any()) else 0.0
            no_object = float(probability[query, -1])
            confidence = float(probability[query, :-1].max())
            rows.append(
                {
                    **identity,
                    "kind": row["kind"],
                    "query": query,
                    "gtCenterPx": [_num(gt_cx), _num(gt_cy)],
                    "predCenterPx": [_num(pred_cx), _num(pred_cy)],
                    "gtWhPx": row["gtWhPx"],
                    "predWhPx": row["predWhPx"],
                    "centerDxPx": _num(pred_cx - gt_cx),
                    "centerDyPx": _num(pred_cy - gt_cy),
                    "centerPx": row["centerPx"],
                    "relativeDx": _num((pred_cx - gt_cx) / max(float(row["gtWhPx"][0]), 1e-6)),
                    "relativeDy": _num((pred_cy - gt_cy) / max(float(row["gtWhPx"][1]), 1e-6)),
                    "centerOverShortSide": row["centerOverShortSide"],
                    "widthRatio": row["widthRatio"],
                    "heightRatio": row["heightRatio"],
                    "areaRatio": _num((float(row["predWhPx"][0]) * float(row["predWhPx"][1])) / max(float(row["gtWhPx"][0]) * float(row["gtWhPx"][1]), 1e-6)),
                    "iou": row["iou"],
                    "iouWithGroundTruthSize": row["iouWithGroundTruthSize"],
                    "iouWithGroundTruthCenter": row["iouWithGroundTruthCenter"],
                    "predictedClass": row["predictedClass"],
                    "confidence": _num(confidence),
                    "noObject": _num(no_object),
                    "decoded": bool(confidence >= 0.05 and confidence >= no_object),
                    "entropyFraction": row["entropyFraction"],
                    "attentionPeakPx": [_num(float(peak_xy[0]) * width), _num(float(peak_xy[1]) * height)],
                    "attentionPeakDistancePx": _num(torch.tensor([peak_dx, peak_dy]).norm().item()),
                    "attentionCenterDistancePx": row["centerPx"],
                    "attentionSecondPeak": _num(second),
                    "multimodal": bool(second >= 0.5 * float(distribution.max())),
                    "massInside": row["massInside"],
                    "assignedIsBest": row["assignedIsBest"],
                    "bestQueryIou": row["bestQueryIou"],
                }
            )
    if cursor != len(identities):
        raise RuntimeError("Identity rows and targets describe different objects.")
    return rows


def _prediction_census(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)
    extras = 0
    unmatched = 0
    max_per_truth = 0
    for index, target in enumerate(targets):
        rows = decoded[index].detach().cpu()
        truth = target["boxes"].detach().cpu()
        if rows.numel() == 0 or truth.numel() == 0:
            unmatched += int(rows.shape[0])
            continue
        overlap = box_iou(rows[:, :4], truth)
        assigned = overlap >= 0.5
        extras += int((assigned.sum(dim=0) - 1).clamp(min=0).sum())
        max_per_truth = max(max_per_truth, int(assigned.sum(dim=0).max()))
        unmatched += int((~assigned.any(dim=1)).sum())
    return {"extraOverlaps": extras, "unmatchedDecoded": unmatched, "maxPredictionsPerTruth": max_per_truth}


def _mutate_score(decoded: list[torch.Tensor], targets: list[dict], mode: str) -> dict[str, object]:
    packed = []
    for rows, target in zip(decoded, targets, strict=True):
        rows = rows.detach().cpu().clone()
        truth = target["boxes"].detach().cpu()
        if rows.numel() and truth.numel():
            overlap = box_iou(rows[:, :4], truth)
            best_iou, best_truth = overlap.max(dim=1)
            matched = best_iou >= 0.5
            if mode == "rankMatchedFirst":
                rows[:, 4] = torch.where(matched, torch.full_like(rows[:, 4], 0.99), torch.full_like(rows[:, 4], 0.01))
            elif mode == "dropDuplicates":
                keep = torch.ones(rows.shape[0], dtype=torch.bool)
                winners: dict[int, int] = {}
                order = rows[:, 4].argsort(descending=True)
                for index in order.tolist():
                    if not bool(matched[index]):
                        continue
                    truth_index = int(best_truth[index])
                    if truth_index in winners:
                        keep[index] = False
                    else:
                        winners[truth_index] = index
                rows = rows[keep]
            elif mode == "dropUnmatched":
                rows = rows[matched]
            else:
                raise ValueError(mode)
        packed.append(_pack(rows))
    scored = summarize_detections(packed, [_truth(target) for target in targets], _NAMES)
    return {
        "ap50": _num(scored["ap50"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "meanMatchedIou": _num(scored["meanMatchedIou"]),
        "note": "Oracle edit of saved decoded boxes. Not a trained detector.",
    }


def _coordinate_audit(targets: list[dict], identities: list[dict]) -> dict[str, object]:
    widths = (0.5, 1.0, 2.0, 3.0, 4.0, 8.0)
    cases = []
    for box_w in widths:
        for box_h, name in ((box_w, "square"), (box_w * 4, "horizontal"), (box_w / 4, "vertical")):
            for center in ((320.0, 320.0), (4.0, 4.0), (8.0, 320.0), (0.25, 320.0), (639.5, 639.5)):
                x1, y1 = center[0] - box_w / 2, center[1] - box_h / 2
                x2, y2 = center[0] + box_w / 2, center[1] + box_h / 2
                original = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float64)
                restored = round_trip(original, _SIZE, _SIZE)
                cases.append(
                    {
                        "shape": name,
                        "wh": [box_w, box_h],
                        "center": list(center),
                        "maxAbsPx": _num(float((restored - original).abs().max())),
                    }
                )
    real = []
    max_real = 0.0
    clamp_delta = 0.0
    for target in targets:
        boxes = target["boxes"].detach().double().cpu()
        restored = round_trip(boxes, _SIZE, _SIZE)
        delta = float((restored - boxes).abs().max()) if boxes.numel() else 0.0
        max_real = max(max_real, delta)
        normalized = xyxy_to_cxcywh(boxes, _SIZE, _SIZE)
        clamp_delta = max(clamp_delta, float((normalized.clamp(0, 1) - normalized).abs().max()))
    stride8 = token_coordinates(80, 80, torch.device("cpu"), torch.float64)
    stride16 = token_coordinates(40, 40, torch.device("cpu"), torch.float64)
    stride32 = token_coordinates(20, 20, torch.device("cpu"), torch.float64)
    coordinates = torch.cat((stride8, stride16, stride32), dim=0)
    cell0 = cell_center_px(0, 80, _SIZE)
    # Pixel 4 is a stride-8 center. Pixel 6 sits halfway between that center and the stride-16 center at pixel 8.
    centers = torch.tensor([[cell0 / _SIZE, 0.5], [6.0 / _SIZE, 0.5]], dtype=torch.float64)
    biases = {}
    for sigma in (0.01, 0.0075, 0.005, 0.0025):
        error = lattice_bias_px(centers, coordinates, sigma, _SIZE)
        target = gaussian_target(coordinates, centers[:1], sigma)
        biases[f"{sigma:.4f}"] = {
            "onCellPx": _num(float(error[0])),
            "betweenCellsPx": _num(float(error[1])),
            "peakMassOnCell": _num(float(target.max())),
            "entropy": _num(float(-(target * target.clamp(min=1e-12).log()).sum())),
        }
    areas = []
    for identity in identities:
        area = normalized_area(identity["sourceWh"][0], identity["sourceWh"][1], _SIZE)
        loss = perfect_box_giou(identity["sourceWh"][0], identity["sourceWh"][1], _SIZE)
        areas.append({"wh": identity["sourceWh"], "normalizedArea": _num(area), "perfectGiouLoss": _num(loss), "belowClamp": area < 1.0e-6})
    return {
        "syntheticMaxAbsPx": _num(max(row["maxAbsPx"] for row in cases)),
        "realBoxMaxAbsPx": _num(max_real),
        "lossClampMaxAbs": _num(clamp_delta),
        "stride8Cell0Px": _num(cell0),
        "coordinateMatchesCellCenter": abs(float(stride8[0, 0]) * _SIZE - cell0) < 1e-9,
        "gaussianLattice": biases,
        "perfectGiouByObject": areas,
        "perfectGiouAbove1e-4": sum(1 for row in areas if row["perfectGiouLoss"] > 1e-4),
        "syntheticCases": len(cases),
    }


def _object_gradients(outputs: dict[str, torch.Tensor], targets: list[dict], identities: list[dict], image_size: tuple[int, int]) -> dict[str, object]:
    height, width = image_size
    groups = {"narrow": [], "wide": []}
    epsilon = 1.0 / width
    for image_index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][image_index].float(), outputs["boxes"][image_index].float(), target, image_size)
        query_index = roles["query_index"]
        truth = roles["normalized"][roles["target_index"]].detach()
        chosen = outputs["boxes"][image_index, query_index].float().detach().requires_grad_(True)
        l1 = (chosen - truth).abs().sum(-1)
        overlap = giou_loss(cxcywh_to_xyxy(chosen, 1, 1), cxcywh_to_xyxy(truth, 1, 1))
        objective = (5.0 * l1 + 2.0 * overlap).sum()
        geometry_grad = torch.autograd.grad(objective, chosen, retain_graph=True)[0]
        relative_x = (chosen[:, 0] - truth[:, 0]) / truth[:, 2].clamp(min=epsilon)
        relative_y = (chosen[:, 1] - truth[:, 1]) / truth[:, 3].clamp(min=epsilon)
        huber_x = torch.where(relative_x.abs() <= 1, 0.5 * relative_x.square(), relative_x.abs() - 0.5)
        huber_y = torch.where(relative_y.abs() <= 1, 0.5 * relative_y.square(), relative_y.abs() - 0.5)
        relative_grad = torch.autograd.grad((huber_x + huber_y).sum(), chosen)[0]
        image_identities = [row for row in identities if row["image"] == image_index]
        order = roles["target_index"].tolist()
        for row_index, target_index in enumerate(order):
            identity = image_identities[int(target_index)]
            groups[identity["bin"]].append(
                {
                    "l1": float(l1[row_index].detach()),
                    "giou": float(overlap[row_index].detach()),
                    "centerGrad": float(geometry_grad[row_index, :2].norm()),
                    "sizeGrad": float(geometry_grad[row_index, 2:].norm()),
                    "relativeCenterGrad": float(relative_grad[row_index, :2].norm()),
                    "widthPx": identity["sourceWh"][0],
                }
            )
    summary = {}
    for name, rows in groups.items():
        def _median(key: str, members: list[dict] = rows) -> float:
            values = sorted(member[key] for member in members)
            return _num(values[len(values) // 2])

        summary[name] = {
            "count": len(rows),
            "medianL1": _median("l1"),
            "medianGiou": _median("giou"),
            "medianCenterGrad": _median("centerGrad"),
            "medianSizeGrad": _median("sizeGrad"),
            "medianRelativeCenterGrad": _median("relativeCenterGrad"),
        }
    return {"epsilonNormalized": _num(epsilon), "huberDelta": 1.0, "bins": summary}


def _parameter_gradients(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.train()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    if images.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(images.device)
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        features = model.encoder(images)
    if images.device.type == "cuda":
        torch.cuda.synchronize()
    encoder_s = time.perf_counter() - started
    started = time.perf_counter()
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        detected = model.decoder(features)
    if images.device.type == "cuda":
        torch.cuda.synchronize()
    decoder_s = time.perf_counter() - started
    outputs = {"logits": detected["logits"], "boxes": detected["boxes"], "weights": detected["weights"], "coordinates": detected["coordinates"]}
    started = time.perf_counter()
    loss = set_criterion(outputs, targets, (height, width), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
    if images.device.type == "cuda":
        torch.cuda.synchronize()
    loss_s = time.perf_counter() - started
    started = time.perf_counter()
    loss.total.backward()
    if images.device.type == "cuda":
        torch.cuda.synchronize()
    backward_s = time.perf_counter() - started
    groups = {"encoder": 0.0, "attention": 0.0, "boxHead": 0.0, "classHead": 0.0, "other": 0.0}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        norm = float(parameter.grad.detach().float().norm())
        if name.startswith("encoder."):
            groups["encoder"] += norm
        elif "box_head" in name:
            groups["boxHead"] += norm
        elif "class_head" in name:
            groups["classHead"] += norm
        elif "cross_attn" in name or "query_embed" in name or "project" in name:
            groups["attention"] += norm
        else:
            groups["other"] += norm
    peak = int(torch.cuda.max_memory_allocated(images.device)) if images.device.type == "cuda" else 0
    reserved = int(torch.cuda.max_memory_reserved(images.device)) if images.device.type == "cuda" else 0
    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "loss": {
            "total": _num(float(loss.total.detach())),
            "classification": _num(float(loss.classification.detach())),
            "boxL1": _num(float(loss.box_l1.detach())),
            "weightedL1": _num(float(5.0 * loss.box_l1.detach())),
            "giou": _num(float(loss.giou.detach())),
            "weightedGiou": _num(float(2.0 * loss.giou.detach())),
            "attention": _num(float(loss.attention.detach())),
        },
        "gradientNorms": {key: _num(value) for key, value in groups.items()},
        "seconds": {
            "encoder": _num(encoder_s),
            "decoder": _num(decoder_s),
            "loss": _num(loss_s),
            "backward": _num(backward_s),
        },
        "peakAllocatedBytes": peak,
        "peakReservedBytes": reserved,
        "finite": bool(torch.isfinite(loss.total.detach())),
    }


def _attention_targets(outputs: dict[str, torch.Tensor], targets: list[dict], identities: list[dict], image_size: tuple[int, int]) -> dict[str, object]:
    height, width = image_size
    coordinates = outputs["coordinates"].float()
    collected = []
    nll_parts = []
    for image_index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][image_index].float(), outputs["boxes"][image_index].float(), target, image_size)
        centers = roles["normalized"][roles["target_index"], :2].detach()
        for sigma in (0.01, 0.0075, 0.005):
            bias = lattice_bias_px(centers, coordinates, sigma, width)
            target_map = gaussian_target(coordinates, centers, sigma)
            weights = outputs["weights"][image_index].float().mean(0)[roles["query_index"]]
            nll = attention_target_nll(weights, coordinates, centers, sigma=sigma)
            if sigma == _SIGMA:
                nll_parts.append(float(nll.detach()))
            collected.append((sigma, bias, target_map, centers, weights))
    by_sigma: dict[str, dict[str, object]] = {}
    for sigma in (0.01, 0.0075, 0.005):
        rows = [item for item in collected if item[0] == sigma]
        bias = torch.cat([item[1] for item in rows])
        mass = []
        for _sigma, _bias, target_map, centers, weights in rows:
            distance = (coordinates.unsqueeze(0) - centers.unsqueeze(1)).norm(dim=-1)
            near = distance <= (8.0 / width)
            mass.append((target_map * near).sum(-1))
        near_mass = torch.cat(mass)
        by_sigma[f"{sigma:.4f}"] = {
            "medianLatticeBiasPx": _num(float(bias.median())),
            "maxLatticeBiasPx": _num(float(bias.max())),
            "medianTargetMassWithin8Px": _num(float(near_mass.median())),
        }
    return {"bySigma": by_sigma, "trainedAttentionNll": _num(sum(nll_parts) / max(len(nll_parts), 1))}


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    model, loaded = _research_load(device)
    reproduced = _score(model, images, targets)
    counts = _counts(model, images, targets)
    published = _published()
    reproduction_gap = abs(float(reproduced["ap50"]) - float(published["ap50"]))
    with torch.no_grad():
        outputs = model(images)
    image_size = (_SIZE, _SIZE)
    rows = _detail_rows(outputs, targets, identities, image_size)
    pairs = []
    for image_index, target in enumerate(targets):
        _image_rows, pair = _rows_for_image(outputs, target, image_index, image_size)
        pairs.append(pair)
    oracles = {}
    for mode in ("groundTruthCenter", "groundTruthSize", "groundTruthGeometry", "groundTruthClass", "groundTruthDetection"):
        logits, boxes = _apply_oracle(outputs, targets, pairs, image_size, mode)
        oracles[mode] = _score_tensors(logits, boxes, targets, image_size)
        oracles[mode]["oracle"] = True
    with torch.no_grad():
        decoded = decode_queries(outputs, image_size, score_threshold=0.05)
    for mode in ("rankMatchedFirst", "dropDuplicates", "dropUnmatched"):
        oracles[mode] = _mutate_score(decoded, targets, mode)
    coordinate = _coordinate_audit(targets, identities)
    gradients = _object_gradients(outputs, targets, identities, image_size)
    profile = _parameter_gradients(model, images, targets)
    attention = _attention_targets(outputs, targets, identities, image_size)
    below = [row for row in rows if float(row["iou"]) < 0.5]
    record = {
        "load": loaded,
        "published": published,
        "reproduced": reproduced,
        "reproducedCounts": counts,
        "reproductionAbsGap": _num(reproduction_gap),
        "reproductionMatches": reproduction_gap < 1.0e-4,
        "census": _prediction_census(model, images, targets),
        "oracles": oracles,
        "coordinate": coordinate,
        "gradients": gradients,
        "profile": profile,
        "attention": attention,
        "objects": rows,
        "below50": len(below),
        "kinds": {},
    }
    for row in rows:
        record["kinds"][row["kind"]] = record["kinds"].get(row["kind"], 0) + 1
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)
    print(json.dumps({
        "wrote": str(_RECORD),
        "reproductionMatches": record["reproductionMatches"],
        "ap50": reproduced["ap50"],
        "gap": record["reproductionAbsGap"],
        "below50": len(below),
        "kinds": record["kinds"],
        "oracleAp50": {name: row["ap50"] for name, row in oracles.items()},
    }), flush=True)


if __name__ == "__main__":
    main()
