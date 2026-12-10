"""Staged geometry optimization from the v0.2.5 640 px checkpoint.

The source checkpoint stores weights only. These runs are warm-start fine-tunes
with a fresh AdamW, not an exact resume. The extra budget is 100 steps, the
length of the last logged stretch of the control, during which the loss fell
from 5.135 to 4.384 and attention NLL only from 3.454 to 3.228.

Readout names are fixed before any of them is scored. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.staged_geometry
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.checkpoint import ARCHITECTURE, VERSION, load_checkpoint
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _score, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.native_resolution import _latency, _load_split
from app.research.airportvisionnet.v2.precision import (
    attention_expectation,
    attention_power,
    mode_local_expectation,
    ramp_weight,
)
from app.research.airportvisionnet.v2.stability import _write_attention

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.7-staged.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "staged-geometry"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.7-overlays"
_HEATMAPS = _DOCS / "airportvisionnet-v0.2.7-attention"
_CHECKPOINT = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "native" / "four-image-sigma-001-seed-4101.pt"
_SIZE = 640
_SIGMA = 0.01
_EXTRA_STEPS = 100
_RAMP_STEPS = 40
_ATTENTION_MARGIN = 1.0
_READOUTS = ("expectation", "argmax", "power-2", "power-4", "local-8", "local-16")
_COARSE = ((0, 2, "cone"), (0, 4, "aircraft"), (0, 11, "worker"))
_FRACTIONS = (0.10, 0.25)


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _load(device: torch.device) -> tuple[AirportVisionNetV2, dict[str, object], dict[str, torch.Tensor]]:
    probe = AirportVisionNetV2()
    try:
        load_checkpoint(_CHECKPOINT, probe)
        refusal = None
    except ValueError as exc:
        refusal = str(exc)
    payload = torch.load(_CHECKPOINT, map_location="cpu", weights_only=False)
    if payload.get("architecture") != ARCHITECTURE or payload.get("version") != "0.2.5-baseline":
        raise RuntimeError(f"Unexpected checkpoint stamp: {payload.get('version')}.")
    if float(payload.get("sigma", 0)) != _SIGMA or int(payload.get("input", 0)) != _SIZE:
        raise RuntimeError("The checkpoint is not the 640 px sigma 0.01 baseline.")
    state = payload["state"]
    model = AirportVisionNetV2().to(device).eval()
    model.load_state_dict(state)
    inventory = {
        "officialLoaderRefused": refusal is not None,
        "officialLoaderMessage": refusal,
        "libraryVersion": VERSION,
        "keys": sorted(payload.keys()),
        "hasOptimizer": "optimizer" in payload,
        "hasScheduler": "scheduler" in payload,
        "hasScaler": "scaler" in payload or "amp" in payload,
        "hasStep": "step" in payload,
        "hasRng": "rng" in payload or "torchRng" in payload,
        "continuation": "warm-start fine-tune with a fresh AdamW" if "optimizer" not in payload else "exact resume",
        "parameters": model.parameter_count(),
    }
    return model, inventory, {key: value.detach().cpu().clone() for key, value in state.items()}


def _distribution(weights: torch.Tensor) -> torch.Tensor:
    return weights.float().mean(dim=0)


def _readout_centers(kind: str, distribution: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
    if kind == "expectation":
        return attention_expectation(distribution, coordinates)
    if kind == "argmax":
        return coordinates[distribution.argmax(dim=-1)]
    if kind.startswith("power-"):
        return attention_expectation(attention_power(distribution, float(kind.split("-")[1])), coordinates)
    if kind.startswith("local-"):
        return mode_local_expectation(distribution, coordinates, float(kind.split("-")[1]), _SIZE)
    raise ValueError(kind)


def _score_boxes(logits: torch.Tensor, boxes: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    decoded = decode_queries({"logits": logits, "boxes": boxes}, (_SIZE, _SIZE), score_threshold=0.05)
    scored = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    return {
        "ap50": _num(float(scored["ap50"])),
        "ap50To95": _num(float(scored["ap50To95"])),
        "precisionAt50": _num(float(scored["precisionAt50"])),
        "recallAt50": _num(float(scored["recallAt50"])),
        "decoded": int(sum(int(rows.shape[0]) for rows in decoded)),
        "perClass": {
            name: {"ap50": _num(float(values["ap50"])) if values["ap50"] is not None else None, "recallAt50": _num(float(values["recallAt50"])) if values["recallAt50"] is not None else None}
            for name, values in scored["perClass"].items()
            if values["groundTruth"]
        },
        "decodedRows": decoded,
    }


def _attention_report(outputs: dict[str, torch.Tensor], targets: list[dict], identities: list[dict]) -> list[dict[str, object]]:
    coordinates = outputs["coordinates"].float()
    rows = []
    cursor = 0
    for image_index, target in enumerate(targets):
        count = int(target["labels"].shape[0])
        identity_rows = identities[cursor : cursor + count]
        cursor += count
        roles = supervision_roles(outputs["logits"][image_index].float(), outputs["boxes"][image_index].float(), target, (_SIZE, _SIZE))
        distribution = _distribution(outputs["weights"][image_index])
        by_target = {int(target_index): row_index for row_index, target_index in enumerate(roles["target_index"].tolist())}
        for identity in identity_rows:
            row_index = by_target[int(identity["targetIndex"])]
            query = int(roles["query_index"][row_index])
            weights = distribution[query]
            truth = roles["normalized"][int(identity["targetIndex"])]
            mean = attention_expectation(weights.unsqueeze(0), coordinates)[0]
            peak = int(weights.argmax())
            mode = coordinates[peak]
            centered = coordinates - mean
            variance = (weights.unsqueeze(-1) * centered.square()).sum(0)
            covariance = (weights * centered[:, 0] * centered[:, 1]).sum()
            second_mask = (coordinates - mode).norm(dim=-1) * _SIZE > 16
            second = float(weights[second_mask].max()) if bool(second_mask.any()) else 0.0
            entropy = float(-(weights * weights.clamp(min=1e-12).log()).sum())
            radii = {}
            for radius in (8, 16, 32, 64):
                inside = (coordinates - mode).norm(dim=-1) * _SIZE <= radius
                outside = weights[~inside].sum()
                kept = weights * inside.to(weights.dtype)
                if float(kept.sum()) > 0:
                    local_mean = attention_expectation((kept / kept.sum()).unsqueeze(0), coordinates)[0]
                    shift = float((mean - local_mean).norm() * _SIZE)
                else:
                    shift = None
                radii[str(radius)] = {"massOutside": _num(float(outside)), "tailShiftPx": None if shift is None else _num(shift)}
            rows.append(
                {
                    "image": identity["image"],
                    "targetIndex": identity["targetIndex"],
                    "className": identity["className"],
                    "bin": identity["bin"],
                    "query": query,
                    "entropy": _num(entropy),
                    "variancePx": [_num(float(variance[0]) * _SIZE * _SIZE), _num(float(variance[1]) * _SIZE * _SIZE)],
                    "covariancePx": _num(float(covariance) * _SIZE * _SIZE),
                    "modeDistancePx": _num(float((mode - truth[:2]).norm() * _SIZE)),
                    "meanDistancePx": _num(float((mean - truth[:2]).norm() * _SIZE)),
                    "modeMeanGapPx": _num(float((mean - mode).norm() * _SIZE)),
                    "secondPeak": _num(second),
                    "multimodal": bool(second >= 0.5 * float(weights.max())),
                "radii": radii,
            }
            )
    return rows


def _heatmaps(model: AirportVisionNetV2, images: torch.Tensor, outputs: dict[str, torch.Tensor], targets: list[dict]) -> None:
    _HEATMAPS.mkdir(parents=True, exist_ok=True)
    coordinates = outputs["coordinates"].float()
    for image_index, target_index, _name in _COARSE:
        roles = supervision_roles(outputs["logits"][image_index].float(), outputs["boxes"][image_index].float(), targets[image_index], (_SIZE, _SIZE))
        match = (roles["target_index"] == target_index).nonzero(as_tuple=False)
        query = int(roles["query_index"][int(match[0])])
        weights = _distribution(outputs["weights"][image_index])[query].detach().cpu().numpy()
        xy = coordinates.detach().cpu().numpy()
        canvas = np.zeros((80, 80), dtype=np.float32)
        ix = np.clip((xy[:, 0] * 79).astype(np.int64), 0, 79)
        iy = np.clip((xy[:, 1] * 79).astype(np.int64), 0, 79)
        np.add.at(canvas, (iy, ix), weights)
        canvas = canvas / max(float(canvas.max()), 1e-8)
        color = cv2.applyColorMap((canvas * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)
        color = cv2.resize(color, (_SIZE, _SIZE), interpolation=cv2.INTER_NEAREST)
        rgb = (images[image_index].detach().float().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        mixed = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, color, 0.45, 0)
        cv2.imwrite(str(_HEATMAPS / f"image{image_index}-target{target_index}-query{query}.jpg"), mixed)


def _group_parameters(model: AirportVisionNetV2) -> dict[str, list[torch.nn.Parameter]]:
    groups = {"encoder": [], "attention": [], "boxHead": [], "classHead": [], "query": []}
    for name, parameter in model.named_parameters():
        if name.startswith("encoder."):
            groups["encoder"].append(parameter)
        elif "box_head" in name:
            groups["boxHead"].append(parameter)
        elif "class_head" in name:
            groups["classHead"].append(parameter)
        elif "query_embed" in name:
            groups["query"].append(parameter)
        elif "cross_attn" in name or name.startswith("decoder.project"):
            groups["attention"].append(parameter)
    return groups


def _flat(loss: torch.Tensor, parameters: list[torch.nn.Parameter]) -> torch.Tensor:
    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    pieces = []
    for parameter, gradient in zip(parameters, gradients, strict=True):
        pieces.append(torch.zeros_like(parameter).reshape(-1) if gradient is None else gradient.detach().reshape(-1))
    return torch.cat(pieces)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    denom = float(left.norm() * right.norm())
    if denom == 0:
        return 0.0
    return _num(float(torch.dot(left, right) / denom))


def _gradients(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.train()
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(
        outputs,
        targets,
        (_SIZE, _SIZE),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=_SIGMA,
        relative_center_weight=1.0,
        auxiliary_log_size_weight=1.0,
    )
    original = loss.classification + 5.0 * loss.box_l1 + 2.0 * loss.giou + loss.attention
    groups = _group_parameters(model)
    original_flat = {name: _flat(original, parameters) for name, parameters in groups.items()}
    relative_flat = {name: _flat(loss.relative, parameters) for name, parameters in groups.items()}
    log_flat = {name: _flat(loss.log_size, parameters) for name, parameters in groups.items()}
    base = float(original_flat["attention"].norm())
    relative_norm = float(relative_flat["attention"].norm())
    log_norm = float(log_flat["attention"].norm())
    center_weights = [_num(fraction * base / max(relative_norm, 1e-12)) for fraction in _FRACTIONS]
    size_weight = _num(0.10 * base / max(log_norm, 1e-12))
    model.zero_grad(set_to_none=True)
    model.eval()
    return {
        "scalar": {
            "original": _num(float(original.detach())),
            "relative": _num(float(loss.relative.detach())),
            "logSize": _num(float(loss.log_size.detach())),
            "classification": _num(float(loss.classification.detach())),
            "weightedL1": _num(float(5.0 * loss.box_l1.detach())),
            "weightedGiou": _num(float(2.0 * loss.giou.detach())),
            "attention": _num(float(loss.attention.detach())),
        },
        "norms": {
            name: {
                "original": _num(float(original_flat[name].norm())),
                "relative": _num(float(relative_flat[name].norm())),
                "logSize": _num(float(log_flat[name].norm())),
            }
            for name in groups
        },
        "cosine": {
            name: {
                "relative": _cosine(original_flat[name], relative_flat[name]),
                "logSize": _cosine(original_flat[name], log_flat[name]),
            }
            for name in groups
        },
        "centerWeights": {"fraction10": center_weights[0], "fraction25": center_weights[1]},
        "logSizeWeight": size_weight,
        "rule": "Auxiliary weight = fraction * ||original attention grad|| / ||auxiliary attention grad||.",
    }


def _blank_and_flip(model: AirportVisionNetV2, image: torch.Tensor, kind: str) -> dict[str, float]:
    def _centers(batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = model(batch)
        distribution = _distribution(outputs["weights"][0])
        return _readout_centers(kind, distribution, outputs["coordinates"].float())

    real = _centers(image.unsqueeze(0))
    blank = _centers(torch.zeros_like(image).unsqueeze(0))
    flipped = _centers(image.unsqueeze(0).flip(-1))
    flipped = flipped.clone()
    flipped[:, 0] = 1.0 - flipped[:, 0]
    return {
        "blankL1": _num(float((real - blank).abs().mean())),
        "flipCenterPx": _num(float((real - flipped).norm(dim=-1).mean() * _SIZE)),
    }


def _readouts(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], identities: list[dict]) -> list[dict[str, object]]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    coordinates = outputs["coordinates"].float()
    results = []
    for kind in _READOUTS:
        boxes = outputs["boxes"].float().clone()
        started = time.perf_counter()
        for _repeat in range(20):
            for image_index in range(images.shape[0]):
                distribution = _distribution(outputs["weights"][image_index])
                boxes[image_index, :, :2] = _readout_centers(kind, distribution, coordinates)
        readout_ms = (time.perf_counter() - started) / 20 * 1000
        scored = _score_boxes(outputs["logits"], boxes, targets)
        decoded = scored.pop("decodedRows")
        roles_rows = []
        for image_index, target in enumerate(targets):
            roles = supervision_roles(outputs["logits"][image_index].float(), boxes[image_index], target, (_SIZE, _SIZE))
            truth = roles["normalized"][roles["target_index"]]
            chosen = boxes[image_index, roles["query_index"]]
            center_px = (chosen[:, :2] - truth[:, :2]).norm(dim=-1) * _SIZE
            for row_index, target_index in enumerate(roles["target_index"].tolist()):
                identity = next(row for row in identities if row["image"] == image_index and row["targetIndex"] == int(target_index))
                roles_rows.append({"bin": identity["bin"], "image": image_index, "targetIndex": int(target_index), "centerPx": float(center_px[row_index]), "className": identity["className"]})
        narrow = [row for row in roles_rows if row["bin"] == "narrow"]
        wide = [row for row in roles_rows if row["bin"] == "wide"]
        coarse = []
        for image_index, target_index, class_name in _COARSE:
            match = next(row for row in roles_rows if row["image"] == image_index and row["targetIndex"] == target_index)
            coarse.append({"image": image_index, "targetIndex": target_index, "className": class_name, "centerPx": _num(match["centerPx"])})
        visual = _blank_and_flip(model, images[0], kind)
        forward_ms = _latency(model, images)
        results.append(
            {
                "kind": kind,
                "scores": {key: value for key, value in scored.items() if key != "decodedRows"},
                "narrowRecall50": _num(sum(row["centerPx"] >= 0 and True for row in narrow) and 0),
                "narrowMedianCenterPx": _num(sorted(row["centerPx"] for row in narrow)[len(narrow) // 2]),
                "wideMedianCenterPx": _num(sorted(row["centerPx"] for row in wide)[len(wide) // 2]),
                "coarse": coarse,
                "visual": visual,
                "readoutMs": _num(readout_ms),
                "forwardMs": forward_ms,
                "decoded": scored["decoded"],
            }
        )
        _ = decoded
    # Recompute narrow recall properly from IoU, not from the placeholder above.
    with torch.no_grad():
        outputs = model(images)
    coordinates = outputs["coordinates"].float()
    for result in results:
        boxes = outputs["boxes"].float().clone()
        for image_index in range(images.shape[0]):
            boxes[image_index, :, :2] = _readout_centers(result["kind"], _distribution(outputs["weights"][image_index]), coordinates)
        narrow_hits = []
        wide_hits = []
        for image_index, target in enumerate(targets):
            roles = supervision_roles(outputs["logits"][image_index].float(), boxes[image_index], target, (_SIZE, _SIZE))
            chosen = boxes[image_index, roles["query_index"]]
            truth = roles["normalized"][roles["target_index"]]
            paired = box_iou(cxcywh_to_xyxy(chosen, _SIZE, _SIZE), cxcywh_to_xyxy(truth, _SIZE, _SIZE)).diag()
            for row_index, target_index in enumerate(roles["target_index"].tolist()):
                identity = next(row for row in identities if row["image"] == image_index and row["targetIndex"] == int(target_index))
                hit = float(paired[row_index]) >= 0.5
                (narrow_hits if identity["bin"] == "narrow" else wide_hits).append(hit)
        result["narrowRecall50"] = _num(sum(narrow_hits) / len(narrow_hits))
        result["wideRecall50"] = _num(sum(wide_hits) / len(wide_hits))
        result["scores"].pop("decodedRows", None)
    return results


def _restore(model: AirportVisionNetV2, state: dict[str, torch.Tensor], device: torch.device) -> None:
    model.load_state_dict({key: value.to(device) for key, value in state.items()})


def _finetune(
    name: str,
    center_target: float,
    size_target: float,
    steps: int,
    stage2: int | None,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
    model: AirportVisionNetV2,
    state: dict[str, torch.Tensor] | None,
    control_attention: dict[int, float] | None,
) -> dict[str, object]:
    torch.manual_seed(4101)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(4101)
        torch.cuda.reset_peak_memory_stats(device)
    if state is None:
        model = AirportVisionNetV2().to(device)
    else:
        _restore(model, state, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    trace = []
    stopped = None
    started = time.perf_counter()
    for step in range(steps):
        if stage2 is None:
            center_weight = ramp_weight(step, 0, _RAMP_STEPS, center_target)
            size_weight = ramp_weight(step, 0, _RAMP_STEPS, size_target)
        else:
            center_weight = 0.0 if step < stage2 else ramp_weight(step, stage2, _RAMP_STEPS, center_target)
            size_weight = 0.0 if step < stage2 else ramp_weight(step, stage2, _RAMP_STEPS, size_target)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(images)
        loss = set_criterion(
            outputs,
            targets,
            (_SIZE, _SIZE),
            background_norm="matched",
            attention_weight=1.0,
            attention_sigma=_SIGMA,
            relative_center_weight=center_weight,
            auxiliary_log_size_weight=size_weight,
        )
        if not torch.isfinite(loss.total):
            stopped = "nonfinite"
            break
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 20 == 0 or step == steps - 1:
            row = {
                "step": step,
                "loss": _num(float(loss.total.detach())),
                "attention": _num(float(loss.attention.detach())),
                "relative": _num(float(loss.relative.detach())),
                "logSize": _num(float(loss.log_size.detach())),
                "centerWeight": _num(center_weight),
                "sizeWeight": _num(size_weight),
            }
            trace.append(row)
            print(json.dumps({"train": name, **row}), flush=True)
            if control_attention is not None and step in control_attention and row["attention"] > control_attention[step] + _ATTENTION_MARGIN:
                stopped = f"attention nll exceeded the continuation control by more than {_ATTENTION_MARGIN}"
                break
    seconds = time.perf_counter() - started
    scored = _score(model, images, targets)
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
    summary = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    scored["ap50To95"] = _num(float(summary["ap50To95"]))
    if identities:
        for index, target in enumerate(targets):
            _overlay(images[index], target, decoded[index].detach().cpu(), _OVERLAYS / f"{name}-boxes-image{index}.jpg")
            _write_attention(
                _OVERLAYS / f"{name}-attention-image{index}.jpg",
                images[index],
                {**outputs, "logits": outputs["logits"][index : index + 1], "boxes": outputs["boxes"][index : index + 1], "weights": outputs["weights"][index : index + 1]},
                target,
            )
    path = _RUNS / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": ARCHITECTURE,
            "version": "0.2.7-staged",
            "name": name,
            "completedSteps": 0 if not trace else int(trace[-1]["step"]) + 1,
            "centerTarget": center_target,
            "sizeTarget": size_target,
            "stage2": stage2,
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
            "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
        path,
    )
    return {
        "name": name,
        "centerTarget": center_target,
        "sizeTarget": size_target,
        "stage2": stage2,
        "stepsRequested": steps,
        "stopped": stopped,
        "seconds": _num(seconds),
        "latencyMs": _latency(model, images),
        "peakAllocatedBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "peakReservedBytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else 0,
        "parameters": model.parameter_count(),
        "trace": trace,
        "scores": scored,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    record: dict[str, object] = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.is_file() else {}
    model, inventory, state = _load(device)
    if "reproduction" not in record:
        reproduced = _score(model, images, targets)
        record["inventory"] = inventory
        record["reproduction"] = reproduced
        record["reproductionMatches"] = abs(float(reproduced["ap50"]) - 0.605524) < 1e-4
        record["budget"] = {
            "extraSteps": _EXTRA_STEPS,
            "rampSteps": _RAMP_STEPS,
            "reason": "The control loss fell from 5.135 at step 200 to 4.384 at step 299, while attention NLL fell only from 3.454 to 3.228. One hundred further steps match that last logged stretch.",
            "readouts": list(_READOUTS),
        }
        _save(record)
        print(json.dumps({"reproduction": reproduced["ap50"], "matches": record["reproductionMatches"], "continuation": inventory["continuation"]}), flush=True)
        if not record["reproductionMatches"]:
            raise RuntimeError("The checkpoint did not reproduce AP50 0.605524.")
    if "attention" not in record:
        with torch.no_grad():
            outputs = model(images)
        rows = _attention_report(outputs, targets, identities)
        _heatmaps(model, images, outputs, targets)
        record["attention"] = rows
        _save(record)
        print(json.dumps({"attentionRows": len(rows)}), flush=True)
    if "readouts" not in record:
        record["readoutMatrix"] = list(_READOUTS)
        _save(record)
        record["readouts"] = _readouts(model, images, targets, identities)
        _save(record)
        print(json.dumps({"readouts": [{row["kind"]: row["scores"]["ap50"]} for row in record["readouts"]]}), flush=True)
    if "gradients" not in record:
        record["gradients"] = _gradients(model, images, targets)
        _save(record)
        print(json.dumps({"gradients": record["gradients"]["centerWeights"], "log": record["gradients"]["logSizeWeight"]}), flush=True)
    runs = record.setdefault("runs", {})
    weights = record["gradients"]
    plan = [
        ("E0-continuation", 0.0, 0.0, None),
        ("E1-center-10", float(weights["centerWeights"]["fraction10"]), 0.0, None),
        ("E2-center-25", float(weights["centerWeights"]["fraction25"]), 0.0, None),
        ("E3-log-size", 0.0, float(weights["logSizeWeight"]), None),
    ]
    control_attention: dict[int, float] | None = None
    for name, center_target, size_target, stage2 in plan:
        if name in runs:
            if name == "E0-continuation":
                control_attention = {int(row["step"]): float(row["attention"]) for row in runs[name]["trace"]}
            continue
        print(json.dumps({"start": name, "center": center_target, "size": size_target}), flush=True)
        result = _finetune(name, center_target, size_target, _EXTRA_STEPS, stage2, images, targets, identities, device, model, state, control_attention)
        runs[name] = result
        record["runs"] = runs
        _save(record)
        print(json.dumps({"done": name, "ap50": result["scores"]["ap50"], "stopped": result["stopped"]}), flush=True)
        if name == "E0-continuation":
            control_attention = {int(row["step"]): float(row["attention"]) for row in result["trace"]}
    e0 = float(runs["E0-continuation"]["scores"]["ap50"])
    center_name = max(("E1-center-10", "E2-center-25"), key=lambda key: float(runs[key]["scores"]["ap50"]))
    center_gain = float(runs[center_name]["scores"]["ap50"]) > e0 + 0.01
    size_gain = float(runs["E3-log-size"]["scores"]["ap50"]) > e0 + 0.01
    if center_gain and size_gain and "E4-combined" not in runs:
        result = _finetune(
            "E4-combined",
            float(runs[center_name]["centerTarget"]),
            float(runs["E3-log-size"]["sizeTarget"]),
            _EXTRA_STEPS,
            None,
            images,
            targets,
            identities,
            device,
            model,
            state,
            control_attention,
        )
        runs["E4-combined"] = result
        record["runs"] = runs
        _save(record)
    best = max(runs.values(), key=lambda row: float(row["scores"]["ap50"]))
    record["best"] = best["name"]
    meaningful = float(best["scores"]["ap50"]) > e0 + 0.02 and best["name"] != "E0-continuation"
    record["curriculumJustified"] = meaningful
    if meaningful and "scratch-control" not in runs:
        winning = runs[str(best["name"])]
        for name, center_target, size_target, stage2 in (
            ("scratch-control", 0.0, 0.0, None),
            ("scratch-curriculum", float(winning["centerTarget"]), float(winning["sizeTarget"]), 200),
        ):
            if name in runs:
                continue
            print(json.dumps({"start": name, "stage2": stage2}), flush=True)
            result = _finetune(name, center_target, size_target, 400, stage2, images, targets, identities, device, model, None, None)
            runs[name] = result
            record["runs"] = runs
            _save(record)
    promising = [row["name"] for row in runs.values() if float(row["scores"]["ap50"]) >= 0.75]
    record["promising"] = promising
    if promising:
        record["decision"] = "A run reached AP50 0.75. Sixteen-image training still requires Gate 2 on the required seeds."
    elif meaningful:
        record["decision"] = "A warm-start candidate beat unchanged continuation. It did not reach AP50 0.75, so extra seeds and sixteen-image training were not started."
    else:
        record["decision"] = "No warm-start candidate beat unchanged continuation by 0.02 AP50. From-scratch curriculum, extra seeds, and sixteen-image training were not started."
    _save(record)
    print(json.dumps({"wrote": str(_RECORD), "decision": record["decision"], "best": record["best"]}), flush=True)


if __name__ == "__main__":
    main()
