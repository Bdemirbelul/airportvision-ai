"""Extend the unchanged v0.2.1 objective from the E0 warm-start.

The E0 file has AdamW moments and a CPU generator snapshot. It does not have
Python, NumPy, or CUDA generator state, so the primary run resumes the
optimizer and captures a new full RNG snapshot. It does not reset AdamW.
Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.convergence
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.checkpoint import VERSION, load_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.geometry_audit import _apply_oracle, _rows_for_image
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _score, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2, AirportVisionNetV2Config
from app.research.airportvisionnet.v2.native_resolution import _latency, _load_split, _selected
from app.research.airportvisionnet.v2.precision import attention_expectation, gaussian_target
from app.research.airportvisionnet.v2.precision_audit import _mutate_score, _score_tensors
from app.research.airportvisionnet.v2.recovery import _visual
from app.research.airportvisionnet.v2.research_checkpoint import (
    git_provenance,
    load_research_checkpoint,
    metric_row,
    save_research_checkpoint,
)
from app.research.airportvisionnet.v2.stability import _write_attention

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.8-convergence.json"
_PLOT = _DOCS / "airportvisionnet-v0.2.8-trajectory.svg"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "convergence-recovery"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.8-overlays"
_E0 = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "staged-geometry" / "E0-continuation.pt"
_NATIVE = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "native" / "four-image-sigma-001-seed-4101.pt"
_NATIVE_JSON = _DOCS / "airportvisionnet-v0.2.5-native.json"
_STAGED_JSON = _DOCS / "airportvisionnet-v0.2.7-staged.json"
_SIZE = 640
_SIGMA = 0.01
_LR = 1e-4
_MAX_EXTENSION = 400
_EVAL_STEPS = (0, 25, 50, 75, 100, 150, 200, 300, 400)
_BRANCH_STEPS = 100
_SCREEN_AP50 = 0.75
_SCREEN_PRECISION = 0.70
_SCREEN_RECALL = 0.70
_SCREEN_WIDE = 0.90
_SCREEN_BLANK = 0.01
_SCREEN_SPATIAL = 80.0
_PLATEAU_AP = 0.01
_PLATEAU_LOSS = 0.02
_SCRATCH_MARGIN = 0.02
_E0_AP50 = 0.728771

_POLICY = {
    "maxExtensionSteps": _MAX_EXTENSION,
    "evalSteps": list(_EVAL_STEPS),
    "branchSteps": _BRANCH_STEPS,
    "screen": {
        "ap50": _SCREEN_AP50,
        "precisionAt50": _SCREEN_PRECISION,
        "recallAt50": _SCREEN_RECALL,
        "wideRecall": _SCREEN_WIDE,
        "blankL1": _SCREEN_BLANK,
        "spatialMeanPx": _SCREEN_SPATIAL,
        "classMismatch": 0,
    },
    "earlyStop": "Stop the primary extension at the first eval that meets every screen value. Keep that checkpoint and move to the optimizer branches, then from-scratch replication if the gain over E0 is at least 0.02 AP50.",
    "plateau": "After the primary run, a plateau is an AP50 change below 0.01 and a relative loss change below 0.02 across the last eval window of at least 50 steps.",
    "learningRate": "Run a 1e-5 constant and a linear decay from 1e-4 to 1e-5 only when that plateau coincides with clipped gradients on more than 80 percent of recent steps, a median update L2 below 1e-4, or a loss that changes sign on more than half of recent steps. Keep AdamW moments. Do not reset them.",
    "optimizerBranches": "D0 is an exact resume of moments. D1 loads the same weights and starts a fresh AdamW at the same learning rate. One hundred steps each. If the primary run already contains that exact-resume segment, reuse it.",
    "scratch": "From-scratch training uses 300 + 100 + the number of primary extension steps, seed 4101, and no mid-run optimizer reset. Seeds 4102 and 4103 use that same from-scratch budget only if the scratch run itself meets the screen.",
    "cap": "The optimizer investigation stays inside 400 primary steps, 200 branch steps, and at most 200 learning-rate steps.",
}


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _training_config() -> dict[str, object]:
    return {
        "optimizer": "AdamW",
        "lr": _LR,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weightDecay": 1e-4,
        "clip": 1.0,
        "scheduler": None,
        "scaler": None,
        "amp": "autocast-fp16-forward-only",
        "sigma": _SIGMA,
        "attentionWeight": 1.0,
        "relativeCenterWeight": 0.0,
        "auxiliaryLogSizeWeight": 0.0,
        "backgroundNorm": "matched",
        "batchSize": 4,
        "augmentation": None,
    }


def _model_config(model: AirportVisionNetV2) -> dict[str, object]:
    config = model.config
    assert isinstance(config, AirportVisionNetV2Config)
    return {
        "stemChannels": config.stem_channels,
        "stageChannels": list(config.stage_channels),
        "residualDepth": config.residual_depth,
        "fusedChannels": config.fused_channels,
        "decoderDim": config.decoder_dim,
        "decoderHeads": config.decoder_heads,
        "decoderLayers": config.decoder_layers,
        "decoderFfn": config.decoder_ffn,
        "queries": config.queries,
        "classes": config.classes,
        "parameters": model.parameter_count(),
        "libraryVersion": VERSION,
    }


def _data_order() -> list[str]:
    return [str(row["sample"]["sha256"]) for row in _selected()]


def _optimizer(model: AirportVisionNetV2, lr: float = _LR) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)


def _move_optimizer(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def _moment_summary(optimizer: torch.optim.Optimizer) -> dict[str, object]:
    avg = 0.0
    second = 0.0
    steps = []
    for state in optimizer.state.values():
        if "exp_avg" not in state:
            continue
        avg += float(state["exp_avg"].detach().float().square().sum())
        second += float(state["exp_avg_sq"].detach().float().square().sum())
        step = state.get("step")
        steps.append(int(step.detach().cpu()) if torch.is_tensor(step) else int(step))
    return {
        "expAvgL2": _num(avg**0.5),
        "expAvgSqL2": _num(second**0.5),
        "momentStep": steps[0] if steps else 0,
        "learningRate": _num(float(optimizer.param_groups[0]["lr"])),
    }


def _open_e0(model: AirportVisionNetV2, device: torch.device) -> tuple[torch.optim.AdamW, dict[str, object]]:
    try:
        load_checkpoint(_E0, AirportVisionNetV2())
        official = None
    except ValueError as exc:
        official = str(exc)
    try:
        load_research_checkpoint(_E0, AirportVisionNetV2(), policy="weights-only")
        schema = None
    except ValueError as exc:
        schema = str(exc)
    payload = torch.load(_E0, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state"])
    optimizer = _optimizer(model)
    if isinstance(payload.get("optimizer"), dict):
        optimizer.load_state_dict(payload["optimizer"])
        _move_optimizer(optimizer, device)
        resume = "optimizer-state resume with incomplete RNG"
    else:
        raise RuntimeError("E0 has no optimizer state. The primary run will not invent a fresh one silently.")
    inventory = {
        "officialLoaderRefused": official is not None,
        "officialLoaderMessage": official,
        "researchSchemaRefused": schema is not None,
        "researchSchemaMessage": schema,
        "keys": sorted(payload.keys()),
        "hasOptimizer": isinstance(payload.get("optimizer"), dict),
        "hasScheduler": "scheduler" in payload and payload.get("scheduler") is not None,
        "hasScaler": "scaler" in payload and payload.get("scaler") is not None,
        "rngType": type(payload.get("rng")).__name__,
        "rngIsFull": isinstance(payload.get("rng"), dict),
        "resumeClass": resume,
        "parameters": model.parameter_count(),
        "libraryVersion": VERSION,
        "moments": _moment_summary(optimizer),
    }
    return optimizer, inventory


def _screen(metrics: dict[str, object]) -> bool:
    return (
        float(metrics["ap50"]) >= _SCREEN_AP50
        and float(metrics["precisionAt50"]) >= _SCREEN_PRECISION
        and float(metrics["recallAt50"]) >= _SCREEN_RECALL
        and float(metrics["wideRecall"]) >= _SCREEN_WIDE
        and float(metrics["blankL1"]) >= _SCREEN_BLANK
        and float(metrics["spatialMeanPx"]) >= _SCREEN_SPATIAL
        and int(metrics["classMismatch"]) == 0
    )


def _rows(outputs: dict[str, torch.Tensor], targets: list[dict], identities: list[dict]) -> list[dict[str, object]]:
    identity = {(row["image"], row["targetIndex"]): row for row in identities}
    rows = []
    coordinates = outputs["coordinates"].float()
    for image_index, target in enumerate(targets):
        image_rows, pair = _rows_for_image(outputs, target, image_index, (_SIZE, _SIZE))
        weights = outputs["weights"][image_index].float().mean(0)
        for row_index, (row, target_index) in enumerate(zip(image_rows, pair["target"].tolist(), strict=True)):
            copied = dict(row)
            copied["targetIndex"] = int(target_index)
            info = identity[(image_index, int(target_index))]
            copied["bin"] = info["bin"]
            copied["sourceWh"] = info["sourceWh"]
            query = int(row["query"])
            distribution = weights[query]
            truth = pair["truth"][row_index]
            mode = coordinates[int(distribution.argmax())]
            expectation = attention_expectation(distribution.unsqueeze(0), coordinates)[0]
            target_map = gaussian_target(coordinates, truth[:2].unsqueeze(0), _SIGMA)[0]
            copied["attentionNll"] = _num(float(-(target_map * distribution.clamp(min=1e-12).log()).sum()))
            copied["modePx"] = _num(float((mode - truth[:2]).norm() * _SIZE))
            copied["expectationPx"] = _num(float((expectation - truth[:2]).norm() * _SIZE))
            rows.append(copied)
    return rows


def _slim(row: dict[str, object]) -> dict[str, object]:
    return {
        "image": row["image"],
        "targetIndex": row["targetIndex"],
        "className": row["className"],
        "bin": row["bin"],
        "sourceWh": row["sourceWh"],
        "gtWhPx": row["gtWhPx"],
        "query": row["query"],
        "kind": row["kind"],
        "iou": row["iou"],
        "centerPx": row["centerPx"],
        "widthRatio": row["widthRatio"],
        "heightRatio": row["heightRatio"],
        "confidence": row["confidence"],
        "predictedClass": row["predictedClass"],
        "attentionNll": row["attentionNll"],
        "modePx": row["modePx"],
        "expectationPx": row["expectationPx"],
        "assignedIsBest": row["assignedIsBest"],
        "bestQueryIou": row["bestQueryIou"],
    }


def _evaluate(
    model: AirportVisionNetV2,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    step: int,
    loss_value: float,
    attention_value: float,
    grad_norm: float,
    update_norm: float,
    write_overlays: bool,
) -> dict[str, object]:
    model.eval()
    scored = _score(model, images, targets)
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
    summary = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    rows = _rows(outputs, targets, identities)
    narrow = [row for row in rows if row["bin"] == "narrow"]
    wide = [row for row in rows if row["bin"] == "wide"]
    centers = sorted(float(row["centerPx"]) for row in rows)
    visual = _visual(model, images[0], targets[0])
    counts = _counts(model, images, targets)
    hungarian_hits = sum(float(row["iou"]) >= 0.5 for row in rows)
    metrics = metric_row(
        step=step,
        loss=_num(loss_value),
        attention=_num(attention_value),
        ap50=_num(float(scored["ap50"])),
        ap50To95=_num(float(summary["ap50To95"])),
        precisionAt50=_num(float(scored["precisionAt50"])),
        recallAt50=_num(float(scored["recallAt50"])),
        narrowRecall=_num(sum(float(row["iou"]) >= 0.5 for row in narrow) / len(narrow)),
        wideRecall=_num(sum(float(row["iou"]) >= 0.5 for row in wide) / len(wide)),
        coneAp50=_num(float(scored["perClass"]["cone"]["ap50"])),
        meanMatchedIou=_num(float(scored["meanMatchedIou"])),
        medianCenterPx=_num(centers[len(centers) // 2]),
        gradNorm=_num(grad_norm),
        updateNorm=_num(update_norm),
        learningRate=_num(float(optimizer.param_groups[0]["lr"])),
    )
    metrics["classMismatch"] = sum(1 for row in rows if row["predictedClass"] != row["className"])
    metrics["hungarianHits"] = hungarian_hits
    metrics["evaluatorTruePositives"] = counts["tp"]
    metrics["falsePositives"] = counts["fp"]
    metrics["falseNegatives"] = counts["fn"]
    metrics["blankL1"] = visual["blankPermutationL1"]
    metrics["flipCenterPx"] = visual["flipCenterPixels"]
    metrics["spatialMeanPx"] = visual["spatialMeanCenterPixels"]
    metrics["entropyFraction"] = _num(float(np.mean([float(row["entropyFraction"]) for row in rows])))
    metrics["medianWidthRatio"] = _num(sorted(float(row["widthRatio"]) for row in rows)[len(rows) // 2])
    metrics["medianHeightRatio"] = _num(sorted(float(row["heightRatio"]) for row in rows)[len(rows) // 2])
    metrics["perClass"] = {
        name: {"ap50": _num(float(values["ap50"])) if values["ap50"] is not None else None}
        for name, values in scored["perClass"].items()
        if values["groundTruth"]
    }
    metrics["screen"] = _screen(metrics)
    if write_overlays:
        _OVERLAYS.mkdir(parents=True, exist_ok=True)
        for index, target in enumerate(targets):
            _overlay(images[index], target, decoded[index].detach().cpu(), _OVERLAYS / f"step-{step}-image{index}-boxes.jpg")
            _write_attention(
                _OVERLAYS / f"step-{step}-image{index}-attention.jpg",
                images[index],
                {**outputs, "logits": outputs["logits"][index : index + 1], "boxes": outputs["boxes"][index : index + 1], "weights": outputs["weights"][index : index + 1]},
                target,
            )
    return {"metrics": metrics, "objects": [_slim(row) for row in rows]}


def _loss_only(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
            outputs = model(images)
        loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
    return float(loss.total), float(loss.attention)


def _step(
    model: AirportVisionNetV2,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    targets: list[dict],
) -> tuple[float, float, float, float]:
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
    if not torch.isfinite(loss.total):
        raise RuntimeError("The unchanged objective produced a non-finite loss.")
    loss.total.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    update = torch.sqrt(sum((parameter.detach() - saved).float().square().sum() for parameter, saved in zip(model.parameters(), before, strict=True)))
    return float(loss.total.detach()), float(loss.attention.detach()), grad_norm, float(update)


def _checkpoint(
    path: Path,
    model: AirportVisionNetV2,
    optimizer: torch.optim.Optimizer,
    step: int,
    best: dict[str, object],
    role: str,
    extra: dict[str, object],
) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training=_training_config(),
        model_config=_model_config(model),
        data_order=_data_order(),
        sample_position=0,
        best=best,
        role=role,
        git=git_provenance(_ROOT),
        extra=extra,
    )


def _profile(model: AirportVisionNetV2, optimizer: torch.optim.Optimizer, images: torch.Tensor, targets: list[dict], device: torch.device) -> dict[str, object]:
    if device.type != "cuda":
        return {"device": "cpu"}
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(3):
        _step(model, optimizer, images, targets)
    torch.cuda.synchronize()
    starter.record()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(images)
    ender.record()
    torch.cuda.synchronize()
    forward_ms = starter.elapsed_time(ender)
    loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
    starter.record()
    loss.total.backward()
    ender.record()
    torch.cuda.synchronize()
    backward_ms = starter.elapsed_time(ender)
    starter.record()
    optimizer.step()
    ender.record()
    torch.cuda.synchronize()
    optimizer_ms = starter.elapsed_time(ender)
    return {
        "forwardMs": _num(forward_ms),
        "backwardMs": _num(backward_ms),
        "optimizerMs": _num(optimizer_ms),
        "evalMs": _latency(model, images),
        "note": "One timed step after three warmup steps. Eval latency is the existing twenty-forward protocol.",
    }


def _extend(
    model: AirportVisionNetV2,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
    record: dict[str, object],
) -> None:
    extension = record.setdefault("extension", {"trainedSteps": 0, "evals": {}, "trace": [], "stopped": None})
    trained = int(extension["trainedSteps"])
    best = extension.setdefault("best", {"metric": "ap50", "value": 0.0, "step": 0})
    if trained == 0 and "0" not in extension["evals"]:
        loss_value, attention_value = _loss_only(model, images, targets)
        evaluated = _evaluate(model, optimizer, images, targets, identities, 0, loss_value, attention_value, 0.0, 0.0, True)
        extension["evals"]["0"] = evaluated["metrics"]
        extension["objects"] = {"0": evaluated["objects"]}
        best = {"metric": "ap50", "value": evaluated["metrics"]["ap50"], "step": 0}
        extension["best"] = best
        _checkpoint(_RUNS / "extension-step-0.pt", model, optimizer, 0, best, "boundary", {"source": "E0 optimizer moments; RNG captured at extension start"})
        _save(record)
        print(json.dumps({"eval": 0, "ap50": evaluated["metrics"]["ap50"], "screen": evaluated["metrics"]["screen"]}), flush=True)
        if evaluated["metrics"]["screen"]:
            extension["stopped"] = "screen at step 0"
            _record_memory(extension, device)
            _save(record)
            return
    snapshot = _RUNS / f"extension-step-{trained}.pt"
    if snapshot.is_file():
        load_research_checkpoint(snapshot, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
    while trained < _MAX_EXTENSION and extension["stopped"] is None:
        loss_value, attention_value, grad_norm, update_norm = _step(model, optimizer, images, targets)
        trained += 1
        extension["trainedSteps"] = trained
        extension["trace"].append(
            {"step": trained, "loss": _num(loss_value), "attention": _num(attention_value), "gradNorm": _num(grad_norm), "updateNorm": _num(update_norm)}
        )
        if trained in _EVAL_STEPS:
            evaluated = _evaluate(model, optimizer, images, targets, identities, trained, loss_value, attention_value, grad_norm, update_norm, True)
            extension["evals"][str(trained)] = evaluated["metrics"]
            extension.setdefault("objects", {})[str(trained)] = evaluated["objects"]
            if float(evaluated["metrics"]["ap50"]) >= float(best["value"]):
                best = {"metric": "ap50", "value": evaluated["metrics"]["ap50"], "step": trained}
                extension["best"] = best
                _checkpoint(_RUNS / "extension-best.pt", model, optimizer, trained, best, "best", {"source": "primary extension"})
            role = "final" if trained == _MAX_EXTENSION else "boundary"
            _checkpoint(_RUNS / f"extension-step-{trained}.pt", model, optimizer, trained, best, role, {"source": "primary extension"})
            _save(record)
            print(json.dumps({"eval": trained, "ap50": evaluated["metrics"]["ap50"], "loss": _num(loss_value), "screen": evaluated["metrics"]["screen"]}), flush=True)
            if evaluated["metrics"]["screen"]:
                extension["stopped"] = f"screen at step {trained}"
                _record_memory(extension, device)
                _save(record)
                return
        elif trained % 25 == 0:
            _save(record)
            print(json.dumps({"step": trained, "loss": _num(loss_value), "attention": _num(attention_value)}), flush=True)
    if extension["stopped"] is None:
        extension["stopped"] = "budget"
    _record_memory(extension, device)
    _save(record)


def _plateau(evals: dict[str, dict[str, object]]) -> dict[str, object]:
    points = sorted((int(step), row) for step, row in evals.items() if int(step) > 0)
    if len(points) < 2:
        return {"plateau": False, "reason": "fewer than two evals"}
    last_step, last = points[-1]
    previous = None
    for step, row in reversed(points[:-1]):
        if last_step - step >= 50:
            previous = (step, row)
            break
    if previous is None:
        return {"plateau": False, "reason": "no eval at least 50 steps earlier"}
    ap_delta = abs(float(last["ap50"]) - float(previous[1]["ap50"]))
    loss_fraction = abs(float(last["loss"]) - float(previous[1]["loss"])) / max(float(previous[1]["loss"]), 1e-6)
    return {
        "plateau": ap_delta < _PLATEAU_AP and loss_fraction < _PLATEAU_LOSS,
        "fromStep": previous[0],
        "toStep": last_step,
        "apDelta": _num(ap_delta),
        "lossFraction": _num(loss_fraction),
    }


def _step_size(trace: list[dict[str, object]]) -> dict[str, object]:
    recent = trace[-100:] if len(trace) >= 100 else trace
    if not recent:
        return {"classification": "not-a-step-size-problem"}
    grads = [float(row["gradNorm"]) for row in recent]
    updates = [float(row["updateNorm"]) for row in recent]
    losses = [float(row["loss"]) for row in recent]
    deltas = [right - left for left, right in zip(losses, losses[1:], strict=False)]
    sign_changes = sum(left * right < 0 for left, right in zip(deltas, deltas[1:], strict=False))
    clipped = sum(value >= 0.999 for value in grads) / len(grads)
    median_update = sorted(updates)[len(updates) // 2]
    if clipped > 0.8:
        kind = "too-large"
    elif median_update < 1e-4:
        kind = "too-small"
    elif len(losses) > 2 and sign_changes / max(len(losses) - 1, 1) > 0.5:
        kind = "oscillating"
    else:
        kind = "not-a-step-size-problem"
    return {
        "classification": kind,
        "clippedFraction": _num(clipped),
        "medianUpdateL2": _num(median_update),
        "medianGradNorm": _num(sorted(grads)[len(grads) // 2]),
        "lossSignChanges": sign_changes,
    }


def _run_branch(
    name: str,
    model: AirportVisionNetV2,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
    source: Path,
    *,
    reset_optimizer: bool,
    lr_policy: str | None,
) -> dict[str, object]:
    optimizer = _optimizer(model)
    if reset_optimizer:
        load_research_checkpoint(source, model, policy="weights-only")
        optimizer = _optimizer(model)
    else:
        load_research_checkpoint(source, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
    start_moments = _moment_summary(optimizer)
    if reset_optimizer:
        start_moments = _moment_summary(optimizer)
    trace = []
    for index in range(_BRANCH_STEPS):
        if lr_policy == "constant-1e-5":
            for group in optimizer.param_groups:
                group["lr"] = 1e-5
        elif lr_policy == "decay-1e-4-to-1e-5":
            fraction = index / max(_BRANCH_STEPS - 1, 1)
            for group in optimizer.param_groups:
                group["lr"] = _LR + (1e-5 - _LR) * fraction
        loss_value, attention_value, grad_norm, update_norm = _step(model, optimizer, images, targets)
        if index % 25 == 0 or index == _BRANCH_STEPS - 1:
            trace.append({"step": index + 1, "loss": _num(loss_value), "attention": _num(attention_value), "gradNorm": _num(grad_norm), "updateNorm": _num(update_norm), "lr": _num(float(optimizer.param_groups[0]["lr"]))})
            print(json.dumps({"branch": name, **trace[-1]}), flush=True)
    evaluated = _evaluate(model, optimizer, images, targets, identities, _BRANCH_STEPS, loss_value, attention_value, grad_norm, update_norm, False)
    path = _RUNS / f"{name}.pt"
    _checkpoint(path, model, optimizer, _BRANCH_STEPS, {"metric": "ap50", "value": evaluated["metrics"]["ap50"], "step": _BRANCH_STEPS}, "branch", {"source": str(source.name), "resetOptimizer": reset_optimizer, "lrPolicy": lr_policy})
    return {
        "name": name,
        "resetOptimizer": reset_optimizer,
        "lrPolicy": lr_policy,
        "source": str(source.relative_to(_ROOT)).replace("\\", "/"),
        "startMoments": start_moments,
        "endMoments": _moment_summary(optimizer),
        "trace": trace,
        "metrics": evaluated["metrics"],
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def _scratch(
    name: str,
    seed: int,
    steps: int,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
    eval_steps: tuple[int, ...],
) -> dict[str, object]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = AirportVisionNetV2().to(device)
    optimizer = _optimizer(model)
    trace = []
    evals = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    loss_value = attention_value = grad_norm = update_norm = 0.0
    for step in range(steps):
        loss_value, attention_value, grad_norm, update_norm = _step(model, optimizer, images, targets)
        done = step + 1
        if done % 25 == 0 or done in eval_steps:
            trace.append({"step": done, "loss": _num(loss_value), "attention": _num(attention_value), "gradNorm": _num(grad_norm), "updateNorm": _num(update_norm)})
            print(json.dumps({"scratch": name, "step": done, "loss": _num(loss_value)}), flush=True)
        if done in eval_steps:
            evaluated = _evaluate(model, optimizer, images, targets, identities, done, loss_value, attention_value, grad_norm, update_norm, False)
            evals[str(done)] = evaluated["metrics"]
            print(json.dumps({"scratch": name, "eval": done, "ap50": evaluated["metrics"]["ap50"]}), flush=True)
    seconds = time.perf_counter() - started
    path = _RUNS / f"{name}.pt"
    final = evals[str(steps)]
    _checkpoint(path, model, optimizer, steps, {"metric": "ap50", "value": final["ap50"], "step": steps}, "final", {"seed": seed, "fromScratch": True})
    return {
        "name": name,
        "seed": seed,
        "steps": steps,
        "seconds": _num(seconds),
        "stepsPerSecond": _num(steps / max(seconds, 1e-6)),
        "peakAllocatedBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "trace": trace,
        "evals": evals,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def _subpixel(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], identities: list[dict]) -> list[dict[str, object]]:
    model.eval()
    rows = []
    for identity in identities:
        width, _height = identity["sourceWh"]
        if identity["className"] != "aircraft" or float(width) > 0.6:
            continue
        image_index = int(identity["image"])
        target_index = int(identity["targetIndex"])
        box = targets[image_index]["boxes"][target_index].detach().float().cpu()
        cx = float((box[0] + box[2]) * 0.5)
        cy = float((box[1] + box[3]) * 0.5)
        image = images[image_index].detach()

        def _std(center_x: float, center_y: float, radius: int) -> float:
            x0 = max(0, int(round(center_x)) - radius)
            y0 = max(0, int(round(center_y)) - radius)
            patch = image[:, y0 : y0 + 2 * radius + 1, x0 : x0 + 2 * radius + 1]
            return float(patch.float().std())

        far_x = cx + 32 if cx + 32 < _SIZE - 3 else cx - 32
        on_std = _std(cx, cy, 2)
        far_std = _std(far_x, cy, 2)

        def _mask(center_x: float, center_y: float) -> torch.Tensor:
            cloned = image.clone()
            x0 = max(0, int(round(center_x)) - 1)
            y0 = max(0, int(round(center_y)) - 1)
            ring = image[:, max(0, y0 - 3) : y0 + 6, max(0, x0 - 3) : x0 + 6].float()
            fill = ring.median(dim=-1).values.median(dim=-1).values
            cloned[:, y0 : y0 + 3, x0 : x0 + 3] = fill[:, None, None]
            return cloned

        def _cell_delta(masked: torch.Tensor) -> float:
            with torch.no_grad():
                base = model.encoder(image.unsqueeze(0))["stride8"].float()
                other = model.encoder(masked.unsqueeze(0))["stride8"].float()
            cell_y = min(base.shape[-2] - 1, max(0, int(cy / 8)))
            cell_x = min(base.shape[-1] - 1, max(0, int(cx / 8)))
            return float((base[0, :, cell_y, cell_x] - other[0, :, cell_y, cell_x]).abs().mean())

        rows.append(
            {
                "image": image_index,
                "targetIndex": target_index,
                "sourceWh": identity["sourceWh"],
                "centerPx": [_num(cx), _num(cy)],
                "localStd5": _num(on_std),
                "shiftedStd5": _num(far_std),
                "stdRatio": _num(on_std / max(far_std, 1e-8)),
                "maskDeltaStride8": _num(_cell_delta(_mask(cx, cy))),
                "farMaskDeltaStride8": _num(_cell_delta(_mask(far_x, cy))),
            }
        )
    return rows


def _oracle(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
    pairs = []
    for index, target in enumerate(targets):
        _rows_image, pair = _rows_for_image(outputs, target, index, (_SIZE, _SIZE))
        pairs.append(pair)
    found = {}
    for mode in ("groundTruthCenter", "groundTruthSize", "groundTruthGeometry", "groundTruthClass"):
        logits, boxes = _apply_oracle(outputs, targets, pairs, (_SIZE, _SIZE), mode)
        found[mode] = _score_tensors(logits, boxes, targets, (_SIZE, _SIZE))
    for mode in ("rankMatchedFirst", "dropDuplicates", "dropUnmatched"):
        found[mode] = _mutate_score(decoded, targets, mode)
    return found


def _svg(record: dict[str, object]) -> None:
    history = record.get("history", {})
    native = history.get("nativeTrace", [])
    e0 = history.get("e0Trace", [])
    extension = record.get("extension", {}).get("trace", [])
    points = []
    for row in native:
        points.append((float(row["step"]), float(row["loss"])))
    for row in e0:
        points.append((300 + float(row["step"]), float(row["loss"])))
    for row in extension:
        points.append((400 + float(row["step"]), float(row["loss"])))
    if len(points) < 2:
        return
    width, height = 760, 280
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1)
    span_y = max(max_y - min_y, 1e-6)

    def _xy(x: float, y: float) -> str:
        px = 40 + (x - min_x) / span_x * (width - 60)
        py = 20 + (1 - (y - min_y) / span_y) * (height - 50)
        return f"{px:.1f},{py:.1f}"

    polyline = " ".join(_xy(x, y) for x, y in points)
    evals = record.get("extension", {}).get("evals", {})
    markers = []
    for step, row in evals.items():
        markers.append(f'<text x="{40 + (400 + float(step) - min_x) / span_x * (width - 60):.1f}" y="270" font-size="9">{row["ap50"]}</text>')
    document = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<polyline fill="none" stroke="#1f4e79" stroke-width="2" points="{polyline}"/>
<text x="40" y="16" font-size="12">Loss. Steps 0-299 are the original run, 300-399 are the E0 warm-start, and later steps are this extension.</text>
{''.join(markers)}
</svg>
"""
    _PLOT.write_text(document, encoding="utf-8")


def _history() -> dict[str, object]:
    native = json.loads(_NATIVE_JSON.read_text(encoding="utf-8"))["runs"]["four-image-sigma-001"]
    staged = json.loads(_STAGED_JSON.read_text(encoding="utf-8"))
    e0 = staged["runs"]["E0-continuation"]
    return {
        "originalSteps": 300,
        "e0Steps": 100,
        "effectiveBatchSize": 4,
        "dataOrder": "The same four development images, in sha256 selection order, every step. No shuffle and no augmentation.",
        "learningRate": _LR,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weightDecay": 1e-4,
        "clip": 1.0,
        "scheduler": None,
        "scaler": None,
        "amp": "autocast fp16 on the forward only",
        "whyTrainingStopped": "Both runs used a fixed step budget. The 300-step run logs a finite loss through step 299, and that loss is still falling. There is no early-stopping, plateau, or instability branch in that trainer.",
        "nativeTrace": native["trace"],
        "nativeFinal": {"ap50": native["scores"]["ap50"], "precisionAt50": native["scores"]["precisionAt50"], "recallAt50": native["scores"]["recallAt50"]},
        "e0Trace": e0["trace"],
        "e0Final": {"ap50": e0["scores"]["ap50"], "precisionAt50": e0["scores"]["precisionAt50"], "recallAt50": e0["scores"]["recallAt50"]},
        "apDuringOriginalRun": "AP50 was measured at the end of the 300 steps and again after the 100-step warm-start. It was not measured at the intermediate loss logs.",
    }


def _crossings(objects: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    steps = sorted((int(step), rows) for step, rows in objects.items() if step.lstrip("-").isdigit())
    keys = {(row["image"], row["targetIndex"]) for _step, rows in steps for row in rows}
    found = []
    for key in sorted(keys):
        series = []
        for step, rows in steps:
            match = next(row for row in rows if row["image"] == key[0] and row["targetIndex"] == key[1])
            series.append((step, float(match["iou"]), match["className"], match["bin"]))
        first = next((step for step, iou, _name, _bin in series if iou >= 0.5), None)
        regressions = []
        seen = False
        for step, iou, _name, _bin in series:
            if iou >= 0.5:
                seen = True
            elif seen:
                regressions.append(step)
                seen = False
        found.append(
            {
                "image": key[0],
                "targetIndex": key[1],
                "className": series[0][2],
                "bin": series[0][3],
                "firstIou50": first,
                "regressions": regressions,
                "endIou": series[-1][1],
            }
        )
    return found


def _record_memory(extension: dict[str, object], device: torch.device) -> None:
    if device.type != "cuda" or "peakAllocatedBytes" in extension:
        return
    extension["peakAllocatedBytes"] = int(torch.cuda.max_memory_allocated(device))
    extension["peakReservedBytes"] = int(torch.cuda.max_memory_reserved(device))


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    record: dict[str, object] = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.is_file() else {}
    record.setdefault("policy", _POLICY)
    _save(record)
    model = AirportVisionNetV2().to(device)
    if "reproduction" not in record:
        optimizer, inventory = _open_e0(model, device)
        loss_value, attention_value = _loss_only(model, images, targets)
        evaluated = _evaluate(model, optimizer, images, targets, identities, 0, loss_value, attention_value, 0.0, 0.0, False)
        record["inventory"] = inventory
        record["reproduction"] = evaluated["metrics"]
        record["reproductionMatches"] = abs(float(evaluated["metrics"]["ap50"]) - _E0_AP50) < 1e-4
        record["history"] = _history()
        record["determinism"] = {
            "cudnnBenchmark": bool(torch.backends.cudnn.benchmark) if device.type == "cuda" else None,
            "cudnnDeterministic": bool(torch.backends.cudnn.deterministic) if device.type == "cuda" else None,
            "tf32Matmul": bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else None,
            "note": "GPU flags were left at the process defaults so the E0 reproduction uses the same convolution settings as the previous eval. A restored checkpoint repeats Python, NumPy, CPU torch, and CUDA generator state. CUDA atomic adds can still change a resumed GPU step. The interrupted-training test is exact on CPU.",
        }
        _save(record)
        print(json.dumps({"reproduction": evaluated["metrics"]["ap50"], "matches": record["reproductionMatches"], "resume": inventory["resumeClass"]}), flush=True)
        if not record["reproductionMatches"]:
            raise RuntimeError("E0 did not reproduce AP50 0.728771.")
    else:
        optimizer, _inventory = _open_e0(model, device)
    if "prior300" not in record:
        native_payload = torch.load(_NATIVE, map_location="cpu", weights_only=False)
        model.load_state_dict(native_payload["state"])
        native_optimizer = _optimizer(model)
        loss_value, attention_value = _loss_only(model, images, targets)
        prior = _evaluate(model, native_optimizer, images, targets, identities, -300, loss_value, attention_value, 0.0, 0.0, False)
        record["prior300"] = {"metrics": prior["metrics"], "objects": prior["objects"]}
        _save(record)
        optimizer, _inventory = _open_e0(model, device)
        print(json.dumps({"prior300": prior["metrics"]["ap50"]}), flush=True)
    if "profile" not in record:
        profile_model = AirportVisionNetV2().to(device)
        profile_optimizer = _optimizer(profile_model)
        record["profile"] = _profile(profile_model, profile_optimizer, images, targets, device)
        del profile_model, profile_optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        _save(record)
    _extend(model, optimizer, images, targets, identities, device, record)
    extension = record["extension"]
    if "branches" not in record:
        source_step = 100 if (_RUNS / "extension-step-100.pt").is_file() else int(extension["trainedSteps"])
        source = _RUNS / f"extension-step-{source_step}.pt"
        primary_has_d0 = str(source_step + _BRANCH_STEPS) in extension["evals"] and source_step > 0
        if primary_has_d0:
            d0 = {
                "name": "D0-exact",
                "resetOptimizer": False,
                "source": str(source.relative_to(_ROOT)).replace("\\", "/"),
                "note": "This is the primary extension segment, which did not reset AdamW.",
                "fromStep": source_step,
                "toStep": source_step + _BRANCH_STEPS,
                "start": extension["evals"][str(source_step)],
                "metrics": extension["evals"][str(source_step + _BRANCH_STEPS)],
            }
        else:
            d0 = _run_branch("D0-exact", model, images, targets, identities, device, source, reset_optimizer=False, lr_policy=None)
        d1 = _run_branch("D1-restart", model, images, targets, identities, device, source, reset_optimizer=True, lr_policy=None)
        record["branches"] = {"sourceStep": source_step, "D0": d0, "D1": d1}
        _save(record)
        print(json.dumps({"D0": d0["metrics"]["ap50"], "D1": d1["metrics"]["ap50"]}), flush=True)
    if "stepSize" not in record:
        record["plateau"] = _plateau(extension["evals"])
        record["stepSize"] = _step_size(extension["trace"])
        _save(record)
    if "learningRate" not in record:
        run_lr = bool(record["plateau"].get("plateau")) and record["stepSize"]["classification"] != "not-a-step-size-problem" and extension["stopped"] == "budget"
        if run_lr:
            final_step = int(extension["trainedSteps"])
            source = _RUNS / f"extension-step-{final_step}.pt"
            record["learningRate"] = {
                "ran": True,
                "constant": _run_branch("lr-1e-5", model, images, targets, identities, device, source, reset_optimizer=False, lr_policy="constant-1e-5"),
                "decay": _run_branch("lr-decay", model, images, targets, identities, device, source, reset_optimizer=False, lr_policy="decay-1e-4-to-1e-5"),
            }
        else:
            record["learningRate"] = {"ran": False, "reason": "The predeclared step-size rule was not met, or the primary run stopped on the screen."}
        _save(record)
    best_step = int(extension["best"]["step"])
    best_path = _RUNS / ("extension-best.pt" if best_step else "extension-step-0.pt")
    if "oracle" not in record:
        optimizer = _optimizer(model)
        load_research_checkpoint(best_path, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        record["oracle"] = _oracle(model, images, targets)
        record["subpixel"] = _subpixel(model, images, targets, identities)
        merged_objects = dict(extension.get("objects", {}))
        if "prior300" in record:
            merged_objects["-300"] = record["prior300"]["objects"]
        record["crossings"] = _crossings(merged_objects)
        if device.type == "cuda":
            record["memory"] = {
                "peakAllocatedBytes": int(torch.cuda.max_memory_allocated(device)),
                "peakReservedBytes": int(torch.cuda.max_memory_reserved(device)),
            }
        _save(record)
    best_ap = float(extension["best"]["value"])
    if "scratch" not in record:
        if best_ap > _E0_AP50 + _SCRATCH_MARGIN:
            steps = 300 + 100 + int(extension["trainedSteps"])
            eval_steps = tuple(step for step in (300, 400, steps) if step <= steps)
            record["scratch"] = _scratch("scratch-4101", 4101, steps, images, targets, identities, device, eval_steps)
        else:
            record["scratch"] = {"ran": False, "reason": "The primary extension did not beat E0 by 0.02 AP50."}
        _save(record)
    scratch = record["scratch"]
    if "seeds" not in record:
        final_metrics = None if not scratch.get("evals") else scratch["evals"][str(scratch["steps"])]
        if final_metrics is not None and _screen(final_metrics):
            seeds = {}
            for seed in (4102, 4103):
                seeds[str(seed)] = _scratch(f"scratch-{seed}", seed, int(scratch["steps"]), images, targets, identities, device, (int(scratch["steps"]),))
            values = [float(row["evals"][str(scratch["steps"])]["ap50"]) for row in seeds.values()]
            values.append(float(final_metrics["ap50"]))
            record["seeds"] = {
                "ran": True,
                "steps": scratch["steps"],
                "runs": seeds,
                "meanAp50": _num(float(np.mean(values))),
                "stdAp50": _num(float(np.std(values))),
                "worstAp50": _num(min(values)),
            }
        else:
            record["seeds"] = {"ran": False, "reason": "The from-scratch recipe did not meet the screen, so seeds 4102 and 4103 were not trained."}
        _save(record)
    _svg(record)
    best_metrics = extension["evals"][str(best_step)]
    record["decision"] = {
        "bestStep": best_step,
        "bestAp50": best_metrics["ap50"],
        "bestAp50To95": best_metrics["ap50To95"],
        "screen": best_metrics["screen"],
        "gate2": float(best_metrics["ap50"]) >= 0.90 and float(best_metrics["precisionAt50"]) >= 0.90 and float(best_metrics["recallAt50"]) >= 0.90,
    }
    _save(record)
    print(json.dumps({"wrote": str(_RECORD), **record["decision"]}), flush=True)


if __name__ == "__main__":
    main()
