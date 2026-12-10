"""Class-balance probes for the frozen sixteen-image checkpoint.

The qualified loss is unchanged unless a branch passes an explicit weight
vector. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.class_balance
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.records import load_manifest
from app.research.airportvisionnet.v2.balance import (
    ALPHA_CONSERVATIVE,
    ALPHA_STRONGER,
    CONTINUATION_STEPS,
    NAMES,
    PROBE_STEPS,
    RARE,
    beats_control,
    class_counts,
    foreground_weights,
    provisional_pass,
    propose_coverage,
    train_distribution,
    weight_vector,
    within_limits,
)
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.memorize import _NAMES
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.sixteen import (
    _BATCH,
    _ENDPOINT,
    _ROOT,
    _SIGMA,
    _SIZE,
    _evaluate,
    _forward,
    _load_images,
    _move_optimizer,
    _oracle,
    _step,
    freeze_manifest,
    measure_hardware,
)
from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.v2.memorize import _pack, _truth
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

_FINGERPRINT = "422e8d46190cdc0aae13b2ee72239e88e7465b85732a19c4b242f328b95ea454"
_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "class-balanced-learning"
_BASELINE = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "external"
    / "runs"
    / "sanity"
    / "v2"
    / "sixteen-image-learning"
    / "seed-4101-step-4000.pt"
)
_RECORD = _ROOT / "docs" / "research" / "airportvisionnet-v0.3.1-class-balanced.json"
_EXPECTED = {"ap50": 0.777422, "precisionAt50": 0.928144, "recallAt50": 0.906433}
_TOLERANCE = 1.0e-4
_MILESTONES = (0, 100, 250, 500, 750, 1000)


def _num(value: float | None) -> float | None:
    if value is None:
        return None
    return float(f"{float(value):.6g}")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _load(device: torch.device) -> tuple[AirportVisionNetV2, torch.optim.AdamW, dict]:
    model = AirportVisionNetV2().to(device)
    optimizer = new_adamw(model)
    payload = load_research_checkpoint(_BASELINE, model, optimizer, policy="exact")
    _move_optimizer(optimizer, device)
    if int(payload["globalStep"]) != _ENDPOINT:
        raise RuntimeError(f"Baseline checkpoint is step {payload['globalStep']}, expected {_ENDPOINT}.")
    if int(payload["extra"]["resets"]) != 1:
        raise RuntimeError("Baseline continuation requires the single existing reset.")
    if payload["extra"].get("fingerprint") != _FINGERPRINT:
        raise RuntimeError("Baseline checkpoint belongs to a different manifest.")
    if not isinstance(payload.get("optimizer"), dict) or not isinstance(payload.get("rng"), dict):
        raise RuntimeError("Baseline checkpoint cannot support an exact continuation.")
    return model, optimizer, payload


def _slim_metrics(metrics: dict) -> dict:
    return {key: value for key, value in metrics.items() if key not in {"objects", "misses", "perImage"}}


def _official(metrics: dict) -> dict[str, float]:
    sixteen = metrics["cohorts"]["sixteen"]
    return {
        "ap50": float(sixteen["ap50"]),
        "precisionAt50": float(sixteen["precisionAt50"]),
        "recallAt50": float(sixteen["recallAt50"]),
    }


def _reproduce(metrics: dict) -> dict[str, object]:
    official = _official(metrics)
    delta = {key: _num(official[key] - _EXPECTED[key]) for key in _EXPECTED}
    return {"expected": _EXPECTED, "measured": {key: _num(value) for key, value in official.items()}, "delta": delta, "withinTolerance": all(abs(value) <= _TOLERANCE for value in delta.values())}


def _source_allowed(source: str) -> torch.Tensor:
    allowed_ids = SOURCE_SUPERVISED_DETECTION[source]
    compact = [class_id in allowed_ids for class_id, _name in DETECTION_CLASSES]
    return torch.tensor(compact, dtype=torch.bool)


def _mask_logits(logits: torch.Tensor, sources: list[str]) -> torch.Tensor:
    masked = logits.clone()
    for index, source in enumerate(sources):
        allowed = _source_allowed(source).to(device=logits.device)
        masked[index, :, :-1] = masked[index, :, :-1].masked_fill(~allowed, -1.0e4)
    return masked


def _score_decoded(decoded: list[torch.Tensor], targets: list[dict]) -> dict[str, object]:
    scored = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    per_class = {
        name: {"groundTruth": values["groundTruth"], "ap50": _num(values["ap50"]) if values["ap50"] is not None else None, "precisionAt50": _num(values["precisionAt50"]) if values["precisionAt50"] is not None else None, "recallAt50": _num(values["recallAt50"]) if values["recallAt50"] is not None else None}
        for name, values in scored["perClass"].items()
        if values["groundTruth"]
    }
    return {"ap50": _num(scored["ap50"]), "precisionAt50": _num(scored["precisionAt50"]), "recallAt50": _num(scored["recallAt50"]), "perClass": per_class}


def _confusion(rows: list[dict]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {}
    for row in rows:
        matrix.setdefault(str(row["className"]), {})
        predicted = str(row["predictedClass"])
        matrix[row["className"]][predicted] = matrix[row["className"]].get(predicted, 0) + 1
    return matrix


def _ranking(probability: torch.Tensor) -> list[dict[str, object]]:
    order = torch.argsort(probability, descending=True)
    return [{"className": NAMES[int(index)], "probability": _num(float(probability[index]))} for index in order.tolist()]


def _rare_rows(outputs: dict[str, torch.Tensor], identities: list[dict], manifest: dict, rows: list[dict]) -> list[dict]:
    sources = [str(image["source"]) for image in manifest["images"]]
    full = torch.softmax(outputs["logits"].float(), dim=-1)
    masked = torch.softmax(_mask_logits(outputs["logits"].float(), sources), dim=-1)
    found = []
    identity = {(int(row["image"]), int(row["targetIndex"])): row for row in identities}
    for row in rows:
        if row["className"] not in RARE:
            continue
        image = int(row["image"])
        query = int(row["query"])
        label = NAMES.index(str(row["className"]))
        predicted = NAMES.index(str(row["predictedClass"]))
        allowed = _source_allowed(sources[image])
        found.append(
            {
                "image": image,
                "role": identity[(image, int(row["targetIndex"]))]["role"],
                "targetIndex": int(row["targetIndex"]),
                "query": query,
                "groundTruth": row["className"],
                "predicted": row["predictedClass"],
                "predictedOutsideSource": not bool(allowed[predicted]),
                "correctProbability": _num(float(full[image, query, label])),
                "predictedProbability": _num(float(full[image, query, predicted])),
                "maskedCorrectProbability": _num(float(masked[image, query, label])),
                "ranking": _ranking(full[image, query, :-1]),
                "maskedRanking": _ranking(masked[image, query, :-1]),
                "iou": row["iou"],
                "centerPx": row["centerPx"],
                "widthRatio": row["widthRatio"],
                "heightRatio": row["heightRatio"],
                "sourceWh": row["sourceWh"],
            }
        )
    return found


def _matched_class_loss(outputs: dict[str, torch.Tensor], batch_targets: list[dict], class_index: int | None) -> tuple[torch.Tensor, int]:
    from app.research.airportvisionnet.v2.criterion import supervision_roles

    pieces = []
    seen = 0
    for local, target in enumerate(batch_targets):
        roles = supervision_roles(outputs["logits"][local].float(), outputs["boxes"][local].float(), target, (_SIZE, _SIZE))
        if not int(roles["query_index"].numel()):
            continue
        labels = target["labels"][roles["target_index"]]
        chosen = torch.ones_like(labels, dtype=torch.bool) if class_index is None else labels == class_index
        if not bool(chosen.any()):
            continue
        log_probability = roles["log_probability"][roles["query_index"]][chosen]
        pieces.append(torch.nn.functional.nll_loss(log_probability, labels[chosen], reduction="sum"))
        seen += int(chosen.sum())
    if not pieces:
        return outputs["logits"].new_zeros(()), 0
    return torch.stack(pieces).sum(), seen


def _class_gradients(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], groups: list[list[int]], weights: list[float]) -> dict[str, object]:
    """One pass of foreground gradients. No optimizer step is taken."""
    head = model.decoder.class_head
    model.train()
    per_class = []
    for class_index, name in enumerate(NAMES):
        model.zero_grad(set_to_none=True)
        losses = []
        seen = 0
        for group in groups:
            with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
                outputs = model(images[group])
            class_loss, class_seen = _matched_class_loss(outputs, [targets[index] for index in group], class_index)
            if class_seen:
                losses.append(class_loss)
                seen += class_seen
        if seen:
            (torch.stack([loss for loss in losses]).sum() / seen).backward()
        grad = head.weight.grad
        per_class.append(
            {
                "className": name,
                "objects": seen,
                "rowNorm": _num(float(grad[class_index].detach().norm())) if grad is not None and seen else 0.0,
                "biasNorm": _num(float(head.bias.grad[class_index].detach().abs())) if head.bias.grad is not None and seen else 0.0,
            }
        )
    buckets = {name: 0.0 for name in ("classification", "box", "attention", "noObjectRow")}
    foreground_rows = {name: 0.0 for name in NAMES}
    for group in groups:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
            outputs = model(images[group])
        loss = set_criterion(outputs, [targets[index] for index in group], (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
        loss.classification.backward(retain_graph=True)
        buckets["classification"] += float(head.weight.grad.detach().norm())
        buckets["noObjectRow"] += float(head.weight.grad.detach()[-1].norm())
        for class_index, name in enumerate(NAMES):
            foreground_rows[name] += float(head.weight.grad.detach()[class_index].norm())
        model.zero_grad(set_to_none=True)
        (5.0 * loss.box_l1 + 2.0 * loss.giou).backward(retain_graph=True)
        geometry = torch.sqrt(sum(parameter.grad.detach().float().square().sum() for parameter in model.parameters() if parameter.grad is not None))
        buckets["box"] += float(geometry)
        model.zero_grad(set_to_none=True)
        loss.attention.backward()
        attention = torch.sqrt(sum(parameter.grad.detach().float().square().sum() for parameter in model.parameters() if parameter.grad is not None))
        buckets["attention"] += float(attention)
    model.zero_grad(set_to_none=True)
    weighted_rows = {name: 0.0 for name in NAMES}
    weighted_total = 0.0
    weighted_background = 0.0
    vector = weight_vector(weights).to(device=images.device)
    for group in groups:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
            outputs = model(images[group])
        loss = set_criterion(
            outputs,
            [targets[index] for index in group],
            (_SIZE, _SIZE),
            background_norm="matched",
            attention_weight=1.0,
            attention_sigma=_SIGMA,
            class_weights=vector,
        )
        loss.classification.backward()
        weighted_total += float(head.weight.grad.detach().norm())
        weighted_background += float(head.weight.grad.detach()[-1].norm())
        for class_index, name in enumerate(NAMES):
            weighted_rows[name] += float(head.weight.grad.detach()[class_index].norm())
    model.zero_grad(set_to_none=True)
    return {
        "perClassMean": per_class,
        "fullClassificationRowSums": {name: _num(value) for name, value in foreground_rows.items() if value},
        "weightedClassificationRowSums": {name: _num(value) for name, value in weighted_rows.items() if value},
        "passSums": {key: _num(value) for key, value in buckets.items()},
        "weightedPass": {"classification": _num(weighted_total), "noObjectRow": _num(weighted_background)},
        "note": "perClassMean is the class-head row gradient of the mean foreground NLL for that class. Row sums add the ordinary classification term across the four batches. weightedClassificationRowSums repeat that term with the alpha 0.5 foreground weights. Box and attention gradients do not use those weights.",
    }


def _weighted_step(model, optimizer, images, targets, class_weights: torch.Tensor | None):
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(
        outputs,
        targets,
        (_SIZE, _SIZE),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=_SIGMA,
        class_weights=class_weights,
    )
    if not torch.isfinite(loss.total):
        raise RuntimeError("The objective produced a non-finite loss.")
    loss.total.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    update = torch.sqrt(sum((parameter.detach() - saved).float().square().sum() for parameter, saved in zip(model.parameters(), before, strict=True)))
    return float(loss.total.detach()), float(loss.attention.detach()), grad_norm, float(update)


def _freeze_classifier_only(model: AirportVisionNetV2) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("decoder.class_head")


def _run_probe(kind: str, images, targets, identities, manifest, device, class_weights: torch.Tensor | None) -> dict[str, object]:
    model, _optimizer, _payload = _load(device)
    _freeze_classifier_only(model)
    with torch.no_grad():
        before = model(images[:_BATCH])["boxes"].detach().clone()
    head = [parameter for parameter in model.decoder.class_head.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(head, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)
    groups = manifest["batchGroups"]
    _weighted_step(model, optimizer, images[groups[0]], [targets[index] for index in groups[0]], class_weights)
    with torch.no_grad():
        after = model(images[:_BATCH])["boxes"].detach()
    geometry_delta = _num(float((after - before).abs().max()))
    if geometry_delta is None or geometry_delta > 1.0e-6:
        raise RuntimeError("Freezing the encoder and box head did not preserve geometry.")
    for step in range(1, PROBE_STEPS):
        group = groups[step % len(groups)]
        _weighted_step(model, optimizer, images[group], [targets[index] for index in group], class_weights)
    metrics = _evaluate(model, images, targets, identities, manifest, PROBE_STEPS, groups, write_overlays=False, seed=4101)
    return {"kind": kind, "steps": PROBE_STEPS, "geometryMaxAbs": geometry_delta, "metrics": _slim_metrics(metrics), "official": _official(metrics)}


def _continue(name: str, images, targets, identities, manifest, device, class_weights: torch.Tensor | None, baseline: dict) -> dict[str, object]:
    model, optimizer, _payload = _load(device)
    groups = manifest["batchGroups"]
    completed = _ENDPOINT
    milestones: dict[str, dict] = {}
    path = _RUNS / name
    latest = path / "latest.pt"
    if latest.is_file():
        resumed = load_research_checkpoint(latest, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        completed = int(resumed["globalStep"])
        for step in _MILESTONES:
            sidecar = path / f"step-{step}.json"
            if sidecar.is_file() and _ENDPOINT + step <= completed:
                milestones[str(step)] = json.loads(sidecar.read_text(encoding="utf-8"))["metrics"]
    if "0" not in milestones:
        milestones["0"] = baseline
    target_step = _ENDPOINT + CONTINUATION_STEPS
    while completed < target_step:
        if int(model.decoder.class_head.weight.requires_grad) != 1:
            raise RuntimeError("Joint training must leave the classifier trainable.")
        group = groups[completed % len(groups)]
        if class_weights is None:
            _step(model, optimizer, images[group], [targets[index] for index in group])
        else:
            _weighted_step(model, optimizer, images[group], [targets[index] for index in group], class_weights)
        completed += 1
        additional = completed - _ENDPOINT
        if additional in _MILESTONES:
            # 250 and 750 updates are mid-pass. exposures_after only accepts a
            # completed pass, so the metric call uses a legal step and the
            # recorded step is the real update count.
            legal_step = completed if completed % 4 == 0 else _ENDPOINT
            metrics = _evaluate(model, images, targets, identities, manifest, legal_step, groups, write_overlays=False, seed=4101)
            metrics["step"] = completed
            metrics["exposuresPerImage"] = completed // 4
            slim = _slim_metrics(metrics)
            milestones[str(additional)] = slim
            path.mkdir(parents=True, exist_ok=True)
            _write_json(path / f"step-{additional}.json", {"step": additional, "globalStep": completed, "metrics": slim})
            save_research_checkpoint(
                path / f"step-{additional}.pt",
                model,
                optimizer,
                global_step=completed,
                training={"name": name, "classWeights": class_weights is not None, "parent": "seed-4101-step-4000"},
                model_config={"queries": 64, "parameters": model.parameter_count()},
                data_order=[str(row["sha256"]) for row in manifest["images"]],
                sample_position=completed % len(groups),
                best={"additionalStep": CONTINUATION_STEPS},
                role="final" if additional == CONTINUATION_STEPS else "snapshot",
                git=git_provenance(_ROOT),
                extra={"resets": 1, "fingerprint": _FINGERPRINT, "branch": name},
            )
            save_research_checkpoint(
                latest,
                model,
                optimizer,
                global_step=completed,
                training={"name": name, "classWeights": class_weights is not None},
                model_config={"queries": 64, "parameters": model.parameter_count()},
                data_order=[str(row["sha256"]) for row in manifest["images"]],
                sample_position=completed % len(groups),
                best={"additionalStep": CONTINUATION_STEPS},
                role="snapshot",
                git=git_provenance(_ROOT),
                extra={"resets": 1, "fingerprint": _FINGERPRINT, "branch": name},
            )
            sixteen = metrics["cohorts"]["sixteen"]
            print(json.dumps({"branch": name, "additional": additional, "ap50": sixteen["ap50"], "precision": sixteen["precisionAt50"], "recall": sixteen["recallAt50"]}), flush=True)
    endpoint = milestones[str(CONTINUATION_STEPS)]
    return {"name": name, "completed": completed, "milestones": milestones, "endpoint": endpoint, "provisional": provisional_pass(endpoint)}


def main() -> None:
    started = time.perf_counter()
    print(json.dumps({"classBalance": "start"}), flush=True)
    _RUNS.mkdir(parents=True, exist_ok=True)
    record_path = _RUNS / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    samples = load_manifest()
    manifest = freeze_manifest(samples)
    if manifest["fingerprint"] != _FINGERPRINT:
        raise RuntimeError("The sixteen-image manifest fingerprint changed.")
    device = _device()
    images, targets, identities = _load_images(manifest, device)
    if "hardware" not in record:
        record["hardware"] = measure_hardware(device, images, targets)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    counts = class_counts(manifest["images"])
    record["counts"] = counts
    record["weights"] = {
        "alpha0.5": foreground_weights(counts, alpha=ALPHA_CONSERVATIVE),
        "alpha1": foreground_weights(counts, alpha=ALPHA_STRONGER),
        "names": NAMES,
        "epsilon": 1.0,
        "clip": [0.5, 3.0],
    }
    if "distribution" not in record:
        record["distribution"] = train_distribution(samples)
        proposal = propose_coverage(samples, 64, rounds=4)
        record["proposed64"] = {"count": len(proposal), "rule": "round-robin minimum-sha coverage, four rounds, train representatives only", "images": proposal}
        _write_json(_RUNS / "proposed-64.json", record["proposed64"])
        proposal128 = propose_coverage(samples, 128, rounds=8)
        record["proposed128"] = {"count": len(proposal128), "rule": "round-robin minimum-sha coverage, eight rounds, train representatives only", "images": proposal128}
        _write_json(_RUNS / "proposed-128.json", record["proposed128"])
    if "reproduction" not in record:
        model, _optimizer, payload = _load(device)
        metrics = _evaluate(model, images, targets, identities, manifest, _ENDPOINT, manifest["batchGroups"], write_overlays=False, seed=4101)
        outputs, _decoded = _forward(model, images)
        sources = [str(image["source"]) for image in manifest["images"]]
        masked_logits = _mask_logits(outputs["logits"].float(), sources)
        masked_decoded = decode_queries({"logits": masked_logits, "boxes": outputs["boxes"]}, (_SIZE, _SIZE), score_threshold=0.05)
        record["reproduction"] = _reproduce(metrics)
        record["baseline"] = _slim_metrics(metrics)
        record["maskedDecode"] = _score_decoded(masked_decoded, targets)
        record["confusion"] = _confusion(metrics.get("objects") or [])
        record["rare"] = _rare_rows(outputs, identities, manifest, metrics.get("objects") or [])
        record["checkpoint"] = {
            "globalStep": int(payload["globalStep"]),
            "resets": int(payload["extra"]["resets"]),
            "hasOptimizer": True,
            "hasRng": True,
            "parameters": model.parameter_count(),
        }
        print(json.dumps({"reproduction": record["reproduction"]}), flush=True)
        if not record["reproduction"]["withinTolerance"]:
            _write_json(record_path, record)
            raise RuntimeError(f"Baseline reproduction missed tolerance: {record['reproduction']['delta']}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _write_json(record_path, record)
    if "gradients" not in record:
        model, _optimizer, _payload = _load(device)
        record["gradients"] = _class_gradients(model, images, targets, manifest["batchGroups"], record["weights"]["alpha0.5"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _write_json(record_path, record)
    if "probes" not in record:
        vector = weight_vector(record["weights"]["alpha0.5"]).to(device)
        plain = _run_probe("original", images, targets, identities, manifest, device, None)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        balanced = _run_probe("alpha-0.5", images, targets, identities, manifest, device, vector)
        record["probes"] = {"original": plain, "balanced": {"kind": balanced["kind"], "steps": balanced["steps"], "geometryMaxAbs": balanced["geometryMaxAbs"], "official": balanced["official"], "perClass": balanced["metrics"]["cohorts"]["sixteen"]["perClass"], "rareRecallReady": True}}
        record["probes"]["original"]["perClass"] = plain["metrics"]["cohorts"]["sixteen"]["perClass"]
        del plain["metrics"]
        record["probes"]["balanced"]["center"] = balanced["metrics"]["medianCenterPx"]
        record["probes"]["balanced"]["classificationAccuracy"] = balanced["metrics"]["matchedClassificationAccuracy"]
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _write_json(record_path, record)
    # Joint branches. E0 is the matched-budget control. E1 is the predeclared alpha 0.5 branch.
    rare_before = [record["baseline"]["cohorts"]["sixteen"]["perClass"].get(name, {}).get("ap50") or 0.0 for name in RARE]
    rare_after = [record["probes"]["balanced"]["perClass"].get(name, {}).get("ap50") or 0.0 for name in RARE]
    probe_gain = sum(rare_after) - sum(rare_before)
    record["probeGain"] = _num(probe_gain)
    # E1 is the predeclared conservative joint branch. The frozen-head probe is
    # evidence, not a reason to skip it: joint training can still move features.
    branches = [("E0", None), ("E1", weight_vector(record["weights"]["alpha0.5"]))]
    record["plannedBranches"] = [name for name, _weights in branches]
    record["probeMovedRareAp"] = bool(probe_gain >= 0.2 or any(float(after) > float(before) for before, after in zip(rare_before, rare_after, strict=True)))
    for name, weights in branches:
        existing = record.get("branches", {}).get(name)
        if existing and int(existing.get("completed", 0)) >= _ENDPOINT + CONTINUATION_STEPS and "endpoint" in existing:
            continue
        vector = None if weights is None else weights.to(device)
        result = _continue(name, images, targets, identities, manifest, device, vector, record["baseline"])
        record.setdefault("branches", {})[name] = result
        _write_json(record_path, record)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if "E1" in record.get("branches", {}) and "E0" in record["branches"]:
        e0 = record["branches"]["E0"]["endpoint"]
        e1 = record["branches"]["E1"]["endpoint"]
        record["comparison"] = {"beatsControl": beats_control(e1, e0), "withinLimits": within_limits(e1, e0), "e1Provisional": provisional_pass(e1)}
        if beats_control(e1, e0) and not provisional_pass(e1) and "E2" not in record["branches"]:
            early = record["branches"]["E1"]["milestones"].get("250")
            if early and within_limits(early, record["branches"]["E0"]["milestones"]["250"]):
                result = _continue("E2", images, targets, identities, manifest, device, weight_vector(record["weights"]["alpha1"]).to(device), record["baseline"])
                record["branches"]["E2"] = result
    finished = [name for name in ("E0", "E1", "E2") if name in record.get("branches", {}) and "endpoint" in record["branches"][name]]
    if "E0" in finished:
        control = record["branches"]["E0"]["endpoint"]
        chosen = "E0"
        for candidate in ("E2", "E1"):
            branch = record.get("branches", {}).get(candidate)
            if branch and "endpoint" in branch and beats_control(branch["endpoint"], control):
                chosen = candidate
        model = AirportVisionNetV2().to(device)
        load_research_checkpoint(_RUNS / chosen / "step-1000.pt", model, policy="weights-only")
        record["selected"] = chosen
        record["oracle"] = _oracle(model, images, targets)
        record["selectedProvisional"] = provisional_pass(record["branches"][chosen]["endpoint"])
        del model
    if finished and any(name not in record.get("rareEndpoints", {}) for name in finished):
        record.setdefault("rareEndpoints", {})
        for name in finished:
            if name in record["rareEndpoints"]:
                continue
            branch_model = AirportVisionNetV2().to(device)
            load_research_checkpoint(_RUNS / name / "step-1000.pt", branch_model, policy="weights-only")
            branch_metrics = _evaluate(branch_model, images, targets, identities, manifest, _ENDPOINT, manifest["batchGroups"], write_overlays=False, seed=4101)
            branch_outputs, _decoded = _forward(branch_model, images)
            record["rareEndpoints"][name] = _rare_rows(branch_outputs, identities, manifest, branch_metrics.get("objects") or [])
            del branch_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    record["officialGate3"] = "UNDEFINED"
    record["multiSeed"] = "NOT RUN"
    record["seconds"] = _num(time.perf_counter() - started)
    record["git"] = git_provenance(_ROOT)
    _write_json(record_path, record)
    _write_json(_RECORD, record)
    print(json.dumps({"class-balance run complete": True, "selected": record.get("selected"), "provisional": record.get("selectedProvisional")}), flush=True)


if __name__ == "__main__":
    main()
