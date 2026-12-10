"""Nano training on the frozen 1,024-image manifest.

The run starts from random weights. The 128-image checkpoint is not loaded.
One AdamW reset happens after 300 updates. Validation AP50–95 selects the
checkpoint. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.scale
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import ap50_for_area_band, box_iou, summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.convergence import _move_optimizer, _step
from app.research.airportvisionnet.v2.coverage_scale import (
    BATCH,
    EPOCHS,
    EXTENSION_EPOCHS,
    EXTENSION_MILESTONES,
    MILESTONE_EPOCHS,
    RESET_STEP,
    RULE,
    SEED,
    allow_extension,
    manifest_from_samples,
    select_checkpoint,
    steps_per_epoch,
    stop_reason,
)
from app.research.airportvisionnet.v2.criterion import supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.generalization import _percentile, drop_unknown_class_predictions
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw, reseed_historical_boundary, reset_optimizer
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.sixteen import _ROOT, _SIZE, _num, _oracle
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "generalization-recovery"
_BASELINE = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "intermediate-scale-learning"
_OLD = _BASELINE / "seed-4101-step-32000.pt"
_REFERENCE_AP50 = 0.579692


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _move(target: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}


def _class_agnostic_recall(predictions: list[dict], truths: list[dict]) -> float | None:
    hits = 0
    total = 0
    for prediction, truth in zip(predictions, truths, strict=True):
        total += int(truth["labels"].shape[0])
        if prediction["boxes"].numel() == 0 or truth["boxes"].numel() == 0:
            continue
        overlap = box_iou(prediction["boxes"], truth["boxes"])
        used: set[int] = set()
        order = torch.argsort(prediction["scores"], descending=True)
        for index in order.tolist():
            best = int(overlap[index].argmax())
            if float(overlap[index, best]) >= 0.5 and best not in used:
                used.add(best)
                hits += 1
    if total == 0:
        return None
    return hits / total


def score_samples(model: AirportVisionNetV2, samples: list[dict], device: torch.device) -> dict[str, object]:
    """Unrestricted score plus labeled diagnostics. Learned decode is unmasked."""
    model.eval()
    predictions = []
    aware = []
    masked_predictions = []
    truths = []
    sources = []
    sequences = []
    foreign = 0
    matched = 0
    hits = 0
    masked_hits = 0
    centers: list[float] = []
    width_ratios: list[float] = []
    height_ratios: list[float] = []
    unknown = 0
    background_sum = 0.0
    background_count = 0
    size_hits = {"small": 0, "medium": 0, "large": 0}
    size_total = {"small": 0, "medium": 0, "large": 0}
    narrow_hits = 0
    narrow_total = 0
    for start in range(0, len(samples), BATCH):
        chunk = samples[start : start + BATCH]
        images = []
        targets = []
        for sample in chunk:
            image, target = prepare_detection(sample, _SIZE, device)
            images.append(image)
            targets.append(target)
        batch = torch.stack(images)
        with torch.no_grad():
            outputs = model(batch)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
        masked_logits = outputs["logits"].float().clone()
        for index, sample in enumerate(chunk):
            allowed_ids = SOURCE_SUPERVISED_DETECTION[str(sample["source"])]
            keep = torch.tensor([class_id in allowed_ids for class_id, _name in DETECTION_CLASSES], device=device)
            masked_logits[index, :, :-1] = masked_logits[index, :, :-1].masked_fill(~keep, -1.0e4)
            allowed_names = {name for class_id, name in DETECTION_CLASSES if class_id in allowed_ids}
            roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), targets[index], (_SIZE, _SIZE))
            probability = torch.softmax(outputs["logits"][index].float(), dim=-1)
            masked_probability = torch.softmax(masked_logits[index], dim=-1)
            winner = probability[:, :-1].argmax(-1)
            masked_winner = masked_probability[:, :-1].argmax(-1)
            matched_queries = {int(query) for query in roles["query_index"].tolist()}
            foreground = probability[:, :-1].amax(-1)
            for query in range(int(foreground.shape[0])):
                if query not in matched_queries:
                    background_sum += float(foreground[query])
                    background_count += 1
            labels = targets[index]["labels"]
            for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True):
                gt = int(labels[int(target_index)])
                pred = int(winner[int(query)])
                matched += 1
                hits += int(pred == gt)
                masked_hits += int(int(masked_winner[int(query)]) == gt)
                foreign += int(_NAMES[pred] not in allowed_names)
                chosen = outputs["boxes"][index, int(query)].float()
                truth = roles["normalized"][int(target_index)]
                center = float(torch.stack(((chosen[0] - truth[0]) * _SIZE, (chosen[1] - truth[1]) * _SIZE)).norm())
                centers.append(center)
                width_ratios.append(float(chosen[2] / truth[2].clamp(min=1e-6)))
                height_ratios.append(float(chosen[3] / truth[3].clamp(min=1e-6)))
                area = float(truth[2] * truth[3]) * _SIZE * _SIZE
                bucket = "small" if area < 32 * 32 else "medium" if area < 96 * 96 else "large"
                pixels = cxcywh_to_xyxy(torch.stack((chosen, truth)), _SIZE, _SIZE)
                object_iou = float(box_iou(pixels[:1], pixels[1:2])[0, 0])
                size_total[bucket] += 1
                size_hits[bucket] += int(object_iou >= 0.5)
                short = min(float(truth[2]), float(truth[3])) * _SIZE
                if short < 16:
                    narrow_total += 1
                    narrow_hits += int(object_iou >= 0.5)
            kept, dropped = drop_unknown_class_predictions(decoded[index].detach().cpu(), str(sample["source"]))
            unknown += dropped
            predictions.append(_pack(decoded[index].detach().cpu()))
            aware.append(_pack(kept))
            masked_decoded = decode_queries({"logits": masked_logits[index : index + 1], "boxes": outputs["boxes"][index : index + 1]}, (_SIZE, _SIZE), score_threshold=0.05)
            masked_predictions.append(_pack(masked_decoded[0].detach().cpu()))
            truths.append(_truth(targets[index]))
            sources.append(str(sample["source"]))
            sequences.append(str(sample["sequence_id"]))
    scored = summarize_detections(predictions, truths, _NAMES)
    aware_scored = summarize_detections(aware, truths, _NAMES)
    masked_scored = summarize_detections(masked_predictions, truths, _NAMES)
    ordered = sorted(centers)
    per_class = {
        name: {"groundTruth": values["groundTruth"], "ap50": _num(values["ap50"]) if values["ap50"] is not None else None}
        for name, values in scored["perClass"].items()
        if values["groundTruth"]
    }
    by_source = {}
    for source in sorted(set(sources)):
        indexes = [index for index, value in enumerate(sources) if value == source]
        summary = summarize_detections([predictions[index] for index in indexes], [truths[index] for index in indexes], _NAMES)
        by_source[source] = {"ap50": _num(summary["ap50"]), "groundTruth": summary["groundTruth"], "recallAt50": _num(summary["recallAt50"])}
    return {
        "ap50": _num(scored["ap50"]),
        "ap50To95": _num(scored["ap50To95"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "meanMatchedIou": _num(scored["meanMatchedIou"]),
        "smallAp50": _num(scored["smallAp50"]),
        "mediumAp50": _num(ap50_for_area_band(predictions, truths, _NAMES, 32 * 32, 96 * 96)),
        "largeAp50": _num(ap50_for_area_band(predictions, truths, _NAMES, 96 * 96, float("inf"))),
        "centerP90Px": _percentile(ordered, 0.9),
        "centerP95Px": _percentile(ordered, 0.95),
        "groundTruth": scored["groundTruth"],
        "truePositive": scored["truePositive"],
        "falsePositive": scored["falsePositive"],
        "annotationAwareAp50": _num(aware_scored["ap50"]),
        "sourceMaskedAp50": _num(masked_scored["ap50"]),
        "unknownClassPredictions": unknown,
        "classAgnosticRecall": _num(_class_agnostic_recall(predictions, truths)),
        "foreignWinnerRate": _num(foreign / matched) if matched else None,
        "classificationAccuracy": _num(hits / matched) if matched else None,
        "sourceMaskedClassificationAccuracy": _num(masked_hits / matched) if matched else None,
        "medianCenterPx": _num(ordered[len(ordered) // 2]) if ordered else None,
        "medianWidthRatio": _percentile(width_ratios, 0.5),
        "medianHeightRatio": _percentile(height_ratios, 0.5),
        "sizeRecall": {name: _num(size_hits[name] / size_total[name]) if size_total[name] else None for name in size_hits},
        "narrowRecall": _num(narrow_hits / narrow_total) if narrow_total else None,
        "meanUnmatchedForeground": _num(background_sum / background_count) if background_count else None,
        "perClass": per_class,
        "perSource": by_source,
        "perSequenceAp50": {
            sequence: _num(
                summarize_detections(
                    [predictions[index] for index, value in enumerate(sequences) if value == sequence],
                    [truths[index] for index, value in enumerate(sequences) if value == sequence],
                    _NAMES,
                )["ap50"]
            )
            for sequence in sorted(set(sequences))
        },
    }


def _load_split(samples: list[dict], hashes: set[str]) -> list[dict]:
    by_hash = {str(sample["sha256"]): sample for sample in samples}
    return [by_hash[digest] for digest in sorted(hashes)]


def reproduce(device: torch.device) -> dict[str, object]:
    samples = load_manifest()
    train = [sample for sample in samples if sample.get("split") == "train"]
    old = json.loads((_BASELINE / "manifest.json").read_text(encoding="utf-8"))
    subset = _load_split(train, {str(row["sha256"]) for row in old["images"]})
    model = AirportVisionNetV2().to(device)
    payload = load_research_checkpoint(_OLD, model, policy="weights-only")
    scored = score_samples(model, subset, device)
    delta = abs(float(scored["ap50"] or 0) - _REFERENCE_AP50)
    validation = development_samples(samples, "val", representatives_only=False)
    probe = sorted(validation, key=lambda sample: str(sample["sha256"]))[:48]
    images = []
    targets = []
    for sample in probe:
        image, target = prepare_detection(sample, _SIZE, device)
        images.append(image)
        targets.append(target)
    oracle = _oracle(model, torch.stack(images), targets)
    with torch.no_grad():
        outputs = model(torch.stack(images))
    entropies = []
    masses = []
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (_SIZE, _SIZE))
        weights = outputs["weights"][index].float().mean(0)
        for query in roles["query_index"].tolist():
            distribution = weights[int(query)].clamp(min=1.0e-8)
            distribution = distribution / distribution.sum()
            entropies.append(float(-(distribution * distribution.log()).sum()))
            masses.append(float(distribution.max()))
    return {
        "checkpointStep": int(payload["globalStep"]),
        "parameters": model.parameter_count(),
        "trainingReproduction": scored,
        "referenceAp50": _REFERENCE_AP50,
        "absoluteDelta": _num(delta),
        "reproductionOk": delta <= 0.01,
        "validationProbeImages": len(probe),
        "probeSelection": "48 validation images with the smallest SHA-256. Not chosen by model score.",
        "oracleProbe": {
            mode: {"ap50": _num(oracle[mode]["ap50"]), "recallAt50": _num(oracle[mode].get("recallAt50"))}
            for mode in ("groundTruthClass", "groundTruthCenter", "groundTruthSize", "groundTruthGeometry", "rankMatchedFirst")
        },
        "attention": {
            "meanEntropy": _num(sum(entropies) / len(entropies)) if entropies else None,
            "maxTokenMass": _num(sum(masses) / len(masses)) if masses else None,
            "uniformEntropyLn8400": 9.036,
        },
    }


def _status(payload: dict) -> None:
    _write(_RUNS / "status.json", payload)


def _cache_training(manifest: dict, samples: list[dict]) -> tuple[torch.Tensor, list[dict]]:
    by_hash = {str(sample["sha256"]): sample for sample in samples if sample.get("split") == "train"}
    images = []
    targets = []
    for row in manifest["images"]:
        image, target = prepare_detection(by_hash[str(row["sha256"])], _SIZE, torch.device("cpu"))
        images.append(image)
        targets.append(target)
    return torch.stack(images), targets


def main() -> None:
    started = time.perf_counter()
    _RUNS.mkdir(parents=True, exist_ok=True)
    device = _device()
    samples = load_manifest()
    manifest_path = _RUNS / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        old = json.loads((_BASELINE / "manifest.json").read_text(encoding="utf-8"))
        validation = development_samples(samples, "val", representatives_only=False)
        manifest = manifest_from_samples(
            samples,
            previous_hashes={str(row["sha256"]) for row in old["images"]},
            validation_hashes={str(sample["sha256"]) for sample in validation},
            validation_sequences={str(sample["sequence_id"]) for sample in validation},
        )
        if manifest["validationHashOverlap"] or manifest["validationSequenceOverlap"]:
            raise RuntimeError("The 1,024-image manifest overlaps validation.")
        if int(manifest["maxObjects"]) > 64:
            raise RuntimeError("A selected image has more objects than queries.")
        _write(manifest_path, manifest)
        print(json.dumps({"manifest": manifest["selected"], "fingerprint": manifest["fingerprint"], "pool": manifest["pool"], "sources": manifest["sources"], "sequences": manifest["sequences"]}), flush=True)
    if manifest["rule"] != RULE:
        raise RuntimeError("The frozen manifest rule changed.")
    audit_path = _RUNS / "audit.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        audit = reproduce(device)
        audit["git"] = git_provenance(_ROOT)
        _write(audit_path, audit)
        print(json.dumps({"audit": audit["reproductionOk"], "delta": audit["absoluteDelta"], "trainAp50": audit["trainingReproduction"]["ap50"]}), flush=True)
    if not audit["reproductionOk"]:
        raise RuntimeError(f"The 128-image score moved by {audit['absoluteDelta']}. Training was not started.")
    history_path = _RUNS / "history.json"
    history_rows = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    history = {int(row["epoch"]): float(row["ap50To95"] or 0) for row in history_rows}
    recorded_stop = stop_reason(history, max(history)) if history else None
    if recorded_stop is not None:
        print(json.dumps({"scale": "already-stopped", "reason": recorded_stop, "epoch": max(history)}), flush=True)
        return
    validation = development_samples(samples, "val", representatives_only=False)
    images, targets = _cache_training(manifest, samples)
    epoch_steps = steps_per_epoch(len(manifest["images"]))
    primary_steps = EPOCHS * epoch_steps
    latest = _RUNS / "seed-4101-latest.pt"
    if latest.is_file():
        model = AirportVisionNetV2().to(device)
        optimizer = new_adamw(model)
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resets"])
        if payload["extra"].get("fingerprint") != manifest["fingerprint"]:
            raise RuntimeError("Resume checkpoint belongs to a different 1,024-image manifest.")
    else:
        torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        model = AirportVisionNetV2().to(device)
        if model.parameter_count() != 822_407:
            raise RuntimeError("The generalization run is the Nano detector.")
        optimizer = new_adamw(model)
        completed = 0
        resets = 0
    endpoint = primary_steps
    if allow_extension(history):
        endpoint = EXTENSION_EPOCHS * epoch_steps
    groups = manifest["batchGroups"]
    milestones = set(MILESTONE_EPOCHS + EXTENSION_MILESTONES)
    stopped = False

    def evaluate_epoch(step: int) -> None:
        nonlocal endpoint, stopped
        if step % epoch_steps != 0:
            return
        epoch = step // epoch_steps
        if epoch not in milestones or any(int(row["epoch"]) == epoch for row in history_rows):
            return
        metrics = score_samples(model, validation, device)
        row = {
            "epoch": epoch,
            "step": step,
            "ap50": metrics["ap50"],
            "ap50To95": metrics["ap50To95"],
            "recallAt50": metrics["recallAt50"],
            "medianCenterPx": metrics["medianCenterPx"],
            "metrics": metrics,
        }
        history_rows.append(row)
        history[epoch] = float(metrics["ap50To95"] or 0)
        _write(history_path, history_rows)
        _write(_RUNS / f"epoch-{epoch}.json", row)
        _save(_RUNS / f"seed-4101-epoch-{epoch}.pt", model, optimizer, step, resets, manifest)
        reason = stop_reason(history, epoch)
        if reason is not None:
            stopped = True
            _status({"phase": "stopped", "reason": reason, "epoch": epoch, "globalStep": step, "fingerprint": manifest["fingerprint"]})
            print(json.dumps({"stopped": reason, "epoch": epoch, "ap50": metrics["ap50"]}), flush=True)
            return
        if epoch == 50 and allow_extension(history):
            endpoint = EXTENSION_EPOCHS * epoch_steps

    evaluate_epoch(completed)
    _status(
        {
            "phase": "v0.3.5-nano-1024",
            "pid": os.getpid(),
            "globalStep": completed,
            "epoch": completed // epoch_steps,
            "endpoint": endpoint,
            "fingerprint": manifest["fingerprint"],
            "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.scale",
        }
    )
    while completed < endpoint and not stopped:
        group = groups[completed % len(groups)]
        batch = images[group].to(device)
        moved = [_move(targets[index], device) for index in group]
        loss_value, _attention, _grad, _update = _step(model, optimizer, batch, moved)
        if not torch.isfinite(torch.tensor(loss_value)):
            raise RuntimeError("The 1,024-image loss is not finite.")
        completed += 1
        if completed == RESET_STEP and resets == 0:
            reseed_historical_boundary(SEED)
            optimizer, resets = reset_optimizer(model, completed, resets)
        if completed % 100 == 0:
            print(json.dumps({"update": completed, "epoch": completed / epoch_steps, "loss": _num(loss_value)}), flush=True)
        if completed % epoch_steps == 0 or completed == endpoint:
            _save(latest, model, optimizer, completed, resets, manifest)
            evaluate_epoch(completed)
            if stopped:
                break
            _status(
                {
                    "phase": "v0.3.5-nano-1024",
                    "pid": os.getpid(),
                    "globalStep": completed,
                    "epoch": completed // epoch_steps,
                    "endpoint": endpoint,
                    "resets": resets,
                    "loss": _num(loss_value),
                    "fingerprint": manifest["fingerprint"],
                    "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.scale",
                    "elapsedSeconds": _num(time.perf_counter() - started),
                }
            )
    if history_rows:
        best = select_checkpoint(history_rows)
        chosen = next(row for row in history_rows if int(row["step"]) == int(best["step"]))
        _write(
            _RUNS / "selected.json",
            {
                "rule": "highest validation AP50-95, then AP50, then earlier step",
                "checkpoint": str(_RUNS / f"seed-4101-epoch-{int(chosen['epoch'])}.pt"),
                "selected": {key: chosen[key] for key in ("epoch", "step", "ap50", "ap50To95", "recallAt50", "medianCenterPx")},
            },
        )
    print(json.dumps({"scale": "complete", "step": completed}), flush=True)


def _save(path: Path, model, optimizer, step: int, resets: int, manifest: dict) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training={"name": RULE, "seed": SEED, "resetStep": RESET_STEP, "epochs": EPOCHS, "classWeights": None, "initialization": "random"},
        model_config={"queries": 64, "parameters": 822_407, "sigma": 0.01},
        data_order=[str(row["sha256"]) for row in manifest["images"]],
        sample_position=step % steps_per_epoch(len(manifest["images"])),
        best={"metric": "validationAp50To95"},
        role="snapshot",
        git=git_provenance(_ROOT),
        extra={"resets": resets, "rule": RULE, "fingerprint": manifest["fingerprint"]},
    )


if __name__ == "__main__":
    main()
