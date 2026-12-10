"""Independent validation of the frozen 128-image Nano endpoint.

Learned inference is the full softmax. Source masks are used only to build
the labeled diagnostic and the annotation-aware count. The test split is not
opened. This module does not train.

Run from ``backend`` after the endpoint checkpoint exists:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.generalization
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.alignment import SCREENING, coverage
from app.research.airportvisionnet.v2.criterion import supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.family import FAMILY, NANO_PARAMETERS, build
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw
from app.research.airportvisionnet.v2.recovery import _visual
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.sixteen import _ROOT, _SIZE, _num
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "global-classification-alignment"
_BASELINE = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "intermediate-scale-learning"
_CHECKPOINT = _BASELINE / "seed-4101-step-32000.pt"
_FINGERPRINT = "fcf5198c081f8524ce2e8077d21478b6f9885b6212fd7fbb1bc99c54a0351be6"
_BATCH = 4


def validation_samples() -> list[dict]:
    samples = development_samples(load_manifest(), "val", representatives_only=False)
    if any(sample.get("split") == "test" for sample in samples):
        raise RuntimeError("The validation loader returned a test image.")
    return samples


def drop_unknown_class_predictions(decoded: torch.Tensor, source: str) -> tuple[torch.Tensor, int]:
    """Remove predictions whose class the source does not annotate.

    This is an annotation-aware diagnostic. It is not the learned decoder.
    """
    allowed = {index for index, (class_id, _name) in enumerate(DETECTION_CLASSES) if class_id in SOURCE_SUPERVISED_DETECTION[source]}
    if decoded.numel() == 0:
        return decoded, 0
    keep = torch.tensor([int(class_index) in allowed for class_index in decoded[:, 5].tolist()], dtype=torch.bool)
    return decoded[keep], int((~keep).sum())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _allowed(source: str) -> set[str]:
    return {name for class_id, name in DETECTION_CLASSES if class_id in SOURCE_SUPERVISED_DETECTION[source]}


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return _num(ordered[index])


def _slim(scored: dict[str, object]) -> dict[str, object]:
    per_class = {
        name: {
            "groundTruth": values["groundTruth"],
            "ap50": _num(values["ap50"]) if values["ap50"] is not None else None,
            "ap50To95": _num(values["ap50To95"]) if values["ap50To95"] is not None else None,
            "precisionAt50": _num(values["precisionAt50"]) if values["precisionAt50"] is not None else None,
            "recallAt50": _num(values["recallAt50"]) if values["recallAt50"] is not None else None,
        }
        for name, values in scored["perClass"].items()
        if values["groundTruth"]
    }
    return {
        "ap50": _num(scored["ap50"]),
        "ap50To95": _num(scored["ap50To95"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "meanMatchedIou": _num(scored["meanMatchedIou"]),
        "smallAp50": _num(scored["smallAp50"]),
        "smallAp50To95": _num(scored["smallAp50To95"]),
        "groundTruth": scored["groundTruth"],
        "perClass": per_class,
    }


def _group_score(predictions: list[dict], truths: list[dict], indexes: list[int]) -> dict[str, object]:
    if not indexes:
        return {"ap50": None, "groundTruth": 0}
    decoded = predictions
    return _slim(
        summarize_detections(
            [decoded[index] for index in indexes],
            [truths[index] for index in indexes],
            _NAMES,
        )
    )


def _profile(model: AirportVisionNetV2, device: torch.device) -> dict[str, object]:
    image = torch.rand(4, 3, _SIZE, _SIZE, device=device)
    target = {
        "labels": torch.tensor([0], device=device),
        "boxes": torch.tensor([[200.0, 200.0, 400.0, 400.0]], device=device),
        "ignore_boxes": torch.zeros((0, 4), device=device),
        "supervised": torch.zeros(len(DETECTION_CLASSES), dtype=torch.bool, device=device),
    }
    target["supervised"][0] = True
    optimizer = new_adamw(model)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(image)
        from app.research.airportvisionnet.v2.criterion import set_criterion

        set_criterion(outputs, [target, target, target, target], (_SIZE, _SIZE), background_norm="matched").total.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    outputs = model(image)
    if device.type == "cuda":
        torch.cuda.synchronize()
    forward_ms = (time.perf_counter() - started) * 1000
    from app.research.airportvisionnet.v2.criterion import set_criterion

    loss = set_criterion(outputs, [target, target, target, target], (_SIZE, _SIZE), background_norm="matched").total
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()
    backward_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    optimizer_ms = (time.perf_counter() - started) * 1000
    single = image[:1]
    for _ in range(3):
        model(single)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        model(single)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - started) * 1000
    allocated = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    reserved = int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else 0
    model.zero_grad(set_to_none=True)
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "parameters": model.parameter_count(),
        "forwardMs": _num(forward_ms),
        "backwardMs": _num(backward_ms),
        "optimizerMs": _num(optimizer_ms),
        "singleImageInferenceMs": _num(infer_ms),
        "profilePeakAllocated": allocated,
        "profilePeakReserved": reserved,
        "protocol": "Three warmup steps, then one synchronized forward, backward, and optimizer step on four 640 px random images. Inference is one image after three warmup forwards. The profile updates the weights and must run before the checkpoint is loaded.",
    }


def main() -> None:
    started = time.perf_counter()
    if not _CHECKPOINT.is_file():
        raise RuntimeError("The step-32000 checkpoint is missing.")
    device = _device()
    samples = validation_samples()
    train_manifest = json.loads((_BASELINE / "manifest.json").read_text(encoding="utf-8"))
    if train_manifest["fingerprint"] != _FINGERPRINT:
        raise RuntimeError("The 128-image fingerprint changed.")
    train_hashes = {str(row["sha256"]) for row in train_manifest["images"]}
    train_sequences = {str(row["sequence"]) for row in train_manifest["images"]}
    hashes = [str(sample["sha256"]) for sample in samples]
    duplicate_groups = {digest: count for digest, count in Counter(hashes).items() if count > 1}
    sequences = Counter(str(sample.get("sequence_id")) for sample in samples)
    overlap = sorted(set(sequences) & train_sequences)
    hash_overlap = sorted(set(hashes) & train_hashes)
    if overlap or hash_overlap:
        raise RuntimeError("Validation shares a sequence or image hash with the 128-image manifest.")
    profile_model = build("nano").to(device)
    profile = _profile(profile_model, device)
    del profile_model
    model = AirportVisionNetV2().to(device)
    payload = load_research_checkpoint(_CHECKPOINT, model, policy="weights-only")
    if int(payload["globalStep"]) != 32000 or model.parameter_count() != NANO_PARAMETERS:
        raise RuntimeError("The validation checkpoint is not the Nano endpoint.")
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    predictions: list[dict] = []
    aware_predictions: list[dict] = []
    masked_predictions: list[dict] = []
    truths: list[dict] = []
    sources: list[str] = []
    sequence_ids: list[str] = []
    unknown_predictions = 0
    foreign = 0
    matched = 0
    class_hits = 0
    masked_hits = 0
    centers: list[float] = []
    widths: list[float] = []
    heights: list[float] = []
    narrow_hits = 0
    narrow_total = 0
    small_hits = 0
    small_total = 0
    background_sum = 0.0
    background_count = 0
    confusion = [[0 for _ in _NAMES] for _ in _NAMES]
    focus = {name: {"objects": 0, "foreignWinners": 0} for name in ("safety-vest", "tug", "connected-catering-truck", "baggage-truck", "connected-boarding-bridge", "cargo-loading-equipment")}
    overlays = 0
    hash_failures = 0
    quarantined = 0
    for sample in samples:
        quarantined += len(sample.get("quarantined_boxes") or [])
    for start in range(0, len(samples), _BATCH):
        chunk = samples[start : start + _BATCH]
        images = []
        targets = []
        for sample in chunk:
            path = Path(str(sample["image"]))
            if _sha256(path) != str(sample["sha256"]):
                hash_failures += 1
                raise RuntimeError(f"Validation image hash does not match the manifest: {sample['sample_id']}.")
            image, target = prepare_detection(sample, _SIZE, device)
            images.append(image)
            targets.append(target)
        batch = torch.stack(images)
        with torch.no_grad():
            outputs = model(batch)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
        masked_logits = outputs["logits"].float().clone()
        for index, sample in enumerate(chunk):
            allowed = SOURCE_SUPERVISED_DETECTION[str(sample["source"])]
            keep = torch.tensor(
                [class_id in allowed for class_id, _name in DETECTION_CLASSES],
                device=device,
            )
            masked_logits[index, :, :-1] = masked_logits[index, :, :-1].masked_fill(~keep, -1.0e4)
        masked = decode_queries({"logits": masked_logits, "boxes": outputs["boxes"]}, (_SIZE, _SIZE), score_threshold=0.05)
        names = _NAMES
        for index, sample in enumerate(chunk):
            source = str(sample["source"])
            allowed_names = _allowed(source)
            roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), targets[index], (_SIZE, _SIZE))
            probability = torch.softmax(outputs["logits"][index].float(), dim=-1)
            matched_queries = {int(query) for query in roles["query_index"].tolist()}
            foreground = probability[:, :-1].amax(dim=-1)
            for query in range(int(foreground.shape[0])):
                if query not in matched_queries:
                    background_sum += float(foreground[query])
                    background_count += 1
            labels = targets[index]["labels"]
            winner = probability[:, :-1].argmax(dim=-1)
            masked_probability = torch.softmax(masked_logits[index], dim=-1)
            masked_winner = masked_probability[:, :-1].argmax(dim=-1)
            for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True):
                gt = int(labels[int(target_index)])
                pred = int(winner[int(query)])
                confusion[gt][pred] += 1
                matched += 1
                class_hits += int(pred == gt)
                masked_hits += int(int(masked_winner[int(query)]) == gt)
                foreign += int(names[pred] not in allowed_names)
                chosen = outputs["boxes"][index, int(query)].float()
                truth = roles["normalized"][int(target_index)]
                center = float(torch.stack(((chosen[0] - truth[0]) * _SIZE, (chosen[1] - truth[1]) * _SIZE)).norm())
                centers.append(center)
                widths.append(float(chosen[2] / truth[2].clamp(min=1e-6)))
                heights.append(float(chosen[3] / truth[3].clamp(min=1e-6)))
                area = float(truth[2] * truth[3]) * _SIZE * _SIZE
                short = min(float(truth[2]), float(truth[3])) * _SIZE
                paired = cxcywh_to_xyxy(torch.stack((chosen, truth)), _SIZE, _SIZE)
                object_iou = float(box_iou(paired[:1], paired[1:2])[0, 0])
                if short < 16:
                    narrow_total += 1
                    narrow_hits += int(object_iou >= 0.5)
                if area < 32 * 32:
                    small_total += 1
                    small_hits += int(object_iou >= 0.5)
                gt_name = names[gt]
                if gt_name in focus:
                    focus[gt_name]["objects"] += 1
                    focus[gt_name]["foreignWinners"] += int(names[pred] not in allowed_names)
                if gt_name == "safety-vest" and names[pred] not in allowed_names and overlays < 8:
                    path = _RUNS / "overlays" / f"vest-{sample['sample_id']}.jpg"
                    _overlay(images[index], targets[index], decoded[index], path)
                    overlays += 1
            aware, dropped = drop_unknown_class_predictions(decoded[index].detach().cpu(), source)
            unknown_predictions += dropped
            predictions.append(_pack(decoded[index].detach().cpu()))
            aware_predictions.append(_pack(aware))
            masked_predictions.append(_pack(masked[index].detach().cpu()))
            truths.append(_truth(targets[index]))
            sources.append(source)
            sequence_ids.append(str(sample.get("sequence_id")))
        if (start // _BATCH) % 25 == 0:
            print(json.dumps({"validated": start + len(chunk), "of": len(samples)}), flush=True)
    indexes = list(range(len(samples)))
    unrestricted = _group_score(predictions, truths, indexes)
    annotation_aware = _group_score(aware_predictions, truths, indexes)
    source_masked = _group_score(masked_predictions, truths, indexes)
    by_source = {}
    for source in sorted(set(sources)):
        chosen = [index for index, value in enumerate(sources) if value == source]
        by_source[source] = _group_score(predictions, truths, chosen)
    by_sequence = {}
    for sequence in sorted(set(sequence_ids)):
        chosen = [index for index, value in enumerate(sequence_ids) if value == sequence]
        summary = _group_score(predictions, truths, chosen)
        by_sequence[sequence] = {
            "images": len(chosen),
            "ap50": summary["ap50"],
            "precisionAt50": summary["precisionAt50"],
            "recallAt50": summary["recallAt50"],
            "groundTruth": summary["groundTruth"],
        }
    visual_indexes = list(range(0, len(samples), max(len(samples) // 8, 1)))[:8]
    visuals = []
    for index in visual_indexes:
        image, target = prepare_detection(samples[index], _SIZE, device)
        visuals.append(_visual(model, image, target))
    family = {name: build(name).parameter_count() for name in FAMILY}
    elapsed = time.perf_counter() - started
    record = {
        "checkpoint": str(_CHECKPOINT),
        "globalStep": 32000,
        "parameters": NANO_PARAMETERS,
        "fingerprint": _FINGERPRINT,
        "learnedInference": "full softmax, score 0.05, class-wise NMS 0.5, max 100",
        "testOpened": False,
        "alignment": coverage(),
        "screening": SCREENING,
        "audit": {
            "validationImages": len(samples),
            "validationSequences": len(sequences),
            "supervisedObjects": sum(int(truth["labels"].shape[0]) for truth in truths),
            "quarantinedBoxes": quarantined,
            "duplicateShaGroups": len(duplicate_groups),
            "hashFailures": hash_failures,
            "trainSequenceOverlap": overlap,
            "trainHashOverlap": hash_overlap,
            "cameraField": None,
            "cameraNote": "The manifest has sequence_id and no camera id. Sequence separation is not camera independence.",
            "sources": dict(Counter(sources)),
            "personCoverage": dict(Counter(str(sample.get("person_coverage")) for sample in samples)),
            "knownDetectionClassesNote": "known_detection_classes is the set of class names present in an image's boxes. It is not a closed-world negative list.",
        },
        "hardware": {
            **profile,
            "evaluationPeakAllocated": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
            "evaluationPeakReserved": int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else 0,
            "elapsedSeconds": _num(elapsed),
            "imagesPerSecond": _num(len(samples) / elapsed),
        },
        "familyParameters": family,
        "unrestricted": unrestricted,
        "annotationAware": {
            **annotation_aware,
            "unknownClassPredictionsExcluded": unknown_predictions,
            "note": "Predictions outside the source label set are counted here as unknown, not as verified false positives. Learned inference still emits them.",
        },
        "sourceMasked": {
            **source_masked,
            "note": "Diagnostic softmax over the source label set. Not used by learned inference.",
        },
        "perSource": by_source,
        "perSequence": by_sequence,
        "matchedQueries": {
            "matched": matched,
            "classificationAccuracy": _num(class_hits / matched) if matched else None,
            "sourceMaskedClassificationAccuracy": _num(masked_hits / matched) if matched else None,
            "foreignWinners": foreign,
            "foreignWinnerRate": _num(foreign / matched) if matched else None,
            "medianCenterPx": _percentile(centers, 0.5),
            "centerP90Px": _percentile(centers, 0.9),
            "centerP95Px": _percentile(centers, 0.95),
            "medianWidthRatio": _percentile(widths, 0.5),
            "medianHeightRatio": _percentile(heights, 0.5),
            "narrowObjects": narrow_total,
            "narrowRecall": _num(narrow_hits / narrow_total) if narrow_total else None,
            "smallObjects": small_total,
            "smallRecall": _num(small_hits / small_total) if small_total else None,
            "meanUnmatchedForeground": _num(background_sum / background_count) if background_count else None,
            "focus": focus,
        },
        "confusionMatchedQuery": {"classes": _NAMES, "counts": confusion},
        "visualSample": {
            "images": visual_indexes,
            "blankL1": _num(sum(float(item["blankPermutationL1"]) for item in visuals) / len(visuals)),
            "flipCenterPx": _num(sum(float(item["flipCenterPixels"]) for item in visuals) / len(visuals)),
        },
        "git": git_provenance(_ROOT),
        "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.generalization",
    }
    _RUNS.mkdir(parents=True, exist_ok=True)
    path = _RUNS / "validation.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    (_RUNS / "status.json").write_text(
        json.dumps(
            {
                "phase": "v0.3.4-validation",
                "globalStep": 32000,
                "checkpoint": str(_CHECKPOINT),
                "fingerprint": _FINGERPRINT,
                "validationImages": len(samples),
                "unrestrictedAp50": unrestricted["ap50"],
                "sourceMaskedAp50": source_masked["ap50"],
                "foreignWinnerRate": record["matchedQueries"]["foreignWinnerRate"],
                "alignmentTrained": False,
                "testOpened": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "wrote": str(path),
                "ap50": unrestricted["ap50"],
                "masked": source_masked["ap50"],
                "aware": annotation_aware["ap50"],
                "foreign": record["matchedQueries"]["foreignWinnerRate"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
