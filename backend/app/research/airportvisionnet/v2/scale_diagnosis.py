"""Post-hoc measurements for the stopped v0.3.5 Nano run.

Loads the checkpoint selected by validation AP50–95. Does not train and does
not open the test split.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.criterion import supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.generalization import _percentile, _profile
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recovery import _visual
from app.research.airportvisionnet.v2.research_checkpoint import load_research_checkpoint
from app.research.airportvisionnet.v2.scale import _RUNS, _load_split, score_samples
from app.research.airportvisionnet.v2.sixteen import _SIZE, _num, _oracle


def main() -> None:
    device = _device()
    selected = json.loads((_RUNS / "selected.json").read_text(encoding="utf-8"))
    checkpoint = Path(str(selected["checkpoint"]))
    profile = _profile(AirportVisionNetV2().to(device), device)
    model = AirportVisionNetV2().to(device)
    load_research_checkpoint(checkpoint, model, policy="weights-only")
    model.eval()
    samples = load_manifest()
    manifest = json.loads((_RUNS / "manifest.json").read_text(encoding="utf-8"))
    training = _load_split(
        [sample for sample in samples if sample.get("split") == "train"],
        {str(row["sha256"]) for row in manifest["images"]},
    )
    if len(training) != 1024:
        raise RuntimeError(f"The frozen manifest resolved to {len(training)} training images.")
    print(json.dumps({"diagnosis": "training-score"}), flush=True)
    train_score = score_samples(model, training, device)
    validation = development_samples(samples, "val", representatives_only=False)
    probe = sorted(validation, key=lambda sample: str(sample["sha256"]))[:48]
    probe_images = []
    probe_targets = []
    for sample in probe:
        image, target = prepare_detection(sample, _SIZE, device)
        probe_images.append(image)
        probe_targets.append(target)
    oracle = _oracle(model, torch.stack(probe_images), probe_targets)
    with torch.no_grad():
        probe_outputs = model(torch.stack(probe_images))
    entropies = []
    masses = []
    for index, target in enumerate(probe_targets):
        roles = supervision_roles(probe_outputs["logits"][index].float(), probe_outputs["boxes"][index].float(), target, (_SIZE, _SIZE))
        weights = probe_outputs["weights"][index].float().mean(0)
        for query in roles["query_index"].tolist():
            distribution = weights[int(query)].clamp(min=1.0e-8)
            distribution = distribution / distribution.sum()
            entropies.append(float(-(distribution * distribution.log()).sum()))
            masses.append(float(distribution.max()))
    confusion = [[0 for _ in _NAMES] for _ in _NAMES]
    centers: list[float] = []
    predictions = []
    truths = []
    overlays = 0
    visual_indexes = list(range(0, len(validation), max(len(validation) // 8, 1)))[:8]
    visuals = []
    print(json.dumps({"diagnosis": "validation", "images": len(validation)}), flush=True)
    for start in range(0, len(validation), 4):
        chunk = validation[start : start + 4]
        images = []
        targets = []
        for sample in chunk:
            image, target = prepare_detection(sample, _SIZE, device)
            images.append(image)
            targets.append(target)
        with torch.no_grad():
            outputs = model(torch.stack(images))
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
        for index, sample in enumerate(chunk):
            roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), targets[index], (_SIZE, _SIZE))
            probability = torch.softmax(outputs["logits"][index].float(), dim=-1)
            winner = probability[:, :-1].argmax(dim=-1)
            labels = targets[index]["labels"]
            for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True):
                gt = int(labels[int(target_index)])
                pred = int(winner[int(query)])
                confusion[gt][pred] += 1
                chosen = outputs["boxes"][index, int(query)].float()
                truth = roles["normalized"][int(target_index)]
                centers.append(float(torch.stack(((chosen[0] - truth[0]) * _SIZE, (chosen[1] - truth[1]) * _SIZE)).norm()))
            predictions.append(_pack(decoded[index].detach().cpu()))
            truths.append(_truth(targets[index]))
            absolute = start + index
            if absolute in visual_indexes and overlays < 8:
                path = _RUNS / "overlays" / f"val-{absolute}-{sample['sample_id']}.jpg"
                _overlay(images[index], targets[index], decoded[index], path)
                visuals.append(_visual(model, images[index], targets[index]))
                overlays += 1
    scored = summarize_detections(predictions, truths, _NAMES)
    ordered = sorted(centers)
    top_confusion = []
    for gt, row in enumerate(confusion):
        ranked = sorted(((count, pred) for pred, count in enumerate(row) if count), reverse=True)[:3]
        if ranked:
            top_confusion.append({"groundTruth": _NAMES[gt], "predictions": [{"class": _NAMES[pred], "count": count} for count, pred in ranked]})
    record = {
        "checkpoint": str(checkpoint),
        "selected": selected["selected"],
        "trainingScore": {
            key: train_score[key]
            for key in (
                "ap50",
                "ap50To95",
                "precisionAt50",
                "recallAt50",
                "truePositive",
                "falsePositive",
                "groundTruth",
                "sourceMaskedAp50",
                "foreignWinnerRate",
                "classificationAccuracy",
                "medianCenterPx",
                "classAgnosticRecall",
                "sizeRecall",
                "perClass",
                "perSource",
            )
        },
        "validationCounts": {
            "truePositive": scored["truePositive"],
            "falsePositive": scored["falsePositive"],
            "falseNegative": int(scored["groundTruth"]) - int(scored["truePositive"]),
            "groundTruth": scored["groundTruth"],
            "precisionAt50": _num(scored["precisionAt50"]),
            "recallAt50": _num(scored["recallAt50"]),
            "ap50": _num(scored["ap50"]),
        },
        "centerPercentilesPx": {
            "p50": _percentile(ordered, 0.5),
            "p90": _percentile(ordered, 0.9),
            "p95": _percentile(ordered, 0.95),
        },
        "oracleProbe": {
            mode: {"ap50": _num(oracle[mode]["ap50"]), "recallAt50": _num(oracle[mode].get("recallAt50"))}
            for mode in ("groundTruthClass", "groundTruthCenter", "groundTruthSize", "groundTruthGeometry", "rankMatchedFirst")
        },
        "attention": {
            "meanEntropy": _num(sum(entropies) / len(entropies)) if entropies else None,
            "meanMaxTokenMass": _num(sum(masses) / len(masses)) if masses else None,
            "uniformEntropyLn8400": 9.036,
        },
        "visualSample": {
            "indexes": visual_indexes,
            "blankL1": _num(sum(float(item["blankPermutationL1"]) for item in visuals) / len(visuals)) if visuals else None,
            "flipCenterPx": _num(sum(float(item["flipCenterPixels"]) for item in visuals) / len(visuals)) if visuals else None,
        },
        "confusionTop": top_confusion,
        "hardwareProfile": profile,
        "checkpointBytes": {path.name: path.stat().st_size for path in sorted(_RUNS.glob("*.pt"))},
        "composition": {
            "selected": manifest["selected"],
            "pool": manifest["pool"],
            "sources": manifest["sources"],
            "sequences": manifest["sequences"],
            "objects": sum(manifest["classObjectCounts"].values()),
            "maxObjects": manifest["maxObjects"],
            "quarantinedBoxes": manifest["quarantinedBoxes"],
            "overlapWith128": len(manifest["overlapWith128"]),
            "validationHashOverlap": len(manifest["validationHashOverlap"]),
            "validationSequenceOverlap": len(manifest["validationSequenceOverlap"]),
            "baggageTruckImages": manifest["classImageCounts"].get("baggage-truck", 0),
            "multiSourceClasses": manifest["multiSourceClasses"],
            "sizeBins": manifest["sizeBins"],
            "resolutions": manifest["resolutions"],
        },
        "classSupport": dict(Counter(name for row in manifest["images"] for name in row["classes"])),
    }
    (_RUNS / "diagnosis.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    (_RUNS / "confusion.json").write_text(json.dumps({"classes": _NAMES, "counts": confusion}, indent=2), encoding="utf-8")
    print(json.dumps({"diagnosis": "written", "trainAp50": train_score["ap50"], "validationAp50": _num(scored["ap50"])}), flush=True)


if __name__ == "__main__":
    main()
