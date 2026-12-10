"""Exposure-matched Nano training on the frozen 128-image coverage manifest.

v0.3.2 was not present in the repository: no report, no run directory, and no
checkpoint. This runner is that experiment. It starts from random weights,
uses the sixteen-image recipe, and does not load the sixteen-image checkpoint.

Declared before the first update:

- 128 train representatives from proposed-128.json
- batch size 4, so 32 updates is one pass
- 32,000 updates, which is 1,000 exposures per image
- one AdamW reset after 300 completed updates
- seed 4101
- no class weights
- score threshold 0.05
- no early stop on training AP

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.intermediate
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.v2.convergence import _move_optimizer, _rows, _step
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw, reseed_historical_boundary, reset_optimizer
from app.research.airportvisionnet.v2.recovery import _visual
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.sixteen import (
    _BATCH,
    _ROOT,
    _SIGMA,
    _SIZE,
    _describe_selected,
    _forward,
    _num,
    _score_indexes,
)
from app.research.unified.accounting import stem_of
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

_RULE = "v0.3.2-coverage-128-v1"
_ENDPOINT = 32_000
_RESET = 300
_SEED = 4101
_MILESTONES = (1000, 2000, 4000, 8000, 16000, 32000)
_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "intermediate-scale-learning"
_PROPOSAL = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "external"
    / "runs"
    / "sanity"
    / "v2"
    / "class-balanced-learning"
    / "proposed-128.json"
)
_STATUS = _RUNS / "status.json"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _fingerprint(images: list[dict]) -> str:
    payload = [(row["sha256"], row["annotationSha256"], row["role"]) for row in images]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_manifest(samples: list[dict]) -> dict[str, object]:
    proposal = json.loads(_PROPOSAL.read_text(encoding="utf-8"))
    if int(proposal["count"]) != 128 or len(proposal["images"]) != 128:
        raise RuntimeError("The 128-image proposal is not 128 images.")
    reps = {str(sample["sha256"]): sample for sample in development_samples(samples, "train", representatives_only=True)}
    mates: dict[tuple[str, str], int] = {}
    for sample in samples:
        if sample.get("split") != "train":
            continue
        key = (str(sample.get("source")), stem_of(str(sample["image"])))
        mates[key] = mates.get(key, 0) + 1
    images = []
    for row in proposal["images"]:
        sample = reps.get(str(row["sha256"]))
        if sample is None:
            raise RuntimeError("A proposed image is not a train representative.")
        described = _describe_selected(sample, str(row["pickedFor"]), "coverage-128", mates)
        if described["source"] != row["source"] or described["sequence"] != row["sequence"]:
            raise RuntimeError("The proposal no longer matches the training manifest.")
        if int(described["objects"]) > 64:
            raise RuntimeError(f"{described['sha256']} has more objects than queries.")
        images.append(described)
    order = sorted(range(len(images)), key=lambda index: str(images[index]["sha256"]))
    groups = [order[start : start + _BATCH] for start in range(0, len(images), _BATCH)]
    if len(groups) != 32 or any(len(group) != _BATCH for group in groups):
        raise RuntimeError("128 images do not form 32 batches of 4.")
    return {
        "rule": _RULE,
        "fingerprint": _fingerprint(images),
        "images": images,
        "batchGroups": groups,
        "budget": {
            "updates": _ENDPOINT,
            "stepsPerPass": 32,
            "exposuresPerImage": _ENDPOINT // 32,
            "resetStep": _RESET,
            "seed": _SEED,
            "classWeights": None,
        },
    }


def freeze_manifest(samples: list[dict]) -> dict[str, object]:
    payload = build_manifest(samples)
    path = _RUNS / "manifest.json"
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != payload["fingerprint"] or existing.get("rule") != _RULE:
            raise RuntimeError("The 128-image manifest changed after it was frozen.")
        return existing
    _write_json(path, payload)
    return payload


def _load_images(manifest: dict, device: torch.device):
    by_hash = {str(sample["sha256"]): sample for sample in load_manifest() if sample.get("split") == "train"}
    prepared = []
    identities = []
    for image_index, row in enumerate(manifest["images"]):
        raw = by_hash[str(row["sha256"])]
        image, target = prepare_detection(raw, _SIZE, device)
        if int(target["boxes"].shape[0]) != int(row["objects"]):
            raise RuntimeError(f"Image {image_index} dropped or added a supervised box.")
        prepared.append((image, target))
        allowed = SOURCE_SUPERVISED_DETECTION[str(row["source"])]
        cursor = 0
        for box in raw["detection_boxes"]:
            class_id = int(box["classId"])
            if class_id not in allowed:
                continue
            names = [name for class_id_, name in DETECTION_CLASSES]
            compact = {class_id_: index for index, (class_id_, _name) in enumerate(DETECTION_CLASSES)}
            if class_id not in compact:
                continue
            source_w = float(box["width"]) * int(row["resolution"][0])
            identities.append(
                {
                    "image": image_index,
                    "targetIndex": cursor,
                    "role": row["role"],
                    "cohort": row["cohort"],
                    "className": names[compact[class_id]],
                    "sourceWh": [_num(source_w), _num(float(box["height"]) * int(row["resolution"][1]))],
                    "bin": "narrow" if source_w < 16.0 else "wide",
                }
            )
            cursor += 1
        if cursor != int(row["objects"]):
            raise RuntimeError(f"Image {image_index} identity count drifted.")
    images = torch.stack([image for image, _target in prepared])
    targets = [target for _image, target in prepared]
    return images, targets, identities


def _allowed_names(source: str) -> set[str]:
    allowed = SOURCE_SUPERVISED_DETECTION[source]
    return {name for class_id, name in DETECTION_CLASSES if class_id in allowed}


def _mask_logits(logits: torch.Tensor, sources: list[str]) -> torch.Tensor:
    masked = logits.clone()
    names = [name for _class_id, name in DETECTION_CLASSES]
    for index, source in enumerate(sources):
        allowed = _allowed_names(source)
        keep = torch.tensor([name in allowed for name in names], device=logits.device)
        masked[index, :, :-1] = masked[index, :, :-1].masked_fill(~keep, -1.0e4)
    return masked


def _foreign(rows: list[dict], sources: list[str]) -> dict[str, object]:
    foreign = 0
    for row in rows:
        allowed = _allowed_names(sources[int(row["image"])])
        if str(row["predictedClass"]) not in allowed:
            foreign += 1
    return {
        "matched": len(rows),
        "foreignWinners": foreign,
        "foreignWinnerRate": _num(foreign / len(rows)) if rows else None,
    }


def _evaluate(model, images, targets, identities, manifest, step: int) -> dict[str, object]:
    model.eval()
    outputs, decoded = _forward(model, images)
    sources = [str(row["source"]) for row in manifest["images"]]
    rows = _rows(outputs, targets, identities)
    masked_logits = _mask_logits(outputs["logits"].float(), sources)
    masked_decoded = decode_queries({"logits": masked_logits, "boxes": outputs["boxes"]}, (_SIZE, _SIZE), score_threshold=0.05)
    indexes = list(range(len(targets)))
    by_source = {}
    for source in sorted(set(sources)):
        chosen = [index for index, value in enumerate(sources) if value == source]
        by_source[source] = _score_indexes(decoded, targets, chosen)
    centers = sorted(float(row["centerPx"]) for row in rows)
    widths = sorted(float(row["widthRatio"]) for row in rows)
    heights = sorted(float(row["heightRatio"]) for row in rows)
    narrow = [row for row in rows if row["bin"] == "narrow"]
    wide = [row for row in rows if row["bin"] == "wide"]
    mismatches = sum(1 for row in rows if row["predictedClass"] != row["className"])
    masked_rows = _rows({**outputs, "logits": masked_logits}, targets, identities)
    masked_mismatches = sum(1 for row in masked_rows if row["predictedClass"] != row["className"])
    visual_indexes = list(range(0, len(targets), 16))[:8]
    visuals = [_visual(model, images[index], targets[index]) for index in visual_indexes]
    unrestricted = _score_indexes(decoded, targets, indexes)
    masked = _score_indexes(masked_decoded, targets, indexes)
    return {
        "step": step,
        "exposuresPerImage": step // 32,
        "unrestricted": unrestricted,
        "sourceMasked": masked,
        "gapAp50": _num(float(masked["ap50"] or 0) - float(unrestricted["ap50"] or 0)),
        "foreign": _foreign(rows, sources),
        "perSource": by_source,
        "matchedClassificationAccuracy": _num((len(rows) - mismatches) / len(rows)) if rows else None,
        "sourceMaskedClassificationAccuracy": _num((len(masked_rows) - masked_mismatches) / len(masked_rows)) if masked_rows else None,
        "narrowRecall": _num(sum(float(row["iou"]) >= 0.5 for row in narrow) / len(narrow)) if narrow else None,
        "wideRecall": _num(sum(float(row["iou"]) >= 0.5 for row in wide) / len(wide)) if wide else None,
        "medianCenterPx": _num(centers[len(centers) // 2]) if centers else None,
        "medianWidthRatio": _num(widths[len(widths) // 2]) if widths else None,
        "medianHeightRatio": _num(heights[len(heights) // 2]) if heights else None,
        "visualSample": {
            "images": visual_indexes,
            "blankL1": _num(sum(float(item["blankPermutationL1"]) for item in visuals) / len(visuals)),
            "flipCenterPx": _num(sum(float(item["flipCenterPixels"]) for item in visuals) / len(visuals)),
        },
        "note": "Source-masked scores are a diagnostic. Learned inference uses the full softmax.",
    }


def _save(path: Path, model, optimizer, step: int, resets: int, manifest: dict, metrics: dict | None) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training={"name": _RULE, "seed": _SEED, "endpoint": _ENDPOINT, "resetStep": _RESET, "classWeights": None},
        model_config={"queries": 64, "parameters": model.parameter_count(), "sigma": _SIGMA},
        data_order=[str(row["sha256"]) for row in manifest["images"]],
        sample_position=step % 32,
        best={"step": _ENDPOINT, "rule": "score the declared endpoint, not the best training step"},
        role="final" if step == _ENDPOINT else "snapshot",
        git=git_provenance(_ROOT),
        extra={"resets": resets, "rule": _RULE, "fingerprint": manifest["fingerprint"]},
    )
    if metrics:
        _write_json(path.with_suffix(".json"), {"step": step, "metrics": metrics})


def _status(step: int, resets: int, manifest: dict, metrics: dict | None, started: float) -> None:
    _write_json(
        _STATUS,
        {
            "phase": "v0.3.2-coverage-128",
            "variant": "nano",
            "globalStep": step,
            "resets": resets,
            "endpoint": _ENDPOINT,
            "remainingUpdates": _ENDPOINT - step,
            "latestCheckpoint": str(_RUNS / "seed-4101-latest.pt"),
            "fingerprint": manifest["fingerprint"],
            "latestMetrics": None
            if metrics is None
            else {
                "step": metrics["step"],
                "unrestrictedAp50": metrics["unrestricted"]["ap50"],
                "sourceMaskedAp50": metrics["sourceMasked"]["ap50"],
                "foreignWinnerRate": metrics["foreign"]["foreignWinnerRate"],
            },
            "elapsedSeconds": _num(time.perf_counter() - started),
            "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.intermediate",
        },
    )


def main() -> None:
    started = time.perf_counter()
    print(json.dumps({"intermediate": "start", "endpoint": _ENDPOINT, "rule": _RULE}), flush=True)
    _RUNS.mkdir(parents=True, exist_ok=True)
    samples = load_manifest()
    manifest = freeze_manifest(samples)
    device = _device()
    images, targets, identities = _load_images(manifest, device)
    objects = sum(int(target["labels"].shape[0]) for target in targets)
    print(json.dumps({"images": int(images.shape[0]), "objects": objects, "fingerprint": manifest["fingerprint"]}), flush=True)
    groups = manifest["batchGroups"]
    latest = _RUNS / "seed-4101-latest.pt"
    if latest.is_file():
        model = AirportVisionNetV2().to(device)
        optimizer = new_adamw(model)
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resets"])
        if payload["extra"].get("fingerprint") != manifest["fingerprint"]:
            raise RuntimeError("Resume checkpoint belongs to a different 128-image manifest.")
        if int(payload["extra"].get("resets", 0)) > 1:
            raise RuntimeError("The 128-image run allows one reset.")
    else:
        torch.manual_seed(_SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(_SEED)
        model = AirportVisionNetV2().to(device)
        if model.parameter_count() != 822_407:
            raise RuntimeError("The 128-image run is the Nano detector.")
        optimizer = new_adamw(model)
        completed = 0
        resets = 0
    if completed >= _ENDPOINT:
        print(json.dumps({"intermediate": "complete", "step": completed}), flush=True)
        return
    _status(completed, resets, manifest, None, started)
    while completed < _ENDPOINT:
        if resets > 1 or (completed > _RESET and resets != 1) or (completed < _RESET and resets != 0):
            raise RuntimeError("Reset state does not match the declared recipe.")
        group = groups[completed % len(groups)]
        loss_value, _attention, _grad, _update = _step(model, optimizer, images[group], [targets[index] for index in group])
        if not torch.isfinite(torch.tensor(loss_value)):
            raise RuntimeError("The 128-image loss is not finite.")
        completed += 1
        if completed == _RESET and resets == 0:
            reseed_historical_boundary(_SEED)
            optimizer, resets = reset_optimizer(model, completed, resets)
        if completed % 100 == 0:
            print(json.dumps({"update": completed, "loss": _num(loss_value), "exposures": completed // 32}), flush=True)
        if completed in _MILESTONES or (completed % 1000 == 0):
            metrics = _evaluate(model, images, targets, identities, manifest, completed) if completed in _MILESTONES else None
            _save(latest, model, optimizer, completed, resets, manifest, metrics)
            if completed in _MILESTONES:
                _save(_RUNS / f"seed-4101-step-{completed}.pt", model, optimizer, completed, resets, manifest, metrics)
                print(
                    json.dumps(
                        {
                            "step": completed,
                            "ap50": metrics["unrestricted"]["ap50"],
                            "maskedAp50": metrics["sourceMasked"]["ap50"],
                            "foreign": metrics["foreign"]["foreignWinnerRate"],
                            "precision": metrics["unrestricted"]["precisionAt50"],
                            "recall": metrics["unrestricted"]["recallAt50"],
                        }
                    ),
                    flush=True,
                )
            _status(completed, resets, manifest, metrics, started)
    print(json.dumps({"intermediate": "complete", "step": completed}), flush=True)


if __name__ == "__main__":
    main()
