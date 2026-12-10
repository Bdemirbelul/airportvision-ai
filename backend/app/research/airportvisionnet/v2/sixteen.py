"""Sixteen-image learning run for AirportVisionNet v0.2.1.

The architecture, loss, decoder, Gaussian sigma, and 0.05 score are the Gate 2
recipe. Training starts from a random initialization. The four-image checkpoint
is not loaded. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.sixteen
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.four_image_sanity import select_images
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.metrics import _class_pairs, _decisions, summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.records import FROZEN_SEQUENCES
from app.research.airportvisionnet.sanity import _overlay
from app.research.unified.accounting import stem_of
from app.research.airportvisionnet.v2.convergence import _move_optimizer, _rows, _slim, _step
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.geometry_audit import _apply_oracle, _rows_for_image
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.native_resolution import _latency
from app.research.airportvisionnet.v2.precision_audit import _mutate_score, _score_tensors
from app.research.airportvisionnet.v2.recipe import new_adamw, reseed_historical_boundary, reset_optimizer
from app.research.airportvisionnet.v2.recovery import _visual
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.stability import _write_attention
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, SOURCE_SUPERVISED_DETECTION
from app.research.airportvisionnet.evaluation_stability import _device

_ROOT = Path(__file__).resolve().parents[5]
_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "sixteen-image-learning"
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.3.0-sixteen-image.json"
_SIZE = 640
_QUERIES = 64
_BATCH = 4
_IMAGES = 16
_ENDPOINT = 4000
_RESET = 300
_MILESTONES = (300, 600, 1000, 1500, 2000, 2500, 3000, 3500, 4000)
_SEEDS = (4101, 4102, 4103)
_SIGMA = 0.01
_NARROW_SOURCE_PX = 16.0
_RULE = "v0.3.0-sixteen-v1"
_MANIFEST = _RUNS / "manifest.json"
_OVERLAYS = _RUNS / "overlays"


def _num(value: float | None) -> float | None:
    if value is None:
        return None
    return float(f"{float(value):.6g}")


def sixteen_config() -> dict[str, object]:
    """Budget and checkpoint rule, fixed before the pilot sees a score."""
    return {
        "name": "airportvisionnet-v2-sixteen-restart300-endpoint4000",
        "parent": "airportvisionnet-v2-restart300-endpoint1000",
        "initialization": "random",
        "loadsFourImageCheckpoint": False,
        "images": _IMAGES,
        "batchSize": _BATCH,
        "totalSteps": _ENDPOINT,
        "resetStep": _RESET,
        "resets": 1,
        "repeatedResets": False,
        "milestones": list(_MILESTONES),
        "optimizer": "AdamW",
        "lr": 1e-4,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weightDecay": 1e-4,
        "clip": 1.0,
        "scheduler": None,
        "sigma": _SIGMA,
        "attentionWeight": 1.0,
        "relativeCenterWeight": 0.0,
        "auxiliaryLogSizeWeight": 0.0,
        "sizeObjective": "absolute",
        "backgroundNorm": "matched",
        "augmentation": None,
        "scoreThreshold": 0.05,
        "nmsIou": 0.5,
        "maxDetections": 100,
        "queries": _QUERIES,
        "historicalReseedAtReset": True,
        "selection": (
            "Every trained seed is scored at step 4000. Earlier milestones are diagnostic "
            "and cannot replace the endpoint."
        ),
        "screen": (
            "Seeds 4102 and 4103 start only when seed 4101 at step 4000 has sixteen-image "
            "AP50, precision, and recall each at least 0.90. That screen is a provisional "
            "diagnostic. It is not an official Gate 3."
        ),
    }


def exposure_budget() -> dict[str, object]:
    """Gate 2 saw four images on every update. This run keeps that batch of four."""
    steps_per_pass = _IMAGES // _BATCH
    gate2_updates = 1000
    return {
        "gate2BatchSize": _BATCH,
        "gate2Updates": gate2_updates,
        "gate2ImagesPerUpdate": _BATCH,
        "gate2ExposuresPerImage": gate2_updates,
        "sixteenImages": _IMAGES,
        "imagesPerUpdate": _BATCH,
        "stepsPerPass": steps_per_pass,
        "updateMatchedUpdates": gate2_updates,
        "updateMatchedExposuresPerImage": gate2_updates // steps_per_pass,
        "exposureMatchedUpdates": gate2_updates * steps_per_pass,
        "exposureMatchedExposuresPerImage": gate2_updates,
        "declaredUpdates": _ENDPOINT,
        "declaredEpochs": _ENDPOINT // steps_per_pass,
        "resetStep": _RESET,
        "exposuresAtReset": _RESET // steps_per_pass,
        "positiveObjectExposures": "object count times exposures per image",
    }


def exposures_after(updates: int) -> int:
    """How many times each image has been optimized after a whole number of passes."""
    if updates < 0:
        raise ValueError("Updates cannot be negative.")
    steps_per_pass = _IMAGES // _BATCH
    if updates % steps_per_pass != 0:
        raise ValueError("Exposure is reported on a completed pass over the sixteen images.")
    return updates // steps_per_pass


def selected_step(metrics_by_step: dict[int, dict[str, object]]) -> int:
    """The scored checkpoint is the endpoint, including when an earlier step scores higher."""
    if _ENDPOINT not in metrics_by_step:
        raise RuntimeError("The endpoint checkpoint is missing.")
    return _ENDPOINT


def provisional_pass(metrics: dict[str, object] | None) -> bool:
    """Diagnostic reference only. This does not define Gate 3."""
    if not metrics:
        return False
    needed = ("ap50", "precisionAt50", "recallAt50")
    if any(metrics.get(key) is None for key in needed):
        return False
    return all(float(metrics[key]) >= 0.90 for key in needed)


def should_train_seed(seed: int, seed_4101_endpoint: dict[str, object] | None) -> bool:
    if seed == _SEEDS[0]:
        return True
    return provisional_pass(seed_4101_endpoint)


def gate3_status() -> str:
    """No numeric sixteen-image floor was written for this detector.

    v0.2.2 through v0.2.10 left Gate 3 unstarted. v0.2.10 refused to invent a
    floor. Experiment B stage S3 is a different cell detector and is not applied.
    """
    return "UNDEFINED"


def aggregate_sixteen(seeds: dict[str, dict[str, object]]) -> dict[str, object]:
    """Mean, both standard deviations, and the worst seed. A mean is not a pass."""
    if set(seeds) != {str(seed) for seed in _SEEDS}:
        raise RuntimeError("Aggregation requires seeds 4101, 4102, and 4103.")

    def _column(key: str) -> list[float]:
        return [float(seeds[str(seed)][key]) for seed in _SEEDS]

    def _stats(values: list[float]) -> dict[str, float]:
        mean = sum(values) / len(values)
        population = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        sample = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
        return {
            "mean": _num(mean),
            "populationStd": _num(population),
            "sampleStd": _num(sample),
            "min": _num(min(values)),
            "max": _num(max(values)),
        }

    floors = {
        str(seed): min(float(seeds[str(seed)]["ap50"]), float(seeds[str(seed)]["precisionAt50"]), float(seeds[str(seed)]["recallAt50"]))
        for seed in _SEEDS
    }
    worst = min(floors, key=floors.get)
    return {
        "ap50": _stats(_column("ap50")),
        "precisionAt50": _stats(_column("precisionAt50")),
        "recallAt50": _stats(_column("recallAt50")),
        "worstSeed": worst,
        "worstFloor": _num(floors[worst]),
        "provisional": all(provisional_pass(seeds[str(seed)]) for seed in _SEEDS),
        "officialGate3": gate3_status(),
    }


def capacity_audit(object_counts: list[int], *, queries: int = _QUERIES, max_detections: int = 100) -> dict[str, object]:
    """Every ground-truth box needs its own query. Nothing is dropped to fit."""
    if any(count < 0 for count in object_counts):
        raise ValueError("Object counts cannot be negative.")
    maximum = max(object_counts) if object_counts else 0
    return {
        "queries": queries,
        "maxObjects": maximum,
        "maxDetections": max_detections,
        "everyGroundTruthAssignable": maximum <= queries,
        "backgroundQueries": queries - maximum,
        "decodeCapBelowQueries": max_detections < queries,
    }


def split_census(samples: list[dict]) -> dict[str, object]:
    """Counts the current manifest. The frozen test files are not opened."""
    test_available = [
        sample
        for sample in samples
        if sample.get("split") == "test" and sample.get("detection_supervision") == "available"
    ]
    frozen_test = [sample for sample in test_available if str(sample.get("sequence_id")) in FROZEN_SEQUENCES]
    return {
        "manifestFiles": len(samples),
        "trainDetectionAvailableExcludingFrozen": len(development_samples(samples, "train", representatives_only=False)),
        "valDetectionAvailableExcludingFrozen": len(development_samples(samples, "val", representatives_only=False)),
        "testDetectionAvailable": len(test_available),
        "testFrozenSequence": len(frozen_test),
        "testReadableByDevelopmentLoader": 0,
        "note": (
            "6825 and 1439 match the development loaders. 1444 is the test files whose detection "
            "supervision is available, including frozen ground:02. The development loader refuses the test split."
        ),
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _annotation_sha(boxes: list[dict]) -> str:
    payload = json.dumps(boxes, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _supervised_objects(sample: dict) -> list[dict[str, object]]:
    allowed = SOURCE_SUPERVISED_DETECTION.get(str(sample.get("source")), frozenset())
    objects = []
    for box in sample.get("detection_boxes") or []:
        class_id = box.get("classId")
        if class_id is None or int(class_id) not in CANONICAL_TO_DETECTION:
            continue
        if int(class_id) not in allowed:
            continue
        width = float(box["width"]) * int(sample["width"])
        height = float(box["height"]) * int(sample["height"])
        objects.append(
            {
                "classId": int(class_id),
                "className": _NAMES[CANONICAL_TO_DETECTION[int(class_id)]],
                "width": width,
                "height": height,
            }
        )
    return objects


def _ineligible(sample: dict) -> str | None:
    allowed = SOURCE_SUPERVISED_DETECTION.get(str(sample.get("source")), frozenset())
    for box in sample.get("detection_boxes") or []:
        class_id = box.get("classId")
        if class_id is None or int(class_id) not in CANONICAL_TO_DETECTION:
            return "non-canonical-detection-box"
        if int(class_id) not in allowed:
            return "class-outside-source-mask"
        if not (float(box["width"]) > 0 and float(box["height"]) > 0):
            return "non-positive-box"
    if not _supervised_objects(sample):
        return "no-supervised-object"
    return None


def _candidate(sample: dict) -> dict[str, object]:
    objects = _supervised_objects(sample)
    counts: dict[str, int] = {}
    for row in objects:
        counts[str(row["className"])] = counts.get(str(row["className"]), 0) + 1
    aircraft = [max(float(row["width"]), float(row["height"])) for row in objects if row["className"] == "aircraft"]
    return {
        "sample": sample,
        "sha256": str(sample["sha256"]),
        "source": str(sample.get("source")),
        "sequence": str(sample.get("sequence_id")),
        "objects": len(objects),
        "counts": counts,
        "maxAircraftSide": max(aircraft) if aircraft else 0.0,
    }


def _predicate_rows() -> tuple[tuple[str, object], ...]:
    def _ground(sequence: str, row: dict[str, object]) -> bool:
        return row["source"] == "airport-ground-operations" and row["sequence"] == sequence

    return (
        ("dense-ground-03", lambda row, _ctx: _ground("ground:03", row) and int(row["objects"]) >= 20),
        ("dense-ground-04", lambda row, _ctx: _ground("ground:04", row) and int(row["objects"]) >= 12),
        ("extra-cones-05", lambda row, _ctx: _ground("ground:05", row) and int(row["counts"].get("cone", 0)) >= 3),
        (
            "extra-workers-03",
            lambda row, _ctx: _ground("ground:03", row)
            and int(row["counts"].get("worker", 0)) >= 4
            and int(row["counts"].get("safety-vest", 0)) >= 3,
        ),
        ("extra-tug-05", lambda row, _ctx: _ground("ground:05", row) and int(row["counts"].get("tug", 0)) >= 1),
        ("sparse-ground-05", lambda row, _ctx: _ground("ground:05", row) and 1 <= int(row["objects"]) <= 3),
        ("sparse-ground-03", lambda row, _ctx: _ground("ground:03", row) and 1 <= int(row["objects"]) <= 3),
        (
            "large-aircraft-04",
            lambda row, _ctx: _ground("ground:04", row) and int(row["counts"].get("aircraft", 0)) >= 1 and float(row["maxAircraftSide"]) >= 200,
        ),
        ("fuel-truck-diploma", lambda row, _ctx: row["source"] == "diploma-2" and int(row["counts"].get("fuel-truck", 0)) >= 1),
        (
            "support-truck-diploma",
            lambda row, _ctx: row["source"] == "diploma-2"
            and int(row["counts"].get("baggage-truck", 0)) + int(row["counts"].get("ground-power-unit", 0)) + int(row["counts"].get("catering-truck", 0)) >= 1,
        ),
        (
            "bridge-and-loader",
            lambda row, _ctx: row["source"] == "aircraft-turnaround"
            and int(row["counts"].get("connected-boarding-bridge", 0)) >= 1
            and int(row["counts"].get("cargo-loading-equipment", 0)) >= 1,
        ),
        (
            "pushback-other-camera",
            lambda row, _ctx: row["source"] == "aircraft-turnaround"
            and int(row["counts"].get("connected-pushback-tug", 0)) >= 1
            and row["sequence"] != _ctx.get("bridgeSequence"),
        ),
    )


def _describe_selected(sample: dict, role: str, cohort: str, mates: dict[tuple[str, str], int]) -> dict[str, object]:
    objects = _supervised_objects(sample)
    counts: dict[str, int] = {}
    narrow = 0
    subpixel = 0
    small = medium = large = 0
    for row in objects:
        counts[str(row["className"])] = counts.get(str(row["className"]), 0) + 1
        width = float(row["width"])
        height = float(row["height"])
        if width < _NARROW_SOURCE_PX:
            narrow += 1
        if width < 1.0 or height < 1.0:
            subpixel += 1
        area = width * height
        if area < 32 * 32:
            small += 1
        elif area >= 96 * 96:
            large += 1
        else:
            medium += 1
    frame = letterbox_params(int(sample["width"]), int(sample["height"]), _SIZE)
    stem = stem_of(str(sample["image"]))
    key = (str(sample.get("source")), stem)
    path = Path(str(sample["image"]))
    digest = _sha256_file(path)
    if digest != str(sample["sha256"]):
        raise RuntimeError(f"{role} file hash does not match the manifest.")
    return {
        "role": role,
        "cohort": cohort,
        "split": sample.get("split"),
        "source": sample.get("source"),
        "sequence": sample.get("sequence_id"),
        "cameraGroup": sample.get("sequence_id"),
        "duplicateGroup": stem,
        "mateCount": int(mates.get(key, 1) - 1),
        "sha256": digest,
        "annotationSha256": _annotation_sha(list(sample.get("detection_boxes") or [])),
        "quarantineSha256": _annotation_sha(list(sample.get("quarantined_boxes") or [])),
        "image": str(path),
        "objects": len(objects),
        "counts": counts,
        "narrow": narrow,
        "subpixel": subpixel,
        "sizeBins": {"small": small, "medium": medium, "large": large},
        "resolution": [int(sample["width"]), int(sample["height"])],
        "letterbox": {
            "size": _SIZE,
            "resized": [frame.resized_width, frame.resized_height],
            "pad": [frame.pad_x, frame.pad_y],
            "scale": _num(frame.resized_width / int(sample["width"])),
            "interpolation": "cv2.INTER_LINEAR",
            "color": "BGR file to RGB float divided by 255",
        },
        "quarantine": len(sample.get("quarantined_boxes") or []),
    }


def build_sixteen(samples: list[dict]) -> tuple[list[dict[str, object]], dict[str, object]]:
    """The original four training images plus twelve train representatives.

    Each additional image is the minimum SHA-256 match of a fixed predicate.
    Validation, the frozen test split, and frozen ground:02 are not candidates.
    """
    reps = development_samples(samples, "train", representatives_only=True)
    four = select_images(reps)
    mates: dict[tuple[str, str], int] = {}
    for sample in samples:
        if sample.get("split") != "train":
            continue
        key = (str(sample.get("source")), stem_of(str(sample["image"])))
        mates[key] = mates.get(key, 0) + 1
    chosen = [
        _describe_selected(row["sample"], str(row["description"]["role"]), "original-four", mates) for row in four
    ]
    used = {row["sha256"] for row in chosen}
    indexed = []
    skipped: dict[str, int] = {}
    for sample in reps:
        if str(sample["sha256"]) in used:
            continue
        reason = _ineligible(sample)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        indexed.append(_candidate(sample))
    indexed.sort(key=lambda row: str(row["sha256"]))
    context: dict[str, object] = {}
    for role, predicate in _predicate_rows():
        match = next((row for row in indexed if str(row["sha256"]) not in used and predicate(row, context)), None)
        if match is None:
            raise RuntimeError(f"The sixteen-image rule matched nothing for {role}.")
        if role == "bridge-and-loader":
            context["bridgeSequence"] = match["sequence"]
        used.add(str(match["sha256"]))
        chosen.append(_describe_selected(match["sample"], role, "additional-twelve", mates))
    if len(chosen) != _IMAGES:
        raise RuntimeError(f"The sixteen-image rule returned {len(chosen)} images.")
    chosen_counts = [int(row["objects"]) for row in chosen]
    pool_counts = chosen_counts + [int(row["objects"]) for row in indexed]
    audit = capacity_audit(chosen_counts)
    audit["poolMaxObjects"] = max(pool_counts) if pool_counts else 0
    audit["poolEveryGroundTruthAssignable"] = int(audit["poolMaxObjects"]) <= _QUERIES
    audit["skippedIneligible"] = skipped
    return chosen, audit


def select_sixteen(samples: list[dict]) -> list[dict[str, object]]:
    images, _audit = build_sixteen(samples)
    return images


def manifest_fingerprint(images: list[dict[str, object]]) -> str:
    payload = [(row["sha256"], row["annotationSha256"], row["role"], row["cohort"]) for row in images]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def batch_groups(images: list[dict[str, object]]) -> list[list[int]]:
    """Four fixed groups in SHA-256 order. The cycle does not shuffle."""
    order = sorted(range(len(images)), key=lambda index: str(images[index]["sha256"]))
    if len(order) != _IMAGES:
        raise RuntimeError("Batch groups require the frozen sixteen images.")
    return [order[start : start + _BATCH] for start in range(0, _IMAGES, _BATCH)]


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def freeze_manifest(samples: list[dict]) -> dict[str, object]:
    images, audit = build_sixteen(samples)
    fingerprint = manifest_fingerprint(images)
    payload = {
        "rule": _RULE,
        "fingerprint": fingerprint,
        "images": images,
        "batchGroups": batch_groups(images),
        "capacity": audit,
        "budget": exposure_budget(),
        "census": split_census(samples),
        "preprocessing": "letterbox to 640, linear interpolation, no augmentation",
        "quarantinePolicy": "Quarantine boxes are recorded and are not supervised targets.",
        "selection": sixteen_config()["selection"],
    }
    if _MANIFEST.is_file():
        existing = json.loads(_MANIFEST.read_text(encoding="utf-8"))
        if existing.get("fingerprint") != fingerprint or existing.get("rule") != _RULE:
            raise RuntimeError("The sixteen-image manifest changed after it was frozen.")
        return existing
    _write_json(_MANIFEST, payload)
    return payload


def _load_images(manifest: dict[str, object], device: torch.device) -> tuple[torch.Tensor, list[dict], list[dict]]:
    by_hash = {
        str(sample["sha256"]): sample
        for sample in load_manifest()
        if sample.get("split") == "train"
    }
    prepared = []
    identities = []
    for image_index, row in enumerate(manifest["images"]):
        raw = by_hash[str(row["sha256"])]
        frame = letterbox_params(int(row["resolution"][0]), int(row["resolution"][1]), _SIZE)
        if row["cohort"] == "original-four" and (frame.pad_x or frame.pad_y or frame.resized_width != int(row["resolution"][0])):
            raise RuntimeError(f"{row['role']} is not a 1:1 640 load.")
        if _annotation_sha(list(raw.get("detection_boxes") or [])) != row["annotationSha256"]:
            raise RuntimeError(f"{row['role']} annotations changed after the manifest was frozen.")
        if _sha256_file(Path(str(raw["image"]))) != str(row["sha256"]):
            raise RuntimeError(f"{row['role']} no longer matches its frozen hash.")
        image, target = prepare_detection(raw, _SIZE, device)
        if int(target["boxes"].shape[0]) != int(row["objects"]):
            raise RuntimeError(f"{row['role']} dropped or added a supervised box.")
        prepared.append((image, target))
        allowed = SOURCE_SUPERVISED_DETECTION[str(row["source"])]
        box_cursor = 0
        for box in raw["detection_boxes"]:
            class_id = int(box["classId"])
            if class_id not in CANONICAL_TO_DETECTION or class_id not in allowed:
                raise RuntimeError(f"{row['role']} contains a box the loss cannot supervise.")
            source_w = float(box["width"]) * int(row["resolution"][0])
            source_h = float(box["height"]) * int(row["resolution"][1])
            identities.append(
                {
                    "image": image_index,
                    "targetIndex": box_cursor,
                    "role": row["role"],
                    "cohort": row["cohort"],
                    "className": _NAMES[CANONICAL_TO_DETECTION[class_id]],
                    "sourceWh": [_num(source_w), _num(source_h)],
                    "bin": "narrow" if source_w < _NARROW_SOURCE_PX else "wide",
                }
            )
            box_cursor += 1
    images = torch.stack([image for image, _target in prepared])
    targets = [target for _image, target in prepared]
    return images, targets, identities


def _decision_counts(decoded: list[torch.Tensor], targets: list[dict]) -> dict[str, int]:
    true_positive = 0
    false_positive = 0
    for name_index, _name in enumerate(_NAMES):
        for rows, target in zip(decoded, targets, strict=True):
            prediction = {
                "boxes": rows[:, :4].detach().cpu() if rows.numel() else torch.zeros((0, 4)),
                "scores": rows[:, 4].detach().cpu() if rows.numel() else torch.zeros(0),
                "labels": rows[:, 5].detach().cpu().long() if rows.numel() else torch.zeros(0, dtype=torch.long),
            }
            truth = {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
                "ignore": target["ignore_boxes"].detach().cpu(),
            }
            pairs, boxes = _class_pairs(prediction, truth, name_index)
            kept = _decisions(pairs, boxes, 0.5, "match-then-suppress")
            true_positive += sum(1 for flag, _score, _box, _index in kept if flag)
            false_positive += sum(1 for flag, _score, _box, _index in kept if not flag)
    ground_truth = sum(int(target["labels"].shape[0]) for target in targets)
    return {"tp": true_positive, "fp": false_positive, "fn": ground_truth - true_positive}


def _forward(model: AirportVisionNetV2, images: torch.Tensor) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    parts = []
    decoded: list[torch.Tensor] = []
    for start in range(0, int(images.shape[0]), _BATCH):
        chunk = images[start : start + _BATCH]
        with torch.no_grad():
            outputs = model(chunk)
        parts.append(outputs)
        decoded.extend(decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05))
    coordinates = parts[0]["coordinates"]
    for part in parts[1:]:
        if not torch.equal(part["coordinates"], coordinates):
            raise RuntimeError("Token coordinates changed between evaluation batches.")
    feature_names = parts[0]["features"].keys()
    merged = {
        "logits": torch.cat([part["logits"] for part in parts], 0),
        "boxes": torch.cat([part["boxes"] for part in parts], 0),
        "weights": torch.cat([part["weights"] for part in parts], 0),
        "coordinates": coordinates,
        "features": {name: torch.cat([part["features"][name] for part in parts], 0) for name in feature_names},
    }
    return merged, decoded


def _score_indexes(decoded: list[torch.Tensor], targets: list[dict], indexes: list[int]) -> dict[str, object]:
    scored = summarize_detections(
        [_pack(decoded[index].detach().cpu()) for index in indexes],
        [_truth(targets[index]) for index in indexes],
        _NAMES,
    )
    counts = _decision_counts([decoded[index] for index in indexes], [targets[index] for index in indexes])
    per_class = {
        name: {"groundTruth": values["groundTruth"], "ap50": _num(values["ap50"]) if values["ap50"] is not None else None}
        for name, values in scored["perClass"].items()
        if values["groundTruth"]
    }
    return {
        "ap50": _num(scored["ap50"]),
        "ap50To95": _num(scored["ap50To95"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "meanMatchedIou": _num(scored["meanMatchedIou"]),
        "groundTruth": scored["groundTruth"],
        "truePositives": counts["tp"],
        "falsePositives": counts["fp"],
        "falseNegatives": counts["fn"],
        "perClass": per_class,
    }


def _background_confidence(outputs: dict[str, torch.Tensor], targets: list[dict]) -> dict[str, object]:
    probability = torch.softmax(outputs["logits"].float(), dim=-1)
    foregrounds = []
    assigned = 0
    objects = 0
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index], outputs["boxes"][index], target, (_SIZE, _SIZE))
        matched = {int(query) for query in roles["query_index"].tolist()}
        assigned += len(matched)
        objects += int(target["labels"].shape[0])
        foreground = probability[index, :, :-1].amax(dim=-1)
        for query in range(int(foreground.shape[0])):
            if query not in matched:
                foregrounds.append(float(foreground[query]))
    return {
        "meanUnmatchedForeground": _num(sum(foregrounds) / len(foregrounds)) if foregrounds else None,
        "assignedQueries": assigned,
        "groundTruth": objects,
        "assignmentCoversGroundTruth": assigned == objects,
    }


def _epoch_loss(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], groups: list[list[int]]) -> tuple[float, float]:
    model.eval()
    totals = []
    attentions = []
    for group in groups:
        batch_images = images[group]
        batch_targets = [targets[index] for index in group]
        with torch.no_grad():
            with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
                outputs = model(batch_images)
            loss = set_criterion(
                outputs,
                batch_targets,
                (_SIZE, _SIZE),
                background_norm="matched",
                attention_weight=1.0,
                attention_sigma=_SIGMA,
            )
        totals.append(float(loss.total))
        attentions.append(float(loss.attention))
    return sum(totals) / len(totals), sum(attentions) / len(attentions)


def _evaluate(
    model: AirportVisionNetV2,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    manifest: dict[str, object],
    step: int,
    groups: list[list[int]],
    *,
    write_overlays: bool,
    seed: int,
) -> dict[str, object]:
    model.eval()
    loss_value, attention_value = _epoch_loss(model, images, targets, groups)
    outputs, decoded = _forward(model, images)
    rows = _rows(outputs, targets, identities)
    cohorts = {
        "sixteen": list(range(_IMAGES)),
        "originalFour": [index for index, row in enumerate(manifest["images"]) if row["cohort"] == "original-four"],
        "additionalTwelve": [index for index, row in enumerate(manifest["images"]) if row["cohort"] == "additional-twelve"],
    }
    scored = {name: _score_indexes(decoded, targets, indexes) for name, indexes in cohorts.items()}
    narrow = [row for row in rows if row["bin"] == "narrow"]
    wide = [row for row in rows if row["bin"] == "wide"]
    centers = sorted(float(row["centerPx"]) for row in rows)
    widths = sorted(float(row["widthRatio"]) for row in rows)
    heights = sorted(float(row["heightRatio"]) for row in rows)
    mismatches = sum(1 for row in rows if row["predictedClass"] != row["className"])
    visuals = [_visual(model, images[index], targets[index]) for index in range(_IMAGES)]
    per_image = []
    for index, row in enumerate(manifest["images"]):
        image_score = _score_indexes(decoded, targets, [index])
        per_image.append(
            {
                "index": index,
                "role": row["role"],
                "cohort": row["cohort"],
                "sha256": row["sha256"],
                "ap50": image_score["ap50"],
                "precisionAt50": image_score["precisionAt50"],
                "recallAt50": image_score["recallAt50"],
                "truePositives": image_score["truePositives"],
                "falsePositives": image_score["falsePositives"],
                "falseNegatives": image_score["falseNegatives"],
            }
        )
    metrics = {
        "step": step,
        "loss": _num(loss_value),
        "attention": _num(attention_value),
        "cohorts": scored,
        "narrowRecall": _num(sum(float(row["iou"]) >= 0.5 for row in narrow) / len(narrow)) if narrow else None,
        "wideRecall": _num(sum(float(row["iou"]) >= 0.5 for row in wide) / len(wide)) if wide else None,
        "matchedClassificationAccuracy": _num((len(rows) - mismatches) / len(rows)) if rows else None,
        "classMismatch": mismatches,
        "hungarianHits": len(rows),
        "medianCenterPx": _num(centers[len(centers) // 2]) if centers else None,
        "medianWidthRatio": _num(widths[len(widths) // 2]) if widths else None,
        "medianHeightRatio": _num(heights[len(heights) // 2]) if heights else None,
        "meanAttentionNll": _num(sum(float(row["attentionNll"]) for row in rows) / len(rows)) if rows else None,
        "background": _background_confidence(outputs, targets),
        "visual": {
            "blankL1": _num(sum(float(item["blankPermutationL1"]) for item in visuals) / len(visuals)),
            "flipCenterPx": _num(sum(float(item["flipCenterPixels"]) for item in visuals) / len(visuals)),
            "spatialMeanPx": _num(sum(float(item["spatialMeanCenterPixels"]) for item in visuals) / len(visuals)),
        },
        "exposuresPerImage": exposures_after(step),
        "perImage": per_image,
        "provisionalPass": provisional_pass(scored["sixteen"]),
    }
    if step in (1000, _ENDPOINT):
        metrics["objects"] = [_slim(row) for row in rows]
        metrics["misses"] = [_slim(row) for row in rows if float(row["iou"]) < 0.5]
    if write_overlays:
        _OVERLAYS.mkdir(parents=True, exist_ok=True)
        for index, target in enumerate(targets):
            _overlay(
                images[index],
                target,
                decoded[index].detach().cpu(),
                _OVERLAYS / f"seed-{seed}-step-{step}-image{index}-boxes.jpg",
            )
            _write_attention(
                _OVERLAYS / f"seed-{seed}-step-{step}-image{index}-attention.jpg",
                images[index],
                {
                    "logits": outputs["logits"][index : index + 1],
                    "boxes": outputs["boxes"][index : index + 1],
                    "weights": outputs["weights"][index : index + 1],
                    "features": {name: value[index : index + 1] for name, value in outputs["features"].items()},
                },
                target,
            )
    return metrics


def _oracle(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    """Edited predictions. These numbers are not the learned detector."""
    model.eval()
    outputs, decoded = _forward(model, images)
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
    found["note"] = "Oracle edits are diagnostic. Inference does not receive ground truth."
    return found


def _save_seed(path: Path, model, optimizer, step: int, resets: int, manifest: dict[str, object], metrics: dict[str, object]) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training=sixteen_config(),
        model_config={"queries": _QUERIES, "sigma": _SIGMA, "parameters": model.parameter_count()},
        data_order=[str(row["sha256"]) for row in manifest["images"]],
        sample_position=step % (_IMAGES // _BATCH),
        best={"step": _ENDPOINT, "rule": sixteen_config()["selection"]},
        role="snapshot" if step != _ENDPOINT else "final",
        git=git_provenance(_ROOT),
        extra={"resets": resets, "rule": _RULE, "fingerprint": manifest["fingerprint"]},
    )
    if metrics:
        sidecar = path.with_suffix(".json")
        _write_json(sidecar, {"step": step, "metrics": metrics})


def train_seed(
    seed: int,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    manifest: dict[str, object],
    device: torch.device,
) -> tuple[AirportVisionNetV2, dict[str, object]]:
    groups = manifest["batchGroups"]
    latest = _RUNS / f"seed-{seed}-latest.pt"
    trace_path = _RUNS / f"seed-{seed}-trace.json"
    trace: list[dict[str, object]] = []
    milestones: dict[str, dict[str, object]] = {}
    if trace_path.is_file():
        trace = list(json.loads(trace_path.read_text(encoding="utf-8")))
    if latest.is_file():
        model = AirportVisionNetV2().to(device)
        optimizer = new_adamw(model)
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resets"])
        if payload["extra"].get("fingerprint") != manifest["fingerprint"]:
            raise RuntimeError("Resume checkpoint belongs to a different sixteen-image manifest.")
    else:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        model = AirportVisionNetV2().to(device)
        optimizer = new_adamw(model)
        completed = 0
        resets = 0
    if trace and int(trace[-1]["step"]) > completed:
        trace = [row for row in trace if int(row["step"]) <= completed]
    for step in _MILESTONES:
        sidecar = _RUNS / f"seed-{seed}-step-{step}.json"
        if sidecar.is_file() and step <= completed:
            stored = json.loads(sidecar.read_text(encoding="utf-8"))["metrics"]
            milestones[str(step)] = {key: value for key, value in stored.items() if key != "objects"}
    while completed < _ENDPOINT:
        if resets > 1 or (completed > _RESET and resets != 1) or (completed < _RESET and resets != 0):
            raise RuntimeError("The sixteen-image run allows one reset, after step 300.")
        group_index = completed % len(groups)
        group = groups[group_index]
        loss_value, attention_value, grad_norm, update_norm = _step(
            model,
            optimizer,
            images[group],
            [targets[index] for index in group],
        )
        completed += 1
        if completed == _RESET and resets == 0:
            reseed_historical_boundary(seed)
            optimizer, resets = reset_optimizer(model, completed, resets)
        trace.append(
            {
                "step": completed,
                "loss": _num(loss_value),
                "attention": _num(attention_value),
                "gradNorm": _num(grad_norm),
                "updateNorm": _num(update_norm),
                "group": group_index,
            }
        )
        if completed % 100 == 0:
            print(json.dumps({"seed": seed, "update": completed, "loss": _num(loss_value)}), flush=True)
        if completed in _MILESTONES or completed % 200 == 0:
            _write_json(trace_path, trace)
            metrics: dict[str, object] = {}
            if completed in _MILESTONES:
                metrics = _evaluate(
                    model,
                    images,
                    targets,
                    identities,
                    manifest,
                    completed,
                    groups,
                    write_overlays=completed in (1000, _ENDPOINT),
                    seed=seed,
                )
                window = [row for row in trace if int(row["step"]) > completed - 200]
                metrics["meanGradNorm"] = _num(sum(float(row["gradNorm"]) for row in window) / len(window))
                metrics["meanUpdateNorm"] = _num(sum(float(row["updateNorm"]) for row in window) / len(window))
                metrics["lastGradNorm"] = trace[-1]["gradNorm"]
                metrics["lastUpdateNorm"] = trace[-1]["updateNorm"]
                milestones[str(completed)] = {key: value for key, value in metrics.items() if key != "objects"}
                sixteen = metrics["cohorts"]["sixteen"]
                print(
                    json.dumps(
                        {
                            "seed": seed,
                            "step": completed,
                            "ap50": sixteen["ap50"],
                            "precision": sixteen["precisionAt50"],
                            "recall": sixteen["recallAt50"],
                            "loss": metrics["loss"],
                        }
                    ),
                    flush=True,
                )
            _save_seed(latest, model, optimizer, completed, resets, manifest, metrics)
            if completed in _MILESTONES:
                _save_seed(_RUNS / f"seed-{seed}-step-{completed}.pt", model, optimizer, completed, resets, manifest, metrics)
    endpoint = milestones[str(_ENDPOINT)]["cohorts"]["sixteen"]
    return model, {
        "seed": seed,
        "completed": completed,
        "resets": resets,
        "exposuresPerImage": exposures_after(completed),
        "milestones": milestones,
        "endpoint": endpoint,
        "provisionalPass": provisional_pass(endpoint),
        "selectedStep": selected_step({int(step): row["cohorts"]["sixteen"] for step, row in milestones.items()}),
    }


def measure_hardware(device: torch.device, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    parameters = AirportVisionNetV2().parameter_count()
    if device.type != "cuda":
        return {"device": "cpu", "parameters": parameters}
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    model = AirportVisionNetV2().to(device).train()
    optimizer = new_adamw(model)
    batch = images[:_BATCH]
    goals = targets[:_BATCH]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _repeat in range(3):
        _step(model, optimizer, batch, goals)
    torch.cuda.synchronize()
    starter.record()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(batch)
    ender.record()
    torch.cuda.synchronize()
    forward_ms = starter.elapsed_time(ender)
    loss = set_criterion(outputs, goals, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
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
    step_ms = forward_ms + backward_ms + optimizer_ms
    names = torch.cuda.get_device_name(device)
    return {
        "deviceName": names,
        "parameters": parameters,
        "peakAllocated": int(torch.cuda.max_memory_allocated(device)),
        "peakReserved": int(torch.cuda.max_memory_reserved(device)),
        "forwardMs": _num(forward_ms),
        "backwardMs": _num(backward_ms),
        "optimizerMs": _num(optimizer_ms),
        "evalMs": _latency(model, batch),
        "throughputImagesPerSecond": _num(_BATCH / (step_ms / 1000.0)),
        "protocol": "Three warmup updates, then one synchronized forward, backward, and optimizer step on four 640 px images. Eval latency is twenty forwards of one image.",
    }


def _curve(record: dict[str, object]) -> None:
    seeds = record.get("seeds") or {}
    if not seeds:
        return
    width, height = 760, 280
    lines = []
    colors = {"4101": "#0b6e4f", "4102": "#b45309", "4103": "#1d4ed8"}
    for seed, payload in seeds.items():
        points = []
        for step, row in sorted(payload.get("milestones", {}).items(), key=lambda item: int(item[0])):
            ap50 = row["cohorts"]["sixteen"]["ap50"]
            if ap50 is not None:
                points.append((int(step), float(ap50)))
        if len(points) < 2:
            continue
        coords = " ".join(f"{40 + (step / _ENDPOINT) * 680:.1f},{240 - ap50 * 200:.1f}" for step, ap50 in points)
        lines.append(f'<polyline fill="none" stroke="{colors.get(str(seed), "#111")}" stroke-width="2" points="{coords}"/>')
    if not lines:
        return
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        '<rect width="100%" height="100%" fill="#fff"/>'
        '<line x1="40" y1="40" x2="720" y2="40" stroke="#ddd"/>'
        '<line x1="40" y1="240" x2="720" y2="240" stroke="#ddd"/>'
        + "".join(lines)
        + "</svg>"
    )
    (_DOCS / "airportvisionnet-v0.3.0-sixteen-image.svg").write_text(svg, encoding="utf-8")


def main() -> None:
    print(json.dumps({"sixteen": "start", "endpoint": _ENDPOINT, "reset": _RESET}), flush=True)
    started = time.perf_counter()
    _RUNS.mkdir(parents=True, exist_ok=True)
    samples = load_manifest()
    manifest = freeze_manifest(samples)
    record_path = _RUNS / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    record["version"] = "0.3.0"
    record["recipe"] = sixteen_config()
    record["budget"] = manifest["budget"]
    record["capacity"] = manifest["capacity"]
    record["census"] = manifest["census"]
    record["fingerprint"] = manifest["fingerprint"]
    record["officialGate3"] = gate3_status()
    record["git"] = git_provenance(_ROOT)
    if not manifest["capacity"]["everyGroundTruthAssignable"]:
        record["training"] = "NOT RUN"
        record["reason"] = "Query capacity cannot assign every ground-truth object."
        _write_json(record_path, record)
        print(json.dumps({"sixteen-image run complete": True, "training": "NOT RUN"}), flush=True)
        return
    device = _device()
    images, targets, identities = _load_images(manifest, device)
    if "hardware" not in record:
        record["hardware"] = measure_hardware(device, images, targets)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
    seeds = record.setdefault("seeds", {})
    for seed in _SEEDS:
        endpoint = None if "4101" not in seeds else seeds["4101"].get("endpoint")
        if not should_train_seed(seed, endpoint):
            record["multiSeed"] = "NOT RUN"
            break
        if str(seed) in seeds and int(seeds[str(seed)].get("completed", 0)) >= _ENDPOINT and "oracle" in seeds[str(seed)]:
            continue
        model, seed_record = train_seed(seed, images, targets, identities, manifest, device)
        if "oracle" not in seed_record:
            try:
                seed_record["oracle"] = _oracle(model, images, targets)
            except (RuntimeError, TypeError, ValueError) as exc:
                seed_record["oracle"] = {"error": type(exc).__name__, "message": str(exc)}
        seeds[str(seed)] = seed_record
        record["seconds"] = _num(float(record.get("seconds") or 0) + (time.perf_counter() - started))
        started = time.perf_counter()
        _write_json(record_path, record)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if set(seeds) == {str(seed) for seed in _SEEDS} and all("endpoint" in row for row in seeds.values()):
        record["aggregate"] = aggregate_sixteen({seed: row["endpoint"] for seed, row in seeds.items()})
        record["multiSeed"] = "RUN"
    if device.type == "cuda":
        record["trainingPeakAllocated"] = max(int(record.get("trainingPeakAllocated") or 0), int(torch.cuda.max_memory_allocated(device)))
        record["trainingPeakReserved"] = max(int(record.get("trainingPeakReserved") or 0), int(torch.cuda.max_memory_reserved(device)))
    record["seconds"] = _num(float(record.get("seconds") or 0) + (time.perf_counter() - started))
    _write_json(record_path, record)
    _write_json(_RECORD, record)
    _curve(record)
    print(json.dumps({"sixteen-image run complete": True, "officialGate3": record["officialGate3"]}), flush=True)


if __name__ == "__main__":
    main()
