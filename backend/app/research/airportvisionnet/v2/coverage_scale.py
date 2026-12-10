"""Deterministic 1,024-image training manifest for v0.3.5.

Selection uses train representatives only. It does not read model scores, the
validation split, or the test split. Every sequence contributes one image
before any sequence contributes a second. Within a sequence, the next image
covers the currently rarest class and size bin.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from app.research.airportvisionnet.records import development_samples
from app.research.airportvisionnet.v2.sixteen import _ineligible, _supervised_objects
from app.research.airportvisionnet.v2.supervision import supervision_matrix
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

RULE = "v0.3.5-coverage-1024-v1"
TARGET = 1024
BATCH = 4
EPOCHS = 50
EXTENSION_EPOCHS = 100
SEED = 4101
RESET_STEP = 300
MILESTONE_EPOCHS = (0, 5, 10, 20, 30, 40, 50)
EXTENSION_MILESTONES = (60, 70, 80, 90, 100)
DEGRADATION = 0.01
PLATEAU = 0.005
EXTENSION_GAIN = 0.01
BAGGAGE = "baggage-truck"
QUERY_LIMIT = 64


def steps_per_epoch(images: int = TARGET, batch: int = BATCH) -> int:
    if images % batch != 0:
        raise ValueError("The training manifest must divide the batch size.")
    return images // batch


def exposures(epoch: int, images: int = TARGET, batch: int = BATCH) -> int:
    """Completed passes over the manifest. One epoch shows every image once."""
    return epoch


def stop_reason(history: dict[int, float], epoch: int) -> str | None:
    """Predeclared stopping rule. ``history`` maps epoch to validation AP50–95."""
    if epoch not in history or epoch < 20:
        return None
    prior = [score for done, score in history.items() if done < epoch]
    if not prior:
        return None
    best_prior = max(prior)
    current = history[epoch]
    if current < best_prior - DEGRADATION:
        return "degradation"
    if epoch >= 30 and epoch - 10 in history and current < history[epoch - 10] + PLATEAU:
        return "plateau"
    return None


def allow_extension(history: dict[int, float]) -> bool:
    if 50 not in history or 30 not in history:
        return False
    return history[50] >= history[30] + EXTENSION_GAIN and history[50] >= max(history.values())


def select_checkpoint(rows: list[dict[str, float | int]]) -> dict[str, float | int]:
    """Highest validation AP50–95, then AP50, then the earlier step."""
    if not rows:
        raise ValueError("Checkpoint selection needs a scored milestone.")
    return max(rows, key=lambda row: (float(row["ap50To95"]), float(row["ap50"]), -int(row["step"])))


def _size_bin(objects: list[dict[str, object]]) -> str:
    areas = [float(row["width"]) * float(row["height"]) for row in objects]
    smallest = min(areas)
    if smallest < 32 * 32:
        return "small"
    if smallest < 96 * 96:
        return "medium"
    return "large"


def training_records(samples: list[dict]) -> list[dict[str, object]]:
    chosen = development_samples(samples, "train", representatives_only=True)
    records = []
    for sample in chosen:
        if _ineligible(sample) is not None:
            continue
        objects = _supervised_objects(sample)
        if not objects or len(objects) > QUERY_LIMIT:
            continue
        classes = tuple(sorted({str(row["className"]) for row in objects}))
        counts: Counter[str] = Counter(str(row["className"]) for row in objects)
        records.append(
            {
                "sha256": str(sample["sha256"]),
                "source": str(sample["source"]),
                "sequence": str(sample["sequence_id"]),
                "classes": classes,
                "counts": dict(counts),
                "sizeBin": _size_bin(objects),
                "objects": len(objects),
                "quarantined": len(sample.get("quarantined_boxes") or []),
                "width": int(sample["width"]),
                "height": int(sample["height"]),
                "sample": sample,
            }
        )
    return records


def _pick(remaining: list[dict[str, object]], class_counts: Counter[str], bin_counts: Counter[str]) -> dict[str, object]:
    def key(row: dict[str, object]) -> tuple[int, int, str]:
        classes = tuple(row["classes"])
        rare = min(class_counts[name] for name in classes)
        return (rare, bin_counts[str(row["sizeBin"])], str(row["sha256"]))

    return min(remaining, key=key)


def select_records(records: list[dict[str, object]], target: int = TARGET) -> list[dict[str, object]]:
    """One image per sequence before any sequence contributes a second image."""
    if any(str(row.get("split", "train")) == "test" for row in records):
        raise RuntimeError("The 1,024-image selector was offered a test record.")
    selected: list[dict[str, object]] = []
    used: set[str] = set()
    for row in sorted((row for row in records if BAGGAGE in row["classes"]), key=lambda row: str(row["sha256"])):
        if len(selected) >= target:
            break
        selected.append(row)
        used.add(str(row["sha256"]))
    class_counts: Counter[str] = Counter()
    bin_counts: Counter[str] = Counter()
    for row in selected:
        class_counts.update(row["classes"])
        bin_counts[str(row["sizeBin"])] += 1
    pending = [row for row in records if str(row["sha256"]) not in used]
    while len(selected) < target and pending:
        groups: dict[str, list[dict[str, object]]] = {}
        for row in pending:
            groups.setdefault(f"{row['source']}|{row['sequence']}", []).append(row)
        sequence = min(
            groups,
            key=lambda name: (
                sum(1 for row in selected if f"{row['source']}|{row['sequence']}" == name),
                name,
            ),
        )
        choice = _pick(groups[sequence], class_counts, bin_counts)
        pending = [row for row in pending if row["sha256"] != choice["sha256"]]
        selected.append(choice)
        used.add(str(choice["sha256"]))
        class_counts.update(choice["classes"])
        bin_counts[str(choice["sizeBin"])] += 1
    if len({str(row["sha256"]) for row in selected}) != len(selected):
        raise RuntimeError("The selector repeated an image.")
    return selected


def _fingerprint(rows: list[dict[str, object]]) -> str:
    payload = [(str(row["sha256"]), str(row["sequence"]), str(row["source"])) for row in rows]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def manifest_from_samples(samples: list[dict], previous_hashes: set[str] | None = None, validation_hashes: set[str] | None = None, validation_sequences: set[str] | None = None) -> dict[str, object]:
    pool = training_records(samples)
    selected = select_records(pool, TARGET if len(pool) >= TARGET else len(pool))
    if len(selected) != TARGET and len(pool) >= TARGET:
        raise RuntimeError(f"Selection returned {len(selected)} images from a pool of {len(pool)}.")
    ordered = sorted(selected, key=lambda row: str(row["sha256"]))
    batch_groups = [list(range(start, start + BATCH)) for start in range(0, len(ordered), BATCH)]
    if len(ordered) % BATCH != 0:
        raise RuntimeError("The selected manifest does not fill the last batch.")
    class_counts: Counter[str] = Counter()
    class_images: Counter[str] = Counter()
    cooccurrence: Counter[str] = Counter()
    for row in ordered:
        class_counts.update(row["counts"])
        class_images.update(set(row["classes"]))
        names = list(row["classes"])
        for left in range(len(names)):
            for right in range(left + 1, len(names)):
                cooccurrence["|".join(sorted((names[left], names[right])))] += 1
    hashes = {str(row["sha256"]) for row in ordered}
    sequences = {str(row["sequence"]) for row in ordered}
    return {
        "rule": RULE,
        "fingerprint": _fingerprint(ordered),
        "target": TARGET,
        "selected": len(ordered),
        "pool": len(pool),
        "seed": SEED,
        "batchSize": BATCH,
        "stepsPerEpoch": steps_per_epoch(len(ordered)),
        "epochs": EPOCHS,
        "resetStep": RESET_STEP,
        "milestoneEpochs": list(MILESTONE_EPOCHS),
        "selection": "Baggage-truck representatives first, then one image from every remaining sequence before any sequence is repeated. Within a sequence the image covering the rarest selected class and size bin is next. No model scores.",
        "stopping": {
            "degradation": DEGRADATION,
            "plateau": PLATEAU,
            "plateauAfterEpoch": 30,
            "degradationAfterEpoch": 20,
            "extensionGain": EXTENSION_GAIN,
            "primaryEpochs": EPOCHS,
            "extensionEpochs": EXTENSION_EPOCHS,
        },
        "images": [
            {
                "sha256": str(row["sha256"]),
                "source": str(row["source"]),
                "sequence": str(row["sequence"]),
                "objects": int(row["objects"]),
                "classes": list(row["classes"]),
                "sizeBin": str(row["sizeBin"]),
                "quarantined": int(row["quarantined"]),
                "width": int(row["width"]),
                "height": int(row["height"]),
                "image": str(row["sample"]["image"]),
            }
            for row in ordered
        ],
        "batchGroups": batch_groups,
        "sources": dict(Counter(str(row["source"]) for row in ordered)),
        "sequences": len(sequences),
        "classObjectCounts": dict(class_counts),
        "classImageCounts": dict(class_images),
        "sizeBins": dict(Counter(str(row["sizeBin"]) for row in ordered)),
        "maxObjects": max(int(row["objects"]) for row in ordered),
        "quarantinedBoxes": sum(int(row["quarantined"]) for row in ordered),
        "resolutions": dict(Counter(f"{row['width']}x{row['height']}" for row in ordered)),
        "cooccurrence": dict(cooccurrence),
        "overlapWith128": sorted(hashes & (previous_hashes or set())),
        "validationHashOverlap": sorted(hashes & (validation_hashes or set())),
        "validationSequenceOverlap": sorted(sequences & (validation_sequences or set())),
        "supervisionMatrix": supervision_matrix(),
        "multiSourceClasses": [
            {
                "class": name,
                "sources": [source for source, allowed in SOURCE_SUPERVISED_DETECTION.items() if class_id in allowed],
            }
            for class_id, name in DETECTION_CLASSES
            if sum(class_id in allowed for allowed in SOURCE_SUPERVISED_DETECTION.values()) > 1
        ],
    }
