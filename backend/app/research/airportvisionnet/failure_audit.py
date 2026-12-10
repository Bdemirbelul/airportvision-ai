"""Dataset and checkpoint forensics for the 640 px detection run.

The manifest and Experiment A checkpoints are read only. Frozen test sequences
are counted and are not loaded as training or development images.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.records import FROZEN_SEQUENCES, development_samples, load_manifest
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION
from app.research.unified.accounting import representative_index, stem_of

_ROOT = Path(__file__).resolve().parents[3]
_DOCS = _ROOT.parent / "docs" / "research"
_NAMES = {class_id: name for class_id, name in DETECTION_CLASSES}
_HEAD_IDS = set(_NAMES)


def distribution(samples: list[dict]) -> dict[str, object]:
    """Count verified boxes by source, split, class, and letterboxed size."""
    source_class: dict[str, Counter] = defaultdict(Counter)
    split_class: dict[str, Counter] = defaultdict(Counter)
    train_class = Counter()
    validation_class = Counter()
    size_class: dict[str, Counter] = defaultdict(Counter)
    images = Counter()
    box_density = Counter()
    quarantined = Counter()
    unknown_supervised = []
    unknown_quarantine = []
    supervised_outside_source = []
    mates_in_train = 0
    representatives_in_train = 0
    train_boxes_on_mates = Counter()
    sequences = Counter()
    empty_supervised = []
    for sample in samples:
        source = str(sample["source"])
        split = str(sample["split"])
        sequence = str(sample.get("sequence_id"))
        images[f"{source}|{split}"] += 1
        sequences[f"{source}|{sequence}|{split}"] += 1
        allowed = SOURCE_SUPERVISED_DETECTION.get(source, frozenset())
        verified = list(sample.get("detection_boxes") or [])
        held = list(sample.get("quarantined_boxes") or [])
        if sample.get("detection_supervision") == "available" and not verified:
            empty_supervised.append({"source": source, "split": split, "sequence": sequence, "quarantined": len(held)})
        box_density[f"{source}|{min(len(verified), 5)}"] += 1
        for box in held:
            class_id = box.get("classId")
            label = str(box.get("sourceLabel") or box.get("className") or class_id)
            quarantined[f"{source}|{label}"] += 1
            if class_id is not None and int(class_id) not in _HEAD_IDS:
                unknown_quarantine.append(int(class_id))
        for box in verified:
            class_id = int(box["classId"])
            name = _NAMES.get(class_id, f"unknown-{class_id}")
            source_class[source][name] += 1
            split_class[split][name] += 1
            area = _letterboxed_area(sample, box, 640)
            size_class[name][_size_bin(area)] += 1
            if class_id not in _HEAD_IDS:
                unknown_supervised.append(class_id)
            elif class_id not in allowed:
                supervised_outside_source.append({"source": source, "class": name})
    train_rows = development_samples(samples, "train", representatives_only=False)
    validation_rows = development_samples(samples, "val", representatives_only=True)
    representatives, _mates = representative_index(train_rows)
    representative_ids = {id(sample) for sample in representatives}
    for sample in train_rows:
        mate = id(sample) not in representative_ids
        if mate:
            mates_in_train += 1
        else:
            representatives_in_train += 1
        for box in sample.get("detection_boxes") or []:
            name = _NAMES.get(int(box["classId"]), "unknown")
            if mate:
                train_boxes_on_mates[name] += 1
            train_class[name] += 1
    for sample in validation_rows:
        for box in sample.get("detection_boxes") or []:
            validation_class[_NAMES.get(int(box["classId"]), "unknown")] += 1
    names = [name for _class_id, name in DETECTION_CLASSES]
    return {
        "files": len(samples),
        "imagesBySourceAndSplit": dict(images),
        "largeSequences": {key: count for key, count in sequences.items() if count >= 50},
        "frozenSequencesExcludedFromLoaders": sorted(FROZEN_SEQUENCES),
        "sourceByClass": {source: _row(counter, names) for source, counter in sorted(source_class.items())},
        "splitByClass": {split: _row(counter, names) for split, counter in sorted(split_class.items())},
        "trainingBoxesByClass": _row(train_class, names),
        "trainingBoxesOnAugmentationMates": _row(train_boxes_on_mates, names),
        "validationRepresentativeBoxesByClass": _row(validation_class, names),
        "letterboxedSizeAt640": {name: _row(size_class[name], ("small", "medium", "large")) for name in names},
        "trainingImages": len(train_rows),
        "trainingRepresentatives": representatives_in_train,
        "trainingAugmentationMates": mates_in_train,
        "validationRepresentatives": len(validation_rows),
        "validationSources": dict(Counter(str(sample["source"]) for sample in validation_rows)),
        "availableImagesWithNoVerifiedBox": empty_supervised,
        "quarantinedBoxes": dict(quarantined),
        "supervisedClassIdsOutsideHead": sorted(set(unknown_supervised)),
        "supervisedBoxesOutsideSourcePolicy": supervised_outside_source[:20],
        "supervisedBoxesOutsideSourcePolicyCount": len(supervised_outside_source),
        "unknownQuarantineClassIds": sorted({item for item in unknown_quarantine if item is not None}),
        "stems": _stem_report(samples),
        "sizeDefinition": "small is letterboxed area under 32^2, medium under 96^2, otherwise large, at a 640 input",
    }


def _stem_report(samples: list[dict]) -> dict[str, object]:
    grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
    for sample in samples:
        grouped[(str(sample["source"]), stem_of(str(sample["image"])))].add(str(sample["split"]))
    crossing = [key for key, splits in grouped.items() if len(splits) > 1]
    return {"stems": len(grouped), "stemsCrossingSplits": [{"source": source, "stem": stem} for source, stem in crossing]}


def _letterboxed_area(sample: dict, box: dict, size: int) -> float:
    frame = letterbox_params(int(sample["width"]), int(sample["height"]), size)
    scale = frame.resized_width / max(int(sample["width"]), 1)
    return float(box["width"]) * int(sample["width"]) * scale * float(box["height"]) * int(sample["height"]) * scale


def _size_bin(area: float) -> str:
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def _row(counter: Counter, names: tuple[str, ...] | list[str]) -> dict[str, int]:
    return {name: int(counter.get(name, 0)) for name in names}


DEVELOPMENT_FOLDS = frozenset(
    {
        ("airport-ground-operations", "ground:04"),
        ("aircraft-turnaround", "turnaround:screenshots"),
        ("diploma-2", "diploma:video:Airberlin-A320-Turnaround-at-Zurich-Airport_mp4"),
    }
)


def proposed_development_fold(samples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Sequence-disjoint train and development lists from the current train and val pool.

    The frozen test split and ground:02 stay out. The manifest is not modified.
    This fold is a proposal for a later experiment. It is not the Experiment A split.
    """
    train: list[dict] = []
    validation: list[dict] = []
    for sample in samples:
        if sample.get("split") == "test" or str(sample.get("sequence_id")) in FROZEN_SEQUENCES:
            continue
        key = (str(sample.get("source")), str(sample.get("sequence_id")))
        if key in DEVELOPMENT_FOLDS:
            validation.append(sample)
        else:
            train.append(sample)
    train_stems = {(str(sample["source"]), stem_of(str(sample["image"]))) for sample in train}
    validation_stems = {(str(sample["source"]), stem_of(str(sample["image"]))) for sample in validation}
    overlap = train_stems & validation_stems
    if overlap:
        raise ValueError(f"The proposed fold repeats {len(overlap)} stems.")
    return train, validation


def round_robin_by_source(samples: list[dict], seed: int = 4101) -> list[dict]:
    """Yield one image from each source before repeating a source.

    The input list is not modified. This is a sampling order, not a new split.
    """
    import random

    grouped: dict[str, list[dict]] = defaultdict(list)
    for sample in samples:
        grouped[str(sample["source"])].append(sample)
    generator = random.Random(seed)
    for rows in grouped.values():
        generator.shuffle(rows)
    order: list[dict] = []
    sources = sorted(grouped)
    while any(grouped.values()):
        for source in sources:
            if grouped[source]:
                order.append(grouped[source].pop())
    return order


def main() -> None:
    report = distribution(load_manifest())
    _DOCS.mkdir(parents=True, exist_ok=True)
    path = _DOCS / "dataset-distribution-audit.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(path), "trainingImages": report["trainingImages"], "validationRepresentatives": report["validationRepresentatives"]}))


if __name__ == "__main__":
    main()
