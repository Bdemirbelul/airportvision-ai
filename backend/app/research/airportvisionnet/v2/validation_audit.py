"""Validation-manifest census. Images are not decoded and the test split is not read."""

from __future__ import annotations

from collections import Counter

from app.research.airportvisionnet.records import development_samples, load_manifest
from app.research.airportvisionnet.v2.sixteen import split_census
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

_NAMES = [name for _class_id, name in DETECTION_CLASSES]


def _class_counts(samples: list[dict]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for sample in samples:
        allowed = SOURCE_SUPERVISED_DETECTION.get(str(sample.get("source")), frozenset())
        for box in sample.get("detection_boxes") or []:
            class_id = box.get("classId")
            if class_id is None or int(class_id) not in CANONICAL_TO_DETECTION or int(class_id) not in allowed:
                continue
            counts[_NAMES[CANONICAL_TO_DETECTION[int(class_id)]]] += 1
    return dict(counts)


def validation_report(train_sequences: set[str] | None = None) -> dict[str, object]:
    samples = load_manifest()
    census = split_census(samples)
    validation = development_samples(samples, "val", representatives_only=False)
    representatives = development_samples(samples, "val", representatives_only=True)
    sequences = {str(sample.get("sequence_id")) for sample in validation}
    overlap = sorted(sequences & (train_sequences or set()))
    small = 0
    objects = 0
    for sample in validation:
        allowed = SOURCE_SUPERVISED_DETECTION.get(str(sample.get("source")), frozenset())
        for box in sample.get("detection_boxes") or []:
            class_id = box.get("classId")
            if class_id is None or int(class_id) not in allowed or int(class_id) not in CANONICAL_TO_DETECTION:
                continue
            objects += 1
            width = float(box["width"]) * int(sample["width"])
            height = float(box["height"]) * int(sample["height"])
            if width * height < 32 * 32:
                small += 1
    return {
        "census": census,
        "validationImages": len(validation),
        "validationRepresentatives": len(representatives),
        "validationSequences": len(sequences),
        "sources": dict(Counter(str(sample.get("source")) for sample in validation)),
        "classObjects": _class_counts(validation),
        "smallObjects": small,
        "supervisedObjects": objects,
        "trainSequenceOverlap": overlap,
        "testOpened": False,
    }
