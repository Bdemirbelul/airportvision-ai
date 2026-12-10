"""Optional class weights for the AirportVisionNet foreground loss.

The default detector does not use these weights. ``class_weights=None`` in
``set_criterion`` is the qualified objective. Weights apply only to matched
foreground labels. The no-object term is unchanged.

Weights are computed from the frozen sixteen-image counts:

    raw_c = (count_c + epsilon) ** (-alpha)

They are divided by the instance-weighted mean, clipped, and divided again so
one pass over the manifest still has mean weight 1. Absent classes stay at 1
and are never a training target.
"""

from __future__ import annotations

from collections import Counter

import torch

from app.research.airportvisionnet.records import development_samples
from app.research.airportvisionnet.vocabulary import (
    CANONICAL_TO_DETECTION,
    DETECTION_CLASSES,
    SOURCE_SUPERVISED_DETECTION,
)

EPSILON = 1.0
LOW = 0.5
HIGH = 3.0
ALPHA_CONSERVATIVE = 0.5
ALPHA_STRONGER = 1.0
PROBE_STEPS = 200
CONTINUATION_STEPS = 1000
FREQUENT = ("aircraft", "tug", "worker", "safety-vest", "cone")
RARE = ("connected-boarding-bridge", "cargo-loading-equipment", "baggage-truck")
MAX_FREQUENT_DROP = 0.02
MAX_FOUR_DROP = 0.02
MAX_CENTER_INCREASE_PX = 0.5
MIN_WIDE_RECALL = 0.98
MIN_BLANK_L1 = 0.05
NAMES = [name for _class_id, name in DETECTION_CLASSES]


def class_counts(images: list[dict]) -> dict[str, int]:
    """Count supervised objects in a frozen manifest or a list of count maps."""
    totals: dict[str, int] = {name: 0 for name in NAMES}
    for image in images:
        counts = image.get("counts") or {}
        for name, count in counts.items():
            if name not in totals:
                raise KeyError(f"Unknown class {name}.")
            totals[name] += int(count)
    return totals


def foreground_weights(
    counts: dict[str, int],
    *,
    alpha: float,
    epsilon: float = EPSILON,
    low: float = LOW,
    high: float = HIGH,
) -> list[float]:
    """Instance-mean-normalized foreground weights, one per detector class."""
    if alpha < 0:
        raise ValueError("Alpha cannot be negative.")
    if epsilon <= 0 or low <= 0 or high < low:
        raise ValueError("Weight bounds must be positive and ordered.")
    present = [int(counts.get(name, 0)) for name in NAMES]
    if sum(present) <= 0:
        raise ValueError("Class weights need at least one positive object.")
    raw = [(count + epsilon) ** (-alpha) if count > 0 else 1.0 for count in present]
    mean = sum(weight * count for weight, count in zip(raw, present, strict=True)) / sum(present)
    normalized = [weight / mean if count > 0 else 1.0 for weight, count in zip(raw, present, strict=True)]
    clipped = [min(high, max(low, weight)) if count > 0 else 1.0 for weight, count in zip(normalized, present, strict=True)]
    clipped_mean = sum(weight * count for weight, count in zip(clipped, present, strict=True)) / sum(present)
    final = [weight / clipped_mean if count > 0 else 1.0 for weight, count in zip(clipped, present, strict=True)]
    bounded = [min(high, max(low, weight)) if count > 0 else 1.0 for weight, count in zip(final, present, strict=True)]
    if not all(torch.isfinite(torch.tensor(weight)) for weight in bounded):
        raise RuntimeError("Class weights are not finite.")
    return bounded


def weight_vector(weights: list[float]) -> torch.Tensor:
    """Foreground weights plus an unused no-object entry of 1."""
    if len(weights) != len(NAMES):
        raise ValueError("Foreground weights must cover every detector class.")
    vector = torch.ones(len(NAMES) + 1, dtype=torch.float32)
    vector[:-1] = torch.tensor(weights, dtype=torch.float32)
    return vector


def instance_mean(weights: list[float], counts: dict[str, int]) -> float:
    present = [(weight, int(counts.get(name, 0))) for name, weight in zip(NAMES, weights, strict=True) if int(counts.get(name, 0)) > 0]
    total = sum(count for _weight, count in present)
    return sum(weight * count for weight, count in present) / total


def within_limits(candidate: dict[str, object], control: dict[str, object]) -> bool:
    """Reject a branch that gives up localization or a frequent class to buy rare labels."""
    if float(candidate["wideRecall"]) < MIN_WIDE_RECALL:
        return False
    if float(candidate["visual"]["blankL1"]) < MIN_BLANK_L1:
        return False
    if float(candidate["medianCenterPx"]) > float(control["medianCenterPx"]) + MAX_CENTER_INCREASE_PX:
        return False
    if float(candidate["cohorts"]["originalFour"]["ap50"]) < float(control["cohorts"]["originalFour"]["ap50"]) - MAX_FOUR_DROP:
        return False
    for name in FREQUENT:
        treated = candidate["cohorts"]["sixteen"]["perClass"].get(name, {}).get("ap50")
        baseline = control["cohorts"]["sixteen"]["perClass"].get(name, {}).get("ap50")
        if treated is None or baseline is None:
            return False
        if float(treated) < float(baseline) - MAX_FREQUENT_DROP:
            return False
    return True


def beats_control(candidate: dict[str, object], control: dict[str, object]) -> bool:
    """A gain is either macro AP50 or fewer represented classes at AP50 zero."""
    if not within_limits(candidate, control):
        return False
    rare_gain = _zero_classes(candidate) < _zero_classes(control)
    macro_gain = float(candidate["cohorts"]["sixteen"]["ap50"]) >= float(control["cohorts"]["sixteen"]["ap50"]) + 0.01
    return rare_gain or macro_gain


def _zero_classes(metrics: dict[str, object]) -> int:
    per_class = metrics["cohorts"]["sixteen"]["perClass"]
    return sum(1 for row in per_class.values() if row.get("ap50") == 0 or row.get("ap50") == 0.0)


def provisional_pass(metrics: dict[str, object]) -> bool:
    sixteen = metrics["cohorts"]["sixteen"]
    return (
        float(sixteen["ap50"]) >= 0.90
        and float(sixteen["precisionAt50"]) >= 0.90
        and float(sixteen["recallAt50"]) >= 0.90
        and float(metrics["wideRecall"]) >= MIN_WIDE_RECALL
        and float(metrics["visual"]["blankL1"]) >= MIN_BLANK_L1
    )


def train_distribution(samples: list[dict]) -> dict[str, object]:
    """Class coverage of the verified training split. Validation and test are not read."""
    rows = development_samples(samples, "train", representatives_only=True)
    image_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    groups: dict[str, set[str]] = {name: set() for name in NAMES}
    pairs: Counter[tuple[str, str]] = Counter()
    quarantine = 0
    for sample in rows:
        allowed = SOURCE_SUPERVISED_DETECTION.get(str(sample.get("source")), frozenset())
        names = []
        for box in sample.get("detection_boxes") or []:
            class_id = box.get("classId")
            if class_id is None or int(class_id) not in CANONICAL_TO_DETECTION or int(class_id) not in allowed:
                continue
            name = NAMES[CANONICAL_TO_DETECTION[int(class_id)]]
            names.append(name)
            object_counts[name] += 1
            groups[name].add(str(sample.get("sequence_id")))
        quarantine += len(sample.get("quarantined_boxes") or [])
        for name in set(names):
            image_counts[name] += 1
        unique = sorted(set(names))
        for left_index, left in enumerate(unique):
            for right in unique[left_index + 1 :]:
                pairs[(left, right)] += 1
    represented = {name: int(object_counts[name]) for name in NAMES if object_counts[name]}
    return {
        "representatives": len(rows),
        "objects": dict(represented),
        "images": {name: int(image_counts[name]) for name in represented},
        "cameraGroups": {name: len(groups[name]) for name in represented},
        "singletonClasses": [name for name, count in represented.items() if count == 1],
        "underFiveObjects": [name for name, count in represented.items() if count < 5],
        "quarantineBoxes": quarantine,
        "cooccurrence": {f"{left}|{right}": int(count) for (left, right), count in pairs.most_common(30)},
    }


def propose_coverage(samples: list[dict], total: int = 64, rounds: int = 4) -> list[dict[str, object]]:
    """Round-robin minimum-SHA train representatives. Does not open val or test files."""
    from app.research.airportvisionnet.v2.sixteen import _supervised_objects

    rows = []
    for sample in development_samples(samples, "train", representatives_only=True):
        objects = _supervised_objects(sample)
        if not objects:
            continue
        names = sorted({str(item["className"]) for item in objects})
        rows.append((str(sample["sha256"]), str(sample.get("source")), str(sample.get("sequence_id")), names))
    rows.sort(key=lambda item: item[0])
    chosen: list[dict[str, object]] = []
    used: set[str] = set()
    for _round in range(rounds):
        for name in NAMES:
            if len(chosen) >= total:
                break
            match = next((row for row in rows if row[0] not in used and name in row[3]), None)
            if match is None:
                continue
            used.add(match[0])
            chosen.append({"sha256": match[0], "source": match[1], "sequence": match[2], "pickedFor": name, "classes": match[3]})
    for row in rows:
        if len(chosen) >= total:
            break
        if row[0] in used:
            continue
        used.add(row[0])
        chosen.append({"sha256": row[0], "source": row[1], "sequence": row[2], "pickedFor": "fill", "classes": row[3]})
    return chosen[:total]
