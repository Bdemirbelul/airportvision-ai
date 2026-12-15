"""Revision rules for airportvision-core3-v1.1.0.

v1.0.0 stays on disk. Unusable aircraft boxes become ignore regions.
Worker labels and specialist vehicles stay outside the three classes.
Nothing in this module constructs an optimizer.
"""

from __future__ import annotations

import math
from collections import Counter

from app.research.airportvisionnet.v1.core3 import CORE_INDEX, CORE_NAMES, NOT_PERSON, NOT_TRUCK

UNUSABLE_SOURCE_SIDE = 2.0
REPEAT_CAP = 2
EFFECTIVE_BATCH = 8
PREPARED_EPOCHS = 8


def source_side(box: dict, width: int, height: int) -> float:
    return min(abs(float(box["width"])) * width, abs(float(box["height"])) * height)


def geometry_reasons(box: dict, width: int, height: int) -> list[str]:
    reasons = []
    values = [box.get("cx"), box.get("cy"), box.get("width"), box.get("height")]
    if any(not isinstance(value, (int, float)) or not math.isfinite(float(value)) for value in values):
        return ["non-finite"]
    box_width = float(box["width"]) * width
    box_height = float(box["height"]) * height
    if box_width <= 0 or box_height <= 0:
        reasons.append("zero-area")
    cx = float(box["cx"]) * width
    cy = float(box["cy"]) * height
    x0, y0, x1, y1 = cx - box_width / 2, cy - box_height / 2, cx + box_width / 2, cy + box_height / 2
    if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
        reasons.append("outside-image")
    name = str(box.get("className") or "")
    if name not in CORE_INDEX:
        reasons.append("unknown-class")
    if name in NOT_PERSON or name in NOT_TRUCK:
        reasons.append("ontology-rejected")
    return reasons


def _ignore_from(box: dict, reason: str) -> dict:
    return {
        "className": box.get("className"),
        "cx": box.get("cx"),
        "cy": box.get("cy"),
        "width": box.get("width"),
        "height": box.get("height"),
        "reason": reason,
        "original_tier": box.get("tier"),
        "provenance": box.get("provenance"),
    }


def revise_record(record: dict) -> dict:
    """Drop unusable positives into ignore regions. The image is not relabeled as empty."""
    width = int(record.get("width") or 0)
    height = int(record.get("height") or 0)
    kept = []
    retired = []
    ignores = [dict(box) for box in record.get("ignore_regions") or []]
    for box in record.get("detection_boxes") or []:
        reasons = geometry_reasons(box, width, height) if width > 0 and height > 0 else ["missing-image-size"]
        if reasons:
            retired.append({**box, "retired_reason": reasons[0]})
            if reasons[0] not in {"non-finite", "zero-area", "outside-image", "unknown-class", "ontology-rejected", "missing-image-size"}:
                ignores.append(_ignore_from(box, reasons[0]))
            continue
        if str(box.get("className")) == "aircraft" and source_side(box, width, height) < UNUSABLE_SOURCE_SIDE:
            retired.append({**box, "retired_reason": "source-side-below-2px"})
            ignores.append(_ignore_from(box, "source-side-below-2px"))
            continue
        kept.append(dict(box))
    revised = dict(record)
    revised["detection_boxes"] = kept
    revised["ignore_regions"] = ignores
    revised["retired_positive_boxes"] = retired
    revised["supervision_state"] = supervision_state(revised)
    return revised


def supervision_state(record: dict) -> dict[str, str]:
    """Per-class state. Unknown is not a verified negative."""
    mask = record.get("class_supervision") or {}
    present = {name: 0 for name in CORE_NAMES}
    for box in record.get("detection_boxes") or []:
        name = str(box.get("className") or "")
        if name in present and str(box.get("tier") or "gold") == "gold":
            present[name] += 1
    ignored = {name: 0 for name in CORE_NAMES}
    for box in record.get("ignore_regions") or []:
        name = str(box.get("className") or "")
        if name in ignored:
            ignored[name] += 1
    states = {}
    for name in CORE_NAMES:
        if not bool(mask.get(name)):
            states[name] = "unknown"
        elif present[name] > 0 and ignored[name] > 0:
            states[name] = "verified-positive-with-ignore"
        elif present[name] > 0:
            states[name] = "verified-positive"
        elif ignored[name] > 0:
            states[name] = "ignored-unresolved"
        else:
            states[name] = "verified-negative"
    return states


def retire_matching_crowd(record: dict, crowd_boxes: list[dict]) -> dict:
    """COCO crowd regions are ignore regions. They are not instance positives."""
    if not crowd_boxes:
        return record
    kept = []
    retired = list(record.get("retired_positive_boxes") or [])
    ignores = list(record.get("ignore_regions") or [])
    for box in record.get("detection_boxes") or []:
        if any(_same_box(box, crowd) for crowd in crowd_boxes):
            retired.append({**box, "retired_reason": "coco-crowd"})
            ignores.append(_ignore_from(box, "coco-crowd"))
            continue
        kept.append(box)
    for crowd in crowd_boxes:
        if not any(_same_box(crowd, ignore) for ignore in ignores):
            ignores.append(_ignore_from(crowd, "coco-crowd"))
    revised = dict(record)
    revised["detection_boxes"] = kept
    revised["ignore_regions"] = ignores
    revised["retired_positive_boxes"] = retired
    revised["supervision_state"] = supervision_state(revised)
    return revised


def _same_box(left: dict, right: dict) -> bool:
    if str(left.get("className")) != str(right.get("className")):
        return False
    return all(abs(float(left.get(key) or 0) - float(right.get(key) or 0)) <= 1.0e-4 for key in ("cx", "cy", "width", "height"))


def integrity(records: list[dict], locked_hashes: set[str]) -> dict[str, object]:
    splits_for_hash: dict[str, set[str]] = {}
    splits_for_sequence: dict[str, set[str]] = {}
    duplicate_hashes = []
    seen = set()
    for record in records:
        digest = str(record.get("sha256") or "")
        split = str(record.get("split") or "")
        sequence = str(record.get("sequence_id") or "")
        splits_for_hash.setdefault(digest, set()).add(split)
        if sequence:
            splits_for_sequence.setdefault(sequence, set()).add(split)
        if digest in seen:
            duplicate_hashes.append(digest)
        seen.add(digest)
    cross_split_hashes = [digest for digest, splits in splits_for_hash.items() if len(splits) > 1]
    cross_split_sequences = [sequence for sequence, splits in splits_for_sequence.items() if len(splits) > 1]
    locked_in_train = [str(record.get("sha256")) for record in records if record.get("split") == "train" and str(record.get("sha256")) in locked_hashes]
    accepted = not duplicate_hashes and not cross_split_hashes and not cross_split_sequences and not locked_in_train
    return {
        "accepted": accepted,
        "records": len(records),
        "duplicate_hashes": len(duplicate_hashes),
        "cross_split_hashes": len(cross_split_hashes),
        "cross_split_sequences": cross_split_sequences,
        "locked_18_class_hashes_in_train": len(locked_in_train),
    }


def repeat_for(record: dict, sequence_length: int = 1) -> int:
    """Airport frames and truck-positive frames appear twice. A long fixed-camera sequence is not doubled."""
    if int(sequence_length) > 30:
        return 1
    has_truck = any(str(box.get("className")) == "truck" for box in record.get("detection_boxes") or [])
    if str(record.get("domain")) == "airport" or has_truck:
        return REPEAT_CAP
    return 1


def exposure(records: list[dict]) -> dict[str, object]:
    train = [record for record in records if record.get("split") == "train"]
    sequence_length = Counter(str(record.get("sequence_id") or "") for record in train)
    repeats = [repeat_for(record, sequence_length[str(record.get("sequence_id") or "")]) for record in train]
    histogram = Counter(repeats)
    def boxes(name: str, scale: bool) -> int:
        total = 0
        for record, repeat in zip(train, repeats, strict=True):
            count = sum(1 for box in record.get("detection_boxes") or [] if box.get("className") == name)
            total += count * (repeat if scale else 1)
        return total
    def images(domain: str, scale: bool) -> int:
        total = 0
        for record, repeat in zip(train, repeats, strict=True):
            if record.get("domain") == domain:
                total += repeat if scale else 1
        return total
    length = sum(repeats)
    updates = (length + EFFECTIVE_BATCH - 1) // EFFECTIVE_BATCH if length else 0
    return {
        "train_images": len(train),
        "sampler_length": length,
        "repeat_cap": REPEAT_CAP,
        "repeat_histogram": {str(key): value for key, value in sorted(histogram.items())},
        "maximum_repeat": max(repeats) if repeats else 0,
        "unique_image_coverage": len(train),
        "before": {
            "aircraft_boxes": boxes("aircraft", False),
            "person_boxes": boxes("person", False),
            "truck_boxes": boxes("truck", False),
            "airport_images": images("airport", False),
            "general_images": images("general", False),
        },
        "after": {
            "aircraft_boxes": boxes("aircraft", True),
            "person_boxes": boxes("person", True),
            "truck_boxes": boxes("truck", True),
            "airport_images": images("airport", True),
            "general_images": images("general", True),
        },
        "updates_per_epoch": updates,
        "prepared_epochs": PREPARED_EPOCHS,
        "prepared_update_budget": updates * PREPARED_EPOCHS,
        "partial_window": "The trainer flushes a short accumulation window at the end of an epoch, so the budget uses ceil(sampler_length / 8).",
    }


def future_plan(parameters: int, sampler_length: int) -> dict[str, object]:
    updates = (max(0, sampler_length) + EFFECTIVE_BATCH - 1) // EFFECTIVE_BATCH
    plan = {
        "name": "core3-v1.1",
        "executes": False,
        "training_authorized": False,
        "optimizer_updates": 0,
        "initialization": "fresh-core3",
        "initialization_reason": (
            "No three-class checkpoint exists. The 18-class classification tensor is a different width, "
            "and YOLO weights are not loaded. initialize() draws the documented foreground prior."
        ),
        "classes": list(CORE_NAMES),
        "parameters": int(parameters),
        "resolution": 640,
        "physical_batch_size": 1,
        "gradient_accumulation": EFFECTIVE_BATCH,
        "effective_batch_size": EFFECTIVE_BATCH,
        "precision": "bf16",
        "seed": 4101,
        "optimizer": "adamw",
        "learning_rate": 1.0e-4,
        "learning_rate_rationale": (
            "1e-5 belongs to the frozen recovery plan for an already trained run. "
            "This schedule is a fresh initialization, so the prepared rate is 1e-4 with a 500-update warmup. "
            "It was not selected by a search."
        ),
        "warmup_steps": 500,
        "weight_decay": 0.05,
        "sampler_length": int(sampler_length),
        "updates_per_epoch": updates,
        "prepared_epochs": PREPARED_EPOCHS,
        "prepared_update_budget": updates * PREPARED_EPOCHS,
        "max_updates": updates * PREPARED_EPOCHS,
        "silver_weight": 0.0,
        "class_weights": None,
        "class_weight_note": (
            "Positive class weights divide by their own mass in the positive term, so a uniform per-class "
            "weight cancels. They are not part of this configuration."
        ),
        "checkpoint_writes": False,
        "validate_every_updates": 1000,
        "checkpoint_every_updates": 1000,
        "recovery_every_updates": 200,
        "variant": "core3",
        "learning_mode": "v1.5",
        "sampler_policy": "class_balanced",
        "command": (
            "python -m app.research.airportvisionnet.v1.train --plan --variant core3 --learning-mode v1.5 "
            "--profile large --resolution 640 --batch-size 1 --accumulation 8 --amp bf16 --seed 4101 "
            "--learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --sampler-policy class_balanced "
            f"--epochs {PREPARED_EPOCHS} --max-updates {updates * PREPARED_EPOCHS} --validate-every 1000 "
            "--checkpoint-every 1000 --recovery-every 200"
        ),
    }
    if plan["executes"] or plan["training_authorized"] or plan["checkpoint_writes"]:
        raise RuntimeError("The v1.1 plan must not authorize training.")
    return plan


def inventory(records: list[dict]) -> dict[str, object]:
    splits: dict[str, int] = {}
    domains: dict[str, dict[str, int]] = {}
    sequences: dict[str, dict[str, set[str]]] = {}
    boxes = {name: {"gold": 0, "train": 0} for name in CORE_NAMES}
    states = {name: Counter() for name in CORE_NAMES}
    positive_images = {name: Counter() for name in CORE_NAMES}
    for record in records:
        split = str(record.get("split") or "")
        domain = str(record.get("domain") or "")
        splits[split] = splits.get(split, 0) + 1
        domains.setdefault(domain, Counter())[split] += 1
        sequences.setdefault(domain, {}).setdefault(split, set()).add(str(record.get("sequence_id") or ""))
        state = record.get("supervision_state") or {}
        present = Counter(str(box.get("className")) for box in record.get("detection_boxes") or [])
        for name in CORE_NAMES:
            states[name][str(state.get(name) or "missing")] += 1
            count = int(present.get(name) or 0)
            boxes[name]["gold"] += count
            if split == "train":
                boxes[name]["train"] += count
            if count:
                positive_images[name][split] += 1
    return {
        "images": len(records),
        "splits": splits,
        "domains": {domain: dict(counts) for domain, counts in domains.items()},
        "sequences": {
            domain: {split: len(values) for split, values in rows.items()}
            for domain, rows in sequences.items()
        },
        "boxes": boxes,
        "supervision_state": {name: dict(counter) for name, counter in states.items()},
        "positive_images": {name: dict(counter) for name, counter in positive_images.items()},
    }
