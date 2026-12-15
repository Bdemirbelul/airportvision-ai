"""Live manifest audit for the v1.5 candidate. Read-only.

Test-split pixels are not opened. Counts come from the manifest JSON.
This does not relabel, rewrite a split, or change the AP50 denominator.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from app.research.airportvisionnet.v1.evaluation import official_ap_contract
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION


def _side(box: dict, width: int, height: int) -> tuple[float, float]:
    box_width = float(box.get("width") or 0.0) * width
    box_height = float(box.get("height") or 0.0) * height
    return box_width, box_height


def audit_live_manifest(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = list(payload["samples"])
    names = [name for _class_id, name in DETECTION_CLASSES]
    splits = ("train", "val", "test")
    boxes: dict[str, Counter[str]] = {split: Counter() for split in splits}
    images: dict[str, Counter[str]] = {split: Counter() for split in splits}
    sequences: dict[str, dict[str, set[str]]] = {split: defaultdict(set) for split in splits}
    sources: dict[str, Counter[str]] = {split: Counter() for split in splits}
    source_boxes: dict[str, Counter[str]] = {split: Counter() for split in splits}
    sizes: dict[str, Counter[str]] = {name: Counter() for name in names}
    invalid = 0
    missing_detection = Counter()
    verified_empty = Counter()
    quarantined_images = Counter()
    stems: dict[str, set[str]] = defaultdict(set)
    sequence_splits: dict[str, set[str]] = defaultdict(set)
    duplicate_paths: Counter[str] = Counter()
    supervised_ids = {class_id: name for class_id, name in DETECTION_CLASSES}
    for row in rows:
        split = str(row.get("split") or "unassigned")
        source = str(row.get("source") or "unknown")
        sequence = str(row.get("sequence_id") or "")
        image = str(row.get("image") or "")
        if split in sources:
            sources[split][source] += 1
        if sequence:
            sequence_splits[sequence].add(split)
        stem = Path(image).stem
        if stem:
            stems[stem].add(split)
        duplicate_paths[f"{split}|{image}"] += 1
        flag = row.get("detection_supervision")
        detection = row.get("detection_boxes") or []
        if not isinstance(detection, list):
            detection = []
        if flag in {"missing", "absent"}:
            missing_detection[split] += 1
        if flag == "available" and not detection:
            verified_empty[split] += 1
        if row.get("quarantined_boxes"):
            quarantined_images[split] += 1
        width = int(row.get("width") or 0)
        height = int(row.get("height") or 0)
        seen: set[str] = set()
        for box in detection:
            if not isinstance(box, dict):
                invalid += 1
                continue
            name = str(box.get("className") or "")
            box_width, box_height = _side(box, width, height)
            if box_width <= 0 or box_height <= 0 or name not in sizes:
                invalid += 1
                continue
            if split in boxes:
                boxes[split][name] += 1
                source_boxes[split][source] += 1
                seen.add(name)
                if sequence:
                    sequences[split][name].add(sequence)
            area = box_width * box_height
            if area < 32 * 32:
                sizes[name]["small"] += 1
            elif area < 96 * 96:
                sizes[name]["medium"] += 1
            else:
                sizes[name]["large"] += 1
        if split in images:
            for name in seen:
                images[split][name] += 1
    leaked = sorted(name for name, found in sequence_splits.items() if len(found) > 1)
    cross_stems = sorted(stem for stem, found in stems.items() if len(found) > 1)
    repeated_paths = {key: count for key, count in duplicate_paths.items() if count > 1}
    per_class = {}
    for name in names:
        per_class[name] = {
            "train_boxes": int(boxes["train"][name]),
            "val_boxes": int(boxes["val"][name]),
            "test_boxes": int(boxes["test"][name]),
            "train_images": int(images["train"][name]),
            "val_images": int(images["val"][name]),
            "test_images": int(images["test"][name]),
            "train_sequences": len(sequences["train"][name]),
            "val_sequences": len(sequences["val"][name]),
            "test_sequences": len(sequences["test"][name]),
            "sizes_all_splits": dict(sizes[name]),
        }
    scarce = {
        name: per_class[name]["train_boxes"]
        for name in names
        if per_class[name]["train_boxes"] < 40
    }
    return {
        "path": str(path),
        "samples": len(rows),
        "pixels_opened": False,
        "splits_modified": False,
        "official_ap": official_ap_contract(),
        "source_supervision": {source: sorted(supervised_ids[class_id] for class_id in sorted(class_ids)) for source, class_ids in SOURCE_SUPERVISED_DETECTION.items()},
        "per_class": per_class,
        "images_by_source": {split: dict(sources[split]) for split in splits},
        "boxes_by_source": {split: dict(source_boxes[split]) for split in splits},
        "missing_detection_images": dict(missing_detection),
        "verified_empty_images": dict(verified_empty),
        "quarantined_images": dict(quarantined_images),
        "invalid_or_unknown_boxes": invalid,
        "sequence_ids_in_more_than_one_split": leaked,
        "stems_in_more_than_one_split": cross_stems,
        "repeated_split_paths": repeated_paths,
        "train_boxes_below_40": scarce,
        "acquisition_requirements": [
            "More training images from diploma-2 and aircraft-turnaround. Sampling cannot turn 126 diploma training images into the validation domain without repeating them.",
            "Real labels for baggage-truck, ramp-loader, stairway, and the other equipment classes that have fewer than 40 training boxes. Do not invent those boxes.",
            "A review of ground-source frames for unlabeled equipment before any class is treated as verified background.",
        ],
    }
