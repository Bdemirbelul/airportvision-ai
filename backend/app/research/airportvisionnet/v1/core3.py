"""Three-class AirportVisionNet core.

The frozen v1.5 Large detector stays an 18-class model. This module changes
only the class count on a new config. Worker boxes are not people, and
specialist airport vehicles are not trucks. Importing it does not train.
"""

from __future__ import annotations

import hashlib
from dataclasses import fields

from app.research.airportvisionnet.v1.config import ModelConfig
from app.research.airportvisionnet.v1.gold_silver import split_role, tier_for_box
from app.research.airportvisionnet.v1.learning_core import config_for, v15_large_config

CORE_CLASSES: tuple[tuple[int, str], ...] = ((0, "aircraft"), (1, "person"), (2, "truck"))
CORE_NAMES = tuple(name for _index, name in CORE_CLASSES)
CORE_INDEX = {name: index for index, name in CORE_CLASSES}
FROZEN_PARAMETERS = 23_450_241
CORE3_PARAMETERS = 23_424_306
# COCO category names. These are not the 18-class official map.
CORE_FROM_COCO = {"airplane": "aircraft", "person": "person", "truck": "truck"}
NOT_PERSON = frozenset({"worker", "safety-vest", "ramp agent", "passenger"})
NOT_TRUCK = frozenset(
    {
        "tug",
        "baggage-truck",
        "catering-truck",
        "fuel-truck",
        "ground-power-unit",
        "ramp-loader",
        "belt loader",
        "baggage cart",
        "baggage container",
        "connected-pushback-tug",
        "connected-catering-truck",
    }
)
AIRPORT_GOLD_SOURCES = frozenset({"airport-ground-operations", "diploma-2"})
# COCO license ids whose names must contain these phrases. NC and NoDerivs are absent.
COCO_LICENSE_MARKERS = {
    4: "attribution license",
    5: "attribution-sharealike",
    7: "no known copyright",
    8: "united states government work",
}


def core3_config() -> ModelConfig:
    """v1.5 Large with three class outputs. Every other setting matches the frozen config."""
    frozen = v15_large_config()
    if frozen.num_classes != 18:
        raise RuntimeError("The frozen v1.5 config is no longer the 18-class detector.")
    core = config_for("large", "v1.5", num_classes=3)
    for field in fields(ModelConfig):
        if field.name == "num_classes":
            continue
        if getattr(core, field.name) != getattr(frozen, field.name):
            raise RuntimeError(f"The three-class config changed {field.name}.")
    return core


def core_from_coco(name: str) -> str | None:
    return CORE_FROM_COCO.get(name.strip().lower())


def core_from_airport_name(name: str) -> str | None:
    """Aircraft is the only airport class that enters the core. Worker and equipment do not."""
    text = name.strip().lower()
    if text in NOT_PERSON or text in NOT_TRUCK:
        return None
    if text == "aircraft":
        return "aircraft"
    return None


def coco_license_name(licenses: list[dict], license_id: int) -> str | None:
    expected = COCO_LICENSE_MARKERS.get(int(license_id))
    if expected is None:
        return None
    for row in licenses:
        if int(row.get("id") or -1) != int(license_id):
            continue
        name = str(row.get("name") or "")
        if expected not in name.casefold():
            return None
        return name
    return None


def sequence_split(sequence_id: str) -> str:
    """Whole sequences stay together. About 80 percent train, 10 val, 10 test."""
    bucket = int(hashlib.sha256(sequence_id.encode()).hexdigest()[:2], 16) % 10
    if bucket == 0:
        return "val"
    if bucket == 1:
        return "test"
    return "train"


def airport_supervision() -> dict[str, bool]:
    """Aircraft labels do not supervise person or truck."""
    return {"aircraft": True, "person": False, "truck": False}


def coco_supervision() -> dict[str, bool]:
    return {"aircraft": True, "person": True, "truck": True}


def airport_records(samples: list[dict], locked_hashes: set[str]) -> list[dict]:
    """Gold aircraft from the unified training split. Locked val and test hashes are dropped."""
    records = []
    for sample in samples:
        if str(sample.get("split")) != "train":
            continue
        source = str(sample.get("source") or "")
        if source not in AIRPORT_GOLD_SOURCES:
            continue
        digest = str(sample.get("sha256") or "")
        if not digest or digest in locked_hashes:
            continue
        image = str(sample.get("image") or "")
        if not image:
            continue
        boxes = []
        for box in sample.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            if core_from_airport_name(name) != "aircraft":
                continue
            if tier_for_box(source, str(box.get("verification") or "")) != "gold":
                continue
            boxes.append(
                {
                    "className": "aircraft",
                    "classIndex": 0,
                    "cx": float(box["cx"]),
                    "cy": float(box["cy"]),
                    "width": float(box["width"]),
                    "height": float(box["height"]),
                    "tier": "gold",
                    "provenance": "publisher-verified",
                    "verified": True,
                }
            )
        verified_empty = sample.get("detection_supervision") == "verified-empty"
        if not boxes and not verified_empty:
            continue
        sequence = str(sample.get("sequence_id") or digest)
        records.append(
            {
                "sha256": digest,
                "image": image,
                "width": int(sample.get("width") or 0),
                "height": int(sample.get("height") or 0),
                "source": source,
                "license": str(sample.get("license") or ""),
                "split": sequence_split(sequence),
                "sequence_id": sequence,
                "domain": "airport",
                "detection_supervision": "verified-empty" if verified_empty and not boxes else "partial",
                "class_supervision": airport_supervision(),
                "detection_boxes": boxes,
            }
        )
    return records


def select_coco(
    images: list[dict],
    boxes_by_image: dict[int, dict[str, int]],
    licenses: list[dict],
    *,
    max_images: int,
    person_box_target: int = 10_000,
    truck_box_target: int = 10_000,
    background_images: int = 1_500,
) -> list[dict]:
    """License-filtered COCO images. Airplane images come first. NC images are omitted."""
    chosen: list[dict] = []
    seen: set[int] = set()
    person_boxes = 0
    truck_boxes = 0

    def accept(image: dict, role: str) -> bool:
        nonlocal person_boxes, truck_boxes
        image_id = int(image["id"])
        if image_id in seen or len(chosen) >= max_images:
            return False
        license_name = coco_license_name(licenses, int(image.get("license") or 0))
        if license_name is None:
            return False
        counts = boxes_by_image.get(image_id, {})
        seen.add(image_id)
        person_boxes += int(counts.get("person") or 0)
        truck_boxes += int(counts.get("truck") or 0)
        chosen.append({**image, "license_name": license_name, "role": role, "core_counts": counts})
        return True

    ordered = sorted(images, key=lambda image: int(image["id"]))
    for image in ordered:
        counts = boxes_by_image.get(int(image["id"]), {})
        if counts.get("aircraft"):
            accept(image, "airplane")
    for image in ordered:
        if truck_boxes >= truck_box_target:
            break
        counts = boxes_by_image.get(int(image["id"]), {})
        if counts.get("truck"):
            accept(image, "truck")
    for image in ordered:
        if person_boxes >= person_box_target:
            break
        counts = boxes_by_image.get(int(image["id"]), {})
        if counts.get("person"):
            accept(image, "person")
    background = 0
    for image in ordered:
        if background >= background_images or len(chosen) >= max_images:
            break
        if boxes_by_image.get(int(image["id"])):
            continue
        if accept(image, "background"):
            background += 1
    for image in ordered:
        if len(chosen) >= max_images:
            break
        counts = boxes_by_image.get(int(image["id"]), {})
        if counts.get("aircraft") or counts.get("person") or counts.get("truck"):
            accept(image, "coverage")
    return chosen


def interpret_record(record: dict) -> dict[str, object]:
    """Supervised core boxes plus the class mask. A false mask entry is not a negative."""
    boxes = []
    for box in record.get("detection_boxes") or []:
        name = str(box.get("className") or "")
        if name not in CORE_INDEX:
            raise ValueError(f"{name} is not a core class.")
        if core_from_airport_name(name) is None and box.get("provenance") == "publisher-verified":
            raise ValueError(f"{name} cannot be copied from an airport label.")
        if box.get("tier") != "gold" and box.get("tier") != "silver":
            continue
        boxes.append(box)
    supervision = record.get("class_supervision") or {}
    mask = [bool(supervision.get(name)) for name in CORE_NAMES]
    if len(mask) != 3:
        raise RuntimeError("The core supervision mask must have three entries.")
    return {"boxes": boxes, "class_supervision": mask, "labels": [CORE_INDEX[str(box["className"])] for box in boxes]}


def summarize(records: list[dict]) -> dict[str, object]:
    splits: dict[str, int] = {}
    domains: dict[str, int] = {}
    sequences: dict[str, set[str]] = {name: set() for name in ("train", "val", "test")}
    boxes = {name: {"gold": 0, "silver": 0} for name in CORE_NAMES}
    supervised = {name: 0 for name in CORE_NAMES}
    for record in records:
        split = str(record.get("split") or "")
        splits[split] = splits.get(split, 0) + 1
        domain = str(record.get("domain") or "")
        domains[domain] = domains.get(domain, 0) + 1
        if split in sequences:
            sequences[split].add(str(record.get("sequence_id") or ""))
        mask = record.get("class_supervision") or {}
        for name in CORE_NAMES:
            if mask.get(name):
                supervised[name] += 1
        for box in record.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            tier = str(box.get("tier") or "")
            if name in boxes and tier in boxes[name]:
                boxes[name][tier] += 1
    return {
        "images": len(records),
        "splits": splits,
        "domains": domains,
        "sequences": {split: len(values) for split, values in sequences.items()},
        "boxes": boxes,
        "images_supervising": supervised,
    }


def future_plan(train_images: int, parameters: int, silver_boxes: int) -> dict[str, object]:
    """Eight epochs at the frozen effective batch. Constructing the plan does not train."""
    images = max(0, int(train_images))
    updates = (images + 7) // 8
    plan = {
        "name": "core3-v1",
        "executes": False,
        "training_authorized": False,
        "optimizer_updates": 0,
        "classes": list(CORE_NAMES),
        "parameters": int(parameters),
        "frozen_18_class_parameters": FROZEN_PARAMETERS,
        "effective_batch_size": 8,
        "learning_rate": 1.0e-5,
        "learning_rate_rationale": "The frozen v1.5 plan uses 1e-5. The three-class head is not a reason to retune it before a run.",
        "warmup_steps": 500,
        "weight_decay": 0.05,
        "resolution": 640,
        "precision": "bf16",
        "seed": 4101,
        "train_images": images,
        "updates_per_epoch": updates,
        "prepared_epochs": 8,
        "prepared_update_budget": updates * 8,
        "silver_boxes": int(silver_boxes),
        "silver_weight": 0.0 if silver_boxes <= 0 else 0.35,
        "evaluation_protocol": "three-class sequence-separated AP50",
        "historical_evaluation_protocol": "locked 18-class AP50",
        "protocols_are_distinct": True,
        "production_promotion": False,
        "checkpoint_writes": False,
        "ap50_target": 0.50,
        "ap50_validated": False,
    }
    if plan["executes"] or plan["training_authorized"] or plan["checkpoint_writes"]:
        raise RuntimeError("The three-class plan must not authorize training.")
    return plan


def calibration_role(digest: str, split: str) -> str | None:
    """Fit and audit stay inside the training split."""
    if split != "train":
        return None
    return split_role(digest)
