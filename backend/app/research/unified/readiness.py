"""Experiment readiness. A directory of files is not a ready experiment."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.research.unified import ONTOLOGY_VERSION
from app.research.unified.ontology import SOURCE_DECISIONS


def experiment_readiness(settings: Settings) -> dict[str, object]:
    recall = _detection_counts(settings, "airport-recall-eval")
    aircraft = _detection_counts(settings, "aircraft-v1")
    pending = [
        item.raw
        for item in SOURCE_DECISIONS
        if item.ambiguity != "formatting" and item.human_approval == "pending"
    ]
    inventory = _inventory()
    approved_detection = recall["approved"] + aircraft["approved"]
    blockers = {
        "B": [
            "No approved airport detection labels.",
            "AVSS semantic mappings are pending.",
            "Sequence folders are not confirmed cameras, so a three-way split is not independent.",
            "AVSS folder 004 matches the recall benchmark closely enough that the sequence is reserved, not trained.",
        ],
        "C": [
            "Experiment B is blocked.",
            "The spatial fusion block is specified and not implemented.",
        ],
        "D": [
            "No image has approved detection and approved airport-surface segmentation.",
            "The integrated head is specified and not implemented.",
        ],
    }
    return {
        "ontologyVersion": ONTOLOGY_VERSION,
        "approvedDetectionImages": approved_detection,
        "eligibleDetectionImages": approved_detection,
        "eligibleSegmentationImages": 0,
        "eligibleMultiTaskImages": 0,
        "unresolvedClasses": pending,
        "recall": recall,
        "aircraftV1": aircraft,
        "experiments": {
            "B": {"ready": False, "blockers": blockers["B"]},
            "C": {"ready": False, "blockers": blockers["C"]},
            "D": {"ready": False, "blockers": blockers["D"]},
        },
        "productionRuntimeUnchanged": True,
        "trainingStarted": False,
        "sourceImages": inventory.get("jpg"),
        "pairedFrames": inventory.get("paired"),
        "polygons": inventory.get("polygons"),
        "exactDuplicateGroups": inventory.get("exactDuplicateGroups"),
        "pageCorrespondence": inventory.get("pageCorrespondence") or [],
        "imageSizes": inventory.get("sizes") or {},
    }


def _inventory() -> dict[str, object]:
    path = inventory_path()
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _detection_counts(settings: Settings, dataset_id: str) -> dict[str, int | str]:
    path = settings.detection_dataset_path / dataset_id / "manifest.json"
    if not path.is_file():
        return {"status": "missing", "images": 0, "approved": 0, "heldOut": 0, "validation": 0}
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples") or []
    return {
        "status": "present",
        "images": len(samples),
        "approved": sum(1 for sample in samples if sample.get("evaluationApproved")),
        "heldOut": sum(1 for sample in samples if sample.get("split") == "test"),
        "validation": sum(1 for sample in samples if sample.get("split") == "val"),
    }


def inventory_path() -> Path:
    return Path(__file__).resolve().parents[4] / "docs" / "research" / "unified-inventory.json"
