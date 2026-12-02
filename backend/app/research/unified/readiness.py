"""Experiment readiness. A directory of files is not a ready experiment."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.research.unified import DATASET_VERSION, ONTOLOGY_VERSION, UNIFIED_RELEASE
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
    package = _package()
    release = _release()
    package_counts = package.get("counts") if isinstance(package.get("counts"), dict) else {}
    release_counts = release.get("counts") if isinstance(release.get("counts"), dict) else {}
    training_detection = int(release_counts.get("train") or package_counts.get("train") or 0)
    detection_blocker = (
        f"The turnaround package has {training_detection} training images with publisher detection boxes. Training was not started."
        if training_detection
        else "No publisher detection package is available, and the local detection sets have no approved labels."
    )
    blockers = {
        "B": [
            detection_blocker,
            "AVSS semantic mappings are pending and are not part of the training package.",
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
        "eligibleDetectionImages": training_detection,
        "eligibleSegmentationImages": int(package_counts.get("segmentation") or 0),
        "eligibleMultiTaskImages": int(package_counts.get("multiTask") or 0),
        "trainingSplit": release_counts or package_counts,
        "publisherSource": release.get("datasetVersion") or package.get("source"),
        "publisherLicense": release.get("license") or package.get("license"),
        "sources": release_counts.get("bySource") if isinstance(release_counts, dict) else {},
        "personCoverage": release.get("person"),
        "trainingDecision": "NO-GO",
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


def package_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "external" / "unified" / f"{DATASET_VERSION}" / "summary.json"


def release_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "external" / "unified" / UNIFIED_RELEASE / "summary.json"


def _release() -> dict[str, object]:
    path = release_path()
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _package() -> dict[str, object]:
    path = package_path()
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}
