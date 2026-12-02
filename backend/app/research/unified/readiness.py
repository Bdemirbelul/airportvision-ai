"""Experiment readiness. A directory of files is not a ready experiment."""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.research.airportvisionnet import MODEL_VERSION
from app.research.unified import DATASET_VERSION, ONTOLOGY_VERSION, SUPERVISION_RELEASE, UNIFIED_RELEASE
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
    supervision = _supervision()
    micro = _micro()
    package_counts = package.get("counts") if isinstance(package.get("counts"), dict) else {}
    release_counts = release.get("counts") if isinstance(release.get("counts"), dict) else {}
    polygon_report = supervision.get("polygons") if isinstance(supervision.get("polygons"), dict) else {}
    training_detection = int(release_counts.get("train") or package_counts.get("train") or 0)
    detection_blocker = (
        f"The unified release has {training_detection} training images with verified detection boxes. The 640 px development run is not a full training result, and the 960 run was not started."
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
            "The fusion block is implemented in AirportVisionNet and has not been trained as Experiment C.",
        ],
        "D": [
            "Airport-surface masks are not approved. Instance polygons from Ground Operations can supervise aircraft, tug, cone, safety-vest, and worker, with every other pixel ignored.",
            "The segmentation head is implemented and is not the production runtime.",
        ],
    }
    return {
        "ontologyVersion": ONTOLOGY_VERSION,
        "approvedDetectionImages": approved_detection,
        "eligibleDetectionImages": training_detection,
        "eligibleSegmentationImages": int(polygon_report.get("segmentationEligibleImages") or package_counts.get("segmentation") or 0),
        "eligibleMultiTaskImages": int(polygon_report.get("segmentationEligibleImages") or package_counts.get("multiTask") or 0),
        "trainingSplit": release_counts or package_counts,
        "publisherSource": release.get("datasetVersion") or package.get("source"),
        "publisherLicense": release.get("license") or package.get("license"),
        "sources": release_counts.get("bySource") if isinstance(release_counts, dict) else {},
        "personCoverage": release.get("person"),
        "trainingDecision": "NO-GO",
        "supervisionRelease": SUPERVISION_RELEASE if supervision else None,
        "modelVersion": MODEL_VERSION,
        "architectureStatus": "micro-trained" if micro else "implemented",
        "cudaValidated": bool(micro.get("device")),
        "microTrained": bool(micro),
        "fullyTrained": False,
        "independentlyEvaluated": False,
        "productionApproved": False,
        "learning": _learning(),
        "decisions": {
            "architecture": "GO" if micro else "PENDING",
            "detectionTraining": _detection_decision(micro),
            "personTraining": "NO-GO",
            "segmentationTraining": "NO-GO",
            "fullMultiTaskTraining": "NO-GO",
            "frozenTestEvaluation": "NO-GO",
            "productionDeployment": "NO-GO",
        },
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


def supervision_path() -> Path:
    return Path(__file__).resolve().parents[4] / "docs" / "research" / f"{SUPERVISION_RELEASE}-summary.json"


def _supervision() -> dict[str, object]:
    path = supervision_path()
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _learning() -> dict[str, object]:
    accounting = _research_json("dataset-accounting-v1.1.json")
    overfit = _research_json("localization-overfit.json")
    balance = _research_json("segmentation-balance.json")
    profile = _research_json("airportvisionnet-profile.json")
    controlled = _research_json("train-experiment-a-640.json")
    cases = overfit.get("cases") if isinstance(overfit.get("cases"), list) else []
    history = controlled.get("history") if isinstance(controlled.get("history"), list) else []
    compact_history = [_compact_epoch(row) for row in history if isinstance(row, dict)]
    config = controlled.get("config") if isinstance(controlled.get("config"), dict) else {}
    checkpoint = Path(__file__).resolve().parents[3] / "data" / "external" / "runs" / "airportvisionnet" / "experiment-a-640" / "best.pt"
    return {
        "originalsIdentified": accounting.get("originalsIdentified"),
        "heldOutCopiesBySource": accounting.get("heldOutCopiesBySource"),
        "groundPairedStems": accounting.get("groundPairedStems"),
        "localization": [
            {"images": case.get("images"), "finalCellIou": case.get("finalCellIou"), "boxL1": case.get("boxL1"), "steps": case.get("stepsRun")}
            for case in cases
            if isinstance(case, dict)
        ],
        "aircraftShare": balance.get("aircraftShareAllGroundImages"),
        "backgroundPixels": balance.get("backgroundPixels"),
        "segmentationModes": [row.get("mode") for row in balance.get("results", [])] if isinstance(balance.get("results"), list) else [],
        "profile": profile.get("rows") if isinstance(profile.get("rows"), list) else [],
        "experimentA": {
            "task": config.get("task"),
            "imageSize": config.get("image_size"),
            "batchSize": config.get("batch_size"),
            "seed": config.get("seed"),
            "epochs": config.get("epochs"),
            "amp": config.get("amp"),
        },
        "history": compact_history,
        "perClass": _best_per_class(history),
        "experimentAEpochs": len(compact_history),
        "experimentABestEpoch": _best_epoch(history),
        "experimentABestValidationLoss": controlled.get("bestValidationLoss"),
        "experimentACheckpoint": "backend/data/external/runs/airportvisionnet/experiment-a-640/best.pt",
        "experimentACheckpointPresent": checkpoint.is_file(),
        "frozenTestUsed": False,
        "blockers": [
            "Person, worker-as-person, and ground-support-equipment decisions are still null.",
            "Verified background pixels are 0, so segmentation training stays closed.",
            "Experiment A mean development AP50 stayed under 0.01, so the 960 run was not started.",
            "Frozen test sequences were not evaluated.",
            "AirportVisionNet is not the production detector.",
        ],
    }


def _compact_epoch(row: dict[str, object]) -> dict[str, object]:
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    return {
        "epoch": row.get("epoch"),
        "trainLoss": row.get("trainLoss"),
        "validationLoss": row.get("validationLoss"),
        "ap50": metrics.get("ap50"),
        "ap50To95": metrics.get("ap50To95"),
        "precisionAt50": metrics.get("precisionAt50"),
        "recallAt50": metrics.get("recallAt50"),
        "smallAp50": metrics.get("smallAp50"),
        "meanMatchedIou": metrics.get("meanMatchedIou"),
    }


def _best_epoch(history: list[object]) -> int | None:
    rows = [row for row in history if isinstance(row, dict) and isinstance(row.get("validationLoss"), (int, float))]
    if not rows:
        return None
    return int(min(rows, key=lambda row: float(row["validationLoss"]))["epoch"])


def _detection_decision(micro: dict[str, object]) -> str:
    """NO-GO once a finished development run stays below AP50 0.01."""
    history = _research_json("train-experiment-a-640.json").get("history")
    if isinstance(history, list):
        scores = []
        for row in history:
            if not isinstance(row, dict) or not isinstance(row.get("metrics"), dict):
                continue
            value = row["metrics"].get("ap50")
            if isinstance(value, (int, float)):
                scores.append(float(value))
        if scores and max(scores) < 0.01:
            return "NO-GO"
    return "GO" if micro else "PENDING"


def _best_per_class(history: list[object]) -> list[dict[str, object]]:
    rows = [row for row in history if isinstance(row, dict) and isinstance(row.get("validationLoss"), (int, float))]
    if not rows:
        return []
    chosen = min(rows, key=lambda row: float(row["validationLoss"]))
    metrics = chosen.get("metrics") if isinstance(chosen.get("metrics"), dict) else {}
    per_class = metrics.get("perClass") if isinstance(metrics.get("perClass"), dict) else {}
    rows = []
    for name, values in per_class.items():
        if not isinstance(values, dict) or not values.get("groundTruth"):
            continue
        rows.append({
            "name": name,
            "groundTruth": values.get("groundTruth"),
            "ap50": values.get("ap50"),
            "recallAt50": values.get("recallAt50"),
        })
    return rows


def _research_json(name: str) -> dict[str, object]:
    path = Path(__file__).resolve().parents[4] / "docs" / "research" / name
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _micro() -> dict[str, object]:
    path = Path(__file__).resolve().parents[4] / "docs" / "research" / "airportvisionnet-micro.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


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
