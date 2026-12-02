"""Verified-detection readiness, COCO export, and dataset inventory.

Accuracy is computed only from operator-approved labels. Detector prelabels
are counted and then left out of every metric.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.config import Settings
from app.research.detection.metrics import DetBox, ImageDetections, score_detections
from app.research.detection.ontology import SOURCE_MAPPINGS, ambiguous_mappings
from app.research.detection.splits import find_split_leaks
from app.schemas.detection_dataset import DetectionDatasetError
from app.services.detection_dataset import MANIFEST_NAME, RECORD_NAME, _load_pair
from app.services.detection_labels import parse_yolo_label
from app.services.detection_studio import _read_meta

RECALL_DATASET_ID = "airport-recall-eval"
FAILURE_CATEGORIES = (
    "missed-aircraft",
    "small-or-distant-aircraft",
    "multiple-aircraft",
    "partial-visibility",
    "occlusion",
    "incorrect-boundary",
    "background-confusion",
    "ground-support-confusion",
    "pedestrian-failure",
    "infrastructure-false-positive",
    "lighting-or-weather",
)


def detection_readiness(settings: Settings, dataset_id: str = RECALL_DATASET_ID) -> dict[str, object]:
    try:
        _record, manifest, _directory = _load_pair(settings, dataset_id)
    except DetectionDatasetError as exc:
        return {
            "datasetId": dataset_id,
            "status": "missing",
            "frames": 0,
            "approved": 0,
            "remaining": 0,
            "unverifiedPrelabels": 0,
            "verifiedEmpty": 0,
            "metrics": None,
            "note": exc.message,
        }
    frames = len(manifest.samples)
    approved = [sample for sample in manifest.samples if sample.evaluation_approved and sample.label_origin == "human"]
    prelabels = [sample for sample in manifest.samples if sample.label_origin == "detector-prelabel"]
    verified_empty = [
        sample
        for sample in manifest.samples
        if sample.label_status == "negative" and sample.label_origin == "human"
    ]
    remaining = frames - len(approved)
    status = "blocked" if not approved else "partial" if remaining else "ready"
    note = (
        f"{remaining} of {frames} frames are not approved ground truth. "
        "Predictions are suggestions and are not scored."
        if remaining
        else "Every frame in this dataset is an approved human label. The set is still a diagnostic benchmark."
    )
    return {
        "datasetId": dataset_id,
        "status": status,
        "frames": frames,
        "approved": len(approved),
        "remaining": remaining,
        "unverifiedPrelabels": len(prelabels),
        "verifiedEmpty": len(verified_empty),
        "validationFrames": sum(1 for sample in manifest.samples if sample.split == "val"),
        "heldOutFrames": sum(1 for sample in manifest.samples if sample.split == "test"),
        "metrics": None,
        "productionEvidence": False,
        "failureCategories": [
            {
                "id": category,
                "count": None,
                "status": "unavailable",
                "reason": "No approved ground truth is available, so this failure was not counted.",
            }
            for category in FAILURE_CATEGORIES
        ],
        "artifacts": [],
        "note": note,
    }


def export_coco(settings: Settings, dataset_id: str) -> dict[str, object]:
    """Write COCO JSON for approved human labels only."""
    record, manifest, directory = _load_pair(settings, dataset_id)
    approved = [sample for sample in manifest.samples if sample.evaluation_approved and sample.label_origin == "human"]
    if not approved:
        remaining = len(manifest.samples)
        raise DetectionDatasetError(
            f"COCO export needs approved human labels. {remaining} frames remain unverified. "
            "Detector prelabels were not written as ground truth.",
            422,
        )
    images = []
    annotations = []
    annotation_id = 1
    for image_id, sample in enumerate(approved, start=1):
        images.append(
            {
                "id": image_id,
                "file_name": sample.image,
                "width": sample.width,
                "height": sample.height,
                "split": sample.split,
                "labelRevision": sample.label_revision,
            }
        )
        boxes, errors = _approved_boxes(directory, sample.sample_id, sample.width, sample.height)
        if errors:
            raise DetectionDatasetError(errors[0], 422)
        meta = _read_meta(directory, sample.sample_id)
        for index, box in enumerate(boxes):
            occlusion, difficult = meta[index] if index < len(meta) else ("none", False)
            width = box.x2 - box.x1
            height = box.y2 - box.y1
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [box.x1, box.y1, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                    "occlusion": occlusion,
                    "difficult": difficult,
                }
            )
            annotation_id += 1
    payload = {
        "info": {
            "description": f"Approved labels for {record.name}",
            "datasetId": dataset_id,
            "groundTruth": "human-approved",
        },
        "licenses": [{"name": record.usage_terms or "see dataset record"}],
        "categories": [{"id": 1, "name": "aircraft", "supercategory": "dynamic"}],
        "images": images,
        "annotations": annotations,
    }
    destination = directory / "exports" / "coco-approved.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {
        "datasetId": dataset_id,
        "images": len(images),
        "annotations": len(annotations),
        "omittedUnverified": len(manifest.samples) - len(approved),
        "relativePath": "exports/coco-approved.json",
    }


def score_approved_predictions(
    ground_truth: list[ImageDetections],
    class_names: list[str] | None = None,
) -> dict[str, object]:
    """Score caller-supplied predictions. This does not read unverified labels."""
    if not ground_truth:
        return {"status": "blocked", "metrics": None, "note": "No approved images were supplied."}
    score = score_detections(ground_truth, class_names)
    return {
        "status": "scored",
        "productionEvidence": False,
        "metrics": _public_score(score),
        "note": score.note + " A 24-frame set is a diagnostic benchmark.",
    }


def split_report(settings: Settings, dataset_id: str) -> dict[str, object]:
    _record, manifest, _directory = _load_pair(settings, dataset_id)
    leaks = find_split_leaks(
        [
            {
                "split": sample.split,
                "sha256": sample.sha256,
                "camera_group": sample.camera_group,
                "video_id": sample.video_id or sample.upload_id,
            }
            for sample in manifest.samples
        ]
    )
    return {
        "datasetId": dataset_id,
        "leaks": [{"kind": leak.kind, "key": leak.key, "splits": list(leak.splits)} for leak in leaks],
        "leakCount": len(leaks),
    }


def dataset_inventory(settings: Settings) -> dict[str, object]:
    """Count local dataset files. This does not download anything."""
    root = settings.detection_dataset_path
    datasets = []
    if root.is_dir():
        for directory in sorted(path for path in root.iterdir() if path.is_dir()):
            record_path = directory / RECORD_NAME
            manifest_path = directory / MANIFEST_NAME
            if not record_path.is_file() or not manifest_path.is_file():
                continue
            record = json.loads(record_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            samples = manifest.get("samples") or []
            datasets.append(
                {
                    "id": record.get("id"),
                    "name": record.get("name"),
                    "images": len(samples),
                    "trainingUse": record.get("trainingUse"),
                    "license": record.get("usageTerms") or "",
                    "approved": sum(1 for sample in samples if sample.get("evaluationApproved")),
                    "labelOrigins": _counts(sample.get("labelOrigin") or "unset" for sample in samples),
                    "splits": _counts(sample.get("split") or "unset" for sample in samples),
                }
            )
    data_root = settings.detection_dataset_path.parent
    external = data_root / "external" / "aeroscapes"
    segmentation = settings.segmentation_dataset_path
    return {
        "detectionDatasets": datasets,
        "aeroscapesPresent": external.is_dir(),
        "aeroscapesImages": _count_suffix(external, ".jpg") if external.is_dir() else 0,
        "segmentationSets": sorted(path.name for path in segmentation.iterdir() if path.is_dir()) if segmentation.is_dir() else [],
        "ontologyAmbiguous": len(ambiguous_mappings()),
        "ontologyRows": len(SOURCE_MAPPINGS),
        "downloadedThisRequest": False,
    }


def _approved_boxes(directory: Path, sample_id: str, width: int, height: int) -> tuple[list[DetBox], list[str]]:
    path = directory / "labels" / f"{sample_id}.txt"
    if not path.is_file():
        return [], []
    parsed, errors = parse_yolo_label(path.read_text(encoding="utf-8"), f"labels/{sample_id}.txt")
    boxes = []
    for box in parsed:
        x1 = (box.cx - box.width / 2) * width
        y1 = (box.cy - box.height / 2) * height
        x2 = (box.cx + box.width / 2) * width
        y2 = (box.cy + box.height / 2) * height
        boxes.append(DetBox("aircraft", x1, y1, x2, y2))
    return boxes, errors


def _public_score(score: object) -> dict[str, object]:
    from app.research.detection.metrics import DetectionScore

    assert isinstance(score, DetectionScore)
    return {
        "images": score.images,
        "truePositives": score.true_positives,
        "falsePositives": score.false_positives,
        "falseNegatives": score.false_negatives,
        "precision": score.precision,
        "recall": score.recall,
        "f1": score.f1,
        "ap50": score.ap50,
        "ap75": score.ap75,
        "map50To95": score.map50_95,
        "perClass": [
            {
                "className": row.class_name,
                "groundTruth": row.ground_truth,
                "truePositives": row.true_positives,
                "falsePositives": row.false_positives,
                "falseNegatives": row.false_negatives,
                "precision": row.precision,
                "recall": row.recall,
                "f1": row.f1,
                "ap50": row.ap50,
                "ap75": row.ap75,
                "map50To95": row.map50_95,
            }
            for row in score.per_class
        ],
        "perSize": {
            name: {
                "groundTruth": row.ground_truth,
                "precision": row.precision,
                "recall": row.recall,
                "ap50": row.ap50,
            }
            for name, row in score.per_size.items()
        },
        "absentClasses": list(score.absent_classes),
        "definitions": list(score.definitions),
        "note": score.note,
    }


def _counts(values: object) -> dict[str, int]:
    found: dict[str, int] = {}
    for value in values:
        key = str(value)
        found[key] = found.get(key, 0) + 1
    return found


def _count_suffix(directory: Path, suffix: str) -> int:
    if not directory.is_dir():
        return 0
    return sum(1 for path in directory.rglob(f"*{suffix}") if path.is_file())
