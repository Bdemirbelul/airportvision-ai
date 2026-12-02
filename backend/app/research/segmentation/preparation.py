"""Training preparation records. This module does not train and does not authorize AVSS use."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from app.research.segmentation.io import read_unchanged
from app.research.segmentation.mapping import SemanticClassMap
from app.research.segmentation.repairs import _approved_keys

AVSS_PAGE = "http://www.agvs-caac.com/avss/avss.html"
REAL_DATASET_ID = "avss-seg-0.1.3"
PARENT_DATASET_ID = "avss-seg-0.1.0"


def data_use_provenance(user_report: str) -> dict[str, object]:
    """Record a reported invitation separately from verified permission."""

    return {
        "sourceUrl": AVSS_PAGE,
        "researchPurpose": (
            "Noncommercial university Image Processing assignment. "
            "The user reports that the AVSS paper identifies the dataset as a resource for segmentation research."
        ),
        "userReport": user_report,
        "reportedInvitation": True,
        "verifiedLegalPermission": False,
        "licenseText": "",
        "usageTerms": "",
        "trainingUse": "unresolved",
        "trainingAuthorized": False,
        "note": (
            "The reported website invitation to download and use AVSS is not verified legal permission "
            "and is not an explicit license. trainingUse stays unresolved."
        ),
    }


def repair_application_plan() -> dict[str, object]:
    """The repair command is ready. No candidate is approved, so no dataset is written."""

    return {
        "candidates": 270,
        "approved": 0,
        "applied": 0,
        "operatorReviewed": False,
        "parentDatasetId": PARENT_DATASET_ID,
        "parentPreserved": True,
        "nextDatasetId": REAL_DATASET_ID,
        "datasetWritten": False,
        "sourceAnnotationsModified": False,
        "trainingUse": "unresolved",
        "command": (
            "python -m app.cli.segmentation_dataset apply-repairs "
            "--root <001> --root <002> --root <003> --root <004> --root <006> "
            "--mapping app/research/segmentation/maps/semantic-classes-0.1.2.json "
            "--approval <operator-reviewed-repair-decisions.json> "
            f"--id {REAL_DATASET_ID} --output data/segmentation-datasets/{REAL_DATASET_ID} "
            f"--seed 4101 --accept-proposed --parent data/segmentation-datasets/{PARENT_DATASET_ID}"
        ),
        "note": (
            "Application requires reviewed true, an operator note, and an approve or reject on each row. "
            f"The command refuses {PARENT_DATASET_ID} and refuses a non-empty destination."
        ),
    }


def provisional_split_record() -> dict[str, object]:
    """The coverage split keeps every folder whole. Physical cameras remain unknown."""

    return {
        "provisional": True,
        "groupsConfirmed": False,
        "physicalCamerasKnown": False,
        "scoringBlocked": True,
        "knownGroupLeakage": False,
        "recommended": {"train": ["001", "004", "006"], "val": "002", "test": "003"},
        "frameCounts": {"train": 1662, "val": 735, "test": 199},
        "missingClassCount": 15,
        "missingClasses": {
            "train": ["bus", "container", "security post"],
            "val": [
                "boarding bridge",
                "boarding bridge car",
                "bus",
                "container",
                "other car",
                "person",
                "security post",
                "signs",
                "tractor",
            ],
            "test": ["airport terminal", "boarding bridge", "tractor"],
        },
        "filenamePrefixes": {"001": "179", "002": "002", "003": "004", "004": "013", "006": "063"},
        "crossSplitNearDuplicates": 0,
        "closestCrossSplitDhash": 13,
        "exportedSeed4101Assignment": {
            "train": ["001", "002", "003"],
            "val": ["006"],
            "test": ["004"],
            "note": "avss-seg-0.1.0 uses this seed assignment. It is not the coverage recommendation.",
        },
        "note": (
            "Each folder stays in one split, so this recommendation has no known within-folder split leakage. "
            "Folder names are not confirmed physical cameras. A failed overlap test is not independence."
        ),
    }


def repair_priority_report(rows: list[dict], approval: dict | None = None) -> dict[str, object]:
    """Order repair candidates for review. This does not approve any row."""

    approved = _approved_keys(approval) if approval else set()
    ordered = sorted(rows, key=_repair_rank)
    by_severity: Counter[str] = Counter()
    by_class: Counter[str] = Counter()
    severe_plane = []
    index = []
    for row in ordered:
        severity = str(row.get("severity") or "unknown")
        label = str(row.get("normalizedLabel") or row.get("label") or "")
        by_severity[severity] += 1
        by_class[label] += 1
        key = (str(row.get("sequenceId")), str(row.get("annotation")), int(row.get("shapeIndex") or 0))
        entry = {
            "sequenceId": row.get("sequenceId"),
            "annotation": row.get("annotation"),
            "shapeIndex": row.get("shapeIndex"),
            "label": label,
            "severity": severity,
            "candidateDecision": row.get("decision"),
            "approved": key in approved,
        }
        index.append(entry)
        if severity == "severe" and label == "plane":
            severe_plane.append(entry)
    return {
        "candidates": len(rows),
        "approved": len(approved),
        "applied": 0,
        "approvalsInvented": False,
        "operatorReviewed": bool(approval and approval.get("reviewed") is True),
        "priority": "severe, then moderate, then mild; plane before other classes inside a severity",
        "bySeverity": dict(by_severity),
        "byClass": dict(by_class),
        "severePlane": severe_plane,
        "batchApproval": {
            "supported": True,
            "applied": False,
            "rule": (
                "approve-remaining covers only undecided rows after that severity has groupReviewed true and its own note. "
                "An individual reject overrides the group. No batch was applied because no operator review was supplied."
            ),
        },
        "rows": index,
        "sourceAnnotationsModified": False,
        "datasetWritten": False,
    }


def dataset_version_permitted(*, mapping_verified: bool, repairs_approved: int, groups_confirmed: bool, training_use: str) -> dict[str, object]:
    """A new mask version waits for verification, repair approval, and camera confirmation."""

    reasons = []
    if not mapping_verified:
        reasons.append("The research map is not verified. Visual attestation is still pending.")
    if repairs_approved <= 0:
        reasons.append("No polygon repair row is approved.")
    if not groups_confirmed:
        reasons.append("Physical camera relationships are unconfirmed.")
    if training_use != "allowed":
        reasons.append("trainingUse is unresolved. A reported download invitation is not authorization.")
    return {
        "permitted": not reasons,
        "datasetWritten": False,
        "trainingBlocked": True,
        "trainingUse": "unresolved",
        "reasons": reasons,
    }


def split_reconciliation(exported: dict, proposed: dict, leakage: dict | None = None) -> dict[str, object]:
    """Compare the exported seed split with the coverage recommendation. Neither confirms cameras."""

    return {
        "exported": exported,
        "proposed": proposed,
        "sameAssignment": exported.get("assignments") == proposed.get("assignments"),
        "knownGroupLeakage": bool(leakage and int(leakage.get("crossSplitPairs") or 0) > 0),
        "leakage": leakage,
        "groupsConfirmed": False,
        "physicalCamerasKnown": False,
        "scoringBlocked": True,
        "note": (
            "The proposed split keeps each folder whole. Folder names are not confirmed physical cameras. "
            "A failed overlap test is not evidence of independence."
        ),
    }


def mapping_integrity(mapping: SemanticClassMap, attestation: dict | None = None) -> dict[str, object]:
    """Research ids and official AVSS ids are different claims."""

    ids = [item.id for item in mapping.classes]
    distinct = {item.name: item.id for item in mapping.classes if item.name in {"car", "other car", "boarding bridge", "boarding bridge car"}}
    attestation = attestation or {}
    return {
        "mappingVersion": mapping.mapping_version,
        "classCount": len(mapping.classes),
        "idsUnique": len(ids) == len(set(ids)),
        "idsInRange": all(0 <= item.id <= 254 and item.id != mapping.ignore_index for item in mapping.classes),
        "distinctIds": distinct,
        "distinctIdsPreserved": len(distinct) == 4 and len(set(distinct.values())) == 4,
        "researchDecisionsApproveResearchId": attestation.get("decisionsApproveResearchId"),
        "researchAttestationRecorded": attestation.get("researchAttestationRecorded") is True,
        "verified": False,
        "officialAvssClassIds": False,
        "officialAvssVerification": False,
        "difference": (
            "approve-research-id accepts an AirportVision research id. "
            "It does not assign or verify an official AVSS class id. verified stays false until visual attestation is recorded."
        ),
        "trainingUse": "unresolved",
    }


def mask_coverage_for_assignment(dataset_dir: Path, assignments: dict[str, str], class_names: dict[int, str]) -> dict[str, object]:
    """Count class ids already written in masks, regrouped by a proposed folder assignment."""

    samples_path = dataset_dir / "samples.jsonl"
    present: dict[str, set[int]] = {}
    frames: Counter[str] = Counter()
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") != "written":
            continue
        sequence = str(row.get("sequenceId") or "")
        split = assignments.get(sequence)
        if split is None:
            continue
        mask = read_unchanged(dataset_dir / str(row.get("mask") or ""))
        if mask is None:
            continue
        frames[split] += 1
        values = present.setdefault(split, set())
        values.update(int(value) for value in np.unique(mask) if int(value) != 255)
    missing = {}
    for split, values in sorted(present.items()):
        missing[split] = [name for class_id, name in sorted(class_names.items()) if class_id not in values]
    return {"frames": dict(frames), "classIdsBySplit": {split: sorted(values) for split, values in sorted(present.items())}, "missingClasses": missing}


def _repair_rank(row: dict) -> tuple:
    severity = {"severe": 0, "moderate": 1, "mild": 2}.get(str(row.get("severity")), 3)
    label = str(row.get("normalizedLabel") or row.get("label") or "")
    plane = 0 if label == "plane" else 1
    return (severity, plane, str(row.get("sequenceId")), str(row.get("annotation")), int(row.get("shapeIndex") or 0))


def training_preparation(
    *,
    user_report: str,
    preflight: dict[str, object] | None = None,
    smoke: dict[str, object] | None = None,
) -> dict[str, object]:
    provenance = data_use_provenance(user_report)
    return {
        "trainingAuthorized": False,
        "trainingUse": "unresolved",
        "verified": False,
        "benchmarkClaimed": False,
        "measuredAccuracy": None,
        "avssTrainingStarted": False,
        "provenance": provenance,
        "repairs": repair_application_plan(),
        "split": provisional_split_record(),
        "preflight": preflight,
        "smoke": smoke,
        "config": "app/research/segmentation/configs/avseg-real.json",
        "blockedCommand": (
            "python -m app.cli.segmentation_train "
            "--config app/research/segmentation/configs/avseg-real.json "
            f"--dataset data/segmentation-datasets/{PARENT_DATASET_ID} "
            "--output data/research-experiments/avseg-real"
        ),
        "nextCommand": (
            "python -m app.cli.segmentation_train "
            "--config app/research/segmentation/configs/avseg-real.json "
            f"--dataset data/segmentation-datasets/{REAL_DATASET_ID} "
            "--output data/research-experiments/avseg-real"
        ),
        "remainingBeforeTraining": [
            "Verified legal permission is missing. The reported download invitation does not set trainingUse to allowed.",
            "The class map is not verified. Operator visual attestation of the 20 research ids is unchecked.",
            "270 repair candidates are unapproved, so no repaired dataset version was written.",
            "Physical camera relationships are unknown and groupsConfirmed is false.",
            "The coverage split is provisional and is not yet the exported assignment.",
        ],
    }
