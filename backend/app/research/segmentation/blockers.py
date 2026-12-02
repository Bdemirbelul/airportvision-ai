"""Exact training blockers. This report does not clear any of them."""

from __future__ import annotations

import json
from pathlib import Path

from app.research.segmentation.mapping import SemanticClassMap


def exact_blockers(
    mapping: SemanticClassMap,
    *,
    dataset_header: dict | None = None,
    repair_report: dict | None = None,
    camera_report: dict | None = None,
    split_report: dict | None = None,
) -> dict[str, object]:
    groups_confirmed = bool(dataset_header and dataset_header.get("groupsConfirmed"))
    items = [
        {
            "id": "mapping-verification",
            "status": "PASS" if mapping.verified else "BLOCK",
            "detail": "The class mapping is verified." if mapping.verified else "The class mapping is not verified.",
            "action": "Approve every raw-label row in the mapping approval report, then record that approval in the mapping file.",
        },
        {
            "id": "official-avss-ids",
            "status": "PASS",
            "detail": "Official AVSS class ids are not claimed.",
            "action": "Leave officialAvssClassIds false unless a source document publishes them.",
        },
        {
            "id": "training-license",
            "status": "PASS" if mapping.training_use == "allowed" and mapping.license.strip() and mapping.usage_terms.strip() else "BLOCK",
            "detail": f"trainingUse is {mapping.training_use}.",
            "action": "Set trainingUse to allowed only from the dataset's source license and usage terms.",
        },
        {
            "id": "camera-groups",
            "status": "PASS" if groups_confirmed else "BLOCK",
            "detail": "Sequence groups are confirmed." if groups_confirmed else "Sequence folders are not confirmed as independent cameras.",
            "action": "Review the camera-overlap diagnostic and confirm the camera relationship before any published score.",
        },
    ]
    open_conflicts = [conflict for conflict in mapping.conflicts if conflict.status == "needs-approval"]
    if open_conflicts and not mapping.verified:
        names = []
        for conflict in open_conflicts:
            if conflict.labels:
                names.append(" / ".join(conflict.labels))
            elif conflict.normalized:
                names.append(conflict.normalized)
            else:
                names.append(conflict.kind)
        items.append(
            {
                "id": "mapping-conflicts",
                "status": "BLOCK",
                "detail": f"{len(open_conflicts)} mapping conflicts still need an operator decision: {', '.join(names)}.",
                "action": "Resolve case-variant and synonym rows in the approval report before marking the map verified.",
            }
        )
    if repair_report is not None:
        applied = int(repair_report.get("applied") or 0)
        candidates = int(repair_report.get("candidates") or 0)
        items.append(
            {
                "id": "polygon-repairs",
                "status": "WARN" if candidates and applied == 0 else "PASS",
                "detail": f"{candidates} repair candidates, {applied} applied.",
                "action": "Approve individual repair rows before applying them to a new dataset version.",
            }
        )
    if camera_report is not None:
        overlaps = camera_report.get("possibleOverlaps") or []
        items.append(
            {
                "id": "camera-overlap-evidence",
                "status": "WARN" if overlaps else "PASS",
                "detail": f"{len(overlaps)} sequence pairs meet the possible-overlap threshold." if overlaps else "No sampled pair met the possible-overlap threshold.",
                "action": "Treat possible overlap as a review item. The diagnostic does not confirm independence.",
            }
        )
    if split_report is not None:
        items.append(
            {
                "id": "split",
                "status": "BLOCK" if split_report.get("provisional") else "PASS",
                "detail": "The recommended split is provisional." if split_report.get("provisional") else "The split report is not marked provisional.",
                "action": "Approve the group split before using it for a score.",
            }
        )
    if dataset_header is None:
        items.append(
            {
                "id": "dataset",
                "status": "WARN",
                "detail": "No dataset header was supplied.",
                "action": "Point the report at the exported dataset directory.",
            }
        )
    elif dataset_header.get("trainingBlocked") is not False or dataset_header.get("trainingUse") != "allowed":
        items.append(
            {
                "id": "dataset-gate",
                "status": "BLOCK",
                "detail": f"Dataset trainingUse is {dataset_header.get('trainingUse')} and trainingBlocked is {dataset_header.get('trainingBlocked')}.",
                "action": "Do not start AVSS training while this gate is closed.",
            }
        )
    status = "BLOCK" if any(item["status"] == "BLOCK" for item in items) else "WARN" if any(item["status"] == "WARN" for item in items) else "PASS"
    return {
        "status": status,
        "trainingAuthorized": False if status == "BLOCK" else mapping.training_use == "allowed" and mapping.verified and groups_confirmed,
        "measuredAccuracy": None,
        "blockers": [item for item in items if item["status"] == "BLOCK"],
        "warnings": [item for item in items if item["status"] == "WARN"],
        "checks": items,
        "statement": "This report does not authorize training and does not change trainingUse or verified.",
    }


def load_header(dataset_dir: Path | None) -> dict | None:
    if dataset_dir is None:
        return None
    path = dataset_dir / "dataset.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
