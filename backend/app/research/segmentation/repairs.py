"""Apply operator-approved polygon repairs into a new dataset directory.

Source LabelMe JSON is read and checked. It is never written. An existing export
directory is never replaced.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.export import (
    EXPORT_STATEMENT,
    PROTECTED_DATASET_IDS,
    _reject_protected_destination,
    _sample_id,
    _sha256,
    export_segmentation,
)
from app.research.segmentation.mapping import SemanticClassMap, alias_table
from app.research.segmentation.topology import assess_repair

LOCKED_DATASET_IDS = PROTECTED_DATASET_IDS | {"avss-seg-0.1.0"}


def repair_approval_template(rows: list[dict]) -> dict[str, object]:
    """A review file. Every repair stays unapproved until an operator edits it."""

    return {
        "reviewed": False,
        "operatorNote": "",
        "appliesRepairs": False,
        "groupActions": [
            {"severity": severity, "action": "none", "groupReviewed": False, "note": ""}
            for severity in ("severe", "moderate", "mild")
        ],
        "decisions": [
            {
                "sequenceId": row.get("sequenceId"),
                "annotation": row.get("annotation"),
                "shapeIndex": row.get("shapeIndex"),
                "label": row.get("label"),
                "normalizedLabel": row.get("normalizedLabel"),
                "severity": row.get("severity"),
                "candidateDecision": row.get("decision"),
                "operatorDecision": "undecided",
                "approved": False,
            }
            for row in rows
        ],
        "note": (
            "Set reviewed to true, write an operator note, and approve or reject each row. "
            "A group action applies only to undecided rows after groupReviewed is true and that group has its own note. "
            "This template does not approve repairs."
        ),
    }


def repair_status_report(rows: list[dict], approval: dict | None = None) -> dict[str, object]:
    """Say what would be applied. With no reviewed approval, nothing is applied."""

    approved_keys = _approved_keys(approval) if approval and approval.get("reviewed") is True else set()
    return {
        "candidates": len(rows),
        "approved": len(approved_keys),
        "applied": 0,
        "sourceModified": False,
        "datasetCreated": False,
        "note": (
            "No repair has been written into a mask. "
            "Application requires reviewed true, an operator note, and approved true on each accepted row."
        ),
    }


def apply_approved_repairs(
    roots: list[Path],
    destination: Path,
    *,
    dataset_id: str,
    mapping: SemanticClassMap,
    seed: int,
    accept_proposed: bool,
    approval_path: Path,
    parent_dataset: Path | None = None,
    created_at: str | None = None,
) -> dict[str, object]:
    """Rasterize a new dataset and paint only the approved repair candidates."""

    if dataset_id in LOCKED_DATASET_IDS:
        raise SegmentationDataError(
            f"Refusing dataset id {dataset_id}. Choose a new version so the existing export stays intact."
        )
    _reject_protected_destination(dataset_id, destination)
    if parent_dataset is not None and destination.resolve() == parent_dataset.resolve():
        raise SegmentationDataError("Refusing to write repairs over the parent segmentation export.")
    if destination.exists() and any(destination.iterdir()):
        raise SegmentationDataError("Refusing to overwrite an existing segmentation directory.")
    approval = json.loads(approval_path.read_text(encoding="utf-8"))
    if approval.get("reviewed") is not True or not str(approval.get("operatorNote") or "").strip():
        raise SegmentationDataError(
            "Repair application requires reviewed true and a non-empty operator note. The template does not qualify."
        )
    approved = _approved_keys(approval)
    if not approved:
        raise SegmentationDataError("No repair row is approved, so no new dataset was created.")
    header = export_segmentation(
        roots,
        destination,
        dataset_id=dataset_id,
        mapping=mapping,
        seed=seed,
        accept_proposed=accept_proposed,
        groups_confirmed=False,
        created_at=created_at,
    )
    aliases = alias_table(mapping, accept_proposed=accept_proposed)
    applied, skipped, class_pixels, ignore_pixels, preserved, changed_ids = _paint_approved(
        roots, destination, approved, aliases, mapping.ignore_index
    )
    _refresh_sample_hashes(destination, changed_ids)
    header["samplesSha256"] = _sha256(destination / "samples.jsonl")
    header["datasetId"] = dataset_id
    header["repairApplication"] = {
        "approved": len(approved),
        "applied": applied,
        "skipped": skipped,
        "classPixels": class_pixels,
        "ignorePixels": ignore_pixels,
        "preservedPixels": preserved,
        "sourceModified": False,
        "parentDataset": None if parent_dataset is None else str(parent_dataset),
        "operatorNote": str(approval.get("operatorNote")),
    }
    header["trainingBlocked"] = True
    header["measuredAccuracy"] = None
    header["statement"] = EXPORT_STATEMENT
    (destination / "dataset.json").write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
    report = {
        "datasetId": dataset_id,
        "destination": str(destination),
        "approved": len(approved),
        "applied": applied,
        "skipped": skipped,
        "classPixels": class_pixels,
        "ignorePixels": ignore_pixels,
        "preservedPixels": preserved,
        "sourceModified": False,
        "parentUnchanged": True,
        "trainingBlocked": True,
        "measuredAccuracy": None,
    }
    (destination / "repair-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _refresh_sample_hashes(destination: Path, changed_ids: set[str]) -> None:
    samples_path = destination / "samples.jsonl"
    lines = []
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("sampleId") in changed_ids and row.get("mask"):
            row["maskSha256"] = _sha256(destination / str(row["mask"]))
            row["repairApplied"] = True
        lines.append(json.dumps(row, separators=(",", ":")))
    samples_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _approved_keys(approval: dict) -> set[tuple[str, str, int]]:
    groups = {str(item.get("severity")): item for item in approval.get("groupActions") or [] if isinstance(item, dict)}
    keys = set()
    for row in approval.get("decisions") or []:
        if not isinstance(row, dict) or not _row_approved(row, groups):
            continue
        keys.add((str(row.get("sequenceId")), str(row.get("annotation")), int(row.get("shapeIndex"))))
    return keys


def _row_approved(row: dict, groups: dict[str, dict]) -> bool:
    """Individual approve and reject win. A group action covers only leftover undecided rows."""

    decision = str(row.get("operatorDecision") or "undecided")
    if decision == "reject":
        return False
    if decision == "approve" or row.get("approved") is True:
        return True
    group = groups.get(str(row.get("severity") or ""))
    if group is None or group.get("groupReviewed") is not True or not str(group.get("note") or "").strip():
        return False
    return group.get("action") == "approve-remaining" and decision == "undecided"


def _paint_approved(roots, destination, approved, aliases, ignore_index) -> tuple[int, int, int, int, int, set[str]]:
    applied = 0
    skipped = 0
    class_pixels = 0
    ignore_pixels = 0
    preserved = 0
    changed_ids: set[str] = set()
    masks = destination / "masks"
    for root in roots:
        for path in sorted(root.glob("*.json")):
            before = path.read_bytes()
            payload = json.loads(before.decode("utf-8"))
            width = payload.get("imageWidth")
            height = payload.get("imageHeight")
            if not isinstance(width, int) or not isinstance(height, int):
                continue
            sample_id = _sample_id(root.name, path.stem)
            mask_path = masks / f"{sample_id}.png"
            if not mask_path.is_file():
                continue
            from app.research.segmentation.io import read_unchanged, write_image

            mask = read_unchanged(mask_path)
            if mask is None:
                continue
            changed = False
            for index, shape in enumerate(payload.get("shapes") or []):
                key = (root.name, path.name, index)
                if key not in approved or not isinstance(shape, dict):
                    continue
                points = _points(shape)
                label = str(shape.get("label") or "")
                if points is None:
                    skipped += 1
                    continue
                assessment = assess_repair(
                    points,
                    width,
                    height,
                    label=label,
                    class_id=aliases.get(label, ignore_index),
                    ignore_index=ignore_index,
                )
                if assessment.mask is None or assessment.crop is None or assessment.disagree_mask is None:
                    skipped += 1
                    continue
                painted, marked, kept = _blend(mask, assessment, ignore_index)
                class_pixels += painted
                ignore_pixels += marked
                preserved += kept
                applied += 1
                changed = True
            if changed:
                write_image(mask_path, mask)
                changed_ids.add(sample_id)
            if path.read_bytes() != before:
                raise SegmentationDataError(f"Repair application wrote {path.name}. Source JSON must stay unchanged.")
            del mask
    return applied, skipped, class_pixels, ignore_pixels, preserved, changed_ids


def _blend(mask: np.ndarray, assessment, ignore_index: int) -> tuple[int, int, int]:
    x0, y0, width, height = assessment.crop
    y1 = min(mask.shape[0], y0 + height)
    x1 = min(mask.shape[1], x0 + width)
    crop = assessment.mask[: y1 - y0, : x1 - x0]
    disagree = assessment.disagree_mask[: y1 - y0, : x1 - x0]
    view = mask[y0:y1, x0:x1]
    agree = crop != np.uint8(ignore_index)
    empty = view == np.uint8(ignore_index)
    paint = agree & empty
    marked = disagree & empty
    kept = int(np.count_nonzero(agree & ~empty))
    view[paint] = crop[paint]
    view[marked] = np.uint8(ignore_index)
    return int(np.count_nonzero(paint)), int(np.count_nonzero(marked)), kept


def _points(shape: dict) -> list[tuple[float, float]] | None:
    raw = shape.get("points")
    if not isinstance(raw, list) or len(raw) < 3:
        return None
    points = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        points.append((float(point[0]), float(point[1])))
    return points
