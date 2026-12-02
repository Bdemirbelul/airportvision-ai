"""Read-only audits. Nothing here writes LabelMe JSON or changes trainingUse."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.mapping import SemanticClassMap, alias_table, normalize_label
from app.research.segmentation.raster import _prepare_shape
from app.research.segmentation.topology import assess_boundary, assess_repair


def audit_polygons(roots: list[Path], mapping: SemanticClassMap, *, accept_proposed: bool) -> dict[str, object]:
    """Group self-intersections and out-of-frame rings. Source files stay byte-for-byte."""

    aliases = alias_table(mapping, accept_proposed=accept_proposed)
    repairs: list[dict[str, object]] = []
    boundaries: list[dict[str, object]] = []
    for sequence_id, annotation, payload, _before in _frames(roots):
        width = payload.get("imageWidth")
        height = payload.get("imageHeight")
        if not isinstance(width, int) or not isinstance(height, int):
            continue
        for index, shape in enumerate(payload.get("shapes") or []):
            if not isinstance(shape, dict):
                continue
            parsed = _prepare_shape(shape, width, height, aliases, mapping.ignore_index)
            points = _points(shape)
            label = str(shape.get("label") or "")
            if not isinstance(parsed, tuple):
                if parsed.reason != "self-intersection" or points is None:
                    continue
                assessment = assess_repair(
                    points,
                    width,
                    height,
                    label=label,
                    class_id=aliases.get(label, mapping.ignore_index),
                    ignore_index=mapping.ignore_index,
                )
                repairs.append(
                    _repair_row(sequence_id, annotation.name, index, label, assessment)
                )
                continue
            _rounded, _class_id, out_of_bounds = parsed
            if out_of_bounds and points is not None:
                boundary = assess_boundary(points, width, height)
                boundaries.append(_boundary_row(sequence_id, annotation.name, index, label, boundary))
    return {
        "sourceModified": False,
        "repairs": _repair_summary(repairs),
        "boundaries": _boundary_summary(boundaries),
        "repairRows": repairs,
        "boundaryRows": boundaries,
    }


def mapping_review(mapping: SemanticClassMap, inventory: dict[str, object]) -> dict[str, object]:
    """One row per written label. This report does not verify the map."""

    synonym_labels = set()
    for conflict in mapping.conflicts:
        if conflict.kind == "possible-synonym":
            synonym_labels.update(conflict.labels)
    kept_apart = {"car", "other car", "boarding bridge", "boarding bridge car"}
    rows = []
    for group in inventory.get("labels") or []:
        normalized = str(group["normalized"])
        matched = next((item for item in mapping.classes if item.name == normalized), None)
        for written in group["written"]:
            ambiguity = []
            if group.get("caseConflict"):
                ambiguity.append("case-variant")
            if normalized in synonym_labels:
                ambiguity.append("possible-synonym-kept-separate")
            if normalized in kept_apart:
                ambiguity.append("keep-separate-pending-semantic-verification")
            rows.append(
                {
                    "rawLabel": written["label"],
                    "normalizedLabel": normalized,
                    "proposedClassId": None if matched is None else matched.id,
                    "polygonCount": written["count"],
                    "ambiguity": ambiguity or ["proposed-name"],
                    "requiredDecision": "Human approval is required before this row becomes a verified class.",
                    "verified": False,
                    "officialAvssClassId": None,
                }
            )
    return {
        "verified": False,
        "officialAvssClassIds": False,
        "trainingUse": mapping.training_use,
        "rows": rows,
        "note": "car, other car, boarding bridge, and boarding bridge car stay separate pending semantic verification.",
    }


def _frames(roots: list[Path]):
    for root in roots:
        for path in sorted(root.glob("*.json")):
            before = path.read_bytes()
            try:
                payload = json.loads(before.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            yield root.name, path, payload, before
            if path.read_bytes() != before:
                raise RuntimeError(f"Audit wrote {path.name}. Source JSON must stay unchanged.")


def _points(shape: dict) -> list[tuple[float, float]] | None:
    raw = shape.get("points")
    if not isinstance(raw, list):
        return None
    points = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        points.append((float(point[0]), float(point[1])))
    return points


def _repair_row(sequence_id: str, name: str, index: int, label: str, assessment) -> dict[str, object]:
    return {
        "sequenceId": sequence_id,
        "annotation": name,
        "shapeIndex": index,
        "label": label,
        "normalizedLabel": normalize_label(label),
        "crossings": assessment.crossings,
        "shoelaceArea": round(assessment.shoelace_area, 3),
        "repairedArea": round(assessment.repaired_area, 3),
        "components": assessment.components,
        "holes": assessment.holes,
        "repairedPixels": assessment.repaired_pixels,
        "ignorePixels": assessment.ignore_pixels,
        "disagreeFraction": round(assessment.disagree_fraction, 6),
        "severity": assessment.severity,
        "decision": assessment.decision,
        "reason": assessment.reason,
        "sourceModified": False,
    }


def _boundary_row(sequence_id: str, name: str, index: int, label: str, assessment) -> dict[str, object]:
    return {
        "sequenceId": sequence_id,
        "annotation": name,
        "shapeIndex": index,
        "label": label,
        "normalizedLabel": normalize_label(label),
        "category": assessment.category,
        "outsidePoints": assessment.outside_points,
        "pointCount": assessment.point_count,
        "insideArea": round(assessment.inside_area, 3),
        "outsideArea": round(assessment.outside_area, 3),
        "outsideFraction": round(assessment.outside_fraction, 6),
        "maxExcursionPx": round(assessment.max_excursion_px, 3),
        "clippedPixels": assessment.clipped_pixels,
        "reason": assessment.reason,
        "sourceModified": False,
    }


def _size_bin(area: float) -> str:
    if area < 1000:
        return "under-1000"
    if area < 10000:
        return "1000-9999"
    if area < 100000:
        return "10000-99999"
    return "100000-or-more"


def _repair_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "count": len(rows),
        "byDecision": dict(Counter(str(row["decision"]) for row in rows)),
        "bySeverity": dict(Counter(str(row["severity"]) for row in rows)),
        "byClass": dict(Counter(str(row["normalizedLabel"]) for row in rows)),
        "bySequence": dict(Counter(str(row["sequenceId"]) for row in rows)),
        "repairedPixels": int(sum(int(row["repairedPixels"]) for row in rows)),
        "ignorePixels": int(sum(int(row["ignorePixels"]) for row in rows)),
        "sizeBins": dict(Counter(_size_bin(float(row["shoelaceArea"])) for row in rows)),
        "sourceModified": False,
    }


def _boundary_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    return {
        "count": len(rows),
        "byCategory": dict(Counter(str(row["category"]) for row in rows)),
        "byClass": dict(Counter(str(row["normalizedLabel"]) for row in rows)),
        "bySequence": dict(Counter(str(row["sequenceId"]) for row in rows)),
        "clippedPixels": int(sum(int(row["clippedPixels"]) for row in rows)),
        "outsideArea": round(sum(float(row["outsideArea"]) for row in rows), 3),
        "sourceModified": False,
    }
