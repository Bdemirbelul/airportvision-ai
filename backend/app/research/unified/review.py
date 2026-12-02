"""Operator view of unresolved AVSS labels. Source files are not written."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import HTTPException

from app.research.unified.ontology import SOURCE_DECISIONS, registry_document
from app.research.unified.readiness import inventory_path


def review_rows() -> dict[str, object]:
    frequencies = _frequencies()
    examples = _examples()
    rows = []
    for item in SOURCE_DECISIONS:
        if item.ambiguity == "formatting":
            continue
        folded = item.raw.casefold()
        count = sum(value for name, value in frequencies.items() if name.casefold() == folded)
        rows.append(
            {
                "raw": item.raw,
                "frequency": count,
                "proposedCanonical": item.proposed_canonical,
                "ambiguity": item.ambiguity,
                "detectionEligible": item.detection_eligible,
                "segmentationEligible": item.segmentation_eligible,
                "humanApproval": item.human_approval,
                "rationale": item.rationale,
                "cropAvailable": any(name.casefold() == folded for name in examples),
            }
        )
    pending = [row["raw"] for row in rows if row["humanApproval"] == "pending"]
    return {
        "navigation": "Open Dataset Studio. The AVSS class review list is at the top of that page.",
        "rows": rows,
        "pending": pending,
        "pendingCount": len(pending),
        "registry": registry_document(),
    }


def review_crop(label: str) -> bytes:
    example = _example_for(label)
    if example is None or not example.is_file():
        raise HTTPException(status_code=404, detail=f"No local example polygon is recorded for {label}.")
    payload = json.loads(example.read_text(encoding="utf-8"))
    image_path = example.with_suffix(".jpg")
    data = np.fromfile(image_path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=422, detail="The example image could not be decoded.")
    folded = label.casefold()
    points = None
    for shape in payload.get("shapes") or []:
        if str(shape.get("label") or "").casefold() == folded and isinstance(shape.get("points"), list):
            points = np.array(shape["points"], dtype=np.int32)
            break
    if points is None or len(points) < 3:
        raise HTTPException(status_code=404, detail=f"{label} has no polygon in the example frame.")
    drawn = image.copy()
    cv2.polylines(drawn, [points], True, (0, 220, 255), 2)
    x, y, width, height = cv2.boundingRect(points)
    pad = 24
    left = max(0, x - pad)
    top = max(0, y - pad)
    crop = drawn[top : y + height + pad, left : x + width + pad]
    if crop.size == 0:
        crop = drawn
    ok, encoded = cv2.imencode(".png", crop)
    if not ok:
        raise HTTPException(status_code=422, detail="The review crop could not be encoded.")
    return encoded.tobytes()


def _inventory() -> dict[str, object]:
    path = inventory_path()
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def _frequencies() -> dict[str, int]:
    raw = _inventory().get("labels") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(key): int(value) for key, value in raw.items()}


def _examples() -> dict[str, str]:
    raw = _inventory().get("examples") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items()}


def _example_for(label: str) -> Path | None:
    folded = label.casefold()
    for name, value in _examples().items():
        if name.casefold() == folded:
            return Path(value)
    return None
