"""Gold and Silver tiers for the 18 detection classes.

A verified publisher box can be Gold. A teacher box can be Silver only after
an audit split, separate from threshold selection, clears the admission gate.
Locked validation and test images are not calibration data.
"""

from __future__ import annotations

import math

# COCO YOLO11m names that correspond to one official class. Person is not a
# worker. Truck is not a fuel truck, baggage truck, tug, or loader.
COCO_TO_OFFICIAL = {"airplane": "aircraft"}
GOLD_SOURCES = frozenset({"airport-ground-operations", "diploma-2"})
MIN_AUDIT_PREDICTIONS = 50
MIN_AUDIT_REFERENCES = 30
MIN_PRECISION = 0.95
MIN_PRECISION_LOWER = 0.90
MIN_MEDIAN_IOU = 0.80


def official_from_coco(name: str) -> str | None:
    return COCO_TO_OFFICIAL.get(name.strip().lower())


def tier_for_box(source: str, verification: str) -> str:
    """Gold is a verified publisher box. Unset turnaround boxes stay historical."""
    if source in GOLD_SOURCES and verification == "verified":
        return "gold"
    return "historical"


def split_role(sha256: str) -> str:
    """Even leading byte is threshold selection. Odd is the audit split."""
    return "fit" if int(sha256[:2], 16) % 2 == 0 else "audit"


def xyxy(box: dict[str, float]) -> tuple[float, float, float, float]:
    cx = float(box["cx"])
    cy = float(box["cy"])
    width = float(box["width"])
    height = float(box["height"])
    return cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2


def iou(left: dict[str, float], right: dict[str, float]) -> float:
    ax0, ay0, ax1, ay1 = xyxy(left)
    bx0, by0, bx1, by1 = xyxy(right)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0) + max(0.0, bx1 - bx0) * max(0.0, by1 - by0) - inter
    if union <= 0:
        return 0.0
    return inter / union


def wilson_lower(successes: int, total: int, z: float = 1.96) -> float:
    if total <= 0:
        return 0.0
    proportion = successes / total
    denom = 1 + z * z / total
    centre = proportion + z * z / (2 * total)
    margin = z * math.sqrt((proportion * (1 - proportion) + z * z / (4 * total)) / total)
    return max(0.0, (centre - margin) / denom)


def match_counts(predictions: list[dict], references: list[dict], *, min_iou: float = 0.5) -> dict[str, float]:
    """Greedy score order. An unmatched prediction is a false positive."""
    ordered = sorted(predictions, key=lambda box: float(box.get("score") or 0), reverse=True)
    used: set[int] = set()
    matched_ious: list[float] = []
    for prediction in ordered:
        best_index = -1
        best_iou = min_iou
        for index, reference in enumerate(references):
            if index in used:
                continue
            overlap = iou(prediction, reference)
            if overlap >= best_iou:
                best_index = index
                best_iou = overlap
        if best_index >= 0:
            used.add(best_index)
            matched_ious.append(best_iou)
    predictions_n = len(ordered)
    references_n = len(references)
    matches = len(matched_ious)
    ordered_ious = sorted(matched_ious)
    median = ordered_ious[len(ordered_ious) // 2] if ordered_ious else 0.0
    return {
        "predictions": predictions_n,
        "references": references_n,
        "matches": matches,
        "precision": matches / predictions_n if predictions_n else 0.0,
        "recall": matches / references_n if references_n else 0.0,
        "median_iou": median,
        "precision_lower": wilson_lower(matches, predictions_n),
    }


def admit(metrics: dict[str, float]) -> bool:
    """Silver admission for one class on one source. A small perfect sample fails."""
    return (
        metrics["predictions"] >= MIN_AUDIT_PREDICTIONS
        and metrics["references"] >= MIN_AUDIT_REFERENCES
        and metrics["precision"] >= MIN_PRECISION
        and metrics["precision_lower"] >= MIN_PRECISION_LOWER
        and metrics["median_iou"] >= MIN_MEDIAN_IOU
    )
