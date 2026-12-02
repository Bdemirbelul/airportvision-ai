"""Polygon checks and instance boxes.

A semantic region does not become an instance box. Invalid polygons are
reported and are not repaired.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.research.segmentation.raster import rasterize_polygons
from app.research.unified import IGNORE_INDEX
from app.research.unified.ontology import SourceDecision, approved_segmentation_aliases, semantic_decision


class GeometryError(ValueError):
    """A polygon or box cannot be used."""


@dataclass(frozen=True)
class BoxRecord:
    class_name: str
    class_id: int
    cx: float
    cy: float
    width: float
    height: float


@dataclass
class Conversion:
    mask_counts: dict[str, int]
    boxes: list[BoxRecord]
    issues: list[dict[str, str]]
    painted_polygons: int
    unmapped_polygons: int


def normalized_box(points: list[tuple[float, float]], width: int, height: int) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        raise GeometryError("Image dimensions must be positive.")
    if len(points) < 3:
        raise GeometryError("A polygon needs at least 3 points.")
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    left = min(max(0.0, min(xs)), float(width))
    right = min(max(0.0, max(xs)), float(width))
    top = min(max(0.0, min(ys)), float(height))
    bottom = min(max(0.0, max(ys)), float(height))
    box_width = right - left
    box_height = bottom - top
    if box_width <= 0 or box_height <= 0:
        raise GeometryError("The polygon has no positive area inside the image.")
    cx = ((left + right) / 2) / width
    cy = ((top + bottom) / 2) / height
    norm_width = box_width / width
    norm_height = box_height / height
    if not 0 < cx < 1 or not 0 < cy < 1 or not 0 < norm_width <= 1 or not 0 < norm_height <= 1:
        raise GeometryError("The normalized box is outside 0 to 1.")
    return cx, cy, norm_width, norm_height


def convert_polygons(
    width: int,
    height: int,
    shapes: list[dict],
    decisions: list[SourceDecision] | tuple[SourceDecision, ...] | None = None,
) -> Conversion:
    """Rasterize approved segmentation labels and box only approved instances.

    Every other polygon remains an issue. Its pixels stay at the ignore index
    when no approved alias covers the label. Ignore is not background.
    """
    aliases = approved_segmentation_aliases(decisions)
    raster = rasterize_polygons(width, height, shapes, aliases, ignore_index=IGNORE_INDEX)
    issues = [{"label": issue.label, "reason": issue.reason} for issue in raster.issues]
    boxes: list[BoxRecord] = []
    for shape in shapes:
        label = str(shape.get("label") or "")
        decision = semantic_decision(label) if decisions is None else _decision_from(label, decisions)
        if decision is None:
            issues.append({"label": label, "reason": "unknown-label"})
            continue
        if decision.human_approval != "approved":
            issues.append({"label": label, "reason": "unapproved"})
            continue
        if not decision.detection_eligible or decision.instance_semantics != "established":
            continue
        if decision.proposed_canonical == "background":
            issues.append({"label": label, "reason": "background-is-not-a-box"})
            continue
        points = _points(shape)
        if points is None:
            continue
        try:
            cx, cy, box_width, box_height = normalized_box(points, width, height)
        except GeometryError as exc:
            issues.append({"label": label, "reason": str(exc)})
            continue
        from app.research.unified.ontology import class_by_name

        canonical = class_by_name(decision.proposed_canonical or "")
        if canonical is None or not canonical.detection:
            issues.append({"label": label, "reason": "not-a-detection-class"})
            continue
        boxes.append(BoxRecord(canonical.name, canonical.class_id, cx, cy, box_width, box_height))
    counts = {
        "ignore": int((raster.mask == IGNORE_INDEX).sum()),
        "painted": int((raster.mask != IGNORE_INDEX).sum()),
    }
    return Conversion(counts, boxes, issues, raster.painted_polygons, raster.unmapped_polygons)


def _decision_from(label: str, decisions: list[SourceDecision] | tuple[SourceDecision, ...]) -> SourceDecision | None:
    folded = label.casefold()
    semantic = [
        item
        for item in decisions
        if item.ambiguity != "formatting" and (item.raw.casefold() == folded or folded in {name.casefold() for name in item.written})
    ]
    return semantic[0] if semantic else None


def _points(shape: dict) -> list[tuple[float, float]] | None:
    raw = shape.get("points")
    if not isinstance(raw, list):
        return None
    points: list[tuple[float, float]] = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        points.append((float(point[0]), float(point[1])))
    return points
