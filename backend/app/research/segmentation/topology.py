"""Topology checks for LabelMe polygons.

Source JSON is never written. A repair candidate is a mask decision, not a new annotation.
Pixels that two interpretations disagree on become the ignore index. An aircraft region is
not relabeled as background.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.validation import make_valid

from app.research.formulas import polygon_area
from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.raster import round_pixel

AIRCRAFT_LABELS = {"plane", "airplane", "aircraft"}
ACCEPT_DISAGREE = 0.15
AMBIGUOUS_DISAGREE = 0.35


@dataclass
class RepairAssessment:
    decision: str
    severity: str
    crossings: int
    shoelace_area: float
    repaired_area: float
    components: int
    holes: int
    repaired_pixels: int
    ignore_pixels: int
    disagree_fraction: float
    reason: str
    crop: tuple[int, int, int, int] | None = None
    mask: np.ndarray | None = None
    disagree_mask: np.ndarray | None = None
    source_modified: bool = False


@dataclass
class BoundaryAssessment:
    category: str
    outside_points: int
    point_count: int
    inside_area: float
    outside_area: float
    outside_fraction: float
    max_excursion_px: float
    clipped_pixels: int
    reason: str


def assess_repair(
    points: list[tuple[float, float]],
    width: int,
    height: int,
    *,
    label: str,
    class_id: int,
    ignore_index: int = IGNORE_INDEX,
) -> RepairAssessment:
    """Compare ``make_valid`` with the nonzero fill. Disagreeing pixels stay ignore."""

    crossings = count_crossings(points)
    shoelace = polygon_area(points)
    fixed, components, holes = _polygonal_parts(points)
    repaired_area = sum(part.area for part in fixed)
    if not fixed or repaired_area <= 1e-6:
        return RepairAssessment(
            decision="rejected",
            severity="severe",
            crossings=crossings,
            shoelace_area=shoelace,
            repaired_area=repaired_area,
            components=components,
            holes=holes,
            repaired_pixels=0,
            ignore_pixels=0,
            disagree_fraction=1.0,
            reason="make_valid produced no polygonal area. The region stays ignore and is not painted as background.",
        )
    crop = _crop_box(points, width, height)
    if crop is None:
        return RepairAssessment(
            decision="rejected",
            severity="severe",
            crossings=crossings,
            shoelace_area=shoelace,
            repaired_area=repaired_area,
            components=components,
            holes=holes,
            repaired_pixels=0,
            ignore_pixels=0,
            disagree_fraction=1.0,
            reason="The repaired polygon does not meet the frame.",
        )
    nonzero = _fill_ring(crop, points)
    valid = _fill_parts(crop, fixed)
    agree = nonzero & valid
    disagree = nonzero ^ valid
    repaired_pixels = int(agree.sum())
    ignore_pixels = int(disagree.sum())
    union = repaired_pixels + ignore_pixels
    fraction = 1.0 if union == 0 else ignore_pixels / union
    area_ratio = repaired_area / shoelace if shoelace > 1e-6 else math.inf
    close = fraction <= ACCEPT_DISAGREE and 0.5 <= area_ratio <= 1.5
    if close:
        decision = "accepted-candidate"
        reason = "make_valid agrees with most of the nonzero fill. Holes and separate parts are kept. The source file is unchanged."
    else:
        decision = "ambiguous"
        reason = "The repaired area disagrees with the nonzero fill. Disagreeing pixels are ignore."
    if label.casefold() in AIRCRAFT_LABELS:
        reason += " Aircraft pixels are the proposed class or ignore, not background."
    mask = np.full((crop[3], crop[2]), ignore_index, dtype=np.uint8)
    mask[agree] = np.uint8(class_id)
    return RepairAssessment(
        decision=decision,
        severity=_severity(crossings, fraction),
        crossings=crossings,
        shoelace_area=shoelace,
        repaired_area=repaired_area,
        components=components,
        holes=holes,
        repaired_pixels=repaired_pixels,
        ignore_pixels=ignore_pixels,
        disagree_fraction=fraction,
        reason=reason,
        crop=crop,
        mask=mask,
        disagree_mask=disagree,
    )


def assess_boundary(points: list[tuple[float, float]], width: int, height: int) -> BoundaryAssessment:
    """Separate a polygon that only crosses the frame edge from one that mostly lies outside."""

    outside = [(x, y) for x, y in points if x < 0 or y < 0 or x > width or y > height]
    excursion = max((_excursion(x, y, width, height) for x, y in points), default=0.0)
    geom = _clean_polygon(points)
    frame = Polygon([(0, 0), (width, 0), (width, height), (0, height)])
    if geom is None or geom.is_empty:
        return BoundaryAssessment(
            category="malformed",
            outside_points=len(outside),
            point_count=len(points),
            inside_area=0.0,
            outside_area=0.0,
            outside_fraction=1.0,
            max_excursion_px=excursion,
            clipped_pixels=0,
            reason="The ring has no measurable area.",
        )
    fixed, _components, _holes = _polygonal_parts(points)
    area = sum(part.area for part in fixed) or geom.area
    inside = sum(part.intersection(frame).area for part in fixed) if fixed else geom.intersection(frame).area
    outside_area = max(0.0, area - inside)
    fraction = 0.0 if area <= 1e-6 else outside_area / area
    if fraction <= 0.02 or (excursion <= 2.0 and fraction <= 0.10):
        category = "harmless-clip"
        reason = "The part outside the frame is a thin edge clip. Inside pixels are unchanged by the clip."
    elif fraction <= 0.50:
        category = "partial-outside"
        reason = "A substantial part of the polygon lies outside the frame. The mask keeps only the inside portion."
    else:
        category = "mostly-outside"
        reason = "Most of the polygon area is outside the frame. Treat the annotation as malformed until a person reviews it."
    return BoundaryAssessment(
        category=category,
        outside_points=len(outside),
        point_count=len(points),
        inside_area=inside,
        outside_area=outside_area,
        outside_fraction=fraction,
        max_excursion_px=excursion,
        clipped_pixels=int(round(inside)),
        reason=reason,
    )


def paint_polygon_parts(
    width: int,
    height: int,
    polygon: Polygon,
    class_id: int,
    ignore_index: int = IGNORE_INDEX,
) -> np.ndarray:
    """Paint a valid polygon. Interior rings stay ignore so holes are not filled."""

    mask = np.full((height, width), ignore_index, dtype=np.uint8)
    layer = _fill_parts((0, 0, width, height), [polygon])
    mask[layer] = np.uint8(class_id)
    return mask


def count_crossings(points: list[tuple[float, float]]) -> int:
    count = len(points)
    crossings = 0
    if count < 4:
        return 0
    for left in range(count):
        a = points[left]
        b = points[(left + 1) % count]
        for right in range(left + 1, count):
            if (right + 1) % count == left or (left + 1) % count == right:
                continue
            c = points[right]
            d = points[(right + 1) % count]
            if _segments_cross(a, b, c, d):
                crossings += 1
    return crossings


def _polygonal_parts(points: list[tuple[float, float]]) -> tuple[list[Polygon], int, int]:
    geom = _clean_polygon(points)
    if geom is None:
        return [], 0, 0
    fixed = make_valid(geom)
    parts = [part for part in _iter_polygons(fixed) if part.area > 1e-6]
    holes = sum(len(part.interiors) for part in parts)
    return parts, len(parts), holes


def _iter_polygons(geom):
    if isinstance(geom, Polygon):
        yield geom
    elif isinstance(geom, MultiPolygon):
        yield from geom.geoms
    elif isinstance(geom, GeometryCollection):
        for part in geom.geoms:
            yield from _iter_polygons(part)


def _clean_polygon(points: list[tuple[float, float]]) -> Polygon | None:
    if len(points) < 3:
        return None
    if any(not math.isfinite(x) or not math.isfinite(y) for x, y in points):
        return None
    geom = Polygon(points)
    if geom.is_empty:
        return None
    return geom


def _crop_box(points: list[tuple[float, float]], width: int, height: int) -> tuple[int, int, int, int] | None:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x0 = max(0, int(math.floor(min(xs))) - 1)
    y0 = max(0, int(math.floor(min(ys))) - 1)
    x1 = min(width, int(math.ceil(max(xs))) + 2)
    y1 = min(height, int(math.ceil(max(ys))) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _fill_ring(crop: tuple[int, int, int, int], points: list[tuple[float, float]]) -> np.ndarray:
    _x0, _y0, width, height = crop
    x0, y0 = crop[0], crop[1]
    contour = np.array([[round_pixel(x - x0), round_pixel(y - y0)] for x, y in points], dtype=np.int32)
    layer = np.zeros((height, width), dtype=np.uint8)
    if len(contour) >= 3:
        cv2.fillPoly(layer, [contour], 1)
    return layer.astype(bool)


def _fill_parts(crop: tuple[int, int, int, int], parts: list[Polygon]) -> np.ndarray:
    x0, y0, width, height = crop
    layer = np.zeros((height, width), dtype=np.uint8)
    for part in parts:
        shell = _contour(part.exterior.coords, x0, y0)
        if len(shell) >= 3:
            cv2.fillPoly(layer, [shell], 1)
        for hole in part.interiors:
            hole_layer = np.zeros((height, width), dtype=np.uint8)
            ring = _contour(hole.coords, x0, y0)
            if len(ring) >= 3:
                cv2.fillPoly(hole_layer, [ring], 1)
            layer[hole_layer == 1] = 0
    return layer.astype(bool)


def _contour(coords, x0: int, y0: int) -> np.ndarray:
    return np.array([[round_pixel(x - x0), round_pixel(y - y0)] for x, y in coords], dtype=np.int32)


def _excursion(x: float, y: float, width: int, height: int) -> float:
    return max(0.0, -x, -y, x - width, y - height)


def _severity(crossings: int, fraction: float) -> str:
    if crossings <= 2 and fraction < 0.05:
        return "mild"
    if crossings <= 8 and fraction < AMBIGUOUS_DISAGREE:
        return "moderate"
    return "severe"


def _segments_cross(a, b, c, d) -> bool:
    def cross(p, q, r) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    left = cross(a, b, c)
    right = cross(a, b, d)
    other_left = cross(c, d, a)
    other_right = cross(c, d, b)
    return left * right < 0 and other_left * other_right < 0
