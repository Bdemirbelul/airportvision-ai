"""Rasterize LabelMe polygons into one single-channel mask.

Unpainted pixels and unmapped labels use the ignore index. Source JSON is not modified.
The default overlap rule paints the smaller polygon over a larger one, because file
order in this corpus often draws objects before the surrounding region. That rule is
a proposal. ``later-wins`` and ``ignore-different`` are available and tested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from app.research.formulas import polygon_area
from app.research.segmentation import IGNORE_INDEX

AREA_EPSILON = 1e-6


@dataclass
class PolygonIssue:
    label: str
    reason: str


@dataclass
class RasterResult:
    mask: np.ndarray
    painted_polygons: int = 0
    unmapped_polygons: int = 0
    invalid_polygons: int = 0
    out_of_bounds_polygons: int = 0
    overlap_pixels: int = 0
    issues: list[PolygonIssue] = field(default_factory=list)


def round_pixel(value: float) -> int:
    """Round a LabelMe coordinate to a pixel index. Halves move away from zero."""

    if value >= 0:
        return int(math.floor(value + 0.5))
    return int(math.ceil(value - 0.5))


def rasterize_polygons(
    width: int,
    height: int,
    shapes: list[dict],
    aliases: dict[str, int],
    *,
    overlap_policy: str = "smaller-wins",
    ignore_index: int = IGNORE_INDEX,
) -> RasterResult:
    if width <= 0 or height <= 0:
        raise ValueError("Mask width and height must be positive.")
    if overlap_policy not in {"smaller-wins", "later-wins", "ignore-different"}:
        raise ValueError("Unknown overlap policy.")
    mask = np.full((height, width), ignore_index, dtype=np.uint8)
    prepared: list[tuple[int, float, int, np.ndarray]] = []
    result = RasterResult(mask=mask)
    for index, shape in enumerate(shapes):
        parsed = _prepare_shape(shape, width, height, aliases, ignore_index)
        if isinstance(parsed, PolygonIssue):
            result.issues.append(parsed)
            result.invalid_polygons += 1
            continue
        points, class_id, out_of_bounds = parsed
        if out_of_bounds:
            result.out_of_bounds_polygons += 1
            result.issues.append(PolygonIssue(str(shape.get("label") or ""), "out-of-bounds"))
        area = polygon_area([(float(point[0]), float(point[1])) for point in points])
        prepared.append((index, area, class_id, points))
        if class_id == ignore_index:
            result.unmapped_polygons += 1
        else:
            result.painted_polygons += 1
    if overlap_policy == "smaller-wins":
        result.overlap_pixels = _paint_smaller(mask, prepared, ignore_index)
    elif overlap_policy == "later-wins":
        result.overlap_pixels = _paint_order(mask, prepared, ignore_index)
    else:
        result.overlap_pixels = _paint_ignore_conflicts(mask, prepared, ignore_index)
    return result


def _prepare_shape(
    shape: dict, width: int, height: int, aliases: dict[str, int], ignore_index: int
) -> tuple[np.ndarray, int, bool] | PolygonIssue:
    label = str(shape.get("label") or "")
    if shape.get("shape_type") not in (None, "polygon"):
        return PolygonIssue(label, "not-polygon")
    raw_points = shape.get("points")
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        return PolygonIssue(label, "fewer-than-3-points")
    points: list[tuple[float, float]] = []
    for point in raw_points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return PolygonIssue(label, "non-finite")
        try:
            x_coord = float(point[0])
            y_coord = float(point[1])
        except (TypeError, ValueError):
            return PolygonIssue(label, "non-finite")
        if not math.isfinite(x_coord) or not math.isfinite(y_coord):
            return PolygonIssue(label, "non-finite")
        points.append((x_coord, y_coord))
    if polygon_area(points) <= AREA_EPSILON:
        return PolygonIssue(label, "zero-area")
    if _self_intersects(points):
        return PolygonIssue(label, "self-intersection")
    rounded = np.array([[round_pixel(x), round_pixel(y)] for x, y in points], dtype=np.int32)
    out_of_bounds = any(x < 0 or y < 0 or x > width or y > height for x, y in points)
    class_id = aliases.get(label, ignore_index)
    return rounded, class_id, out_of_bounds


def _paint_smaller(mask: np.ndarray, prepared: list[tuple[int, float, int, np.ndarray]], ignore_index: int) -> int:
    order = np.full(mask.shape, np.uint16(65535))
    areas = np.empty(len(prepared), dtype=np.float64)
    overlap = 0
    ordered = sorted(prepared, key=lambda item: (-item[1], item[0]))
    for ordinal, (_index, area, class_id, points) in enumerate(ordered):
        areas[ordinal] = area
        ys, xs = _filled_pixels(mask.shape, points)
        if len(ys) == 0:
            continue
        owners = order[ys, xs]
        empty = owners == np.uint16(65535)
        if np.any(empty):
            mask[ys[empty], xs[empty]] = class_id
            order[ys[empty], xs[empty]] = np.uint16(ordinal)
        taken = ~empty
        if not np.any(taken):
            continue
        owner_area = areas[owners[taken].astype(np.int32)]
        ys_taken = ys[taken]
        xs_taken = xs[taken]
        smaller = owner_area - area > AREA_EPSILON
        tied = np.abs(owner_area - area) <= AREA_EPSILON
        if np.any(smaller):
            previous = mask[ys_taken[smaller], xs_taken[smaller]]
            overlap += int(np.count_nonzero(previous != class_id))
            mask[ys_taken[smaller], xs_taken[smaller]] = class_id
            order[ys_taken[smaller], xs_taken[smaller]] = np.uint16(ordinal)
        if np.any(tied):
            previous = mask[ys_taken[tied], xs_taken[tied]]
            conflict = previous != class_id
            overlap += int(np.count_nonzero(conflict))
            if np.any(conflict):
                mask[ys_taken[tied][conflict], xs_taken[tied][conflict]] = ignore_index
    return overlap


def _paint_order(mask: np.ndarray, prepared: list[tuple[int, float, int, np.ndarray]], ignore_index: int) -> int:
    overlap = 0
    for _index, _area, class_id, points in prepared:
        ys, xs = _filled_pixels(mask.shape, points)
        if len(ys) == 0:
            continue
        previous = mask[ys, xs]
        overlap += int(np.count_nonzero((previous != ignore_index) & (previous != class_id)))
        mask[ys, xs] = class_id
    return overlap


def _paint_ignore_conflicts(
    mask: np.ndarray, prepared: list[tuple[int, float, int, np.ndarray]], ignore_index: int
) -> int:
    seen = np.zeros(mask.shape, dtype=bool)
    overlap = 0
    for _index, _area, class_id, points in prepared:
        ys, xs = _filled_pixels(mask.shape, points)
        if len(ys) == 0:
            continue
        already = seen[ys, xs]
        if np.any(~already):
            mask[ys[~already], xs[~already]] = class_id
            seen[ys[~already], xs[~already]] = True
        if np.any(already):
            previous = mask[ys[already], xs[already]]
            conflict = previous != class_id
            overlap += int(np.count_nonzero(conflict))
            if np.any(conflict):
                mask[ys[already][conflict], xs[already][conflict]] = ignore_index
    return overlap


def _filled_pixels(shape: tuple[int, int], points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    layer = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(layer, [points], 1)
    return np.nonzero(layer)


def _self_intersects(points: list[tuple[float, float]]) -> bool:
    count = len(points)
    if count < 4:
        return False
    for left in range(count):
        a = points[left]
        b = points[(left + 1) % count]
        for right in range(left + 1, count):
            if right == left or (right + 1) % count == left or (left + 1) % count == right:
                continue
            c = points[right]
            d = points[(right + 1) % count]
            if _segments_cross(a, b, c, d):
                return True
    return False


def _segments_cross(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]
) -> bool:
    def cross(p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = cross(a, b, c)
    o2 = cross(a, b, d)
    o3 = cross(c, d, a)
    o4 = cross(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0
