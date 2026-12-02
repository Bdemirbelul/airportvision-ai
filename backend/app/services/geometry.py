"""Normalized polygon tests. Coordinates are fractions of the video frame, in [0, 1]."""

from __future__ import annotations

from collections.abc import Sequence

from app.schemas.zones import NormPoint

ORIENT_EPS = 1e-8
AREA_EPS = 1e-6
DUPLICATE_EPS = 1e-6


def orient(a: NormPoint, b: NormPoint, c: NormPoint) -> float:
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)


def polygon_area(vertices: Sequence[NormPoint]) -> float:
    total = 0.0
    count = len(vertices)
    for index, start in enumerate(vertices):
        end = vertices[(index + 1) % count]
        total += start.x * end.y - end.x * start.y
    return abs(total) / 2


def _on_segment(a: NormPoint, b: NormPoint, point: NormPoint) -> bool:
    return (
        min(a.x, b.x) - ORIENT_EPS <= point.x <= max(a.x, b.x) + ORIENT_EPS
        and min(a.y, b.y) - ORIENT_EPS <= point.y <= max(a.y, b.y) + ORIENT_EPS
        and abs(orient(a, b, point)) <= ORIENT_EPS
    )


def edges_conflict(a: NormPoint, b: NormPoint, c: NormPoint, d: NormPoint) -> bool:
    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if o1 * o2 < 0 and o3 * o4 < 0:
        return True
    if abs(o1) <= ORIENT_EPS and _on_segment(a, b, c):
        return True
    if abs(o2) <= ORIENT_EPS and _on_segment(a, b, d):
        return True
    if abs(o3) <= ORIENT_EPS and _on_segment(c, d, a):
        return True
    if abs(o4) <= ORIENT_EPS and _on_segment(c, d, b):
        return True
    return False


def _close_ring(vertices: Sequence[NormPoint]) -> list[NormPoint]:
    points = list(vertices)
    if len(points) >= 2 and _same(points[0], points[-1]):
        points = points[:-1]
    return points


def _same(left: NormPoint, right: NormPoint) -> bool:
    return abs(left.x - right.x) <= DUPLICATE_EPS and abs(left.y - right.y) <= DUPLICATE_EPS


def validate_polygon(vertices: Sequence[NormPoint]) -> list[str]:
    points = _close_ring(vertices)
    errors: list[str] = []
    if len(points) < 3:
        errors.append("A zone needs at least 3 vertices.")
        return errors
    if len(points) > 64:
        errors.append("A zone can have at most 64 vertices.")
    for index, point in enumerate(points):
        if not (0 <= point.x <= 1 and 0 <= point.y <= 1):
            errors.append(f"Vertex {index + 1} is outside the video.")
    for index, point in enumerate(points):
        for other in points[index + 1 :]:
            if _same(point, other):
                errors.append("Vertices must be distinct.")
                return errors
    if polygon_area(points) <= AREA_EPS:
        errors.append("The polygon area is too small.")
    count = len(points)
    for left in range(count):
        for right in range(left + 1, count):
            if right == left + 1 or (left == 0 and right == count - 1):
                continue
            a = points[left]
            b = points[(left + 1) % count]
            c = points[right]
            d = points[(right + 1) % count]
            if edges_conflict(a, b, c, d):
                errors.append("The polygon crosses itself.")
                return errors
    return errors


def point_in_polygon(point: NormPoint, vertices: Sequence[NormPoint]) -> bool:
    points = _close_ring(vertices)
    count = len(points)
    if count < 3:
        return False
    for index, start in enumerate(points):
        if _on_segment(start, points[(index + 1) % count], point):
            return True
    inside = False
    previous = count - 1
    for index in range(count):
        start = points[index]
        end = points[previous]
        if (start.y > point.y) != (end.y > point.y):
            crossing = (end.x - start.x) * (point.y - start.y) / (end.y - start.y) + start.x
            if point.x < crossing:
                inside = not inside
        previous = index
    return inside


def points_collinear(points: Sequence[NormPoint]) -> bool:
    if len(points) < 3:
        return True
    origin = points[0]
    largest = 0.0
    for index in range(1, len(points)):
        for follow in range(index + 1, len(points)):
            largest = max(largest, abs(orient(origin, points[index], points[follow])) / 2)
    return largest <= AREA_EPS
