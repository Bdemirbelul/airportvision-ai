"""Rasterize verified instance polygons.

Pixels outside a verified polygon stay at the ignore index. A pixel claimed by
two different verified classes is ignore. Bounding boxes are not painted.
"""

from __future__ import annotations

from app.research.segmentation.raster import rasterize_polygons
from app.research.unified import IGNORE_INDEX
from app.research.unified.ontology import mapping_for


def coco_shapes(annotations: list[dict], categories: dict[int, str], source: str) -> tuple[list[dict], dict[str, int]]:
    shapes: list[dict] = []
    counts = {"valid": 0, "invalid": 0, "unmapped": 0, "box-only": 0}
    for annotation in annotations:
        raw = categories.get(int(annotation["category_id"]), "")
        record = mapping_for(source, raw)
        segmentation = annotation.get("segmentation")
        points = _points(segmentation)
        if points is None:
            counts["box-only"] += 1
            continue
        if record is None or record.verification != "verified" or not record.segmentation or not record.canonical:
            counts["unmapped"] += 1
            shapes.append({"label": raw, "points": points, "shape_type": "polygon"})
            continue
        shapes.append({"label": record.canonical, "points": points, "shape_type": "polygon"})
    return shapes, counts


def semantic_mask(width: int, height: int, shapes: list[dict], aliases: dict[str, int]):
    """Paint verified labels. Unmapped polygons and conflicts become ignore."""
    return rasterize_polygons(
        width,
        height,
        shapes,
        aliases,
        overlap_policy="ignore-different",
        ignore_index=IGNORE_INDEX,
    )


def _points(segmentation: object) -> list[list[float]] | None:
    if not isinstance(segmentation, list):
        return None
    flat = segmentation[0] if segmentation and isinstance(segmentation[0], list) else None
    if flat is None or len(flat) < 6 or len(flat) % 2:
        return None
    return [[float(flat[index]), float(flat[index + 1])] for index in range(0, len(flat), 2)]
