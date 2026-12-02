"""Stream frames and check alignment, geometry, class ids, and mask values.

The validator discards each mask after the check. It does not keep a frame stack.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.mapping import SemanticClassMap, alias_table
from app.research.segmentation.raster import rasterize_polygons
from app.research.segmentation.splits import sequence_frames


def validate_dataset(
    roots: list[Path],
    mapping: SemanticClassMap,
    *,
    accept_proposed: bool,
    overlap_policy: str | None = None,
) -> dict[str, object]:
    aliases = alias_table(mapping, accept_proposed=accept_proposed)
    allowed = set(aliases.values()) | {mapping.ignore_index}
    policy = overlap_policy or mapping.overlap_policy
    summary = {
        "frames": 0,
        "sizeMismatches": 0,
        "unreadableImages": 0,
        "unreadableAnnotations": 0,
        "invalidPolygons": 0,
        "outOfBoundsPolygons": 0,
        "unmappedPolygons": 0,
        "unknownLabels": {},
        "maskValueErrors": 0,
        "issues": [],
    }
    unknown: dict[str, int] = {}
    for sequence_id, annotation, image in sequence_frames(roots):
        summary["frames"] += 1
        frame_issues = _check_frame(
            sequence_id,
            annotation,
            image,
            aliases,
            allowed,
            policy,
            mapping.ignore_index,
            unknown,
        )
        for key in ("sizeMismatches", "unreadableImages", "unreadableAnnotations", "invalidPolygons", "outOfBoundsPolygons", "unmappedPolygons", "maskValueErrors"):
            summary[key] += frame_issues[key]
        if frame_issues["notes"] and len(summary["issues"]) < 40:
            summary["issues"].append({"sequenceId": sequence_id, "annotation": annotation.name, "notes": frame_issues["notes"]})
    summary["unknownLabels"] = dict(sorted(unknown.items()))
    summary["acceptProposed"] = accept_proposed
    summary["mappingVerified"] = mapping.verified
    summary["ignoreIndex"] = IGNORE_INDEX
    return summary


def _check_frame(
    sequence_id: str,
    annotation: Path,
    image: Path,
    aliases: dict[str, int],
    allowed: set[int],
    policy: str,
    ignore_index: int,
    unknown: dict[str, int],
) -> dict[str, object]:
    del sequence_id
    counts = {
        "sizeMismatches": 0,
        "unreadableImages": 0,
        "unreadableAnnotations": 0,
        "invalidPolygons": 0,
        "outOfBoundsPolygons": 0,
        "unmappedPolygons": 0,
        "maskValueErrors": 0,
        "notes": [],
    }
    try:
        payload = json.loads(annotation.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        counts["unreadableAnnotations"] += 1
        counts["notes"].append("annotation-unreadable")
        return counts
    if not isinstance(payload, dict):
        counts["unreadableAnnotations"] += 1
        counts["notes"].append("annotation-not-object")
        return counts
    width = payload.get("imageWidth")
    height = payload.get("imageHeight")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        counts["sizeMismatches"] += 1
        counts["notes"].append("json-size-missing")
        return counts
    try:
        with Image.open(image) as opened:
            actual = opened.size
    except (OSError, ValueError):
        counts["unreadableImages"] += 1
        counts["notes"].append("image-unreadable")
        return counts
    if actual != (width, height):
        counts["sizeMismatches"] += 1
        counts["notes"].append(f"size-mismatch json {width}x{height} image {actual[0]}x{actual[1]}")
        return counts
    shapes = [shape for shape in payload.get("shapes") or [] if isinstance(shape, dict)]
    for shape in shapes:
        label = str(shape.get("label") or "")
        if label and label not in aliases:
            unknown[label] = unknown.get(label, 0) + 1
    result = rasterize_polygons(width, height, shapes, aliases, overlap_policy=policy, ignore_index=ignore_index)
    counts["invalidPolygons"] += result.invalid_polygons
    counts["outOfBoundsPolygons"] += result.out_of_bounds_polygons
    counts["unmappedPolygons"] += result.unmapped_polygons
    values = set(int(value) for value in np.unique(result.mask))
    if not values <= allowed or result.mask.dtype != np.uint8 or result.mask.shape != (height, width):
        counts["maskValueErrors"] += 1
        counts["notes"].append("mask-values")
    if result.invalid_polygons:
        counts["notes"].append(f"invalid-polygons {result.invalid_polygons}")
    del result
    return counts
