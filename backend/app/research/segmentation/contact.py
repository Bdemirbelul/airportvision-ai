"""Contact sheets for repair candidates. Source JSON is not modified."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.research.segmentation.io import read_bgr, read_unchanged, write_image
from app.research.segmentation.preview import compose_contact_sheet, write_repair_preview
from app.research.segmentation.topology import assess_repair


def select_contact_rows(rows: list[dict]) -> dict[str, list[dict]]:
    """Keep every severe candidate and one moderate and mild example per class."""

    selected = {"severe": [], "moderate": [], "mild": []}
    seen = {"moderate": set(), "mild": set()}
    for row in rows:
        severity = str(row.get("severity"))
        if severity == "severe":
            selected["severe"].append(row)
            continue
        if severity not in seen:
            continue
        label = str(row.get("normalizedLabel"))
        if label in seen[severity] or len(selected[severity]) >= 3:
            continue
        seen[severity].add(label)
        selected[severity].append(row)
    return selected


def render_contact_sheets(roots: list[Path], rows: list[dict], destination: Path) -> dict[str, object]:
    destination.mkdir(parents=True, exist_ok=True)
    selected = select_contact_rows(rows)
    written = {}
    for severity, chosen in selected.items():
        tiles = []
        for row in chosen:
            tile = _tile(roots, row, destination / "tiles")
            if tile is not None:
                tiles.append(tile)
        if not tiles:
            continue
        sheet = compose_contact_sheet(tiles, columns=2)
        path = destination / f"{severity}.png"
        if not write_image(path, sheet):
            raise ValueError(f"Could not write {path.name}.")
        written[severity] = {"path": str(path), "tiles": len(tiles)}
    return {"sheets": written, "sourceModified": False}


def _tile(roots: list[Path], row: dict, destination: Path) -> np.ndarray | None:
    sequence = str(row.get("sequenceId"))
    folder = next((path for path in roots if path.name == sequence), None)
    if folder is None:
        return None
    annotation = folder / str(row.get("annotation"))
    before = annotation.read_bytes()
    payload = json.loads(before.decode("utf-8"))
    shape = (payload.get("shapes") or [])[int(row["shapeIndex"])]
    points = [(float(point[0]), float(point[1])) for point in shape["points"]]
    image_name = payload.get("imagePath") if isinstance(payload.get("imagePath"), str) else annotation.with_suffix(".jpg").name
    image = read_bgr(folder / image_name)
    if image is None:
        return None
    label = str(shape.get("label") or "")
    assessment = assess_repair(
        points,
        int(payload["imageWidth"]),
        int(payload["imageHeight"]),
        label=label,
        class_id=1,
    )
    if assessment.mask is None or assessment.crop is None:
        if annotation.read_bytes() != before:
            raise RuntimeError(f"Contact sheet wrote {annotation.name}.")
        return None
    sample_id = f"{sequence}-{annotation.stem}-{row.get('severity')}-{row.get('shapeIndex')}"
    path = write_repair_preview(destination, sample_id, image, points, assessment.mask, assessment.crop)
    if annotation.read_bytes() != before:
        raise RuntimeError(f"Contact sheet wrote {annotation.name}.")
    return read_unchanged(Path(path))
