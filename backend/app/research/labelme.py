"""Read LabelMe polygon JSON and describe it for a future segmentation pipeline.

This reader does not rasterize masks, does not write YOLO boxes, and does not train.
``group_id`` null stays null. A polygon label is not an activity and not a track id.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

KNOWN_KEYS = {
    "version",
    "flags",
    "shapes",
    "imagePath",
    "imageData",
    "imageHeight",
    "imageWidth",
    "text",
    "lineColor",
    "fillColor",
}
TRAINING_BLOCK = (
    "Not suitable for training yet. Class names are not normalized, the license is unresolved, "
    "there is no sequence split, and these polygons are not activity labels or track identities."
)


@dataclass
class FolderInspection:
    name: str
    json_files: int = 0
    jpg_files: int = 0
    paired: int = 0
    unreadable: int = 0
    missing_size: int = 0
    non_polygon: int = 0
    group_id_present: int = 0
    sizes: dict[str, int] = field(default_factory=dict)
    filename_prefixes: dict[str, int] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    unexpected_keys: dict[str, int] = field(default_factory=dict)


@dataclass
class LabelMeInspection:
    folders: list[FolderInspection]
    raw_labels: dict[str, int]
    casefolded_labels: dict[str, int]
    frames: int
    paired: int
    group_id_present: int
    non_polygon: int
    notes: list[str]


def inspect_labelme(roots: list[Path]) -> LabelMeInspection:
    folders = [_inspect_folder(path) for path in roots]
    raw: Counter[str] = Counter()
    folded: Counter[str] = Counter()
    unexpected: Counter[str] = Counter()
    for folder in folders:
        raw.update(folder.labels)
        for label, count in folder.labels.items():
            folded[label.casefold()] += count
        unexpected.update(folder.unexpected_keys)
    notes = [
        "Counts are annotation frequencies in the files that were read. They are not detector accuracy.",
        "group_id null is not converted into a persistent track id.",
        "Polygon labels are scene or object names as written. They are not activity intervals.",
    ]
    if unexpected:
        listed = ", ".join(f"{key} ({count})" for key, count in sorted(unexpected.items()))
        notes.append(f"Unexpected top-level keys: {listed}.")
    else:
        notes.append("No inspected file had an activity key or any other unexpected top-level key.")
    if len(folded) < len(raw):
        notes.append("Some labels differ only by case. raw_labels keeps them separate.")
    return LabelMeInspection(
        folders=folders,
        raw_labels=dict(raw.most_common()),
        casefolded_labels=dict(folded.most_common()),
        frames=sum(folder.json_files for folder in folders),
        paired=sum(folder.paired for folder in folders),
        group_id_present=sum(folder.group_id_present for folder in folders),
        non_polygon=sum(folder.non_polygon for folder in folders),
        notes=notes,
    )


def write_segmentation_index(roots: list[Path], destination: Path) -> dict[str, int]:
    """Write one JSON object per frame. The index is not a training set."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    polygons = 0
    with destination.open("w", encoding="utf-8") as handle:
        for root in roots:
            for path in sorted(root.glob("*.json")):
                record, count = _index_record(root, path)
                if record is None:
                    continue
                handle.write(json.dumps(record, separators=(",", ":")))
                handle.write("\n")
                frames += 1
                polygons += count
    return {"frames": frames, "polygons": polygons}


def format_inspection(inspection: LabelMeInspection) -> str:
    lines = [
        f"Frames {inspection.frames}, paired {inspection.paired}, "
        f"group_id present {inspection.group_id_present}, non-polygon {inspection.non_polygon}.",
    ]
    for folder in inspection.folders:
        lines.append(
            f"{folder.name}: json {folder.json_files}, jpg {folder.jpg_files}, paired {folder.paired}, "
            f"unreadable {folder.unreadable}, missing size {folder.missing_size}, "
            f"sizes {folder.sizes}, prefixes {folder.filename_prefixes}."
        )
    lines.append("Labels as written: " + ", ".join(f"{label} {count}" for label, count in inspection.raw_labels.items()))
    lines.extend(inspection.notes)
    return "\n".join(lines) + "\n"


def _inspect_folder(root: Path) -> FolderInspection:
    summary = FolderInspection(name=root.name)
    labels: Counter[str] = Counter()
    sizes: Counter[str] = Counter()
    prefixes: Counter[str] = Counter()
    unexpected: Counter[str] = Counter()
    summary.jpg_files = sum(1 for _path in root.glob("*.jpg"))
    for path in sorted(root.glob("*.json")):
        summary.json_files += 1
        prefixes[_prefix(path.stem)] += 1
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            summary.unreadable += 1
            continue
        if not isinstance(data, dict):
            summary.unreadable += 1
            continue
        for key in data:
            if key not in KNOWN_KEYS:
                unexpected[str(key)] += 1
        width = data.get("imageWidth")
        height = data.get("imageHeight")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            summary.missing_size += 1
        else:
            sizes[f"{width}x{height}"] += 1
        image_name = data.get("imagePath") if isinstance(data.get("imagePath"), str) else path.with_suffix(".jpg").name
        if (root / image_name).is_file():
            summary.paired += 1
        for shape in data.get("shapes") or []:
            if not isinstance(shape, dict):
                continue
            if shape.get("shape_type") != "polygon":
                summary.non_polygon += 1
            if shape.get("group_id") not in (None, ""):
                summary.group_id_present += 1
            label = shape.get("label")
            if isinstance(label, str) and label:
                labels[label] += 1
    summary.labels = dict(labels.most_common())
    summary.sizes = dict(sizes)
    summary.filename_prefixes = dict(prefixes)
    summary.unexpected_keys = dict(unexpected)
    return summary


def _index_record(root: Path, path: Path) -> tuple[dict | None, int]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None, 0
    if not isinstance(data, dict):
        return None, 0
    image_name = data.get("imagePath") if isinstance(data.get("imagePath"), str) else path.with_suffix(".jpg").name
    polygons = []
    for shape in data.get("shapes") or []:
        if not isinstance(shape, dict):
            continue
        points = shape.get("points") if isinstance(shape.get("points"), list) else []
        polygons.append(
            {
                "label": shape.get("label"),
                "points": points,
                "group_id": shape.get("group_id"),
                "shape_type": shape.get("shape_type"),
            }
        )
    record = {
        "sequence_id": root.name,
        "image_name": image_name,
        "image_present": (root / image_name).is_file(),
        "width": data.get("imageWidth"),
        "height": data.get("imageHeight"),
        "polygons": polygons,
        "track_id": None,
        "activity": None,
        "suitable_for_training": False,
        "reason": TRAINING_BLOCK,
    }
    return record, len(polygons)


def _prefix(stem: str) -> str:
    return stem.split("_", 1)[0]
