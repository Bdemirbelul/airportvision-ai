"""Read-only inventory of local airport sources.

Source images and LabelMe JSON are not modified. S5 on the archived download
page uses filename prefix 057 and is not one of the local folders.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

PAGE_PREFIX = {
    "S1": "179",
    "S2": "002",
    "S3": "004",
    "S4": "013",
    "S5": "057",
    "S6": "063",
}


def file_hashes(directory: Path, suffix: str) -> dict[str, str]:
    found: dict[str, str] = {}
    if not directory.is_dir():
        return found
    for path in directory.rglob(f"*{suffix}"):
        if not path.is_file():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        found.setdefault(digest, str(path))
    return found


def exact_overlap(left: dict[str, str], right: dict[str, str]) -> list[str]:
    return sorted(set(left) & set(right))


def audit_labelme_roots(roots: list[Path]) -> dict[str, object]:
    folders = []
    labels: Counter[str] = Counter()
    examples: dict[str, str] = {}
    sizes: Counter[str] = Counter()
    hashes: dict[str, list[str]] = {}
    unreadable = 0
    non_polygon = 0
    short_polygon = 0
    polygons = 0
    paired = 0
    jpg_count = 0
    json_count = 0
    for root in roots:
        folder = _folder(root)
        folders.append(folder)
        jpg_count += int(folder["jpg"])
        json_count += int(folder["json"])
        paired += int(folder["paired"])
        unreadable += int(folder["unreadable"])
        non_polygon += int(folder["nonPolygon"])
        short_polygon += int(folder["shortPolygons"])
        polygons += int(folder["polygons"])
        labels.update(folder["labels"])
        sizes.update(folder["sizes"])
        for label, example in folder["examples"].items():
            examples.setdefault(label, example)
        for digest, name in folder["hashes"].items():
            hashes.setdefault(digest, []).append(name)
    duplicates = {digest: names for digest, names in hashes.items() if len(names) > 1}
    prefix_to_folder = {}
    for folder in folders:
        for prefix in folder["prefixes"]:
            prefix_to_folder[prefix] = folder["name"]
    correspondence = []
    for sequence, prefix in PAGE_PREFIX.items():
        correspondence.append(
            {
                "pageName": sequence,
                "samplePrefix": prefix,
                "localFolder": prefix_to_folder.get(prefix),
                "present": prefix in prefix_to_folder,
            }
        )
    return {
        "rootsPresent": [str(path) for path in roots if path.is_dir()],
        "rootsMissing": [str(path) for path in roots if not path.is_dir()],
        "folders": [{key: value for key, value in folder.items() if key not in {"labels", "examples", "hashes"}} for folder in folders],
        "jpg": jpg_count,
        "json": json_count,
        "paired": paired,
        "unreadable": unreadable,
        "polygons": polygons,
        "nonPolygon": non_polygon,
        "shortPolygons": short_polygon,
        "labels": dict(labels.most_common()),
        "examples": examples,
        "sizes": dict(sizes),
        "exactDuplicateGroups": len(duplicates),
        "exactDuplicateFiles": sum(len(names) for names in duplicates.values()),
        "pageCorrespondence": correspondence,
        "sourceFilesModified": False,
    }


def _folder(root: Path) -> dict[str, object]:
    labels: Counter[str] = Counter()
    examples: dict[str, str] = {}
    sizes: Counter[str] = Counter()
    hashes: dict[str, str] = {}
    prefixes: Counter[str] = Counter()
    jpg = list(root.glob("*.jpg")) if root.is_dir() else []
    json_files = list(root.glob("*.json")) if root.is_dir() else []
    paired = 0
    unreadable = 0
    non_polygon = 0
    short_polygon = 0
    polygons = 0
    jpg_names = {path.stem for path in jpg}
    for path in json_files:
        if path.stem not in jpg_names:
            continue
        paired += 1
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            unreadable += 1
            continue
        width = payload.get("imageWidth")
        height = payload.get("imageHeight")
        if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
            sizes[f"{width}x{height}"] += 1
        prefix = path.stem.split("_", 1)[0]
        prefixes[prefix] += 1
        for shape in payload.get("shapes") or []:
            if not isinstance(shape, dict):
                continue
            if shape.get("shape_type") not in (None, "polygon"):
                non_polygon += 1
                continue
            points = shape.get("points")
            label = shape.get("label")
            if not isinstance(label, str) or not label:
                continue
            polygons += 1
            labels[label] += 1
            examples.setdefault(label, str(path))
            if not isinstance(points, list) or len(points) < 3:
                short_polygon += 1
        image = root / f"{path.stem}.jpg"
        try:
            hashes[hashlib.sha256(image.read_bytes()).hexdigest()] = str(image)
        except OSError:
            unreadable += 1
    return {
        "name": root.name,
        "jpg": len(jpg),
        "json": len(json_files),
        "paired": paired,
        "unreadable": unreadable,
        "polygons": polygons,
        "nonPolygon": non_polygon,
        "shortPolygons": short_polygon,
        "labels": dict(labels),
        "examples": examples,
        "hashes": hashes,
        "sizes": dict(sizes),
        "prefixes": dict(prefixes),
    }
