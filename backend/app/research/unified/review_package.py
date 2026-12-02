"""Export an operator review package. Decisions stay null."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from app.research.unified import UNIFIED_RELEASE

_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    manifest = json.loads((_ROOT / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json").read_text(encoding="utf-8"))
    destination = _ROOT / "data" / "external" / "reviews" / "operator-8.4"
    destination.mkdir(parents=True, exist_ok=True)
    workers = _stratified(manifest["samples"], "detection_boxes", "worker", {"ground:03", "ground:04", "ground:05"})
    people = _stratified(manifest["samples"], "quarantined_boxes", "person", None)
    equipment = _stratified(manifest["samples"], "quarantined_boxes", "ground support equipment", {"ground:03", "ground:04", "ground:05"})
    index = {
        "decisionsRemainNull": True,
        "workerCrops": _write_crops(workers, destination / "worker"),
        "personCrops": _write_crops(people, destination / "person"),
        "equipmentCrops": _write_crops(equipment, destination / "equipment"),
        "overlays": [
            _overlay(workers[0], destination / "worker-overlay.jpg") if workers else None,
            _overlay(people[0], destination / "person-overlay.jpg") if people else None,
            _overlay(equipment[0], destination / "equipment-overlay.jpg") if equipment else None,
        ],
    }
    (destination / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"worker": len(index["workerCrops"]), "person": len(index["personCrops"]), "equipment": len(index["equipmentCrops"])}))


def _stratified(samples: list[dict], field: str, label: str, sequences: set[str] | None) -> list[tuple[dict, dict]]:
    grouped: dict[str, list[tuple[float, dict, dict]]] = {}
    for sample in samples:
        if sample.get("split") != "train":
            continue
        if sequences is not None and str(sample.get("sequence_id")) not in sequences:
            continue
        for box in sample.get(field) or []:
            observed = str(box.get("className") or box.get("sourceLabel")).casefold()
            if observed != label.casefold():
                continue
            area = float(box["width"]) * float(box["height"]) * int(sample["width"]) * int(sample["height"])
            grouped.setdefault(str(sample.get("sequence_id")), []).append((area, sample, box))
    chosen = []
    for rows in grouped.values():
        rows.sort(key=lambda item: item[0])
        picks = [rows[0], rows[len(rows) // 3], rows[(2 * len(rows)) // 3], rows[-1]]
        for _area, sample, box in picks:
            chosen.append((sample, box))
    return chosen[:16]


def _write_crops(rows: list[tuple[dict, dict]], destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    written = []
    for index, (sample, box) in enumerate(rows):
        image = _decode(Path(str(sample["image"])))
        if image is None:
            continue
        crop = _crop(image, sample, box)
        path = destination / f"{index:02d}-{sample['sequence_id'].replace(':', '-')}.jpg"
        cv2.imwrite(str(path), crop)
        written.append(str(path.name))
    return written


def _overlay(row: tuple[dict, dict], path: Path) -> str:
    sample, _box = row
    image = _decode(Path(str(sample["image"])))
    if image is None:
        return ""
    canvas = image.copy()
    for box in (sample.get("detection_boxes") or []) + (sample.get("quarantined_boxes") or []):
        color = (0, 255, 255) if box in (sample.get("quarantined_boxes") or []) else (0, 220, 0)
        _draw(canvas, sample, box, color)
    cv2.imwrite(str(path), canvas)
    return path.name


def _crop(image: np.ndarray, sample: dict, box: dict) -> np.ndarray:
    height, width = image.shape[:2]
    left, top, right, bottom = _edges(sample, box, width, height)
    crop = image[top:bottom, left:right]
    if crop.size == 0:
        crop = image
    return cv2.resize(crop, (160, 160))


def _draw(image: np.ndarray, sample: dict, box: dict, color: tuple[int, int, int]) -> None:
    height, width = image.shape[:2]
    left, top, right, bottom = _edges(sample, box, width, height)
    cv2.rectangle(image, (left, top), (right, bottom), color, 1)


def _edges(sample: dict, box: dict, width: int, height: int) -> tuple[int, int, int, int]:
    cx = float(box["cx"]) * int(sample["width"])
    cy = float(box["cy"]) * int(sample["height"])
    box_width = float(box["width"]) * int(sample["width"])
    box_height = float(box["height"]) * int(sample["height"])
    scale_x = width / int(sample["width"])
    scale_y = height / int(sample["height"])
    left = max(0, int((cx - box_width / 2) * scale_x))
    top = max(0, int((cy - box_height / 2) * scale_y))
    right = min(width - 1, int((cx + box_width / 2) * scale_x))
    bottom = min(height - 1, int((cy + box_height / 2) * scale_y))
    return left, top, max(left + 1, right), max(top + 1, bottom)


def _decode(path: Path) -> np.ndarray | None:
    buffer = np.fromfile(path, dtype=np.uint8)
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


if __name__ == "__main__":
    main()
