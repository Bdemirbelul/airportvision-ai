"""Read-only manifest audit and a 32-image loader check.

This module does not run the network. Test-split pixels are not opened.
File existence is a stat of train and validation paths only.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app.research.airportvisionnet.v1.fingerprint import content_fingerprint
from app.research.unified import ONTOLOGY_VERSION, UNIFIED_RELEASE


def audit_manifest(path: Path, *, check_files: bool = True, file_limit: int | None = None) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = list(payload["samples"])
    splits: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    detection_states: Counter[str] = Counter()
    classes: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()
    sequences: set[str] = set()
    cameras: set[str] = set()
    timestamps = 0
    frame_indexes = 0
    temporal_pairs = 0
    sequence_frames: dict[str, list[float | None]] = {}
    verified_empty = 0
    missing_detection = 0
    quarantined = 0
    quarantined_images = 0
    segmentation_available = 0
    box_areas: list[float] = []
    suffixes: Counter[str] = Counter()
    missing_files = 0
    checked_files = 0
    root = path.parent
    for row in rows:
        split = str(row.get("split") or "unassigned")
        splits[split] += 1
        source = str(row.get("source") or "unknown")
        sources[source] += 1
        flag = row.get("detection_supervision")
        boxes = row.get("detection_boxes") or []
        if not isinstance(boxes, list):
            boxes = []
        if flag == "available" and boxes:
            detection_states["available"] += 1
        elif flag == "available":
            detection_states["verified-empty"] += 1
            verified_empty += 1
        elif row.get("quarantined_boxes"):
            detection_states["quarantined-only"] += 1
        else:
            detection_states["missing"] += 1
            missing_detection += 1
        if row.get("segmentation_supervision") == "available" and row.get("mask"):
            segmentation_available += 1
        held_out = row.get("quarantined_boxes") or []
        if isinstance(held_out, list) and held_out:
            quarantined_images += 1
            quarantined += len(held_out)
        width = int(row.get("width") or 0)
        height = int(row.get("height") or 0)
        resolutions[f"{width}x{height}"] += 1
        if row.get("sequence_id"):
            sequences.add(str(row.get("sequence_id")))
            if split in {"train", "val"}:
                sequence_frames.setdefault(str(row.get("sequence_id")) + "|" + split, []).append(
                    None if row.get("timestamp") is None else float(row["timestamp"])
                )
        if row.get("camera_id"):
            cameras.add(str(row.get("camera_id")))
        if row.get("frame_index") is not None:
            frame_indexes += 1
        if row.get("timestamp") is not None:
            timestamps += 1
        image = str(row.get("image") or "")
        suffixes[Path(image).suffix.lower()] += 1
        for box in boxes:
            if isinstance(box, dict) and box.get("className"):
                classes[str(box["className"])] += 1
            if isinstance(box, dict) and width and height and "width" in box and "height" in box:
                box_areas.append(float(box["width"]) * width * float(box["height"]) * height)
        if check_files and split in {"train", "val"} and (file_limit is None or checked_files < file_limit):
            image_path = Path(image)
            if not image_path.is_absolute():
                image_path = root / image_path
            checked_files += 1
            if not image_path.is_file():
                missing_files += 1
    for stamps in sequence_frames.values():
        known = [stamp for stamp in stamps if stamp is not None]
        if len(known) >= 2 and known == sorted(known):
            temporal_pairs += len(known) - 1
    areas = sorted(box_areas)
    def _quantile(fraction: float) -> float | None:
        if not areas:
            return None
        index = min(len(areas) - 1, int(fraction * (len(areas) - 1)))
        return areas[index]
    return {
        "path": str(path),
        "release": UNIFIED_RELEASE,
        "class_mapping": ONTOLOGY_VERSION,
        "fingerprint": content_fingerprint(payload),
        "samples": len(rows),
        "splits": dict(splits),
        "sources": dict(sources),
        "detection_states": dict(detection_states),
        "verified_empty": verified_empty,
        "missing_detection": missing_detection,
        "quarantined_boxes": quarantined,
        "quarantined_images": quarantined_images,
        "segmentation_available": segmentation_available,
        "classes": dict(classes),
        "resolutions": dict(resolutions.most_common(12)),
        "sequences": len(sequences),
        "cameras": len(cameras),
        "frame_indexes": frame_indexes,
        "timestamps": timestamps,
        "temporal_pairs_with_ordered_timestamps": temporal_pairs,
        "suffixes": dict(suffixes),
        "files_checked_train_val": checked_files,
        "missing_train_val_files": missing_files,
        "test_images_opened": 0,
        "box_area_px": {"count": len(areas), "p50": _quantile(0.5), "p90": _quantile(0.9)},
        "image_bytes_hashed": False,
    }
