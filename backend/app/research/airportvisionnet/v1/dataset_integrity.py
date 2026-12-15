"""Streaming image audit of the frozen unified manifest.

Opens each file once. Does not rewrite the manifest, does not move a split,
and does not promote a quarantined box into a verified label.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

OFFICIAL_IDS = {class_id for class_id, _name in DETECTION_CLASSES}
OFFICIAL_NAMES = {name for _class_id, name in DETECTION_CLASSES}
RARE_NAMES = (
    "baggage-truck",
    "catering-truck",
    "ground-power-unit",
    "jet-bridge",
    "ramp-loader",
    "rolling-stairway",
    "stairway",
    "tank-hose",
)
_EXAMPLE_CAP = 24


def _ahash(image: Image.Image) -> int:
    gray = image.convert("L").resize((8, 8))
    pixels = list(gray.getdata())
    average = sum(pixels) / len(pixels)
    bits = 0
    for index, value in enumerate(pixels):
        if value >= average:
            bits |= 1 << index
    return bits


def _box_pixels(box: dict, width: int, height: int) -> tuple[float, float, float, float] | None:
    try:
        cx = float(box["cx"])
        cy = float(box["cy"])
        bw = float(box["width"])
        bh = float(box["height"])
    except (KeyError, TypeError, ValueError):
        return None
    return (cx - bw / 2.0) * width, (cy - bh / 2.0) * height, bw * width, bh * height


def audit_images(manifest_path: Path) -> dict[str, object]:
    """One pass over every sample. A missing or unreadable file is recorded, not skipped silently."""
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    samples = payload["samples"]
    opened = 0
    unreadable: list[str] = []
    size_mismatch: list[str] = []
    hash_mismatch: list[str] = []
    outside: list[str] = []
    tiny: list[str] = []
    outside_count = 0
    tiny_count = 0
    unknown_class: list[str] = []
    unverified_detection: list[str] = []
    exact_hash_groups: Counter[str] = Counter()
    sequence_frames: dict[tuple[str, str], list[tuple[int, int, str]]] = {}
    quarantine_names: Counter[str] = Counter()
    quarantine_verification: Counter[str] = Counter()
    detection_verification: Counter[str] = Counter()
    split_images: Counter[str] = Counter()
    eligible: Counter[str] = Counter()
    absent: Counter[str] = Counter()
    verified_empty: Counter[str] = Counter()
    quarantine_images: Counter[str] = Counter()
    contact_rare: dict[str, list[str]] = {name: [] for name in RARE_NAMES}
    contact_tiny: list[str] = []
    contact_quarantine: list[str] = []
    class_boxes: dict[str, Counter[str]] = {name: Counter() for _class_id, name in DETECTION_CLASSES}
    class_images: dict[str, Counter[str]] = {name: Counter() for _class_id, name in DETECTION_CLASSES}
    class_sequences: dict[str, dict[str, set[str]]] = {name: {"train": set(), "val": set(), "test": set()} for _class_id, name in DETECTION_CLASSES}
    class_sources: dict[str, Counter[str]] = {name: Counter() for _class_id, name in DETECTION_CLASSES}
    size_bins: dict[str, Counter[str]] = {name: Counter() for _class_id, name in DETECTION_CLASSES}

    for sample in samples:
        split = str(sample.get("split") or "unassigned")
        split_images[split] += 1
        flag = sample.get("detection_supervision")
        boxes = list(sample.get("detection_boxes") or [])
        quarantined = list(sample.get("quarantined_boxes") or [])
        if flag == "available" and boxes:
            eligible[split] += 1
        elif flag == "available":
            verified_empty[split] += 1
            eligible[split] += 1
        elif flag in {"absent", "missing"}:
            absent[split] += 1
        if quarantined:
            quarantine_images[split] += 1
        path = Path(str(sample.get("image") or ""))
        record = str(sample.get("id") or path.name)
        width = int(sample.get("width") or 0)
        height = int(sample.get("height") or 0)
        digest = ""
        visual = None
        try:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                pixel_size = image.size
                visual = _ahash(image)
            opened += 1
        except (OSError, SyntaxError, ValueError) as exc:
            if len(unreadable) < _EXAMPLE_CAP:
                unreadable.append(f"{record}: {exc.__class__.__name__}")
            pixel_size = (0, 0)
        if digest:
            exact_hash_groups[digest] += 1
            recorded = str(sample.get("sha256") or "")
            if recorded and recorded != digest and len(hash_mismatch) < _EXAMPLE_CAP:
                hash_mismatch.append(record)
        if pixel_size != (width, height) and pixel_size != (0, 0) and len(size_mismatch) < _EXAMPLE_CAP:
            size_mismatch.append(f"{record}: file {pixel_size[0]}x{pixel_size[1]} manifest {width}x{height}")
        sequence = str(sample.get("sequence_id") or "")
        frame = int(sample.get("frame_index") or 0)
        if visual is not None and sequence:
            sequence_frames.setdefault((split, sequence), []).append((frame, visual, record))
        for box in boxes:
            name = str(box.get("className") or "")
            class_id = box.get("classId")
            detection_verification[str(box.get("verification") or "unset")] += 1
            if name not in OFFICIAL_NAMES or class_id is None or int(class_id) not in OFFICIAL_IDS:
                if len(unknown_class) < _EXAMPLE_CAP:
                    unknown_class.append(f"{record}: {name}")
            if str(box.get("verification") or "") != "verified" and len(unverified_detection) < _EXAMPLE_CAP:
                unverified_detection.append(record)
            pixels = _box_pixels(box, width, height)
            if pixels is None or pixels[0] < -1 or pixels[1] < -1 or pixels[0] + pixels[2] > width + 1 or pixels[1] + pixels[3] > height + 1:
                outside_count += 1
                if len(outside) < _EXAMPLE_CAP:
                    outside.append(record)
            elif pixels[2] < 2 or pixels[3] < 2:
                tiny_count += 1
                if len(tiny) < _EXAMPLE_CAP:
                    tiny.append(f"{record}: {name} {pixels[2]:.2f}x{pixels[3]:.2f}")
                if split == "train" and len(contact_tiny) < 8:
                    contact_tiny.append(str(path))
            if name in class_boxes and pixels is not None:
                class_boxes[name][split] += 1
                area = pixels[2] * pixels[3]
                size_bins[name]["small" if area < 32 * 32 else "medium" if area < 96 * 96 else "large"] += 1
                class_sources[name][str(sample.get("source") or "unknown")] += 1
        seen_names = {str(box.get("className") or "") for box in boxes}
        for name in seen_names:
            if name in class_images:
                class_images[name][split] += 1
                class_sequences[name].setdefault(split, set()).add(sequence)
        if split == "train":
            for name in RARE_NAMES:
                if name in seen_names and len(contact_rare[name]) < 4:
                    contact_rare[name].append(str(path))
        for box in quarantined:
            label = str(box.get("className") or box.get("sourceLabel") or "unset")
            quarantine_names[label] += 1
            quarantine_verification[str(box.get("verification") or "unset")] += 1
            if split == "train" and len(contact_quarantine) < 8:
                contact_quarantine.append(str(path))

    near_pairs = 0
    near_examples: list[str] = []
    for (split, sequence), frames in sequence_frames.items():
        ordered = sorted(frames)
        for (left_frame, left_hash, left_id), (right_frame, right_hash, _right_id) in zip(ordered, ordered[1:], strict=False):
            if int(left_hash ^ right_hash).bit_count() <= 6:
                near_pairs += 1
                if len(near_examples) < _EXAMPLE_CAP:
                    near_examples.append(f"{split}:{sequence}:{left_frame}-{right_frame}:{left_id}")
    duplicate_files = sum(count - 1 for count in exact_hash_groups.values() if count > 1)
    inventory = []
    for _class_id, name in DETECTION_CLASSES:
        inventory.append(
            {
                "class": name,
                "boxes": dict(class_boxes[name]),
                "images": dict(class_images[name]),
                "sequences": {split: len(values) for split, values in class_sequences[name].items()},
                "sources": dict(class_sources[name]),
                "sizes": dict(size_bins[name]),
            }
        )
    return {
        "manifest": str(manifest_path),
        "pixels_opened": opened,
        "samples": len(samples),
        "unreadable": unreadable,
        "size_mismatch": size_mismatch,
        "sha256_mismatch": hash_mismatch,
        "duplicate_file_extras": duplicate_files,
        "boxes_outside_frame": outside_count,
        "boxes_outside_examples": outside,
        "boxes_under_2px": tiny_count,
        "boxes_under_2px_examples": tiny,
        "unknown_class": unknown_class,
        "unverified_detection_examples": unverified_detection,
        "detection_verification": dict(detection_verification),
        "consecutive_near_duplicate_pairs": near_pairs,
        "near_duplicate_examples": near_examples,
        "split_images": dict(split_images),
        "eligible_available_or_empty": dict(eligible),
        "absent_or_missing": dict(absent),
        "verified_empty": dict(verified_empty),
        "quarantine_images": dict(quarantine_images),
        "quarantine_names": dict(quarantine_names),
        "quarantine_verification": dict(quarantine_verification),
        "inventory": inventory,
        "contact_rare": contact_rare,
        "contact_tiny": contact_tiny,
        "contact_quarantine": contact_quarantine,
        "annotation_completeness": "not established; pixels were opened and boxes were checked, missing objects were not exhaustively labeled",
        "quarantine_promoted": 0,
    }


def write_contact_sheet(paths: list[str], destination: Path, title: str) -> str | None:
    """A fixed 4 by 2 sheet. Empty input writes nothing."""
    chosen = [path for path in paths if Path(path).is_file()][:8]
    if not chosen:
        return None
    sheet = Image.new("RGB", (180 * 4, 24 + 180 * 2), (8, 12, 20))
    header = ImageDraw.Draw(sheet)
    header.text((8, 4), title[:80], fill=(226, 232, 240))
    for index, path in enumerate(chosen):
        thumb = Image.open(path).convert("RGB")
        thumb.thumbnail((176, 176))
        tile = Image.new("RGB", (180, 180), (12, 18, 32))
        tile.paste(thumb, (2, 2))
        column = index % 4
        row = index // 4
        sheet.paste(tile, (column * 180, 24 + row * 180))
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, format="JPEG", quality=70)
    return str(destination)
