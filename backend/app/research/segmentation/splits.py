"""Sequence splits that stay inside one folder.

A folder is one group. This does not mean the folder is one physical camera.
Filename prefixes are reported and are not turned into extra groups.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.research.segmentation.errors import SegmentationDataError
from app.services.detection_split import assign_splits


def sequence_frames(roots: list[Path]) -> list[tuple[str, Path, Path]]:
    """Yield (sequence id, json path, image path) for pairs in folder order."""

    frames: list[tuple[str, Path, Path]] = []
    for root in roots:
        for path in sorted(root.glob("*.json")):
            image = _image_path(root, path)
            if image.is_file():
                frames.append((root.name, path, image))
    return frames


def assign_sequence_splits(roots: list[Path], seed: int, *, groups_confirmed: bool = False) -> dict[str, object]:
    grouped: dict[str, int] = {}
    prefixes: dict[str, set[str]] = {}
    for sequence_id, annotation, _image in sequence_frames(roots):
        grouped[sequence_id] = grouped.get(sequence_id, 0) + 1
        prefixes.setdefault(sequence_id, set()).add(annotation.stem.split("_", 1)[0])
    if not grouped:
        raise SegmentationDataError("No paired image and JSON files were found.")
    assigned = assign_splits([(name, count) for name, count in sorted(grouped.items())], seed)
    risks = [
        "Each folder is kept in one split. Frames from the same folder are not treated as independent.",
        "A folder name is not assumed to be a physical camera.",
        "A published score needs confirmation that these groups do not place the same camera or scene in more than one split.",
    ]
    mismatches = [
        f"{name} uses filename prefix {', '.join(sorted(values))}"
        for name, values in sorted(prefixes.items())
        if values != {name}
    ]
    if mismatches:
        risks.append(
            "Filename prefixes differ from folder names: "
            + "; ".join(mismatches)
            + ". The prefix is not used as another group."
        )
    return {
        "seed": seed,
        "groupsConfirmed": groups_confirmed,
        "scoringBlocked": not groups_confirmed,
        "assignments": assigned,
        "frameCounts": grouped,
        "filenamePrefixes": {name: sorted(values) for name, values in sorted(prefixes.items())},
        "risks": risks,
        "usableForScoring": False if not groups_confirmed else True,
    }


def load_group_confirmation(path: Path | None) -> bool:
    """Read an operator confirmation. This function never creates one."""

    if path is None:
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise SegmentationDataError("Group confirmation file is not UTF-8 JSON.") from exc
    if not isinstance(payload, dict) or payload.get("confirmed") is not True or not str(payload.get("note") or "").strip():
        raise SegmentationDataError(
            "Group confirmation requires confirmed true and a note describing the camera relationship. "
            "This tool does not confirm groups."
        )
    return True


def _image_path(root: Path, annotation: Path) -> Path:
    try:
        payload = json.loads(annotation.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return annotation.with_suffix(".jpg")
    image_name = payload.get("imagePath") if isinstance(payload, dict) else None
    if isinstance(image_name, str) and image_name:
        return root / image_name
    return annotation.with_suffix(".jpg")
