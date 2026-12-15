"""Train-split quarantine review. Val and test rows are not served.

Nothing here writes the unified manifest or promotes a quarantine name.
"""

from __future__ import annotations

import json
from pathlib import Path

_SOURCES = Path(__file__).resolve().parents[4] / "data" / "external" / "sources"


def quarantine_queue(manifest_path: Path, *, offset: int = 0, limit: int = 40) -> dict[str, object]:
    samples = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["samples"]
    items = []
    for sample in samples:
        if str(sample.get("split")) != "train":
            continue
        boxes = list(sample.get("quarantined_boxes") or [])
        if not boxes:
            continue
        digest = str(sample.get("sha256") or "")
        if not digest:
            continue
        names = sorted({str(box.get("className") or "") for box in boxes})
        items.append(
            {
                "id": digest,
                "sequenceId": str(sample.get("sequence_id") or ""),
                "source": str(sample.get("source") or ""),
                "width": int(sample.get("width") or 0),
                "height": int(sample.get("height") or 0),
                "quarantineNames": names,
                "quarantineBoxes": len(boxes),
                "status": "pending-human-review",
                "acceptedClass": None,
            }
        )
    items.sort(key=lambda item: (item["sequenceId"], item["id"]))
    page = items[offset : offset + limit]
    return {"total": len(items), "offset": offset, "limit": limit, "items": page, "promoted": 0}


def train_image_path(manifest_path: Path, digest: str) -> Path:
    """Resolve one training image. A val or test digest raises."""
    samples = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["samples"]
    match = next((sample for sample in samples if str(sample.get("sha256") or "") == digest), None)
    if match is None:
        raise FileNotFoundError(digest)
    if str(match.get("split")) != "train":
        raise PermissionError("Validation and test images are not served for relabeling.")
    path = Path(str(match.get("image") or "")).resolve()
    root = _SOURCES.resolve()
    if root not in path.parents or not path.is_file():
        raise FileNotFoundError(digest)
    return path
