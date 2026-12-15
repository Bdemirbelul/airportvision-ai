"""Train-split quarantine review. Val and test rows are not served.

Importing a review copies the manifest and appends only a human-verified
official box on a training row. The source file is not opened for writing.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_SOURCES = Path(__file__).resolve().parents[4] / "data" / "external" / "sources"
_OFFICIAL = {name: class_id for class_id, name in DETECTION_CLASSES}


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


def import_reviewed(manifest: dict[str, object], review: dict[str, object]) -> dict[str, object]:
    """Return a new manifest with one reviewed training frame applied.

    Validation and test samples are copied unchanged. Quarantine boxes stay
    in place. A practice canvas, an unverified box, or a class outside the
    official 18 is rejected.
    """
    if review.get("practice") is True or str(review.get("id") or "") == "practice":
        raise ValueError("A practice canvas cannot be imported.")
    annotator = str(review.get("annotatorId") or "").strip()
    if len(annotator) < 2:
        raise ValueError("Enter an annotator id before import.")
    status = str(review.get("status") or "")
    if status not in {"verified", "partial", "verified-empty"}:
        raise ValueError("Choose verified, verified-empty, partial, or rejected before import.")
    boxes = list(review.get("boxes") or [])
    if status == "verified-empty" and boxes:
        raise ValueError("Remove boxes before marking the frame verified-empty.")
    if status != "verified-empty" and not boxes:
        raise ValueError("A reviewed import needs at least one verified box.")
    accepted = []
    for box in boxes:
        if box.get("origin") != "human" or box.get("verified") is not True:
            raise ValueError("Verify each box. A suggestion is not ground truth.")
        name = str(box.get("className") or "")
        if name not in _OFFICIAL:
            raise ValueError(f"{name or 'unnamed'} is not an official detection class.")
        cx, cy, width, height = (float(box[key]) for key in ("cx", "cy", "width", "height"))
        if min(cx, cy, width, height) <= 0 or max(cx, cy, width, height) > 1:
            raise ValueError("A reviewed box is outside the frame.")
        accepted.append(
            {
                "className": name,
                "classId": _OFFICIAL[name],
                "cx": cx,
                "cy": cy,
                "width": width,
                "height": height,
                "origin": "human",
                "verification": "verified",
                "reviewer": annotator,
            }
        )
    samples = manifest.get("samples")
    if not isinstance(samples, list):
        raise ValueError("The manifest has no samples.")
    digest = str(review.get("id") or "")
    match = next((sample for sample in samples if str(sample.get("sha256") or "") == digest), None)
    if match is None:
        raise ValueError("That image is not in the training manifest.")
    if str(match.get("split")) != "train":
        raise PermissionError("Validation and test images are not changed by a review import.")
    frame_width = int(match.get("width") or 0)
    frame_height = int(match.get("height") or 0)
    for box in accepted:
        if frame_width and float(box["width"]) * frame_width < 2:
            raise ValueError("A reviewed box is under 2 pixels.")
        if frame_height and float(box["height"]) * frame_height < 2:
            raise ValueError("A reviewed box is under 2 pixels.")
    copied = json.loads(json.dumps(manifest))
    target = next(sample for sample in copied["samples"] if str(sample.get("sha256") or "") == digest)
    if status == "verified-empty":
        target["detection_boxes"] = []
        target["detection_supervision"] = "available"
        target["verification"] = "verified-empty"
    else:
        current = list(target.get("detection_boxes") or [])
        current.extend(accepted)
        target["detection_boxes"] = current
        target["detection_supervision"] = "available"
        known = set(target.get("known_detection_classes") or [])
        known.update(box["className"] for box in accepted)
        target["known_detection_classes"] = sorted(known)
        target["verification"] = "verified"
    target["quarantined_boxes"] = list(match.get("quarantined_boxes") or [])
    history = list(target.get("review_imports") or [])
    history.append({"annotatorId": annotator, "status": status, "acceptedBoxes": len(accepted)})
    target["review_imports"] = history
    locked = [
        sample
        for sample in copied["samples"]
        if str(sample.get("split")) in {"val", "test"}
    ]
    original_locked = [sample for sample in samples if str(sample.get("split")) in {"val", "test"}]
    if locked != original_locked:
        raise RuntimeError("The review import changed a locked split.")
    return {"manifest": copied, "accepted_boxes": len(accepted), "manifest_path_unchanged": True}


def write_successor(source: Path, destination: Path, review: dict[str, object]) -> dict[str, object]:
    """Write a successor manifest. The source file is only read."""
    if source.resolve() == destination.resolve():
        raise ValueError("The source manifest is not overwritten.")
    base_path = destination if destination.is_file() else source
    base = json.loads(base_path.read_text(encoding="utf-8"))
    result = import_reviewed(base, review)
    if result["accepted_boxes"] == 0:
        return {"written": False, "accepted_boxes": 0, "release": None}
    original = json.loads(source.read_text(encoding="utf-8"))
    original_locked = [sample for sample in original["samples"] if str(sample.get("split")) in {"val", "test"}]
    new_locked = [sample for sample in result["manifest"]["samples"] if str(sample.get("split")) in {"val", "test"}]
    if new_locked != original_locked:
        raise RuntimeError("The successor would change a locked split.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result["manifest"]), encoding="utf-8")
    return {"written": True, "accepted_boxes": result["accepted_boxes"], "release": destination.parent.name}
