"""Deterministic manifest fingerprint.

The digest covers the canonical annotation metadata and the image hashes
already stored in the manifest. It does not read image bytes, so two files
with the same recorded hash and the same boxes match even if a pixel changed
without a hash update. A changed manifest at the same path produces a new
digest.
"""

from __future__ import annotations

import hashlib
import json

from app.research.unified import ONTOLOGY_VERSION


def content_fingerprint(payload: dict[str, object], *, class_mapping_version: str = ONTOLOGY_VERSION) -> str:
    samples = payload.get("samples")
    if not isinstance(samples, list):
        raise ValueError("A manifest fingerprint needs a samples list.")
    canonical = []
    for row in samples:
        if not isinstance(row, dict):
            raise ValueError("Each manifest sample must be an object.")
        boxes = row.get("detection_boxes") or []
        classes: list[int] = []
        if isinstance(boxes, list):
            for box in boxes:
                if isinstance(box, dict) and box.get("classId") is not None:
                    classes.append(int(box["classId"]))
        canonical.append(
            {
                "camera": row.get("camera_id"),
                "classes": sorted(classes),
                "detection": row.get("detection_supervision"),
                "frame": row.get("frame_index"),
                "id": row.get("sample_id") or row.get("sha256") or row.get("image"),
                "segmentation": row.get("segmentation_supervision"),
                "sequence": row.get("sequence_id"),
                "sha256": row.get("sha256"),
                "source": row.get("source"),
                "split": row.get("split"),
                "timestamp": row.get("timestamp"),
            }
        )
    canonical.sort(key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")))
    body = {
        "class_mapping_version": class_mapping_version,
        "samples": canonical,
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
