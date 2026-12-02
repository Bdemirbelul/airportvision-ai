"""Identity of the frozen YOLO11m 960 research baseline.

Loading the network is optional. The HTTP report reads the checkpoint hash and
the versioned JSON. It does not replace the production runtime.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from app.config import Settings

BASELINE_ID = "yolo11m-960-v1"
BASELINE_FILE = "yolo11m-960.json"
WEIGHTS_NAME = "yolo11m.pt"
IMAGE_SIZE = 960
CONFIDENCE = 0.20
NMS_IOU = 0.50
MAX_DETECTIONS = 300


def repository_root() -> Path:
    return Path(__file__).resolve().parents[4]


def baseline_path() -> Path:
    return repository_root() / "docs" / "research" / "baselines" / BASELINE_FILE


def checkpoint_file(settings: Settings) -> Path:
    return settings.models_path / WEIGHTS_NAME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_identity(settings: Settings) -> dict[str, object]:
    path = checkpoint_file(settings)
    if not path.is_file():
        return {"present": False, "path": str(path), "sha256": None, "bytes": None}
    return {
        "present": True,
        "path": str(path),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "weights": WEIGHTS_NAME,
    }


def frozen_record() -> dict[str, object] | None:
    path = baseline_path()
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("The frozen baseline file is not an object.")
    return payload


def baseline_report(settings: Settings) -> dict[str, object]:
    """Compare the weight file with the versioned record. Do not invent latency."""
    identity = checkpoint_identity(settings)
    frozen = frozen_record()
    match = False
    if frozen and identity.get("sha256") and frozen.get("sha256") == identity["sha256"]:
        match = True
    return {
        "baselineId": BASELINE_ID,
        "role": "research-baseline",
        "customTrained": False,
        "productionRuntimeUnchanged": True,
        "checkpoint": identity,
        "frozen": frozen,
        "identityMatchesFrozenRecord": match,
        "configuration": {
            "weights": WEIGHTS_NAME,
            "imageSize": IMAGE_SIZE,
            "confidence": CONFIDENCE,
            "nmsIou": NMS_IOU,
            "maxDetections": MAX_DETECTIONS,
            "architecture": "YOLO11m",
        },
        "note": (
            "YOLO11m is the frozen research baseline and the current production detector. "
            "It is not AirportVisionNet and it is not described as custom-trained."
        ),
    }


def write_measurement(payload: dict[str, object]) -> Path:
    path = baseline_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path
