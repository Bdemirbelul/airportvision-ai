"""Load verified detection records and letterbox them into network inputs.

Test split and ground:02 never enter a development loader.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from app.research.airportvisionnet.geometry import apply_letterbox, letterbox_params
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION
from app.research.unified import UNIFIED_RELEASE
from app.research.unified.accounting import representative_index

FROZEN_SEQUENCES = frozenset({"ground:02"})
_ROOT = Path(__file__).resolve().parents[3]


def load_manifest(path: Path | None = None) -> list[dict]:
    manifest_path = path or (_ROOT / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(payload["samples"])


def development_samples(samples: list[dict], split: str, *, representatives_only: bool) -> list[dict]:
    if split == "test":
        raise ValueError("The frozen test split cannot be loaded for development.")
    chosen = []
    for sample in samples:
        if sample.get("split") != split or sample.get("detection_supervision") != "available":
            continue
        if str(sample.get("sequence_id")) in FROZEN_SEQUENCES:
            raise ValueError(f"{sample['sequence_id']} is frozen and was present in {split}.")
        chosen.append(sample)
    if representatives_only:
        chosen, _mates = representative_index(chosen)
    return chosen


def training_memorization_samples(samples: list[dict], count: int) -> list[dict]:
    """One Ground Operations training file per stem, from sequences 03, 04, and 05."""
    pool = []
    for sample in development_samples(samples, "train", representatives_only=True):
        sequence = str(sample.get("sequence_id"))
        if sample.get("source") == "airport-ground-operations" and sequence in {"ground:03", "ground:04", "ground:05"}:
            pool.append(sample)
    pool.sort(key=lambda sample: str(sample["sha256"]))
    if len(pool) < count:
        raise RuntimeError(f"Only {len(pool)} memorization images are available.")
    return pool[:count]


def prepare_detection(sample: dict, size: int, device: torch.device) -> tuple[torch.Tensor, dict]:
    image = _decode(Path(str(sample["image"])))
    frame = letterbox_params(int(sample["width"]), int(sample["height"]), size)
    resized = cv2.resize(image, (frame.resized_width, frame.resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    canvas[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized
    tensor = torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).to(dtype=torch.float32, device=device) / 255.0
    boxes, labels = _boxes(sample, frame, supervised_only=True)
    ignored, _ignored_labels = _boxes(sample, frame, supervised_only=False)
    supervised_ids = SOURCE_SUPERVISED_DETECTION.get(str(sample["source"]), frozenset())
    supervised = torch.tensor([class_id in supervised_ids for class_id, _name in DETECTION_CLASSES], dtype=torch.bool, device=device)
    target = {
        "detection": True,
        "segmentation": False,
        "boxes": boxes.to(device),
        "labels": labels.to(device),
        "ignore_boxes": ignored.to(device),
        "supervised": supervised,
        "mask": torch.full((size, size), 255, dtype=torch.uint8, device=device),
    }
    return tensor, target


def _boxes(sample: dict, frame, *, supervised_only: bool) -> tuple[torch.Tensor, torch.Tensor]:
    source = sample["detection_boxes"] if supervised_only else sample.get("quarantined_boxes") or []
    boxes = []
    labels = []
    for box in source or []:
        width = float(box["width"]) * int(sample["width"])
        height = float(box["height"]) * int(sample["height"])
        cx = float(box["cx"]) * int(sample["width"])
        cy = float(box["cy"]) * int(sample["height"])
        xyxy = torch.tensor([[cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2]], dtype=torch.float32)
        moved = apply_letterbox(xyxy, frame)[0]
        if supervised_only:
            compact = CANONICAL_TO_DETECTION.get(int(box["classId"]))
            if compact is None:
                continue
            labels.append(compact)
        boxes.append(moved)
    if not boxes:
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)
    label_tensor = torch.tensor(labels, dtype=torch.long) if supervised_only else torch.zeros(len(boxes), dtype=torch.long)
    return torch.stack(boxes), label_tensor


def _decode(path: Path) -> np.ndarray:
    buffer = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not decode {path}.")
    return image
