"""PyTorch samples for a future AirportVisionNet experiment.

This loader does not train. A sample with detection supervision absent returns
no detection target. An empty box list is returned only when supervision is
available and the image was verified empty.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from app.research.unified import IGNORE_INDEX


class UnifiedDataError(ValueError):
    """A sample cannot be read as declared."""


class UnifiedDataset(Dataset):
    def __init__(self, samples: list[dict], root: Path, flip: bool = False) -> None:
        self.samples = samples
        self.root = Path(root)
        self.flip = flip

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | int | str]:
        sample = self.samples[index]
        image = _read_image(self.root / str(sample["image"]))
        height, width = image.shape[:2]
        if int(sample.get("width") or width) != width or int(sample.get("height") or height) != height:
            raise UnifiedDataError(f"{sample.get('sample_id')} dimensions do not match the image.")
        mask = None
        if sample.get("segmentation_supervision") == "available":
            mask_path = sample.get("mask")
            if not mask_path:
                raise UnifiedDataError(f"{sample.get('sample_id')} claims a mask and does not name one.")
            mask = _read_mask(self.root / str(mask_path), width, height)
        boxes = _boxes(sample, width, height)
        if self.flip:
            image = np.ascontiguousarray(image[:, ::-1])
            if mask is not None:
                mask = np.ascontiguousarray(mask[:, ::-1])
            boxes = [(1 - cx, cy, box_width, box_height) for cx, cy, box_width, box_height in boxes]
        detection_on = sample.get("detection_supervision") == "available"
        segmentation_on = sample.get("segmentation_supervision") == "available"
        tensor = torch.from_numpy(np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))).float() / 255
        if mask is None:
            mask_tensor = torch.full((height, width), IGNORE_INDEX, dtype=torch.long)
        else:
            mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).long()
        box_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        return {
            "image": tensor,
            "boxes": box_tensor,
            "mask": mask_tensor,
            "m_det": torch.tensor(1 if detection_on else 0, dtype=torch.int64),
            "m_seg": torch.tensor(1 if segmentation_on else 0, dtype=torch.int64),
            "ignore_index": IGNORE_INDEX,
            "sample_id": str(sample.get("sample_id") or index),
        }


def flip_pair(image: np.ndarray, mask: np.ndarray, boxes: list[tuple[float, float, float, float]]):
    """Flip an image, its mask, and normalized boxes together."""
    flipped_boxes = [(1 - cx, cy, width, height) for cx, cy, width, height in boxes]
    return np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(mask[:, ::-1]), flipped_boxes


def _decode(path: Path, flag: int) -> np.ndarray | None:
    import cv2

    if not path.is_file():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flag)


def _read_image(path: Path) -> np.ndarray:
    import cv2

    image = _decode(path, cv2.IMREAD_COLOR)
    if image is None:
        raise UnifiedDataError(f"Image could not be read: {path.name}")
    return image


def _read_mask(path: Path, width: int, height: int) -> np.ndarray:
    import cv2

    mask = _decode(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise UnifiedDataError(f"Mask could not be read: {path.name}")
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.shape != (height, width):
        raise UnifiedDataError("Mask dimensions do not match the image.")
    return mask


def _boxes(sample: dict, width: int, height: int) -> list[tuple[float, float, float, float]]:
    if sample.get("detection_supervision") != "available":
        if sample.get("detection_boxes"):
            raise UnifiedDataError(f"{sample.get('sample_id')} has boxes without detection supervision.")
        return []
    found = []
    for box in sample.get("detection_boxes") or []:
        cx = float(box["cx"])
        cy = float(box["cy"])
        box_width = float(box["width"])
        box_height = float(box["height"])
        if min(cx, cy, box_width, box_height) <= 0 or max(cx, cy, box_width, box_height) > 1:
            raise UnifiedDataError(f"{sample.get('sample_id')} has a box outside 0 to 1.")
        if (cx - box_width / 2) * width < -1 or (cy - box_height / 2) * height < -1:
            raise UnifiedDataError(f"{sample.get('sample_id')} has a box outside the image.")
        found.append((cx, cy, box_width, box_height))
    return found
