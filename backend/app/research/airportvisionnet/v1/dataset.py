"""PyTorch dataset over a manifest the caller names.

The unified airport release is not opened unless that path is passed in.
``__init__`` reads the JSON manifest. Images are read in ``__getitem__``.
A missing supervision flag stays missing. A verified-empty box list is a
real negative. Quarantine boxes are ignore regions, not targets.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from app.research.airportvisionnet.v1.augment import AugmentConfig, apply_synchronized
from app.research.airportvisionnet.v1.batching import SupervisedSample, collate_samples
from app.research.airportvisionnet.v1.data_contract import FROZEN_TEST_SPLIT, from_unified_record, validate_groups
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, letterbox_params
from app.research.airportvisionnet.v1.resources import loader_settings
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, SOURCE_SUPERVISED_DETECTION


def write_ppm(path: Path, image: torch.Tensor) -> None:
    """Write a CHW float image as a binary PPM. Used by synthetic fixtures."""
    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("PPM writing expects a 3×H×W RGB tensor.")
    _channels, height, width = image.shape
    pixels = (image.detach().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(pixels.reshape(-1).tolist()))


def read_ppm(path: Path) -> torch.Tensor:
    raw = path.read_bytes()
    header, _, pixel_start = raw.partition(b"\n")
    if header != b"P6":
        raise ValueError(f"{path} is not a binary PPM.")
    size_line, _, rest = pixel_start.partition(b"\n")
    max_line, _, pixels = rest.partition(b"\n")
    if max_line != b"255":
        raise ValueError("Only 8-bit PPM files are read.")
    width, height = (int(part) for part in size_line.split())
    values = torch.tensor(list(pixels), dtype=torch.uint8)
    if values.numel() != width * height * 3:
        raise ValueError(f"{path} has {values.numel()} pixel bytes.")
    return values.reshape(height, width, 3).permute(2, 0, 1).contiguous().float() / 255.0


def load_image(path: Path) -> torch.Tensor:
    if path.suffix.lower() == ".ppm":
        return read_ppm(path)
    if path.suffix.lower() == ".pt":
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{path} does not contain an image tensor.")
        return tensor.float()
    raise ValueError(f"Unsupported image type {path.suffix}. Synthetic fixtures use PPM.")


def letterbox_image(image: torch.Tensor, size: int) -> tuple[torch.Tensor, object]:
    frame = letterbox_params(int(image.shape[-1]), int(image.shape[-2]), size)
    resized = F.interpolate(image.unsqueeze(0), size=(frame.resized_height, frame.resized_width), mode="bilinear", align_corners=True)[0]
    canvas = image.new_zeros(image.shape[0], size, size)
    canvas[:, frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized
    return canvas, frame


def _xyxy(box: dict[str, object], width: int, height: int) -> torch.Tensor:
    box_width = float(box["width"]) * width
    box_height = float(box["height"]) * height
    cx = float(box["cx"]) * width
    cy = float(box["cy"]) * height
    return torch.tensor([cx - box_width / 2, cy - box_height / 2, cx + box_width / 2, cy + box_height / 2], dtype=torch.float32)


class AirportVisionDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        *,
        resolution: int = 64,
        purpose: str = "train",
        augment: AugmentConfig | None = None,
    ) -> None:
        self.path = Path(manifest_path)
        self.resolution = resolution
        self.purpose = purpose
        self.augment = augment
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        rows = list(payload["samples"])
        contracts = [from_unified_record(row) for row in rows]
        leaks = validate_groups(contracts)
        if not leaks["accepted"]:
            raise ValueError(f"The manifest leaks across splits: {leaks['leaks']}.")
        if split == FROZEN_TEST_SPLIT and purpose != "evaluate":
            raise ValueError("The test split cannot be loaded for training.")
        chosen = []
        for row, contract in zip(rows, contracts, strict=True):
            if contract.split != split:
                continue
            if purpose == "train" and contract.split == FROZEN_TEST_SPLIT:
                raise ValueError("A training dataset included the immutable test split.")
            chosen.append((row, contract))
        self.rows = chosen

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SupervisedSample:
        row, contract = self.rows[index]
        image_path = Path(str(row["image"]))
        if not image_path.is_absolute():
            image_path = self.path.parent / image_path
        image = load_image(image_path)
        canvas, frame = letterbox_image(image, self.resolution)
        boxes, labels = _supervised_boxes(row, contract, frame)
        ignore = _ignore_boxes(row, frame)
        mask = _load_mask(row, self.path.parent, frame, self.resolution)
        detection_on = contract.detection in {"available", "verified-empty"}
        segmentation_on = contract.segmentation == "available" and mask is not None
        sample = SupervisedSample(
            canvas,
            contract.source,
            contract.image_hash,
            boxes,
            labels,
            mask,
            TaskAvailability(detection_on, segmentation_on, contract.temporal == "sequence"),
            small_objects=int(((boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0) < 32 * 32).sum()) if boxes.numel() else 0,
        )
        if self.augment is not None:
            transformed = apply_synchronized(sample.image, sample.boxes, self.augment, mask=sample.mask)
            sample.image = transformed["image"]
            sample.boxes = transformed["boxes"]
            sample.mask = transformed["mask"]
        sample.ignore_boxes = ignore  # type: ignore[attr-defined]
        sample.frame_index = contract.frame_index  # type: ignore[attr-defined]
        sample.sequence_id = contract.sequence_id  # type: ignore[attr-defined]
        return sample


def _supervised_boxes(row: dict, contract, frame) -> tuple[torch.Tensor, torch.Tensor]:
    if contract.detection == "missing":
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)
    allowed = SOURCE_SUPERVISED_DETECTION.get(contract.source, frozenset())
    boxes = []
    labels = []
    for box in row.get("detection_boxes") or []:
        class_id = box.get("classId")
        if class_id is None or int(class_id) not in allowed:
            continue
        compact = CANONICAL_TO_DETECTION.get(int(class_id))
        if compact is None:
            continue
        boxes.append(apply_letterbox(_xyxy(box, contract.width, contract.height).view(1, 4), frame)[0])
        labels.append(compact)
    if not boxes:
        return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)
    return torch.stack(boxes), torch.tensor(labels, dtype=torch.long)


def _ignore_boxes(row: dict, frame) -> torch.Tensor:
    width = int(row["width"])
    height = int(row["height"])
    boxes = [_xyxy(box, width, height) for box in row.get("quarantined_boxes") or [] if "cx" in box]
    if not boxes:
        return torch.zeros((0, 4))
    return apply_letterbox(torch.stack(boxes), frame)


def _load_mask(row: dict, root: Path, frame, resolution: int) -> torch.Tensor | None:
    if row.get("segmentation_supervision") != "available" or not row.get("mask"):
        return None
    mask_path = Path(str(row["mask"]))
    if not mask_path.is_absolute():
        mask_path = root / mask_path
    if mask_path.suffix.lower() == ".pt":
        mask = torch.load(mask_path, map_location="cpu", weights_only=True).long()
    else:
        return None
    resized = F.interpolate(mask.view(1, 1, *mask.shape[-2:]).float(), size=(frame.resized_height, frame.resized_width), mode="nearest")[0, 0].long()
    canvas = torch.full((resolution, resolution), 255, dtype=torch.long)
    canvas[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized
    return canvas


def build_loader(dataset: Dataset, *, batch_size: int, workers: int | None = None, pin_memory: bool | None = None) -> DataLoader:
    settings = loader_settings(workers)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(settings["workers"]),
        pin_memory=bool(settings["pin_memory"] if pin_memory is None else pin_memory),
        collate_fn=collate_samples,
    )


def move_images(batch: dict[str, object], device: torch.device | str, *, non_blocking: bool = False) -> torch.Tensor:
    images = batch["images"]
    assert isinstance(images, torch.Tensor)
    return images.to(device, non_blocking=non_blocking)
