"""Task-aware collation and a deterministic sampler.

Availability is stored on each sample. A mixed batch does not invent a mask
or a box list for a sample that does not have that task.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.objectives import TaskAvailability


@dataclass
class SupervisedSample:
    image: torch.Tensor
    source: str
    image_hash: str
    boxes: torch.Tensor
    labels: torch.Tensor
    mask: torch.Tensor | None
    availability: TaskAvailability
    small_objects: int = 0
    original_size: tuple[int, int] = (0, 0)
    canvas_size: tuple[int, int] = (0, 0)
    ignore_boxes: torch.Tensor | None = None
    class_supervision: torch.Tensor | None = None
    letterbox: object | None = None
    camera_id: str | None = None
    sequence_id: str | None = None
    timestamp: float | None = None
    coordinate_system: str = "canvas"
    padding_mask: torch.Tensor | None = None
    zoom_attempts: int = 0
    zoom_accepted: int = 0
    aircraft_guard_refusals: int = 0
    truncated_ignore: int = 0


def collate_samples(samples: list[SupervisedSample]) -> dict[str, object]:
    if not samples:
        raise ValueError("A batch needs at least one sample.")
    shapes = {tuple(sample.image.shape) for sample in samples}
    if len(shapes) != 1:
        raise ValueError("Samples in one batch must share a tensor shape. Letterbox them first.")
    supervision = [sample.class_supervision for sample in samples]
    stacked_supervision = None
    if all(item is not None for item in supervision):
        stacked_supervision = torch.stack([item for item in supervision if item is not None])
    padding = [sample.padding_mask for sample in samples]
    stacked_padding = torch.stack(padding) if all(item is not None for item in padding) else padding
    return {
        "images": torch.stack([sample.image for sample in samples]),
        "boxes": [sample.boxes for sample in samples],
        "labels": [sample.labels for sample in samples],
        "masks": [sample.mask for sample in samples],
        "availability": [sample.availability for sample in samples],
        "sources": [sample.source for sample in samples],
        "hashes": [sample.image_hash for sample in samples],
        "ignore_boxes": [sample.ignore_boxes if sample.ignore_boxes is not None else torch.zeros((0, 4)) for sample in samples],
        "class_supervision": stacked_supervision,
        "original_sizes": [sample.original_size for sample in samples],
        "canvas_sizes": [sample.canvas_size for sample in samples],
        "letterboxes": [sample.letterbox for sample in samples],
        "camera_ids": [sample.camera_id for sample in samples],
        "sequence_ids": [sample.sequence_id for sample in samples],
        "timestamps": [sample.timestamp for sample in samples],
        "coordinate_system": [sample.coordinate_system for sample in samples],
        "padding_masks": stacked_padding,
        "zoom_attempts": int(sum(sample.zoom_attempts for sample in samples)),
        "zoom_accepted": int(sum(sample.zoom_accepted for sample in samples)),
        "aircraft_guard_refusals": int(sum(sample.aircraft_guard_refusals for sample in samples)),
        "truncated_ignore": int(sum(sample.truncated_ignore for sample in samples)),
    }


def move_batch(batch: dict[str, object], device: torch.device | str, *, non_blocking: bool = False) -> dict[str, object]:
    """Move tensor fields. Strings, sizes, and letterbox records stay on the host."""
    if "images" not in batch:
        return batch
    moved = dict(batch)
    images = moved["images"]
    if isinstance(images, torch.Tensor):
        moved["images"] = images.to(device, non_blocking=non_blocking)
    for key in ("boxes", "labels", "masks", "ignore_boxes"):
        values = moved.get(key)
        if not isinstance(values, list):
            continue
        moved[key] = [_move_optional(item, device, non_blocking=non_blocking) for item in values]
    supervision = moved.get("class_supervision")
    if isinstance(supervision, torch.Tensor):
        moved["class_supervision"] = supervision.to(device, non_blocking=non_blocking)
    padding = moved.get("padding_masks")
    if isinstance(padding, torch.Tensor):
        moved["padding_masks"] = padding.to(device, non_blocking=non_blocking)
    return moved


def _move_optional(value: object, device: torch.device | str, *, non_blocking: bool) -> object:
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=non_blocking)
    return value


def validate_batch(batch: dict[str, object]) -> None:
    """Fail when a tensor field has the wrong rank, dtype, or device."""
    images = batch.get("images")
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3 or images.dtype != torch.float32:
        raise ValueError("Batch images must be a float32 NCHW tensor with three channels.")
    boxes = batch.get("boxes")
    labels = batch.get("labels")
    if not isinstance(boxes, list) or not isinstance(labels, list) or len(boxes) != images.shape[0] or len(labels) != images.shape[0]:
        raise ValueError("Boxes and labels must be one list entry per image.")
    for box, label in zip(boxes, labels, strict=True):
        if not isinstance(box, torch.Tensor) or box.ndim != 2 or box.shape[-1] != 4 or box.dtype != torch.float32:
            raise ValueError("Each box tensor is float32 xyxy with shape (N, 4).")
        if not isinstance(label, torch.Tensor) or label.dtype != torch.long or label.ndim != 1:
            raise ValueError("Each label tensor is a 1-D long tensor.")
        if box.device != images.device or label.device != images.device:
            raise ValueError("Boxes and labels must be on the same device as the images.")
        if int(box.shape[0]) != int(label.shape[0]):
            raise ValueError("A sample has a different number of boxes and labels.")
    masks = batch.get("masks")
    if isinstance(masks, list):
        for mask in masks:
            if mask is None:
                continue
            if not isinstance(mask, torch.Tensor) or mask.dtype != torch.long:
                raise ValueError("Segmentation masks stay integer class ids. They are not normalized as image intensities.")
            if mask.device != images.device:
                raise ValueError("A segmentation mask is on a different device from the image.")
    supervision = batch.get("class_supervision")
    if isinstance(supervision, torch.Tensor):
        if supervision.dtype != torch.bool or supervision.ndim != 2 or supervision.shape[0] != images.shape[0]:
            raise ValueError("Class supervision is a boolean matrix with one row per image.")
        if supervision.device != images.device:
            raise ValueError("Class supervision is on a different device from the image.")


def supervised_indices(batch: dict[str, object], task: str) -> list[int]:
    flags = batch["availability"]
    assert isinstance(flags, list)
    selected = []
    for index, flag in enumerate(flags):
        assert isinstance(flag, TaskAvailability)
        if getattr(flag, task):
            selected.append(index)
    return selected


def sample_order(samples: list[SupervisedSample], seed: int, *, balance_sources: bool = True) -> list[int]:
    """Reproducible order. A rare source is not copied more than once."""
    generator = torch.Generator().manual_seed(seed)
    order = sorted(range(len(samples)), key=lambda index: samples[index].image_hash)
    if not balance_sources:
        permutation = torch.randperm(len(order), generator=generator).tolist()
        return [order[index] for index in permutation]
    groups: dict[str, list[int]] = {}
    for index in order:
        groups.setdefault(samples[index].source, []).append(index)
    names = sorted(groups)
    cursor = {name: 0 for name in names}
    mixed: list[int] = []
    remaining = sum(len(group) for group in groups.values())
    while remaining:
        for name in names:
            group = groups[name]
            if cursor[name] < len(group):
                mixed.append(group[cursor[name]])
                cursor[name] += 1
                remaining -= 1
    extras = [index for index in mixed if samples[index].small_objects > 0]
    seen: set[str] = set()
    for index in extras:
        digest = samples[index].image_hash
        if digest in seen:
            continue
        seen.add(digest)
        mixed.append(index)
    return mixed
