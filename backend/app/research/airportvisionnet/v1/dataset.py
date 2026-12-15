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

from app.research.airportvisionnet.v1.augment import AugmentConfig, apply_synchronized, transform_boxes
from app.research.airportvisionnet.v1.batching import SupervisedSample, collate_samples
from app.research.airportvisionnet.v1.data_contract import FROZEN_TEST_SPLIT, from_unified_record, validate_groups
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, letterbox_params, pad_rectangles
from app.research.airportvisionnet.v1.resources import loader_settings
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

RASTER_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
IMAGE_SUFFIXES = RASTER_SUFFIXES | frozenset({".ppm", ".pt"})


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
    """Read one RGB image as a float32 CHW tensor in ``[0, 1]``.

    JPEG and PNG pixels are oriented with the EXIF orientation tag before the
    tensor is returned. Annotations use that oriented grid. A manifest whose
    width and height still describe the unrotated file is rejected by the
    dataset, rather than being paired with a rotated tensor.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Image file is missing: {path}")
    suffix = path.suffix.lower()
    if suffix == ".ppm":
        return read_ppm(path)
    if suffix == ".pt":
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{path} does not contain an image tensor.")
        return tensor.float()
    if suffix in RASTER_SUFFIXES:
        return _decode_raster(path)
    raise ValueError(f"Unsupported image type {suffix}. Supported types are JPEG, PNG, PPM, and tensor fixtures.")


def load_categorical_mask(path: Path) -> torch.Tensor:
    """Read a palette or grayscale mask as integer class ids. RGB masks are refused."""
    if not path.is_file():
        raise FileNotFoundError(f"Mask file is missing: {path}")
    if path.suffix.lower() == ".pt":
        mask = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(mask, torch.Tensor):
            raise ValueError(f"{path} does not contain a mask tensor.")
        return mask.long()
    if path.suffix.lower() != ".png":
        raise ValueError(f"Segmentation masks are PNG or tensor files. {path.suffix} is not a mask format.")
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise RuntimeError("PNG masks need Pillow, which is part of the training environment.") from error
    try:
        with Image.open(path) as image:
            if image.mode in {"RGB", "RGBA"}:
                raise ValueError(f"{path} is an RGB mask. Class ids are not recovered by treating color channels as intensities.")
            oriented = ImageOps.exif_transpose(image)
            values = torch.from_numpy(_numpy_array(oriented if oriented is not None else image).copy()).long()
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"{path} could not be decoded as a categorical mask.") from error
    if values.ndim != 2:
        raise ValueError(f"{path} decoded to shape {tuple(values.shape)}. A mask is a single integer plane.")
    return values


def _decode_raster(path: Path) -> torch.Tensor:
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise RuntimeError("JPEG and PNG loading need Pillow, which is part of the training environment.") from error
    try:
        with Image.open(path) as image:
            oriented = ImageOps.exif_transpose(image)
            current = oriented if oriented is not None else image
            if current.mode == "RGBA":
                current = current.convert("RGB")
            elif current.mode == "L":
                current = current.convert("RGB")
            elif current.mode != "RGB":
                current = current.convert("RGB")
            array = _numpy_array(current)
    except Exception as error:
        raise ValueError(f"{path} could not be decoded as an RGB image.") from error
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"{path} decoded to shape {tuple(array.shape)}. Expected an RGB image.")
    return torch.from_numpy(array.copy()).permute(2, 0, 1).contiguous().float() / 255.0


def _numpy_array(image: object):
    import numpy

    return numpy.ascontiguousarray(numpy.asarray(image))


def letterbox_image(image: torch.Tensor, size: int, *, align_corners: bool = False) -> tuple[torch.Tensor, object]:
    """Resize into the canvas with the same scale the box transform uses.

    ``align_corners=False`` samples pixel areas by ``resized / source``, which
    is the scale in ``apply_letterbox``. Campaigns A, B1, and B3 resampled with
    ``align_corners=True``, whose scale is ``(source - 1) / (resized - 1)``.
    Pass ``align_corners=True`` only to reproduce those historical pixels.
    """
    frame = letterbox_params(int(image.shape[-1]), int(image.shape[-2]), size)
    resized = F.interpolate(
        image.unsqueeze(0),
        size=(frame.resized_height, frame.resized_width),
        mode="bilinear",
        align_corners=align_corners,
    )[0]
    canvas = image.new_zeros(image.shape[0], size, size)
    canvas[:, frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized
    return canvas, frame


def _xyxy(box: dict[str, object], width: int, height: int) -> torch.Tensor:
    """Convert one box whose format is declared or is the unified cxcywh schema.

    ``xyxy-absolute`` and ``polygon`` are accepted only when ``box_format`` says so.
    A box that mixes those keys without a format is rejected.
    """
    declared = box.get("box_format")
    if declared is None and "cx" in box and "width" in box and "height" in box:
        declared = "normalized-cxcywh"
    if declared in {"normalized-cxcywh", "yolo"}:
        box_width = float(box["width"]) * width
        box_height = float(box["height"]) * height
        cx = float(box["cx"]) * width
        cy = float(box["cy"]) * height
        return torch.tensor([cx - box_width / 2, cy - box_height / 2, cx + box_width / 2, cy + box_height / 2], dtype=torch.float32)
    if declared == "xyxy-absolute":
        return torch.tensor([float(box["x1"]), float(box["y1"]), float(box["x2"]), float(box["y2"])], dtype=torch.float32)
    if declared == "polygon":
        points = box.get("polygon")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError("A polygon annotation needs at least three points.")
        xs = [float(point[0]) for point in points]
        ys = [float(point[1]) for point in points]
        return torch.tensor([min(xs), min(ys), max(xs), max(ys)], dtype=torch.float32)
    raise ValueError(f"Unknown box format {declared!r}. Refusing to guess an annotation layout.")


def class_supervision_vector(source: str, detection_state: str, num_classes: int | None = None) -> torch.Tensor:
    """Boolean mask ``M(c)``. Missing detection leaves every class unsupervised."""
    width = len(DETECTION_CLASSES) if num_classes is None else num_classes
    mask = torch.zeros(width, dtype=torch.bool)
    if detection_state not in {"available", "verified-empty"}:
        return mask
    for canonical in SOURCE_SUPERVISED_DETECTION.get(source, frozenset()):
        compact = CANONICAL_TO_DETECTION.get(int(canonical))
        if compact is not None and compact < width:
            mask[compact] = True
    return mask


class AirportVisionDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        *,
        resolution: int = 64,
        purpose: str = "train",
        augment: AugmentConfig | None = None,
        augment_policy: object | None = None,
        seed: int = 4101,
        preserve_sequences: bool = False,
    ) -> None:
        self.path = Path(manifest_path)
        self.resolution = resolution
        self.purpose = purpose
        self.augment = augment
        self.augment_policy = augment_policy
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self.preserve_sequences = preserve_sequences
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
        from app.research.airportvisionnet.v1.fingerprint import content_fingerprint

        self.fingerprint = content_fingerprint(payload)

    def set_resolution(self, resolution: int) -> None:
        """Letterbox the next sample at ``resolution``. Annotations use the same canvas.

        The training schedule calls this before the next ``__getitem__``.
        Official evaluation resolutions stay in ``SUPPORTED_RESOLUTIONS``.
        800 is accepted here because the v1.1 training schedule uses it.
        """
        from app.research.airportvisionnet.v1.schedule import TRAINING_CANVASES

        canvas = int(resolution)
        if canvas not in TRAINING_CANVASES:
            raise ValueError(
                f"Training canvas {canvas} is outside {TRAINING_CANVASES}. "
                "1280 stays an evaluation resolution and is not part of the v1.1 schedule."
            )
        self.resolution = canvas
        policy = self.augment_policy
        if policy is not None and hasattr(policy, "canvas_size"):
            policy.canvas_size = canvas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_cursor(self, cursor: int) -> None:
        if int(cursor) < 0:
            raise ValueError("The dataset cursor cannot be negative.")
        self.cursor = int(cursor)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SupervisedSample:
        row, contract = self.rows[index]
        image_path = Path(str(row["image"]))
        if not image_path.is_absolute():
            image_path = self.path.parent / image_path
        image = load_image(image_path)
        if tuple(image.shape[-2:]) != (contract.height, contract.width):
            raise ValueError(
                f"{image_path.name} decoded to {tuple(image.shape[-2:])} after EXIF orientation, "
                f"but the manifest records height={contract.height} width={contract.width}. "
                "Boxes stay on the oriented pixel grid, so the two sizes must match."
            )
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
            original_size=(contract.height, contract.width),
            canvas_size=(self.resolution, self.resolution),
            ignore_boxes=ignore,
            class_supervision=class_supervision_vector(contract.source, contract.detection),
            letterbox=frame,
            camera_id=None if row.get("camera_id") is None else str(row.get("camera_id")),
            sequence_id=contract.sequence_id,
            timestamp=contract.timestamp,
            coordinate_system="canvas",
            padding_mask=_padding_mask(frame, self.resolution),
        )
        config = self.augment
        if self.augment_policy is not None and self.purpose == "train":
            from app.research.airportvisionnet.v1.sampling import resolve_augment

            config = resolve_augment(self.augment_policy, index, self.epoch, self.seed, boxes, labels)
            sample.zoom_attempts = int(config.zoom_attempts)
            sample.zoom_accepted = int(config.zoom_accepted)
            sample.aircraft_guard_refusals = int(config.aircraft_guard_refusals)
        if config is not None:
            padding = None if sample.padding_mask is None else sample.padding_mask.float()
            transformed = apply_synchronized(sample.image, sample.boxes, config, mask=sample.mask, valid_mask=padding)
            sample.image = transformed["image"]
            sample.boxes = transformed["boxes"]
            keep = transformed["box_keep"]
            if isinstance(keep, torch.Tensor):
                sample.labels = sample.labels[keep.to(device=sample.labels.device)]
            sample.mask = transformed["mask"]
            from app.research.airportvisionnet.v1.augment import synthesized_ignore

            sample.ignore_boxes = transform_boxes(ignore, config, self.resolution, self.resolution)
            extra = [sample.ignore_boxes, synthesized_ignore(self.resolution, self.resolution, config.scale, config.translation_xy)]
            truncated = transformed.get("truncated_boxes")
            if isinstance(truncated, torch.Tensor) and truncated.numel():
                extra.append(truncated)
                sample.truncated_ignore = int(truncated.shape[0])
            sample.ignore_boxes = torch.cat(extra, dim=0)
            if transformed["valid_mask"] is not None:
                sample.padding_mask = transformed["valid_mask"] > 0.5
            if config.horizontal_flip or config.scale != 1.0 or config.translation_xy != (0.0, 0.0):
                sample.coordinate_system = "canvas-augmented"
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
    boxes = []
    for box in row.get("quarantined_boxes") or []:
        if "cx" in box or "box_format" in box or "polygon" in box:
            boxes.append(_xyxy(box, width, height))
    pads = pad_rectangles(frame)
    if not boxes:
        return pads
    return torch.cat((apply_letterbox(torch.stack(boxes), frame), pads), dim=0)


def _padding_mask(frame, resolution: int) -> torch.Tensor:
    mask = torch.zeros(resolution, resolution, dtype=torch.bool)
    content = torch.ones(frame.resized_height, frame.resized_width, dtype=torch.bool)
    mask[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = content
    return ~mask


def _load_mask(row: dict, root: Path, frame, resolution: int) -> torch.Tensor | None:
    if row.get("segmentation_supervision") != "available" or not row.get("mask"):
        return None
    mask_path = Path(str(row["mask"]))
    if not mask_path.is_absolute():
        mask_path = root / mask_path
    if mask_path.suffix.lower() not in {".pt", ".png"}:
        raise ValueError(f"Unsupported mask type {mask_path.suffix}. Masks are PNG or tensor files.")
    mask = load_categorical_mask(mask_path)
    resized = F.interpolate(mask.view(1, 1, *mask.shape[-2:]).float(), size=(frame.resized_height, frame.resized_width), mode="nearest")[0, 0].long()
    canvas = torch.full((resolution, resolution), 255, dtype=torch.long)
    canvas[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized
    return canvas


def build_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    workers: int | None = None,
    pin_memory: bool | None = None,
    sampler: str = "none",
    seed: int = 4101,
) -> DataLoader:
    settings = loader_settings(workers)
    batch_sampler = None
    if sampler == "epoch":
        from app.research.airportvisionnet.v1.sampling import EpochShuffleSampler

        batch_sampler = EpochShuffleSampler(dataset, seed, preserve_sequences=False)
    elif sampler == "sequence":
        from app.research.airportvisionnet.v1.sampling import EpochShuffleSampler

        batch_sampler = EpochShuffleSampler(dataset, seed, preserve_sequences=True)
    elif sampler == "class_balanced":
        from app.research.airportvisionnet.v1.sampling import ClassBalancedSampler

        batch_sampler = ClassBalancedSampler(dataset, seed)
    elif sampler in {"sequence_capped", "source_balanced"}:
        from app.research.airportvisionnet.v1.sampling import SequenceCappedSampler

        batch_sampler = SequenceCappedSampler(dataset, seed)
    elif sampler != "none":
        raise ValueError("Sampler must be none, epoch, sequence, class_balanced, sequence_capped, or source_balanced.")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=batch_sampler,
        num_workers=int(settings["workers"]),
        pin_memory=bool(settings["pin_memory"] if pin_memory is None else pin_memory),
        collate_fn=collate_samples,
    )


def move_images(batch: dict[str, object], device: torch.device | str, *, non_blocking: bool = False) -> torch.Tensor:
    images = batch["images"]
    assert isinstance(images, torch.Tensor)
    return images.to(device, non_blocking=non_blocking)
