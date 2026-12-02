"""PyTorch dataset interface. Constructing it does not train a model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.io import read_bgr, read_unchanged


class SemanticSegmentationDataset(Dataset):
    """Read one image and one mask per index.

    The default tensors are image float32 CHW in 0..1 and mask int64 HW.
    ``inspection_only`` allows a blocked export to be read. It does not permit training.
    """

    def __init__(
        self,
        dataset_dir: Path,
        *,
        split: str | None = None,
        transform=None,
        inspection_only: bool = False,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.transform = transform
        self.inspection_only = inspection_only
        header_path = self.dataset_dir / "dataset.json"
        samples_path = self.dataset_dir / "samples.jsonl"
        self.header = json.loads(header_path.read_text(encoding="utf-8"))
        if self.header.get("trainingBlocked") and not inspection_only:
            reasons = "; ".join(self.header.get("blockers") or [])
            raise SegmentationDataError(f"This dataset is blocked for training. {reasons}")
        rows = []
        for line in samples_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "written":
                continue
            if split is not None and row.get("split") != split:
                continue
            rows.append(row)
        if not rows:
            raise SegmentationDataError("The requested split has no written masks.")
        self.samples = rows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image_path = self._find_image(sample)
        mask_value = str(sample["mask"])
        mask_path = Path(mask_value)
        if not mask_path.is_file():
            mask_path = self.dataset_dir / mask_value
        image_bgr = read_bgr(image_path)
        mask = read_unchanged(mask_path)
        if image_bgr is None or mask is None:
            raise SegmentationDataError(f"Sample {sample['sampleId']} is missing an image or a mask.")
        if mask.ndim != 2:
            raise SegmentationDataError(f"Mask {sample['sampleId']} is not a single channel.")
        image = torch.from_numpy(image_bgr[:, :, ::-1].copy()).permute(2, 0, 1).contiguous().float() / 255.0
        labels = torch.from_numpy(mask.astype(np.int64, copy=False))
        if self.transform is not None:
            image, labels = self.transform(image, labels)
        if image.ndim != 3 or labels.ndim != 2 or image.shape[1:] != labels.shape:
            raise SegmentationDataError("The image and mask spatial sizes do not match after the transform.")
        return image, labels

    def _find_image(self, sample: dict) -> Path:
        direct = sample.get("image")
        if direct and Path(str(direct)).is_file():
            return Path(str(direct))
        roots = [Path(path) for path in self.header.get("sourceRoots") or []]
        name = str(sample["imageName"])
        sequence = str(sample["sequenceId"])
        for root in roots:
            if root.name == sequence and (root / name).is_file():
                return root / name
            if (root / sequence / name).is_file():
                return root / sequence / name
            if (root / name).is_file():
                return root / name
        raise SegmentationDataError(f"Source image {name} was not found for {sample['sampleId']}.")
