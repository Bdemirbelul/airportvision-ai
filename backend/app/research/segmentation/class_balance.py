"""Class weights and image sampling weights for AeroScapes training.

Frequencies come from the training split only. Validation and test masks are
not read. Ignore-index pixels are not part of the counts passed in.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from app.research.segmentation.io import read_unchanged


def class_weights_from_counts(counts: np.ndarray) -> np.ndarray:
    """ENet-style weights, scaled so their mean is 1.

    ``weight = 1 / log(1.02 + frequency)``. A rare class receives a larger
    weight than a common class. The mean scaling keeps the loss near the
    magnitude of unweighted cross-entropy.
    """

    totals = np.asarray(counts, dtype=np.float64)
    if totals.ndim != 1 or totals.sum() <= 0:
        raise ValueError("Class counts must be a non-empty frequency vector.")
    frequency = totals / totals.sum()
    raw = 1.0 / np.log(1.02 + frequency)
    return (raw / raw.mean()).astype(np.float64)


def image_sampling_weights(presence: np.ndarray, class_weights: np.ndarray) -> np.ndarray:
    """Weight each image by its rarest present class.

    ``presence`` is ``(images, classes)`` with 1 where the class occurs.
    An image with no counted class keeps weight 1.
    """

    present = np.asarray(presence, dtype=np.float64)
    weights = np.asarray(class_weights, dtype=np.float64)
    masked = np.where(present > 0, weights.reshape(1, -1), 0.0)
    sampled = masked.max(axis=1)
    sampled[sampled <= 0] = 1.0
    return sampled


def write_training_statistics(
    dataset_dir: Path,
    destination: Path,
    *,
    image_size: int,
    num_classes: int,
    ignore_index: int,
) -> dict[str, object]:
    """Count training-split labels at the training resolution and save weights."""

    header = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    rows = []
    for line in (dataset_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") == "written" and row.get("split") == "train":
            rows.append(row)
    counts = np.zeros(num_classes, dtype=np.int64)
    presence = np.zeros((len(rows), num_classes), dtype=np.uint8)
    ignore_pixels = 0
    for index, row in enumerate(rows):
        mask_path = Path(str(row["mask"]))
        if not mask_path.is_file():
            mask_path = dataset_dir / str(row["mask"])
        mask = read_unchanged(mask_path)
        if mask is None or mask.ndim != 2:
            raise ValueError(f"Training mask {row.get('sampleId')} is not a single-channel image.")
        ignore_pixels += int((mask == ignore_index).sum())
        labels = torch.from_numpy(np.ascontiguousarray(mask))
        if image_size > 0 and labels.shape[-2:] != (image_size, image_size):
            labels = F.interpolate(labels[None, None].float(), size=(image_size, image_size), mode="nearest")
            labels = labels.squeeze(0).squeeze(0).round().to(dtype=torch.long)
        else:
            labels = labels.to(dtype=torch.long)
        flat = labels.reshape(-1)
        valid = flat[(flat >= 0) & (flat < num_classes)]
        histogram = torch.bincount(valid, minlength=num_classes).cpu().numpy()
        counts += histogram
        presence[index] = histogram > 0
    weights = class_weights_from_counts(counts)
    sampled = image_sampling_weights(presence, weights)
    names = [str(name) for name in header.get("classNames") or []]
    payload = {
        "datasetId": header.get("datasetId"),
        "split": "train",
        "imageSize": image_size,
        "ignoreIndex": ignore_index,
        "ignorePixels": ignore_pixels,
        "formula": "weight = 1 / log(1.02 + frequency), then divided by the mean weight",
        "classNames": names,
        "counts": counts.tolist(),
        "frequency": (counts / counts.sum()).astype(float).tolist(),
        "classWeights": weights.tolist(),
        "imageWeights": sampled.tolist(),
        "sampleIds": [str(row["sampleId"]) for row in rows],
        "validationUsed": False,
        "testUsed": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
