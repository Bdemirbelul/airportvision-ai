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


def collate_samples(samples: list[SupervisedSample]) -> dict[str, object]:
    if not samples:
        raise ValueError("A batch needs at least one sample.")
    shapes = {tuple(sample.image.shape) for sample in samples}
    if len(shapes) != 1:
        raise ValueError("Samples in one batch must share a tensor shape. Letterbox them first.")
    return {
        "images": torch.stack([sample.image for sample in samples]),
        "boxes": [sample.boxes for sample in samples],
        "labels": [sample.labels for sample in samples],
        "masks": [sample.mask for sample in samples],
        "availability": [sample.availability for sample in samples],
        "sources": [sample.source for sample in samples],
        "hashes": [sample.image_hash for sample in samples],
    }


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
