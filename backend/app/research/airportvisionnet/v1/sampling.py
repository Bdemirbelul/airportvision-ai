"""Epoch-seeded shuffle and sequence order.

A temporal stage keeps frames in timestamp order inside each sequence.
Independent images use a shuffle seeded by ``seed + epoch``. The loader is
rebuilt at the start of an epoch, which is the reproducible boundary.
A mid-epoch DataLoader cursor is not stored.
"""

from __future__ import annotations

from torch.utils.data import Sampler

from app.research.airportvisionnet.v1.augment import AugmentConfig


def resolve_augment(policy: "AugmentPolicy", index: int, epoch: int, seed: int) -> AugmentConfig:
    """One reproducible geometric draw. Photometric settings stay at identity."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch) * 1_000_003 + int(index))
    flip = bool(torch.rand(1, generator=generator).item() < policy.horizontal_flip_probability)
    return AugmentConfig(horizontal_flip=flip)


class AugmentPolicy:
    """Fixed training policy. The flip probability is a contract, not a tuned result."""

    def __init__(self, horizontal_flip_probability: float = 0.5) -> None:
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("Flip probability must lie in [0, 1].")
        self.horizontal_flip_probability = horizontal_flip_probability


class EpochShuffleSampler(Sampler[int]):
    def __init__(self, dataset: object, seed: int, *, preserve_sequences: bool = False) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.preserve_sequences = preserve_sequences

    def __len__(self) -> int:
        return len(self.dataset)  # type: ignore[arg-type]

    def __iter__(self):
        import torch

        count = len(self.dataset)  # type: ignore[arg-type]
        if self.preserve_sequences:
            return iter(_sequence_order(self.dataset))
        epoch = int(getattr(self.dataset, "epoch", 0))
        generator = torch.Generator()
        generator.manual_seed(self.seed + epoch)
        return iter(torch.randperm(count, generator=generator).tolist())


def _sequence_order(dataset: object) -> list[int]:
    rows = getattr(dataset, "rows", None)
    if not isinstance(rows, list):
        return list(range(len(dataset)))  # type: ignore[arg-type]
    keyed = []
    loose = []
    for index, (row, contract) in enumerate(rows):
        sequence = getattr(contract, "sequence_id", None) or ""
        frame = row.get("frame_index") if isinstance(row, dict) else None
        timestamp = getattr(contract, "timestamp", None)
        if sequence and frame is not None and timestamp is not None:
            keyed.append((str(sequence), float(timestamp), int(frame), index))
        else:
            loose.append(index)
    keyed.sort()
    return [index for _sequence, _timestamp, _frame, index in keyed] + loose
