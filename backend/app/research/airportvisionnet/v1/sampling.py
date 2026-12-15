"""Epoch-seeded shuffle and sequence order.

A temporal stage keeps frames in timestamp order inside each sequence.
Independent images use a shuffle seeded by ``seed + epoch``. The order is a
pure function of that seed, so a saved cursor resumes at the next sample
without repeating or skipping earlier positions. Augmentation uses the same
seed, epoch, and dataset index, on a private generator.
"""

from __future__ import annotations

import torch
from torch.utils.data import Sampler

from app.research.airportvisionnet.v1.augment import AugmentConfig


def resolve_augment(
    policy: "AugmentPolicy",
    index: int,
    epoch: int,
    seed: int,
    boxes: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    protected_label: int = 0,
) -> AugmentConfig:
    """One reproducible geometric draw. Photometric settings stay at identity.

    The flip draw is always the first random number. Small-object zoom is an
    extra draw, so a policy with zoom probability 0 keeps the Campaign A flip
    sequence.
    """
    import torch

    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch) * 1_000_003 + int(index))
    flip = bool(torch.rand(1, generator=generator).item() < policy.horizontal_flip_probability)
    scale = 1.0
    translation = (0.0, 0.0)
    zoom_attempts = 0
    zoom_accepted = 0
    aircraft_guard_refusals = 0
    if boxes is not None and policy.small_object_probability > 0:
        if float(torch.rand(1, generator=generator).item()) < policy.small_object_probability:
            from app.research.airportvisionnet.v1.learning import focus_small_object

            zoom_attempts = 1
            focus_boxes = boxes.float()
            if flip and focus_boxes.numel():
                flipped = focus_boxes.clone()
                flipped[:, 0] = policy.canvas_size - focus_boxes[:, 2]
                flipped[:, 2] = policy.canvas_size - focus_boxes[:, 0]
                focus_boxes = flipped
            focused = focus_small_object(focus_boxes, policy.canvas_size, generator)
            if focused is not None:
                if _keeps_protected_center(focus_boxes, labels, focused[0], focused[1], policy.canvas_size, protected_label):
                    scale, translation = focused
                    if scale != 1.0 or translation != (0.0, 0.0):
                        zoom_accepted = 1
                else:
                    aircraft_guard_refusals = 1
    return AugmentConfig(
        horizontal_flip=flip,
        scale=scale,
        translation_xy=translation,
        zoom_attempts=zoom_attempts,
        zoom_accepted=zoom_accepted,
        aircraft_guard_refusals=aircraft_guard_refusals,
    )


def _keeps_protected_center(
    boxes: torch.Tensor,
    labels: torch.Tensor | None,
    scale: float,
    translation: tuple[float, float],
    canvas: int,
    protected_label: int,
) -> bool:
    """Reject a zoom that moves every protected center off the canvas.

    Aircraft is the protected class. A crop that deletes every aircraft and
    then treats the remainder as verified background is not used.
    """
    if labels is None or boxes.numel() == 0 or labels.numel() != boxes.shape[0]:
        return True
    selected = labels.long() == int(protected_label)
    if not bool(selected.any()):
        return True
    center = (canvas - 1) * 0.5
    cx = (boxes[selected, 0] + boxes[selected, 2]) * 0.5
    cy = (boxes[selected, 1] + boxes[selected, 3]) * 0.5
    moved_x = center + (cx - center) * scale + translation[0]
    moved_y = center + (cy - center) * scale + translation[1]
    inside = (moved_x >= 0) & (moved_y >= 0) & (moved_x < canvas) & (moved_y < canvas)
    return bool(inside.any())


class AugmentPolicy:
    """Fixed training policy. The flip probability is a contract, not a tuned result."""

    def __init__(
        self,
        horizontal_flip_probability: float = 0.5,
        small_object_probability: float = 0.0,
        canvas_size: int = 640,
    ) -> None:
        if not 0.0 <= horizontal_flip_probability <= 1.0:
            raise ValueError("Flip probability must lie in [0, 1].")
        if not 0.0 <= small_object_probability <= 1.0:
            raise ValueError("Small-object zoom probability must lie in [0, 1].")
        if canvas_size < 32:
            raise ValueError("The augmentation canvas must be at least 32.")
        self.horizontal_flip_probability = horizontal_flip_probability
        self.small_object_probability = small_object_probability
        self.canvas_size = int(canvas_size)


class EpochShuffleSampler(Sampler[int]):
    def __init__(self, dataset: object, seed: int, *, preserve_sequences: bool = False) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.preserve_sequences = preserve_sequences

    def __len__(self) -> int:
        return len(self.dataset) - _cursor(self.dataset)  # type: ignore[arg-type]

    def __iter__(self):
        import torch

        count = len(self.dataset)  # type: ignore[arg-type]
        cursor = _cursor(self.dataset)
        if self.preserve_sequences:
            order = _sequence_order(self.dataset)
        else:
            epoch = int(getattr(self.dataset, "epoch", 0))
            generator = torch.Generator()
            generator.manual_seed(self.seed + epoch)
            order = torch.randperm(count, generator=generator).tolist()
        if cursor > len(order):
            raise ValueError(f"Sampler cursor {cursor} is past the epoch length {len(order)}.")
        return iter(order[cursor:])


class ClassBalancedSampler(Sampler[int]):
    """One epoch contains each image ``sample_repeats[index]`` times, then shuffled.

    The repeat list is computed from class frequency before the epoch starts.
    A cursor slices that shuffled multiset, so a warm start at cursor 0 sees
    the new mixture and an exact Campaign A resume keeps the uniform sampler.
    """

    def __init__(self, dataset: object, seed: int) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self._cached_epoch: int | None = None
        self._cached_order: list[int] = []

    def _order(self) -> list[int]:
        epoch = int(getattr(self.dataset, "epoch", 0))
        if epoch == self._cached_epoch:
            return self._cached_order
        repeats = getattr(self.dataset, "sample_repeats", None)
        count = len(self.dataset)  # type: ignore[arg-type]
        if not isinstance(repeats, list) or len(repeats) != count:
            raise ValueError("Class-balanced sampling needs one repeat count per dataset row.")
        expanded = [index for index, repeat in enumerate(repeats) for _ in range(max(1, int(repeat)))]
        generator = torch.Generator()
        generator.manual_seed(self.seed + epoch)
        permutation = torch.randperm(len(expanded), generator=generator).tolist()
        self._cached_epoch = epoch
        self._cached_order = [expanded[index] for index in permutation]
        return self._cached_order

    def __len__(self) -> int:
        return len(self._order()) - _cursor(self.dataset)

    def __iter__(self):
        order = self._order()
        cursor = _cursor(self.dataset)
        if cursor > len(order):
            raise ValueError(f"Sampler cursor {cursor} is past the epoch length {len(order)}.")
        return iter(order[cursor:])


class SequenceCappedSampler(ClassBalancedSampler):
    """Class-balanced repeats, except a repeat of zero omits that frame.

    ``ClassBalancedSampler`` treats zero as one. This sampler is the v1.5
    long-sequence path. A uniform or class-balanced epoch does not use it.
    """

    def _order(self) -> list[int]:
        epoch = int(getattr(self.dataset, "epoch", 0))
        if epoch == self._cached_epoch:
            return self._cached_order
        repeats = getattr(self.dataset, "sample_repeats", None)
        count = len(self.dataset)  # type: ignore[arg-type]
        if not isinstance(repeats, list) or len(repeats) != count:
            raise ValueError("Sequence-capped sampling needs one repeat count per dataset row.")
        expanded = [index for index, repeat in enumerate(repeats) for _ in range(max(0, int(repeat)))]
        if not expanded:
            raise ValueError("Sequence capping removed every training image.")
        generator = torch.Generator()
        generator.manual_seed(self.seed + epoch)
        permutation = torch.randperm(len(expanded), generator=generator).tolist()
        self._cached_epoch = epoch
        self._cached_order = [expanded[index] for index in permutation]
        return self._cached_order


def _cursor(dataset: object) -> int:
    cursor = getattr(dataset, "cursor", 0)
    if cursor is None:
        return 0
    cursor = int(cursor)
    if cursor < 0:
        raise ValueError("The sampler cursor cannot be negative.")
    return cursor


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
