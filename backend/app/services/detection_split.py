"""Seeded splits that keep every camera group in one partition.

Quotas use Hamilton's largest-remainder method on groups, at 70/15/15.
A group is never divided to fill an empty split.
"""

from __future__ import annotations

import random

from app.schemas.detection_dataset import SPLIT_NAMES, SPLIT_PARTS, DetectionDatasetError


def group_quotas(group_count: int) -> dict[str, int]:
    """How many whole groups each split receives."""
    if group_count < 0:
        raise DetectionDatasetError("Group count cannot be negative.")
    raw = {name: SPLIT_PARTS[name] * group_count for name in SPLIT_NAMES}
    floors = {name: raw[name] // 100 for name in SPLIT_NAMES}
    leftovers = {name: raw[name] % 100 for name in SPLIT_NAMES}
    remaining = group_count - sum(floors.values())
    ranked = sorted(SPLIT_NAMES, key=lambda name: (-leftovers[name], SPLIT_NAMES.index(name)))
    for name in ranked:
        if remaining == 0:
            break
        floors[name] += 1
        remaining -= 1
    return floors


def assign_splits(groups: list[tuple[str, int]], seed: int) -> dict[str, str]:
    """Assign each (group id, sample count) to one split.

    Group ids are shuffled with `seed` before larger groups are placed.
    Equal sizes keep that shuffled order. The same seed assigns the same groups.
    """
    if len({group_id for group_id, _count in groups}) != len(groups):
        raise DetectionDatasetError("Camera group ids must be unique before they are split.")
    if any(count < 1 for _group_id, count in groups):
        raise DetectionDatasetError("Every camera group needs at least one sample before it can be split.")
    quotas = group_quotas(len(groups))
    rng = random.Random(seed)
    ordered = sorted(groups, key=lambda item: item[0])
    rng.shuffle(ordered)
    ordered.sort(key=lambda item: -item[1])
    remaining = dict(quotas)
    counts = {name: 0 for name in SPLIT_NAMES}
    total = sum(count for _group_id, count in groups)
    assigned: dict[str, str] = {}
    for group_id, count in ordered:
        open_splits = [name for name in SPLIT_NAMES if remaining[name] > 0]
        if not open_splits:
            raise DetectionDatasetError("Split quotas were exhausted before every camera group was assigned.")

        def deficit(name: str) -> tuple[int, int]:
            return (SPLIT_PARTS[name] * total - counts[name] * 100, -SPLIT_NAMES.index(name))

        choice = max(open_splits, key=deficit)
        assigned[group_id] = choice
        remaining[choice] -= 1
        counts[choice] += count
    return assigned
