"""Grouped splits and leakage checks.

A sample with no camera, video, or sequence stays unassigned. Two groups are
not turned into a three-way split. Exact hashes and near-duplicate groups
cannot cross a split, and benchmark hashes cannot enter training.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitReport:
    status: str
    assignments: dict[str, str]
    unassigned_groups: tuple[str, ...]
    group_count: int
    note: str


def group_key(sample: dict[str, str | None]) -> str | None:
    for field in ("camera_id", "video_id", "sequence_id"):
        value = sample.get(field)
        if value:
            return f"{field}:{value}"
    return None


def assign_groups(samples: list[dict[str, str | None]], seed: int = 4101) -> SplitReport:
    groups: dict[str, list[int]] = {}
    unresolved: list[str] = []
    for index, sample in enumerate(samples):
        key = group_key(sample)
        if key is None:
            unresolved.append(str(sample.get("sample_id") or index))
            continue
        groups.setdefault(key, []).append(index)
    if len(groups) < 3:
        return SplitReport(
            "insufficient-groups",
            {},
            tuple(sorted(groups) + [f"unresolved:{item}" for item in unresolved]),
            len(groups),
            "Fewer than three camera, video, or sequence groups are known. No train, validation, or test assignment was invented.",
        )
    ranked = sorted(groups)
    buckets = ("train", "val", "test")
    assignments: dict[str, str] = {}
    for key in ranked:
        digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
        assignments[key] = buckets[digest[0] % 3]
    present = set(assignments.values())
    status = "grouped" if present == set(buckets) else "grouped-missing-partition"
    note = "Each known group is in one split. Unknown identities stay unassigned. A folder name is not a confirmed camera."
    return SplitReport(status, assignments, tuple(f"unresolved:{item}" for item in unresolved), len(groups), note)


def assign_by_size(
    samples: list[dict[str, str | None]],
    ratios: tuple[tuple[str, float], ...] = (("train", 0.70), ("val", 0.15), ("test", 0.15)),
) -> dict[str, str]:
    """Assign each sequence to one split, aiming at the ratios without splitting a sequence."""
    sizes: dict[str, int] = {}
    for sample in samples:
        key = group_key(sample)
        if key is None:
            continue
        sizes[key] = sizes.get(key, 0) + 1
    total = sum(sizes.values()) or 1
    targets = dict(ratios)
    counts = {name: 0 for name in targets}
    assignments: dict[str, str] = {}
    for sequence, size in sorted(sizes.items(), key=lambda item: (-item[1], item[0])):
        choice = min(targets, key=lambda name: (counts[name] + size) / total - targets[name])
        assignments[sequence] = choice
        counts[choice] += size
    empty = [name for name, count in counts.items() if count == 0]
    if empty:
        donor = max(counts, key=lambda name: counts[name])
        movable = sorted((sequence for sequence, split in assignments.items() if split == donor), key=lambda sequence: sizes[sequence])
        for split, sequence in zip(empty, movable):
            assignments[sequence] = split
    return assignments


def hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def average_hash_bits(values: list[int]) -> int:
    """Pack 64 luminance values, row-major, into a hash. Values are 0 to 255."""
    if len(values) != 64:
        raise ValueError("An average hash uses 64 values.")
    mean = sum(values) / 64
    bits = 0
    for index, value in enumerate(values):
        if value >= mean:
            bits |= 1 << index
    return bits


def near_duplicate_groups(hashes: dict[str, int], max_distance: int = 4) -> dict[str, str]:
    """Union samples whose average hashes are within max_distance."""
    if max_distance < 0:
        raise ValueError("max_distance cannot be negative.")
    parent = {key: key for key in hashes}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    keys = sorted(hashes)
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1 :]:
            if hamming(hashes[left], hashes[right]) <= max_distance:
                parent[find(right)] = find(left)
    return {key: find(key) for key in keys}


def leakage(samples: list[dict[str, str | None]], near_groups: dict[str, str] | None = None) -> list[str]:
    errors: list[str] = []
    by_hash: dict[str, set[str]] = {}
    by_group: dict[str, set[str]] = {}
    by_near: dict[str, set[str]] = {}
    for sample in samples:
        split = str(sample.get("split") or "unassigned")
        if split == "unassigned":
            continue
        digest = sample.get("sha256")
        if digest:
            by_hash.setdefault(str(digest), set()).add(split)
        key = group_key(sample)
        if key:
            by_group.setdefault(key, set()).add(split)
        sample_id = str(sample.get("sample_id") or "")
        if near_groups and sample_id in near_groups:
            by_near.setdefault(near_groups[sample_id], set()).add(split)
    for digest, splits in by_hash.items():
        if len(splits) > 1:
            errors.append(f"Exact hash {digest} crosses {', '.join(sorted(splits))}.")
    for key, splits in by_group.items():
        if len(splits) > 1:
            errors.append(f"Group {key} crosses {', '.join(sorted(splits))}.")
    for key, splits in by_near.items():
        if len(splits) > 1:
            errors.append(f"Near-duplicate group {key} crosses {', '.join(sorted(splits))}.")
    return errors


def benchmark_contamination(
    training: list[dict[str, str | None]],
    benchmark_hashes: set[str],
    near_groups: dict[str, str] | None = None,
    benchmark_ids: set[str] | None = None,
) -> list[str]:
    """The recall benchmark, including a near duplicate, cannot be a training image."""
    errors: list[str] = []
    reserved = {near_groups[item] for item in (benchmark_ids or set()) if near_groups and item in near_groups}
    for sample in training:
        if sample.get("split") not in {"train", "val", "test"}:
            continue
        digest = str(sample.get("sha256") or "")
        if digest in benchmark_hashes:
            errors.append(f"{sample.get('sample_id')} matches a recall-benchmark hash.")
            continue
        group = near_groups.get(str(sample.get("sample_id"))) if near_groups else None
        if group and group in reserved:
            errors.append(f"{sample.get('sample_id')} is a near duplicate of a recall-benchmark image.")
    return errors
