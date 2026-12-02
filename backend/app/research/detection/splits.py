"""Split leakage checks. A shared camera, video, or image hash must not cross splits."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class SplitLeak:
    kind: str
    key: str
    splits: tuple[str, ...]


def find_split_leaks(samples: list[dict[str, str | None]]) -> list[SplitLeak]:
    """Return groups whose assigned splits are not unique.

    Samples with split ``unassigned`` are ignored. The same SHA-256, camera
    group, or video id in two assigned splits is a leak.
    """
    leaks: list[SplitLeak] = []
    for kind, field in (("sha256", "sha256"), ("camera", "camera_group"), ("video", "video_id")):
        found: dict[str, set[str]] = defaultdict(set)
        for sample in samples:
            split = sample.get("split") or "unassigned"
            key = sample.get(field)
            if split == "unassigned" or not key:
                continue
            found[str(key)].add(str(split))
        for key, splits in sorted(found.items()):
            if len(splits) > 1:
                leaks.append(SplitLeak(kind, key, tuple(sorted(splits))))
    return leaks
