"""Cross-split near-duplicate scan. A similar pair is evidence to review, not a camera identity."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.research.segmentation.io import read_bgr
from app.research.segmentation.splits import sequence_frames


def cross_split_similarity(roots: list[Path], assignments: dict[str, str], *, max_distance: int = 6) -> dict[str, object]:
    hashes: list[tuple[str, str, int]] = []
    unreadable = 0
    for sequence_id, annotation, image in sequence_frames(roots):
        decoded = read_bgr(image)
        if decoded is None:
            unreadable += 1
            continue
        hashes.append((sequence_id, annotation.name, _dhash(decoded)))
        del decoded
    pairs = []
    closest = None
    for left in range(len(hashes)):
        left_sequence, left_name, left_hash = hashes[left]
        left_split = assignments.get(left_sequence)
        for right in range(left + 1, len(hashes)):
            right_sequence, right_name, right_hash = hashes[right]
            right_split = assignments.get(right_sequence)
            if left_split is None or right_split is None or left_split == right_split:
                continue
            distance = (left_hash ^ right_hash).bit_count()
            if closest is None or distance < closest:
                closest = distance
            if distance <= max_distance:
                pairs.append(
                    {
                        "distance": distance,
                        "left": {"sequenceId": left_sequence, "annotation": left_name, "split": left_split},
                        "right": {"sequenceId": right_sequence, "annotation": right_name, "split": right_split},
                    }
                )
    pairs.sort(key=lambda item: int(item["distance"]))
    return {
        "framesHashed": len(hashes),
        "unreadable": unreadable,
        "maxDistance": max_distance,
        "crossSplitPairs": len(pairs),
        "closestCrossSplitDistance": closest,
        "pairs": pairs[:40],
        "camerasConfirmed": False,
        "note": (
            "Sequence folders are not five confirmed cameras. "
            "A small hash distance is a near-duplicate to review, not proof of the same camera."
        ),
    }


def _dhash(image_bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = small[:, 1:] > small[:, :-1]
    value = 0
    for bit in bits.reshape(-1):
        value = (value << 1) | int(bit)
    return value
