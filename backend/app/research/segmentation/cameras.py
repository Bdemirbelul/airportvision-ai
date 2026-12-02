"""Scene-similarity diagnostics across sequence folders.

A folder name is not a camera id. This module never sets camerasConfirmed.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.research.segmentation.io import read_bgr
from app.research.segmentation.leakage import _dhash
from app.research.segmentation.splits import sequence_frames


def camera_overlap_diagnostics(roots: list[Path], *, samples_per_sequence: int = 3) -> dict[str, object]:
    """Compare a few frames from each folder with dHash and ORB matches."""

    grouped: dict[str, list[Path]] = {}
    for sequence_id, _annotation, image in sequence_frames(roots):
        grouped.setdefault(sequence_id, []).append(image)
    chosen = {name: _pick(paths, samples_per_sequence) for name, paths in sorted(grouped.items())}
    decoded = {
        name: [_small(read_bgr(path)) for path in paths]
        for name, paths in chosen.items()
    }
    names = list(decoded)
    pairs = []
    within = []
    for name in names:
        frames = [frame for frame in decoded[name] if frame is not None]
        if len(frames) >= 2:
            within.append({"sequenceId": name, **_compare(frames[0], frames[-1])})
    for left in range(len(names)):
        for right in range(left + 1, len(names)):
            left_frames = [frame for frame in decoded[names[left]] if frame is not None]
            right_frames = [frame for frame in decoded[names[right]] if frame is not None]
            comparisons = [_compare(a, b) for a in left_frames for b in right_frames]
            if not comparisons:
                continue
            inliers = [int(item["orbInliers"]) for item in comparisons]
            distances = [int(item["dhashDistance"]) for item in comparisons]
            homographies = sum(1 for item in comparisons if item["homographyFound"])
            median_inliers = sorted(inliers)[len(inliers) // 2]
            pairs.append(
                {
                    "left": names[left],
                    "right": names[right],
                    "comparisons": len(comparisons),
                    "medianOrbInliers": median_inliers,
                    "maxOrbInliers": max(inliers),
                    "meanDhashDistance": round(sum(distances) / len(distances), 3),
                    "minDhashDistance": min(distances),
                    "homographyComparisons": homographies,
                    "possibleOverlap": median_inliers >= 25 and homographies >= 2,
                }
            )
    return {
        "samplesPerSequence": {name: len(paths) for name, paths in chosen.items()},
        "withinSequence": within,
        "pairs": pairs,
        "possibleOverlaps": [pair for pair in pairs if pair["possibleOverlap"]],
        "camerasConfirmed": False,
        "note": (
            "Sequence ids are not cameras. A high ORB inlier count is a reason to review overlap. "
            "This diagnostic does not confirm that the folders are independent."
        ),
    }


def _pick(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return list(paths)
    if count == 1:
        return [paths[0]]
    indexes = {round(position * (len(paths) - 1) / (count - 1)) for position in range(count)}
    return [paths[index] for index in sorted(indexes)]


def _small(image: np.ndarray | None) -> np.ndarray | None:
    if image is None:
        return None
    height, width = image.shape[:2]
    if width <= 640:
        return image
    scale = 640 / width
    return cv2.resize(image, (640, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


def _compare(left: np.ndarray, right: np.ndarray) -> dict[str, object]:
    distance = (_dhash(left) ^ _dhash(right)).bit_count()
    inliers, homography = _orb_inliers(left, right)
    return {"dhashDistance": distance, "orbInliers": inliers, "homographyFound": homography}


def _orb_inliers(left: np.ndarray, right: np.ndarray) -> tuple[int, bool]:
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=400)
    _points_left, desc_left = orb.detectAndCompute(gray_left, None)
    points_right, desc_right = orb.detectAndCompute(gray_right, None)
    if desc_left is None or desc_right is None or len(desc_left) < 2 or len(desc_right) < 2:
        return 0, False
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    pairs = matcher.knnMatch(desc_left, desc_right, k=2)
    good = [first for pair in pairs if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance for first in pair[:1]]
    if len(good) < 8:
        return len(good), False
    left_xy = np.float32([_points_left[match.queryIdx].pt for match in good])
    right_xy = np.float32([points_right[match.trainIdx].pt for match in good])
    _matrix, inlier_mask = cv2.findHomography(left_xy, right_xy, cv2.RANSAC, 5.0)
    if inlier_mask is None:
        return len(good), False
    inliers = int(inlier_mask.ravel().sum())
    return inliers, inliers >= 12
