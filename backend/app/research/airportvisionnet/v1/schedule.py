"""Deterministic training canvases for v1.1.

``SUPPORTED_RESOLUTIONS`` stays the official evaluation set. 800 is a training
canvas only: it is a multiple of 32, and it is not added to that tuple.

Each optimizer update uses one canvas for every micro-batch in its
accumulation window. The canvas is a pure function of the update index and
the seed, so a resume that restores the update counter restores the schedule
without reading the training RNG.
"""

from __future__ import annotations

TRAINING_CANVASES: tuple[int, ...] = (640, 800, 960)
# Pixel cost relative to 640, after dividing S^2 by 6400: 64, 100, 144.
# Inverse-cost integer weights give each canvas the same expected pixel-work.
TRAINING_WEIGHTS: tuple[int, ...] = (225, 144, 100)
SCHEDULE_NAME = "reference-cost"


def canvas_cost(canvas: int) -> float:
    """Forward cost relative to a 640 canvas, using the pixel ratio."""
    if canvas <= 0:
        raise ValueError("The canvas must be positive.")
    return (float(canvas) / 640.0) ** 2


def canvas_for_update(update_index: int, seed: int, schedule: str = SCHEDULE_NAME) -> int:
    """Canvas for the optimizer update that is about to be accumulated."""
    if schedule != SCHEDULE_NAME:
        raise ValueError(f"Unknown resolution schedule {schedule!r}. The v1.1 schedule is {SCHEDULE_NAME!r}.")
    if update_index < 0 or seed < 0:
        raise ValueError("The update index and seed cannot be negative.")
    weights = TRAINING_WEIGHTS
    total = sum(weights)
    bucket = _mix(update_index, seed) % total
    cursor = 0
    for canvas, weight in zip(TRAINING_CANVASES, weights, strict=True):
        cursor += weight
        if bucket < cursor:
            return canvas
    return TRAINING_CANVASES[-1]


def schedule_histogram(updates: int, seed: int, schedule: str = SCHEDULE_NAME) -> dict[int, int]:
    """How many of the first ``updates`` optimizer steps use each canvas."""
    if updates < 0:
        raise ValueError("The update count cannot be negative.")
    counts = {canvas: 0 for canvas in TRAINING_CANVASES}
    for index in range(updates):
        counts[canvas_for_update(index, seed, schedule)] += 1
    return counts


def expected_work_share() -> dict[int, float]:
    """Fraction of pixel-work each canvas receives. The weights make these equal."""
    weighted = [canvas_cost(canvas) * weight for canvas, weight in zip(TRAINING_CANVASES, TRAINING_WEIGHTS, strict=True)]
    total = sum(weighted)
    return {canvas: value / total for canvas, value in zip(TRAINING_CANVASES, weighted, strict=True)}


def _mix(update_index: int, seed: int) -> int:
    """SplitMix64. Integer-only, so the canvas does not depend on the process RNG."""
    mask = (1 << 64) - 1
    value = ((int(update_index) + 1) * 0x9E3779B97F4A7C15) & mask
    value = (value ^ ((int(seed) * 0xBF58476D1CE4E5B9) & mask)) & mask
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & mask
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & mask
    return value ^ (value >> 31)
