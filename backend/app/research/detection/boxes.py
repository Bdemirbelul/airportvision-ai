"""Operator-requested box cleanup. Nothing here writes a label by itself."""

from __future__ import annotations

from app.research.detection.metrics import DetBox, intersection_over_union


def yolo_to_pixels(
    cx: float,
    cy: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
) -> DetBox:
    x1 = (cx - width / 2) * image_width
    y1 = (cy - height / 2) * image_height
    x2 = (cx + width / 2) * image_width
    y2 = (cy + height / 2) * image_height
    return DetBox("aircraft", x1, y1, x2, y2)


def duplicate_indexes(
    boxes: list[tuple[float, float, float, float]],
    image_width: int,
    image_height: int,
    minimum_iou: float = 0.9,
) -> list[int]:
    """Indexes of later boxes that repeat an earlier box at the given IoU.

    The earlier box is kept. The caller decides whether to delete the rest.
    """
    if not 0 < minimum_iou <= 1:
        raise ValueError("minimum_iou must be between 0 and 1.")
    pixels = [yolo_to_pixels(*box, image_width, image_height) for box in boxes]
    dropped: list[int] = []
    for index, box in enumerate(pixels):
        if index in dropped:
            continue
        for later in range(index + 1, len(pixels)):
            if later in dropped:
                continue
            if intersection_over_union(box, pixels[later]) >= minimum_iou:
                dropped.append(later)
    return dropped
