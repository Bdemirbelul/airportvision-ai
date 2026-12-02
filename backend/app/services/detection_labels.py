"""YOLO label parsing for a one-class aircraft dataset.

An empty file is a negative frame. A missing file is unlabeled, not a negative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.schemas.detection_dataset import AIRCRAFT_CLASS_ID

EDGE_EPSILON = 1e-6


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    cx: float
    cy: float
    width: float
    height: float


def format_yolo_label(boxes: list[YoloBox]) -> str:
    """Serialize boxes in YOLO order. An empty list is a negative frame."""
    if not boxes:
        return ""
    lines = [
        f"{box.class_id} {box.cx:.6f} {box.cy:.6f} {box.width:.6f} {box.height:.6f}"
        for box in boxes
    ]
    return "\n".join(lines) + "\n"


def parse_yolo_label(text: str, label_name: str) -> tuple[list[YoloBox], list[str]]:
    """Return boxes and actionable errors. Blank lines are ignored. An empty file is a negative."""
    boxes: list[YoloBox] = []
    errors: list[str] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 5:
            errors.append(
                f"{label_name} line {line_no}: expected 5 fields 'class cx cy w h', found {len(parts)}. "
                "Example: 0 0.50 0.40 0.20 0.15"
            )
            continue
        class_token, cx_token, cy_token, width_token, height_token = parts
        if not class_token.isdigit() or int(class_token) != AIRCRAFT_CLASS_ID:
            errors.append(f"{label_name} line {line_no}: class must be 0 (aircraft). Found {class_token}.")
            continue
        numbers: dict[str, float] = {}
        for name, token in (("cx", cx_token), ("cy", cy_token), ("w", width_token), ("h", height_token)):
            try:
                value = float(token)
            except ValueError:
                errors.append(f"{label_name} line {line_no}: {name} must be a number. Found {token}.")
                continue
            if not math.isfinite(value):
                errors.append(f"{label_name} line {line_no}: {name} must be a finite number. Found {token}.")
                continue
            numbers[name] = value
        if len(numbers) != 4:
            continue
        cx = numbers["cx"]
        cy = numbers["cy"]
        width = numbers["w"]
        height = numbers["h"]
        if not 0 <= cx <= 1 or not 0 <= cy <= 1:
            errors.append(
                f"{label_name} line {line_no}: center cx={cx_token} cy={cy_token} is outside 0..1. "
                "Use normalized coordinates with the center inside the image."
            )
            continue
        if not 0 < width <= 1 or not 0 < height <= 1:
            errors.append(
                f"{label_name} line {line_no}: width and height must be greater than 0 and at most 1. "
                f"Found w={width_token} h={height_token}."
            )
            continue
        left = cx - width / 2
        top = cy - height / 2
        right = cx + width / 2
        bottom = cy + height / 2
        if left < -EDGE_EPSILON or top < -EDGE_EPSILON or right > 1 + EDGE_EPSILON or bottom > 1 + EDGE_EPSILON:
            errors.append(
                f"{label_name} line {line_no}: box cx={cx_token} cy={cy_token} w={width_token} h={height_token} "
                f"extends outside the image (left={left:.6f}, top={top:.6f}, right={right:.6f}, bottom={bottom:.6f}). "
                "Shrink the box so every edge stays inside 0..1."
            )
            continue
        boxes.append(YoloBox(AIRCRAFT_CLASS_ID, cx, cy, width, height))
    return boxes, errors
