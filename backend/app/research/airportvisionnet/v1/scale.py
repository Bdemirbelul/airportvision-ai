"""Resolution scale for v1.1 distances.

Two different changes are easy to conflate.

A global input-resolution change scales every source object by the same
letterbox factor. An individual object-scale change is the size of one object
relative to the others in that same image. The bin index carries object scale.
The unit scale carries only the global factor.

``stride`` bins are current-canvas stride units. This is the v1.0 contract.
Growing the canvas increases the target bin index of the same source object.

``reference`` bins are stride units of a fixed reference canvas, 640 by
default. Decode multiplies by ``canvas / reference`` because that converts the
unit, not because every object should be enlarged. At the reference canvas the
factor is 1 and the boxes match the stride frame.

``diagnostic_unit_scale`` is the same number used as a control on a frozen
stride-unit head. It assumes the head emits resolution-invariant bin indexes.
Phase 1 showed that assumption is only approximate. The control is an explicit
decode argument. It is not a weight conversion and it is not the training target.
"""

from __future__ import annotations

from app.research.airportvisionnet.v1.config import STRIDES

DISTANCE_FRAMES = ("stride", "reference")
REFERENCE_CANVAS = 640


def distance_unit(frame: str, canvas: int, reference: int = REFERENCE_CANVAS) -> float:
    """Canvas pixels per bin-stride. Stride frame is 1. Reference frame is ``canvas / reference``."""
    if frame not in DISTANCE_FRAMES:
        raise ValueError(f"Distance frame must be one of {DISTANCE_FRAMES}.")
    if canvas <= 0 or reference <= 0:
        raise ValueError("Canvas and reference sizes must be positive.")
    if frame == "stride":
        return 1.0
    return float(canvas) / float(reference)


def diagnostic_unit_scale(canvas: int, reference: int = REFERENCE_CANVAS) -> float:
    """Post-hoc scale for a stride-unit head. Not a v1.1 training target."""
    if canvas <= 0 or reference <= 0:
        raise ValueError("Canvas and reference sizes must be positive.")
    return float(canvas) / float(reference)


def regression_limits(reg_max: int, canvas: int, *, frame: str, reference: int = REFERENCE_CANVAS) -> list[dict[str, float]]:
    """Largest half-side a cell center can represent at each stride.

    The full side of an object centered on that cell is twice the half-side.
    Sides beyond this limit are unmatched. They are not clamped.
    """
    if reg_max < 1:
        raise ValueError("reg_max must be positive.")
    scale = distance_unit(frame, canvas, reference)
    rows: list[dict[str, float]] = []
    for stride in STRIDES:
        half_canvas = float(reg_max) * float(stride) * scale
        rows.append(
            {
                "stride": float(stride),
                "unit_scale": scale,
                "max_half_side_canvas": half_canvas,
                "max_half_side_reference": half_canvas * float(reference) / float(canvas),
                "max_full_side_canvas": 2.0 * half_canvas,
            }
        )
    return rows
