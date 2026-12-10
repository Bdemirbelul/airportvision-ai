"""Evidence-based activity labels.

Landing and takeoff require a configured runway, sustained track history, and
alignment with a configured axis. Image motion by itself is only ``moving``.
Uncertainty is 0 for a fully supported label and 1 when the state is unknown.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.scene.zones import direction_alignment


STATES = ("unknown", "stationary", "moving", "parked", "taxiing", "potential_landing", "potential_takeoff")


@dataclass(frozen=True)
class ActivityEstimate:
    state: str
    uncertainty: float
    evidence: tuple[str, ...]


def classify_activity(
    *,
    speed_px: float | None,
    zone_kind: str | None,
    frames: int,
    axis: torch.Tensor | None = None,
    velocity: torch.Tensor | None = None,
    min_frames: int = 5,
    stationary_speed: float = 0.5,
    moving_speed: float = 1.5,
) -> ActivityEstimate:
    if speed_px is None:
        return ActivityEstimate("unknown", 1.0, ("no track",))
    if zone_kind == "stand" and speed_px <= stationary_speed:
        return ActivityEstimate("parked", 0.2, ("stand zone", "low image speed"))
    if zone_kind == "taxiway" and speed_px >= moving_speed:
        return ActivityEstimate("taxiing", 0.3, ("taxiway zone", "image-plane motion"))
    runway_ready = zone_kind == "runway" and speed_px >= moving_speed and frames >= min_frames and axis is not None and velocity is not None
    if runway_ready:
        alignment = direction_alignment(velocity, axis)
        if alignment > 0.5:
            return ActivityEstimate("potential_takeoff", 0.4, ("runway zone", "sustained motion", "aligned with configured axis"))
        if alignment < -0.5:
            return ActivityEstimate("potential_landing", 0.4, ("runway zone", "sustained motion", "opposed to configured axis"))
    if zone_kind == "runway" and speed_px >= moving_speed:
        return ActivityEstimate("moving", 0.6, ("runway zone", "motion without enough spatial-temporal support for landing or takeoff"))
    if speed_px <= stationary_speed:
        return ActivityEstimate("stationary", 0.3, ("low image speed",))
    if speed_px >= moving_speed:
        return ActivityEstimate("moving", 0.5, ("image-plane motion", "no landing or takeoff claim"))
    return ActivityEstimate("unknown", 0.8, ("speed between stationary and moving thresholds",))
