"""Constants for scene intelligence. An experiment must record the values it used.

These numbers are resolution-normalized where a speed is in frame-widths, or they
are pixel gates for the camera-motion estimator. They are not fitted to a labeled
airport video, and they are not a claim of accuracy.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SceneParameters:
    gap_sec: float = 1.0
    min_observations: int = 4
    min_parked_sec: float = 2.0
    min_taxi_sec: float = 1.5
    min_runway_sec: float = 2.0
    confirm_windows: int = 2
    window_sec: float = 2.0
    min_window_sec: float = 0.4
    stationary_frame_widths_per_sec: float = 0.02
    taxi_low_frame_widths_per_sec: float = 0.035
    taxi_high_frame_widths_per_sec: float = 0.35
    speed_ref_frame_widths_per_sec: float = 0.02
    move_ref_frame_widths_per_sec: float = 0.05
    accel_ref_frame_widths_per_s2: float = 0.04
    path_ref_frame_widths: float = 0.06
    turn_ref_rad: float = math.pi / 6
    parked_threshold: float = 0.62
    taxi_threshold: float = 0.62
    runway_threshold: float = 0.78
    zone_occupancy_floor: float = 0.6
    max_track_side: int = 640
    max_camera_pairs: int = 480
    max_features: int = 400
    min_correspondences: int = 24
    min_inliers: int = 16
    min_inlier_ratio: float = 0.45
    max_rms_px: float = 6.0
    min_support_span: float = 0.15
    max_condition: float = 80.0
    min_camera_reliability: float = 0.35
    max_median_shift_fraction: float = 0.22
    lk_max_error: float = 12.0
    ransac_threshold_px: float = 3.0
    identity_median_px: float = 1.25
    identity_inlier_px: float = 1.75
    runway_axis_ratio: float = 2.0


DEFAULT_SCENE_PARAMETERS = SceneParameters()

SCENE_VERSION = "scene-intelligence-1.1"

PARKING_ZONES = frozenset({"STAND", "APRON"})
TAXI_ZONES = frozenset({"TAXIWAY", "APRON"})
RUNWAY_ZONES = frozenset({"RUNWAY"})

ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    "unknown": frozenset({"unknown", "parked", "taxiing", "takeoff", "landing"}),
    "parked": frozenset({"parked", "taxiing", "unknown"}),
    "taxiing": frozenset({"taxiing", "parked", "takeoff", "landing", "unknown"}),
    "takeoff": frozenset({"takeoff", "unknown"}),
    "landing": frozenset({"landing", "taxiing", "unknown"}),
}


def scene_threshold_snapshot(parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS) -> dict[str, float | int]:
    """Numeric scene constants. Strings are omitted so an evaluation report can store the map."""

    values: dict[str, float | int] = {}
    for key, value in asdict(parameters).items():
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            values[key] = value
        elif isinstance(value, float):
            values[key] = value
    return values


def class_threshold(activity: str, parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS) -> float:
    if activity in {"takeoff", "landing"}:
        return parameters.runway_threshold
    if activity == "taxiing":
        return parameters.taxi_threshold
    if activity == "parked":
        return parameters.parked_threshold
    return 1.0


def minimum_duration(activity: str, parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS) -> float:
    if activity == "parked":
        return parameters.min_parked_sec
    if activity == "taxiing":
        return parameters.min_taxi_sec
    if activity in {"takeoff", "landing"}:
        return parameters.min_runway_sec
    return 0.0
