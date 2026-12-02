"""Trajectory features and operator-zone reasoning.

Tracks are grouped only by the ByteTrack id already on the observation. A time
gap splits a segment. A different id is never attached to close the gap.

Speeds are pixels per second and frame-widths per second. A frame-width speed
removes the effect of image width. It is not meters per second. Metric speed is
left empty unless the caller has a surveyed physical calibration, which the
image-to-image homography in this project is not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.research.formulas import (
    DEFAULT_PARAMETERS,
    FormulaParameters,
    axis_alignment,
    band_support,
    calibration_reliability,
    exponential_decay,
    motion_consistency,
    ols_slope,
    polygon_axis,
    scale_stability,
    trajectory_smoothness,
)
from app.research.observation import CameraMotion
from app.research.robust_trajectory import PRODUCTION_ESTIMATOR, estimate_method
from app.research.scene_parameters import (
    DEFAULT_SCENE_PARAMETERS,
    PARKING_ZONES,
    RUNWAY_ZONES,
    TAXI_ZONES,
    SceneParameters,
)
from app.schemas.analysis import TrackObservation
from app.schemas.zones import NormPoint, ZoneRecord
from app.services.zones import choose_zone

AIRCRAFT = {"airplane", "aircraft", "plane"}


@dataclass
class Sample:
    frame_index: int
    timestamp_sec: float
    center_x: float
    center_y: float
    anchor_x: float
    anchor_y: float
    area: float
    confidence: float
    zone_id: str | None
    zone_type: str | None


@dataclass
class Step:
    timestamp_sec: float
    dt_sec: float | None
    camera_status: str
    raw_velocity_px_s: tuple[float, float] | None
    compensated_velocity_px_s: tuple[float, float] | None
    used_velocity_px_s: tuple[float, float] | None
    zone_id: str | None
    zone_type: str | None


@dataclass
class ZoneFacts:
    """Occupancy uses operator zone polygons only. Segmentation labels are not read."""

    operator_zones: bool
    majority_type: str | None
    majority_id: str | None
    occupancy: float | None
    parking_occupancy: float | None
    taxi_occupancy: float | None
    runway_occupancy: float | None
    consistency: float | None
    transitions: list[tuple[str | None, str | None, float]]
    stationary_sec: float
    runway_axis_rad: float | None
    runway_alignment: float | None
    entered_runway: bool
    reason: str


@dataclass
class TrajectorySummary:
    track_id: str
    class_name: str
    aircraft: bool
    frame_width: int
    frame_height: int
    start_sec: float
    end_sec: float
    duration_sec: float
    samples: list[Sample]
    steps: list[Step]
    camera_status: str
    camera_reliability: float | None
    displacement_px: tuple[float, float] | None
    median_speed_px_s: float | None
    median_speed_frame_widths_per_sec: float | None
    acceleration_frame_widths_per_s2: float | None
    heading_rad: float | None
    heading_stability: float | None
    smoothness: float | None
    stationary_likelihood: float | None
    moving_likelihood: float | None
    taxi_band: float | None
    scale_stability: float | None
    continuity: float | None
    observation_reliability: float | None
    invalid_timestamp_ratio: float
    path_frame_widths: float
    metric_speed_mps: None = None
    metric_reason: str = "Metric aircraft velocity is not reported."
    zone: ZoneFacts | None = None
    reasons: list[str] = field(default_factory=list)
    trajectory_estimator: str = "raw"
    raw_heading_stability: float | None = None
    raw_smoothness: float | None = None
    raw_median_speed_px_s: float | None = None
    raw_acceleration_frame_widths_per_s2: float | None = None
    heading_reliability: float | None = None
    position_noise_px: float | None = None
    meaningful_steps: int = 0
    estimator_reason: str = ""
    raw_displacement_px: tuple[float, float] | None = None
    estimator_path_px: float | None = None


def summarize_segment(
    track_id: str,
    class_name: str,
    samples: list[Sample],
    cameras: dict[int, CameraMotion],
    zones: list[ZoneRecord],
    *,
    frame_width: int,
    frame_height: int,
    metric_calibration: bool,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
    estimator: str = PRODUCTION_ESTIMATOR,
) -> TrajectorySummary:
    """Features for one continuous slice. The caller has already refused to join track ids."""

    visible = [zone for zone in zones if zone.visible]
    return _summarize(
        track_id,
        class_name,
        samples,
        cameras,
        visible,
        frame_width,
        frame_height,
        metric_calibration,
        parameters,
        formula,
        estimator,
    )


def split_tracks(
    tracks: list[TrackObservation],
    zones: list[ZoneRecord],
    cameras: dict[int, CameraMotion],
    *,
    frame_width: int,
    frame_height: int,
    metric_calibration: bool,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
    estimator: str = PRODUCTION_ESTIMATOR,
) -> list[TrajectorySummary]:
    """One summary per continuous segment. Ids are never joined."""

    grouped: dict[str, list[TrackObservation]] = {}
    for track in tracks:
        if track.source != "tracker":
            continue
        grouped.setdefault(track.track_id, []).append(track)
    summaries: list[TrajectorySummary] = []
    visible = [zone for zone in zones if zone.visible and zone.zone_type in {"RUNWAY", "TAXIWAY", "APRON", "STAND", "OTHER"}]
    for track_id in sorted(grouped):
        ordered = sorted(grouped[track_id], key=lambda item: (item.timestamp_sec, item.frame_index))
        samples = [_sample(item, visible, frame_width, frame_height) for item in ordered]
        for segment in _segments(samples, parameters.gap_sec):
            summaries.append(
                _summarize(
                    track_id,
                    ordered[-1].class_name if ordered else "",
                    segment,
                    cameras,
                    visible,
                    frame_width,
                    frame_height,
                    metric_calibration,
                    parameters,
                    formula,
                    estimator,
                )
            )
    return summaries


def _sample(
    track: TrackObservation,
    zones: list[ZoneRecord],
    frame_width: int,
    frame_height: int,
) -> Sample:
    center_x = (track.bbox.x1 + track.bbox.x2) / 2
    center_y = (track.bbox.y1 + track.bbox.y2) / 2
    anchor_x = center_x
    anchor_y = track.bbox.y2
    width = max(0.0, track.bbox.x2 - track.bbox.x1)
    height = max(0.0, track.bbox.y2 - track.bbox.y1)
    zone_id = None
    zone_type = None
    if zones and frame_width > 0 and frame_height > 0:
        point = NormPoint.model_construct(x=anchor_x / frame_width, y=anchor_y / frame_height)
        if 0 <= point.x <= 1 and 0 <= point.y <= 1:
            chosen = choose_zone(point, zones)
            if chosen is not None:
                zone_id = chosen.id
                zone_type = chosen.zone_type
    return Sample(
        frame_index=track.frame_index,
        timestamp_sec=track.timestamp_sec,
        center_x=center_x,
        center_y=center_y,
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        area=width * height,
        confidence=track.confidence,
        zone_id=zone_id,
        zone_type=zone_type,
    )


def _segments(samples: list[Sample], gap_sec: float) -> list[list[Sample]]:
    if not samples:
        return []
    groups = [[samples[0]]]
    for sample in samples[1:]:
        if sample.timestamp_sec - groups[-1][-1].timestamp_sec > gap_sec:
            groups.append([sample])
        else:
            groups[-1].append(sample)
    return groups


def _summarize(
    track_id: str,
    class_name: str,
    samples: list[Sample],
    cameras: dict[int, CameraMotion],
    zones: list[ZoneRecord],
    frame_width: int,
    frame_height: int,
    metric_calibration: bool,
    parameters: SceneParameters,
    formula: FormulaParameters,
    estimator: str,
) -> TrajectorySummary:
    steps = _steps(samples, cameras, frame_width, frame_height, parameters, formula)
    camera_status, camera_reliability = _camera_summary(samples, steps, cameras, formula)
    velocities = _usable_velocities(steps, camera_status)
    duration = samples[-1].timestamp_sec - samples[0].timestamp_sec if len(samples) >= 2 else 0.0
    invalid_ratio = _invalid_ratio(steps)
    continuity = _continuity(steps, duration, parameters.gap_sec)
    speeds = [math.hypot(*vector) for vector in velocities if vector is not None]
    median_px = _median(speeds)
    width = float(frame_width) if frame_width > 0 else None
    median_fw = None if median_px is None or width is None else median_px / width
    times = [step.timestamp_sec for step, vector in zip(steps, _aligned_velocities(steps, camera_status)) if vector is not None]
    speed_series = [math.hypot(*vector) / width for vector in _aligned_velocities(steps, camera_status) if vector is not None and width]
    acceleration = None if width is None else ols_slope(times, speed_series)
    heading = _heading(velocities)
    stability, _resultant, _cv, stability_reason = motion_consistency(velocities, formula)
    smoothness = trajectory_smoothness(velocities, parameters.turn_ref_rad, formula.speed_epsilon_px_s)
    raw_stability = stability
    raw_smoothness = smoothness
    raw_speed = median_px
    raw_acceleration = acceleration
    chosen = estimate_method(
        estimator,
        steps,
        camera_status,
        frame_width=frame_width,
        camera_reliability=camera_reliability,
        continuity=continuity,
        turn_ref_rad=parameters.turn_ref_rad,
        formula=formula,
    )
    estimator_reason = chosen.reason
    if estimator != "raw":
        heading = chosen.heading_rad
        stability = chosen.heading_stability
        smoothness = chosen.smoothness
        acceleration = chosen.acceleration_frame_widths_per_s2
        if chosen.median_speed_px_s is not None:
            median_px = chosen.median_speed_px_s
            median_fw = None if width is None else median_px / width
        velocities = chosen.velocities
        if chosen.reason and chosen.heading_stability is None and camera_status == "estimated":
            stability_reason = chosen.reason
    stationary = None if median_fw is None else exponential_decay(median_fw, parameters.speed_ref_frame_widths_per_sec)
    moving = None
    if median_fw is not None:
        stayed = exponential_decay(median_fw, parameters.move_ref_frame_widths_per_sec)
        moving = None if stayed is None else 1.0 - stayed
    taxi_band = None if median_fw is None else band_support(
        median_fw,
        parameters.taxi_low_frame_widths_per_sec,
        parameters.taxi_high_frame_widths_per_sec,
    )
    scale = scale_stability([sample.area for sample in samples])
    path = _path(samples, frame_width, frame_height)
    confidences = [sample.confidence for sample in samples]
    observation = None
    if continuity is not None and confidences:
        observation = max(0.0, min(1.0, _median(confidences) * continuity))
        if invalid_ratio > 0.2:
            observation *= 0.25
    raw_displacement = _displacement(steps, camera_status)
    displacement = chosen.displacement_px if chosen.displacement_px is not None else raw_displacement
    zone = _zones(samples, steps, zones, frame_width, frame_height, velocities, heading, median_px, parameters)
    reasons: list[str] = []
    if class_name.lower() not in AIRCRAFT:
        reasons.append("Track label is not an aircraft class.")
    if frame_width <= 0 or frame_height <= 0:
        reasons.append("Frame size is unknown, so image motion is not interpreted.")
    if len(samples) < parameters.min_observations or duration + 1e-9 < min(parameters.min_taxi_sec, parameters.min_window_sec):
        reasons.append("The track segment is too short to commit an activity.")
    if invalid_ratio > 0.2:
        reasons.append("Timestamps are invalid, so speed is not trusted.")
    if stability_reason and stability is None and camera_status != "invalid":
        reasons.append(stability_reason)
    if camera_status == "invalid":
        reasons.append("Camera motion estimate was rejected.")
    elif camera_status == "unavailable":
        reasons.append("Camera motion was not estimated, so image speed is not separated from camera motion.")
    metric_reason = (
        "A surveyed physical calibration is present, but this engine still does not convert pixels to meters."
        if metric_calibration
        else "Metric aircraft velocity is not reported. The reference homography is not a surveyed metric calibration."
    )
    return TrajectorySummary(
        track_id=track_id,
        class_name=class_name,
        aircraft=class_name.lower() in AIRCRAFT,
        frame_width=frame_width,
        frame_height=frame_height,
        start_sec=samples[0].timestamp_sec,
        end_sec=samples[-1].timestamp_sec,
        duration_sec=duration,
        samples=samples,
        steps=steps,
        camera_status=camera_status,
        camera_reliability=camera_reliability,
        displacement_px=displacement,
        raw_displacement_px=raw_displacement,
        estimator_path_px=chosen.path_px,
        median_speed_px_s=median_px,
        median_speed_frame_widths_per_sec=median_fw,
        acceleration_frame_widths_per_s2=acceleration,
        heading_rad=heading,
        heading_stability=stability,
        smoothness=smoothness,
        stationary_likelihood=stationary,
        moving_likelihood=moving,
        taxi_band=taxi_band,
        scale_stability=scale,
        continuity=continuity,
        observation_reliability=observation,
        invalid_timestamp_ratio=invalid_ratio,
        path_frame_widths=path,
        metric_speed_mps=None,
        metric_reason=metric_reason,
        zone=zone,
        reasons=reasons,
        trajectory_estimator=estimator,
        raw_heading_stability=raw_stability,
        raw_smoothness=raw_smoothness,
        raw_median_speed_px_s=raw_speed,
        raw_acceleration_frame_widths_per_s2=raw_acceleration,
        heading_reliability=chosen.heading_reliability,
        position_noise_px=chosen.position_noise_px,
        meaningful_steps=chosen.meaningful_steps,
        estimator_reason=estimator_reason,
    )


def _steps(
    samples: list[Sample],
    cameras: dict[int, CameraMotion],
    frame_width: int,
    frame_height: int,
    parameters: SceneParameters,
    formula: FormulaParameters,
) -> list[Step]:
    del parameters
    steps: list[Step] = []
    for index in range(1, len(samples)):
        previous = samples[index - 1]
        current = samples[index]
        dt = current.timestamp_sec - previous.timestamp_sec
        camera = cameras.get(current.frame_index)
        status = "unavailable" if camera is None else camera.status
        if dt <= 1e-6 or not math.isfinite(dt):
            steps.append(
                Step(current.timestamp_sec, None, status, None, None, None, current.zone_id, current.zone_type)
            )
            continue
        raw = ((current.center_x - previous.center_x) / dt, (current.center_y - previous.center_y) / dt)
        compensated = None
        if status == "estimated" and camera is not None and camera.homography is not None and frame_width > 0:
            from app.research.formulas import compensate_motion

            motion = compensate_motion(
                (previous.center_x, previous.center_y),
                (current.center_x, current.center_y),
                camera,
                dt,
                frame_width,
                frame_height,
                formula,
            )
            status = motion.status
            compensated = motion.compensated_velocity_px_s
            if motion.raw_velocity_px_s is not None:
                raw = motion.raw_velocity_px_s
        used = compensated if status == "compensated" else None
        steps.append(
            Step(
                current.timestamp_sec,
                dt,
                "estimated" if status == "compensated" else status,
                raw,
                compensated,
                used,
                current.zone_id,
                current.zone_type,
            )
        )
    return steps


def _camera_summary(
    samples: list[Sample],
    steps: list[Step],
    cameras: dict[int, CameraMotion],
    formula: FormulaParameters,
) -> tuple[str, float | None]:
    del formula
    if not steps:
        return "unavailable", None
    statuses = [step.camera_status for step in steps]
    invalid_fraction = sum(status == "invalid" for status in statuses) / len(statuses)
    estimated_fraction = sum(status == "estimated" for status in statuses) / len(statuses)
    if invalid_fraction > 0.4:
        summary = "invalid"
    elif estimated_fraction >= 0.6:
        summary = "estimated"
    else:
        summary = "unavailable"
    reliabilities: list[float] = []
    for sample in samples[1:]:
        camera = cameras.get(sample.frame_index)
        if camera is None or camera.status != "estimated":
            continue
        value, _reason = calibration_reliability(camera)
        if value is not None:
            reliabilities.append(value)
    reliability = _median(reliabilities) if reliabilities else None
    if summary != "estimated":
        reliability = None
    return summary, reliability


def _usable_velocities(steps: list[Step], camera_status: str) -> list[tuple[float, float] | None]:
    return _aligned_velocities(steps, camera_status)


def _aligned_velocities(steps: list[Step], camera_status: str) -> list[tuple[float, float] | None]:
    vectors: list[tuple[float, float] | None] = []
    for step in steps:
        if step.dt_sec is None or step.raw_velocity_px_s is None:
            vectors.append(None)
            continue
        if camera_status == "invalid":
            vectors.append(None)
        elif camera_status == "estimated":
            vectors.append(step.compensated_velocity_px_s if step.camera_status == "estimated" else None)
        else:
            vectors.append(step.raw_velocity_px_s)
    return vectors


def _displacement(steps: list[Step], camera_status: str) -> tuple[float, float] | None:
    total_x = 0.0
    total_y = 0.0
    used = 0
    for step, vector in zip(steps, _aligned_velocities(steps, camera_status)):
        if vector is None or step.dt_sec is None:
            continue
        total_x += vector[0] * step.dt_sec
        total_y += vector[1] * step.dt_sec
        used += 1
    if used == 0:
        return None
    return total_x, total_y


def _invalid_ratio(steps: list[Step]) -> float:
    if not steps:
        return 1.0
    bad = sum(1 for step in steps if step.dt_sec is None)
    return bad / len(steps)


def _continuity(steps: list[Step], duration: float, gap_sec: float) -> float | None:
    del gap_sec
    if len(steps) < 1 or duration <= 0:
        return 0.0
    dts = [step.dt_sec for step in steps if step.dt_sec]
    if not dts:
        return 0.0
    ordered = sorted(dts)
    median_dt = ordered[len(ordered) // 2]
    missing = sum(max(0.0, step.dt_sec - 2 * median_dt) for step in steps if step.dt_sec)
    ratio = missing / duration if duration > 0 else 1.0
    return max(0.0, min(1.0, 1.0 - ratio))


def _heading(velocities: list[tuple[float, float] | None]) -> float | None:
    usable = [vector for vector in velocities if vector is not None and math.hypot(*vector) > 1e-6]
    if len(usable) < 3:
        return None
    total_x = sum(vector[0] for vector in usable)
    total_y = sum(vector[1] for vector in usable)
    if math.hypot(total_x, total_y) <= 1e-6:
        return None
    return math.atan2(total_y, total_x)


def _path(samples: list[Sample], frame_width: int, frame_height: int) -> float:
    if frame_width <= 0 or frame_height <= 0:
        return 0.0
    total = 0.0
    for previous, current in zip(samples, samples[1:]):
        total += math.hypot(
            (current.center_x - previous.center_x) / frame_width,
            (current.center_y - previous.center_y) / frame_height,
        )
    return total


def _zones(
    samples: list[Sample],
    steps: list[Step],
    zones: list[ZoneRecord],
    frame_width: int,
    frame_height: int,
    velocities: list[tuple[float, float] | None],
    heading: float | None,
    median_speed_px_s: float | None,
    parameters: SceneParameters,
) -> ZoneFacts:
    if not zones:
        return ZoneFacts(
            False, None, None, None, None, None, None, None, [], 0.0, None, None, False,
            "No operator zone is confirmed. AeroScapes labels are not used as zones.",
        )
    labels = [sample.zone_type for sample in samples]
    counts: dict[str, int] = {}
    ids: dict[str, str] = {}
    for sample in samples:
        if sample.zone_type:
            counts[sample.zone_type] = counts.get(sample.zone_type, 0) + 1
            if sample.zone_id:
                ids[sample.zone_type] = sample.zone_id
    majority = None
    majority_id = None
    occupancy = 0.0
    majority = None
    majority_id = None
    occupancy = 0.0
    if counts:
        majority = max(counts, key=lambda name: (counts[name], name))
        occupancy = counts[majority] / len(samples)
        majority_id = ids.get(majority)
        if occupancy < parameters.zone_occupancy_floor:
            majority = None
            majority_id = None
    parking = sum(label in PARKING_ZONES for label in labels) / len(labels)
    taxi = sum(label in TAXI_ZONES for label in labels) / len(labels)
    runway = sum(label in RUNWAY_ZONES for label in labels) / len(labels)
    consistency = occupancy if counts else 0.0
    transitions: list[tuple[str | None, str | None, float]] = []
    for previous, current in zip(samples, samples[1:]):
        if previous.zone_id != current.zone_id:
            transitions.append((previous.zone_type, current.zone_type, current.timestamp_sec))
    stationary_sec = 0.0
    threshold = parameters.stationary_frame_widths_per_sec * frame_width if frame_width > 0 else parameters.stationary_frame_widths_per_sec
    for step, vector in zip(steps, velocities):
        if step.dt_sec is None or step.zone_type is None or vector is None:
            continue
        if math.hypot(*vector) <= threshold:
            stationary_sec += step.dt_sec
    axis = None
    ratio = None
    runway_zone = next((zone for zone in zones if zone.zone_type == "RUNWAY" and zone.visible), None)
    if runway_zone is not None and runway > 0 and frame_width > 0 and frame_height > 0:
        pixels = [(point.x * frame_width, point.y * frame_height) for point in runway_zone.vertices]
        axis, ratio = polygon_axis(pixels)
        if ratio is None or ratio < parameters.runway_axis_ratio:
            axis = None
    alignment = axis_alignment(heading, axis)
    entered = _entered(samples)
    reason = "Operator camera-space zones. Tracks are not projected onto a reference map."
    if median_speed_px_s is None:
        reason = "Operator zones are present. Motion inside them is not trusted yet."
    return ZoneFacts(
        True,
        majority,
        majority_id,
        occupancy if counts else 0.0,
        parking,
        taxi,
        runway,
        consistency,
        transitions,
        stationary_sec,
        axis,
        alignment,
        entered,
        reason,
    )


def _entered(samples: list[Sample]) -> bool:
    if len(samples) < 5:
        return False
    head = samples[: max(1, len(samples) // 5)]
    tail = samples[-max(1, len(samples) // 5) :]
    head_runway = sum(sample.zone_type == "RUNWAY" for sample in head) / len(head)
    tail_runway = sum(sample.zone_type == "RUNWAY" for sample in tail) / len(tail)
    return head_runway < 0.5 and tail_runway >= 0.8


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]
