"""Image-plane motion features. Speeds are not aircraft ground speed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.schemas.analysis import TrackObservation
from app.schemas.zones import ZoneRecord
from app.services.zones import choose_zone

AIRCRAFT_CLASSES = {"airplane", "aircraft", "plane"}


@dataclass
class MotionStep:
    timestamp_sec: float
    dt_sec: float | None
    pixel_speed: float | None
    norm_speed: float | None
    direction: float | None
    acceleration: float | None
    scale_rate: float | None


@dataclass
class MotionSample:
    timestamp_sec: float
    frame_index: int
    center_x: float
    center_y: float
    anchor_x: float
    anchor_y: float
    box_width: float
    box_height: float
    area: float
    aspect: float
    zone_type: str | None
    smoothed_speed: float | None = None


@dataclass
class TrackMotion:
    track_id: str
    class_name: str
    frame_width: int = 0
    frame_height: int = 0
    gap_sec: float = 1.0
    samples: list[MotionSample] = field(default_factory=list)
    steps: list[MotionStep] = field(default_factory=list)
    duration_sec: float = 0.0
    missing_ratio: float = 0.0
    fragmented: bool = False
    unstable: bool = False
    camera_motion: bool = False
    camera_zoom: bool = False
    warnings: list[str] = field(default_factory=list)

    @property
    def segments(self) -> list[list[MotionSample]]:
        if not self.samples:
            return []
        groups: list[list[MotionSample]] = [[self.samples[0]]]
        for sample in self.samples[1:]:
            gap = sample.timestamp_sec - groups[-1][-1].timestamp_sec
            if gap > self.gap_sec:
                groups.append([sample])
            else:
                groups[-1].append(sample)
        return groups


def extract_motions(
    tracks: list[TrackObservation],
    zones: list[ZoneRecord],
    *,
    frame_width: int,
    frame_height: int,
    gap_sec: float = 1.0,
) -> list[TrackMotion]:
    grouped: dict[str, list[TrackObservation]] = {}
    for track in tracks:
        if track.source != "tracker":
            continue
        grouped.setdefault(track.track_id, []).append(track)
    motions = [
        _one_track(track_id, items, zones, frame_width, frame_height, gap_sec)
        for track_id, items in sorted(grouped.items())
    ]
    _flag_camera(motions)
    return motions


def _one_track(
    track_id: str,
    items: list[TrackObservation],
    zones: list[ZoneRecord],
    frame_width: int,
    frame_height: int,
    gap_sec: float,
) -> TrackMotion:
    ordered = sorted(items, key=lambda item: (item.timestamp_sec, item.frame_index))
    motion = TrackMotion(
        track_id=track_id,
        class_name=ordered[-1].class_name if ordered else "",
        frame_width=frame_width,
        frame_height=frame_height,
        gap_sec=gap_sec,
    )
    if ordered and ordered[-1].class_name.lower() not in AIRCRAFT_CLASSES:
        motion.unstable = True
        motion.warnings.append("The track label is not an aircraft class.")
    if frame_width <= 0 or frame_height <= 0:
        motion.unstable = True
        motion.warnings.append("Frame size is unknown, so image motion is not interpreted.")
        return motion
    for item in ordered:
        width = max(0.0, item.bbox.x2 - item.bbox.x1) / frame_width
        height = max(0.0, item.bbox.y2 - item.bbox.y1) / frame_height
        center_x = ((item.bbox.x1 + item.bbox.x2) / 2) / frame_width
        anchor_y = item.bbox.y2 / frame_height
        zone = None
        if zones and 0 <= center_x <= 1 and 0 <= anchor_y <= 1:
            from app.schemas.zones import NormPoint

            chosen = choose_zone(NormPoint(x=center_x, y=anchor_y), zones)
            zone = chosen.zone_type if chosen else None
        motion.samples.append(
            MotionSample(
                timestamp_sec=item.timestamp_sec,
                frame_index=item.frame_index,
                center_x=center_x,
                center_y=((item.bbox.y1 + item.bbox.y2) / 2) / frame_height,
                anchor_x=center_x,
                anchor_y=anchor_y,
                box_width=width,
                box_height=height,
                area=width * height,
                aspect=(width / height) if height > 1e-6 else 0.0,
                zone_type=zone,
            )
        )
    _steps(motion)
    _quality(motion, ordered, gap_sec)
    return motion


def _steps(motion: TrackMotion) -> None:
    speeds: list[float] = []
    for index in range(1, len(motion.samples)):
        previous = motion.samples[index - 1]
        current = motion.samples[index]
        dt = current.timestamp_sec - previous.timestamp_sec
        if dt <= 1e-6:
            motion.steps.append(MotionStep(current.timestamp_sec, None, None, None, None, None, None))
            continue
        dx = current.center_x - previous.center_x
        dy = current.center_y - previous.center_y
        norm_speed = math.hypot(dx, dy) / dt
        pixel_speed = math.hypot(dx * motion.frame_width, dy * motion.frame_height) / dt
        direction = math.atan2(dy, dx)
        scale_rate = (current.area - previous.area) / dt
        accel = None if not speeds else (norm_speed - speeds[-1]) / dt
        speeds.append(norm_speed)
        motion.steps.append(
            MotionStep(current.timestamp_sec, dt, pixel_speed, norm_speed, direction, accel, scale_rate)
        )
    smoothed = _median_smooth([step.norm_speed for step in motion.steps])
    step_index = 0
    for sample_index in range(1, len(motion.samples)):
        speed = smoothed[step_index] if step_index < len(smoothed) else None
        motion.samples[sample_index].smoothed_speed = speed
        step_index += 1


def _median_smooth(values: list[float | None], radius: int = 1) -> list[float | None]:
    smoothed: list[float | None] = []
    for index, value in enumerate(values):
        window = [item for item in values[max(0, index - radius) : index + radius + 1] if item is not None]
        if not window or value is None:
            smoothed.append(value)
            continue
        ordered = sorted(window)
        smoothed.append(ordered[len(ordered) // 2])
    return smoothed


def _quality(motion: TrackMotion, observations: list[TrackObservation], gap_sec: float) -> None:
    if len(motion.samples) < 2:
        motion.duration_sec = 0.0
        motion.missing_ratio = 1.0
        motion.unstable = True
        motion.warnings.append("The track is too short to judge activity.")
        return
    motion.duration_sec = motion.samples[-1].timestamp_sec - motion.samples[0].timestamp_sec
    dts = [step.dt_sec for step in motion.steps if step.dt_sec]
    bad = sum(1 for step in motion.steps if step.dt_sec is None)
    if dts:
        ordered = sorted(dts)
        median_dt = ordered[len(ordered) // 2]
        missing = sum(max(0.0, step.dt_sec - 2 * median_dt) for step in motion.steps if step.dt_sec)
        motion.missing_ratio = missing / motion.duration_sec if motion.duration_sec > 0 else 1.0
        if any(step.dt_sec and step.dt_sec > gap_sec for step in motion.steps):
            motion.fragmented = True
            motion.warnings.append("A time gap splits this track. Later samples are not treated as the same continuous action.")
    else:
        motion.missing_ratio = 1.0
    if motion.steps and bad / len(motion.steps) > 0.2:
        motion.unstable = True
        motion.warnings.append("Timestamps are missing or repeated, so speed is unreliable.")
    confidences = [item.confidence for item in observations]
    median_confidence = sorted(confidences)[len(confidences) // 2]
    aspects = [sample.aspect for sample in motion.samples if sample.aspect > 0]
    aspect_change = 0.0
    if len(aspects) >= 2 and aspects[0] > 0:
        aspect_change = abs(aspects[-1] - aspects[0]) / aspects[0]
    if median_confidence < 0.15 or (aspect_change > 0.75 and _path_length(motion) < 0.04):
        motion.unstable = True
        motion.warnings.append("The box is unstable or the confidence is too low.")
    if motion.missing_ratio > 0.45:
        motion.warnings.append("Many frames are missing inside the track.")


def _path_length(motion: TrackMotion) -> float:
    total = 0.0
    for index in range(1, len(motion.samples)):
        previous = motion.samples[index - 1]
        current = motion.samples[index]
        total += math.hypot(current.center_x - previous.center_x, current.center_y - previous.center_y)
    return total


def _flag_camera(motions: list[TrackMotion]) -> None:
    vectors: list[tuple[TrackMotion, float, float]] = []
    scale_rates: list[tuple[TrackMotion, float]] = []
    for motion in motions:
        speeds = [(step.direction, step.norm_speed) for step in motion.steps if step.direction is not None and step.norm_speed]
        if not speeds:
            continue
        vx = sum(math.cos(direction) * speed for direction, speed in speeds) / len(speeds)
        vy = sum(math.sin(direction) * speed for direction, speed in speeds) / len(speeds)
        vectors.append((motion, vx, vy))
        rates = [step.scale_rate for step in motion.steps if step.scale_rate is not None]
        if rates:
            scale_rates.append((motion, sum(rates) / len(rates)))
    for index, (left, lx, ly) in enumerate(vectors):
        left_speed = math.hypot(lx, ly)
        if left_speed < 0.02:
            continue
        for right, rx, ry in vectors[index + 1 :]:
            right_speed = math.hypot(rx, ry)
            if right_speed < 0.02:
                continue
            cosine = (lx * rx + ly * ry) / (left_speed * right_speed)
            ratio = min(left_speed, right_speed) / max(left_speed, right_speed)
            if cosine >= 0.85 and ratio >= 0.6:
                left.camera_motion = True
                right.camera_motion = True
                left.warnings.append("Several tracks move together, so the camera may be moving.")
                right.warnings.append("Several tracks move together, so the camera may be moving.")
    for index, (left, left_rate) in enumerate(scale_rates):
        if abs(left_rate) < 1e-4:
            continue
        for right, right_rate in scale_rates[index + 1 :]:
            if left_rate * right_rate <= 0:
                continue
            ratio = min(abs(left_rate), abs(right_rate)) / max(abs(left_rate), abs(right_rate))
            if ratio >= 0.6 and abs(left_rate) > 0.002 and abs(right_rate) > 0.002:
                left.camera_zoom = True
                right.camera_zoom = True
                left.warnings.append("Several boxes change size together, so the camera may be zooming.")
                right.warnings.append("Several boxes change size together, so the camera may be zooming.")
