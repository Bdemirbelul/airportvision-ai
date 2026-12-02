"""Explainable temporal rules. A sequence model can replace RuleActivityClassifier later."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.schemas.activity import CLASSIFIER_VERSION, ActivityEvent, ActivityInterval, TrailPoint
from app.services.activity_features import MotionSample, TrackMotion

AIRCRAFT = {"airplane", "aircraft", "plane"}


@dataclass(frozen=True)
class ActivityThresholds:
    window_sec: float = 2.0
    confirm_hits: int = 3
    min_parked_sec: float = 2.0
    min_taxi_sec: float = 1.5
    min_runway_sec: float = 1.0
    provisional_sec: float = 0.8
    stationary_speed: float = 0.02
    taxi_speed_low: float = 0.035
    taxi_speed_high: float = 0.35
    path_stationary: float = 0.06
    direction_resultant_min: float = 0.75
    scale_stable_low: float = 0.85
    scale_stable_high: float = 1.18
    scale_grow: float = 1.25
    scale_shrink: float = 0.8
    max_missing_ratio: float = 0.4
    min_observations: int = 4


@dataclass
class Vote:
    activity: str
    evidence: list[str]
    warnings: list[str]
    score: float


class RuleActivityClassifier:
    """Image-plane rules. Speeds are frame-widths per second, never knots."""

    version = CLASSIFIER_VERSION

    def classify(
        self,
        motions: list[TrackMotion],
        analysis_id: str,
        thresholds: ActivityThresholds | None = None,
    ) -> tuple[list[ActivityInterval], list[ActivityEvent]]:
        settings = thresholds or ActivityThresholds()
        intervals: list[ActivityInterval] = []
        events: list[ActivityEvent] = []
        for motion in motions:
            produced = _classify_motion(motion, analysis_id, settings, self.version)
            intervals.extend(produced)
            events.extend(_events_for(produced, analysis_id, self.version))
        intervals.sort(key=lambda item: (item.start_timestamp_sec, item.track_id))
        events.sort(key=lambda item: (item.timestamp_sec, item.track_id, item.event_type))
        return intervals, _dedupe_events(events)


def commit_labels(raw: list[str], hits: int) -> list[str]:
    """Keep the previous label until a new one wins several windows in a row."""
    committed: list[str] = []
    active = "unknown"
    pending = "unknown"
    run = 0
    required = max(1, hits)
    for label in raw:
        if label == pending:
            run += 1
        else:
            pending = label
            run = 1
        if run >= required:
            active = pending
        committed.append(active)
    return committed


def _classify_motion(motion: TrackMotion, analysis_id: str, settings: ActivityThresholds, version: str) -> list[ActivityInterval]:
    intervals: list[ActivityInterval] = []
    for segment in motion.segments:
        intervals.extend(_classify_segment(motion, segment, analysis_id, settings, version))
    return intervals


def _classify_segment(
    motion: TrackMotion,
    segment: list[MotionSample],
    analysis_id: str,
    settings: ActivityThresholds,
    version: str,
) -> list[ActivityInterval]:
    duration = segment[-1].timestamp_sec - segment[0].timestamp_sec
    warnings = list(dict.fromkeys(motion.warnings))
    if motion.class_name.lower() not in AIRCRAFT:
        return [_make(analysis_id, motion, segment, "unknown", "unknown", 0.0, ["Track label is not an aircraft class."], warnings, version)]
    if len(segment) < settings.min_observations or duration < settings.provisional_sec:
        return [_make(analysis_id, motion, segment, "unknown", "unknown", 0.0, ["Too few observations for a temporal judgment."], warnings, version)]
    windows = _windows(segment, settings.window_sec)
    raw = [_vote(window, motion, settings).activity for window in windows] or ["unknown"]
    if raw and all(label == raw[0] for label in raw):
        vote = _vote(segment, motion, settings)
        status = _status(vote.activity, duration, len(raw) >= settings.confirm_hits, settings)
        activity = vote.activity if status != "unknown" else "unknown"
        if status == "unknown" and vote.activity != "unknown":
            vote.evidence.append("The cue set does not last long enough to confirm.")
            vote.score = min(vote.score, 0.4)
        return [_make(analysis_id, motion, segment, activity, "unknown" if activity == "unknown" else status, vote.score, vote.evidence, warnings + vote.warnings, version)]
    committed = commit_labels(raw, settings.confirm_hits)
    return _split_runs(motion, segment, windows, committed, analysis_id, settings, version, warnings)


def _windows(samples: list[MotionSample], window_sec: float) -> list[list[MotionSample]]:
    windows: list[list[MotionSample]] = []
    for end, sample in enumerate(samples):
        begin = end
        while begin > 0 and sample.timestamp_sec - samples[begin - 1].timestamp_sec <= window_sec:
            begin -= 1
        chunk = samples[begin : end + 1]
        if len(chunk) >= 3 and chunk[-1].timestamp_sec - chunk[0].timestamp_sec >= 0.4:
            windows.append(chunk)
    return windows


def _vote(samples: list[MotionSample], motion: TrackMotion, settings: ActivityThresholds) -> Vote:
    cues = _cues(samples, motion, settings)
    eligible = [vote for vote in (_parked(cues), _taxi(cues), _takeoff(cues), _landing(cues)) if vote is not None]
    if len(eligible) == 1:
        return eligible[0]
    reason = "Cues are contradictory." if len(eligible) > 1 else "Independent cues are incomplete."
    warnings: list[str] = []
    if motion.camera_motion:
        warnings.append("Camera motion is a competing explanation for the image movement.")
    if motion.camera_zoom:
        warnings.append("A shared change in box size is not treated as takeoff or landing.")
    return Vote("unknown", [reason, *cues["notes"]], warnings, min(0.4, max((item.score for item in eligible), default=0.2)))


def _cues(samples: list[MotionSample], motion: TrackMotion, settings: ActivityThresholds) -> dict:
    speeds = [sample.smoothed_speed for sample in samples if sample.smoothed_speed is not None]
    if not speeds:
        speeds = [
            step.norm_speed
            for step in motion.steps
            if step.norm_speed is not None and samples[0].timestamp_sec <= step.timestamp_sec <= samples[-1].timestamp_sec
        ]
    path = 0.0
    for index in range(1, len(samples)):
        path += math.hypot(samples[index].center_x - samples[index - 1].center_x, samples[index].center_y - samples[index - 1].center_y)
    areas = [sample.area for sample in samples]
    scale_ratio = areas[-1] / areas[0] if areas and areas[0] > 1e-8 else 1.0
    deltas = [areas[index] - areas[index - 1] for index in range(1, len(areas))]
    directions = [
        step.direction
        for step in motion.steps
        if step.direction is not None
        and step.norm_speed is not None
        and step.norm_speed >= settings.stationary_speed
        and samples[0].timestamp_sec <= step.timestamp_sec <= samples[-1].timestamp_sec
    ]
    early, late = _thirds(speeds)
    median_speed = _median(speeds)
    return {
        "median_speed": median_speed,
        "path": path,
        "scale_ratio": scale_ratio,
        "grow_fraction": (sum(step > 0 for step in deltas) / len(deltas)) if deltas else 0.0,
        "shrink_fraction": (sum(step < 0 for step in deltas) / len(deltas)) if deltas else 0.0,
        "direction": _resultant(directions),
        "speed_increase": late > max(settings.taxi_speed_low, early * 1.4) and early > 0,
        "zone": _majority(samples, 0.6),
        "entered_runway": _entered_runway(samples),
        "duration": samples[-1].timestamp_sec - samples[0].timestamp_sec,
        "continuous": motion.missing_ratio <= settings.max_missing_ratio and not motion.unstable,
        "camera_motion": motion.camera_motion,
        "camera_zoom": motion.camera_zoom,
        "settings": settings,
        "notes": [
            f"Median image-plane speed {median_speed:.3f} frame-widths/s. This is not ground speed.",
            f"Box scale ratio {scale_ratio:.2f}.",
        ],
    }


def _parked(cues: dict) -> Vote | None:
    settings: ActivityThresholds = cues["settings"]
    if not (
        cues["median_speed"] < settings.stationary_speed
        and cues["path"] <= settings.path_stationary
        and settings.scale_stable_low <= cues["scale_ratio"] <= settings.scale_stable_high
        and cues["continuous"]
        and not cues["camera_motion"]
        and not cues["camera_zoom"]
        and cues["zone"] in {"STAND", "APRON"}
    ):
        return None
    return Vote(
        "parked",
        [
            "Image position stays nearly fixed across the window.",
            "Box scale stays steady, so zoom does not explain the stationary image.",
            f"Most anchors lie in a {cues['zone'].lower()} polygon.",
            "A fixed image position alone is not treated as proof of parking.",
        ],
        ["This estimate does not approve ground contact or schematic projection."],
        0.86,
    )


def _taxi(cues: dict) -> Vote | None:
    settings: ActivityThresholds = cues["settings"]
    if not (
        settings.taxi_speed_low <= cues["median_speed"] <= settings.taxi_speed_high
        and cues["direction"] >= settings.direction_resultant_min
        and settings.scale_stable_low <= cues["scale_ratio"] <= settings.scale_stable_high
        and cues["continuous"]
        and not cues["camera_motion"]
        and not cues["camera_zoom"]
        and cues["zone"] in {"TAXIWAY", "APRON"}
    ):
        return None
    return Vote(
        "taxiing",
        [
            "Image motion continues in one direction.",
            "Box scale stays in a narrow band.",
            f"Most anchors lie in a {cues['zone'].lower()} polygon.",
            "Presence in a taxiway polygon is supporting context, not proof by itself.",
        ],
        ["Image speed is not converted to knots or meters per second."],
        0.84,
    )


def _takeoff(cues: dict) -> Vote | None:
    settings: ActivityThresholds = cues["settings"]
    scale_up = cues["scale_ratio"] >= settings.scale_grow and cues["grow_fraction"] >= 0.6 and not cues["camera_zoom"]
    if not (
        cues["zone"] == "RUNWAY"
        and cues["median_speed"] >= settings.taxi_speed_low
        and cues["direction"] >= settings.direction_resultant_min
        and (cues["speed_increase"] or scale_up)
        and cues["continuous"]
        and not cues["camera_motion"]
    ):
        return None
    return Vote(
        "takeoff",
        [
            "The anchor stays on a runway polygon while the image motion continues.",
            "Speed rises across the window." if cues["speed_increase"] else "The box grows while the track moves.",
            "A larger box alone is not treated as takeoff.",
        ],
        [
            "Classifier estimate only. This is not a verified aircraft operation.",
            "Takeoff does not establish ground contact for the whole sequence.",
        ],
        0.8,
    )


def _landing(cues: dict) -> Vote | None:
    settings: ActivityThresholds = cues["settings"]
    scale_down = cues["scale_ratio"] <= settings.scale_shrink and cues["shrink_fraction"] >= 0.6 and not cues["camera_zoom"]
    if not (
        cues["zone"] == "RUNWAY"
        and cues["median_speed"] >= settings.stationary_speed
        and cues["direction"] >= settings.direction_resultant_min
        and (scale_down or cues["entered_runway"])
        and cues["continuous"]
        and not cues["camera_motion"]
    ):
        return None
    return Vote(
        "landing",
        [
            "The anchor is on a runway polygon during sustained image motion.",
            "The box shrinks across the window." if scale_down else "The track moves onto the runway polygon.",
            "A shrinking box alone is not treated as landing.",
        ],
        [
            "Classifier estimate only. This is not a verified aircraft operation.",
            "Landing does not establish ground contact for the whole sequence.",
        ],
        0.8,
    )


def _status(activity: str, duration: float, hits_met: bool, settings: ActivityThresholds) -> str:
    if activity == "unknown":
        return "unknown"
    minimum = {"parked": settings.min_parked_sec, "taxiing": settings.min_taxi_sec, "takeoff": settings.min_runway_sec, "landing": settings.min_runway_sec}[activity]
    if hits_met and duration + 1e-9 >= minimum:
        return "confirmed"
    if duration + 1e-9 >= settings.provisional_sec:
        return "provisional"
    return "unknown"


def _split_runs(
    motion: TrackMotion,
    segment: list[MotionSample],
    windows: list[list[MotionSample]],
    committed: list[str],
    analysis_id: str,
    settings: ActivityThresholds,
    version: str,
    warnings: list[str],
) -> list[ActivityInterval]:
    if not windows:
        vote = _vote(segment, motion, settings)
        return [_make(analysis_id, motion, segment, "unknown", "unknown", vote.score, vote.evidence, warnings + vote.warnings, version)]
    intervals: list[ActivityInterval] = []
    start = 0
    for index in range(1, len(committed) + 1):
        if index < len(committed) and committed[index] == committed[start]:
            continue
        label = committed[start]
        begin = windows[start][0].timestamp_sec
        end = windows[index - 1][-1].timestamp_sec
        covered = [sample for sample in segment if begin <= sample.timestamp_sec <= end] or segment
        vote = _vote(covered, motion, settings)
        activity = label if label == "unknown" or label == vote.activity else "unknown"
        duration = covered[-1].timestamp_sec - covered[0].timestamp_sec
        status = "unknown" if activity == "unknown" else _status(activity, duration, True, settings)
        intervals.append(_make(analysis_id, motion, covered, activity, status, vote.score if activity != "unknown" else min(vote.score, 0.4), vote.evidence, warnings + vote.warnings, version))
        start = index
    return intervals


def _make(
    analysis_id: str,
    motion: TrackMotion,
    samples: list[MotionSample],
    activity: str,
    status: str,
    score: float,
    evidence: list[str],
    warnings: list[str],
    version: str,
) -> ActivityInterval:
    ground = "supporting" if activity in {"parked", "taxiing"} and status == "confirmed" else "insufficient"
    return ActivityInterval(
        analysis_id=analysis_id,
        track_id=motion.track_id,
        start_timestamp_sec=samples[0].timestamp_sec,
        end_timestamp_sec=samples[-1].timestamp_sec,
        activity=activity,  # type: ignore[arg-type]
        evidence_score=max(0.0, min(0.95, score)),
        evidence=list(dict.fromkeys(evidence)),
        warnings=list(dict.fromkeys(warnings)),
        status=status,  # type: ignore[arg-type]
        classifier_version=version,
        ground_contact_evidence=ground,  # type: ignore[arg-type]
        trail=_trail(samples),
    )


def _trail(samples: list[MotionSample]) -> list[TrailPoint]:
    if len(samples) <= 32:
        chosen = samples
    else:
        step = len(samples) / 32
        chosen = [samples[min(len(samples) - 1, int(index * step))] for index in range(32)]
    return [TrailPoint(timestamp_sec=sample.timestamp_sec, x=sample.center_x, y=sample.center_y) for sample in chosen]


def _events_for(intervals: list[ActivityInterval], analysis_id: str, version: str) -> list[ActivityEvent]:
    events: list[ActivityEvent] = []
    for interval in intervals:
        event_type = _event_type(interval)
        if event_type is None:
            continue
        events.append(
            ActivityEvent(
                analysis_id=analysis_id,
                track_id=interval.track_id,
                event_type=event_type,  # type: ignore[arg-type]
                timestamp_sec=interval.start_timestamp_sec,
                end_timestamp_sec=interval.end_timestamp_sec,
                activity=interval.activity,
                status=interval.status,
                evidence=interval.evidence,
                warnings=interval.warnings,
                classifier_version=version,
            )
        )
    return events


def _event_type(interval: ActivityInterval) -> str | None:
    if interval.activity == "parked" and interval.status == "confirmed":
        return "PARKING_OBSERVED"
    if interval.activity == "taxiing" and interval.status == "confirmed":
        return "TAXIING_OBSERVED"
    if interval.activity == "takeoff" and interval.status in {"provisional", "confirmed"}:
        return "TAKEOFF_CANDIDATE"
    if interval.activity == "landing" and interval.status in {"provisional", "confirmed"}:
        return "LANDING_CANDIDATE"
    if interval.activity == "unknown" and interval.end_timestamp_sec - interval.start_timestamp_sec >= 0.8:
        return "ACTIVITY_UNKNOWN"
    return None


def _dedupe_events(events: list[ActivityEvent]) -> list[ActivityEvent]:
    seen: set[tuple[str, str, str, float]] = set()
    unique: list[ActivityEvent] = []
    for event in events:
        key = (event.track_id, event.event_type, event.status, round(event.timestamp_sec, 2))
        if key in seen:
            continue
        seen.add(key)
        unique.append(event)
    return unique


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _resultant(angles: list[float]) -> float:
    if not angles:
        return 0.0
    return math.hypot(sum(math.sin(angle) for angle in angles), sum(math.cos(angle) for angle in angles)) / len(angles)


def _thirds(speeds: list[float]) -> tuple[float, float]:
    if len(speeds) < 3:
        median = _median(speeds)
        return median, median
    cut = max(1, len(speeds) // 3)
    return _median(speeds[:cut]), _median(speeds[-cut:])


def _majority(samples: list[MotionSample], floor: float) -> str | None:
    counts: dict[str, int] = {}
    for sample in samples:
        if sample.zone_type:
            counts[sample.zone_type] = counts.get(sample.zone_type, 0) + 1
    if not counts or not samples:
        return None
    name = max(counts, key=counts.get)
    return name if counts[name] / len(samples) >= floor else None


def _entered_runway(samples: list[MotionSample]) -> bool:
    if len(samples) < 5:
        return False
    head = samples[: max(1, len(samples) // 5)]
    tail = samples[-max(1, len(samples) // 5) :]
    head_runway = sum(sample.zone_type == "RUNWAY" for sample in head) / len(head)
    tail_runway = sum(sample.zone_type == "RUNWAY" for sample in tail) / len(tail)
    return head_runway < 0.5 and tail_runway >= 0.8
