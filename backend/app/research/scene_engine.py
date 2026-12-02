"""Scene intelligence: evidence fusion, temporal constraints, and ablations.

Ablation A is the existing rule classifier. B adds camera compensation to those
rules. C lets trajectory features veto the baseline. D is the evidence model in
this module. The four runs can share one track list, one zone list, and one
camera-motion map.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import cv2

from app.research.camera_motion import estimate_video_motion
from app.research.evidence import ActivityDecision, EvidenceTerm, Hypothesis, HypothesisScore
from app.research.formulas import DEFAULT_PARAMETERS, FormulaParameters, decide_activity, score_hypothesis
from app.research.observation import CameraMotion
from app.research.robust_trajectory import ESTIMATORS, PRODUCTION_ESTIMATOR
from app.research.scene_parameters import (
    ALLOWED_TRANSITIONS,
    DEFAULT_SCENE_PARAMETERS,
    SCENE_VERSION,
    SceneParameters,
    class_threshold,
    minimum_duration,
)
from app.research.trajectory import Sample, TrajectorySummary, split_tracks, summarize_segment
from app.schemas.activity import ActivityEvent, ActivityInterval, TrailPoint
from app.schemas.analysis import TrackObservation
from app.schemas.zones import ZoneRecord
from app.services.activity_classifier import RuleActivityClassifier, _dedupe_events, _events_for
from app.services.activity_eval import score_labels
from app.services.activity_features import TrackMotion, _median_smooth, extract_motions

ENGINE_NOTES = (
    "Evidence scores are not calibrated probabilities.",
    "Landing and takeoff use a higher score threshold than taxiing or parked.",
    "A missing required channel abstains that hypothesis instead of counting as zero support.",
)


class SceneActivityEngine:
    """Turn ByteTrack observations into evidence-supported activity intervals."""

    version = SCENE_VERSION

    def __init__(
        self,
        parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
        formula: FormulaParameters = DEFAULT_PARAMETERS,
        estimator: str = PRODUCTION_ESTIMATOR,
    ) -> None:
        if estimator not in ESTIMATORS:
            raise ValueError(f"Unknown trajectory estimator {estimator!r}.")
        self.parameters = parameters
        self.formula = formula
        self.estimator = estimator

    def classify(
        self,
        tracks: list[TrackObservation],
        zones: list[ZoneRecord],
        analysis_id: str,
        *,
        frame_width: int,
        frame_height: int,
        video_path: Path | str | None = None,
        cameras: dict[int, CameraMotion] | None = None,
        metric_calibration: bool = False,
    ) -> tuple[list[ActivityInterval], list[ActivityEvent]]:
        motion = cameras
        if motion is None and video_path is not None:
            motion = cameras_for_tracks(video_path, tracks, self.parameters)
        motion = motion or {}
        summaries = split_tracks(
            tracks,
            zones,
            motion,
            frame_width=frame_width,
            frame_height=frame_height,
            metric_calibration=metric_calibration,
            parameters=self.parameters,
            formula=self.formula,
            estimator=self.estimator,
        )
        intervals: list[ActivityInterval] = []
        for summary in summaries:
            intervals.extend(
                self._segment_intervals(
                    summary,
                    analysis_id,
                    zones,
                    motion,
                    frame_width,
                    frame_height,
                    metric_calibration,
                )
            )
        intervals.sort(key=lambda item: (item.start_timestamp_sec, item.track_id))
        events = _dedupe_events(_events_for(intervals, analysis_id, self.version))
        return intervals, events

    def _segment_intervals(
        self,
        summary: TrajectorySummary,
        analysis_id: str,
        zones: list[ZoneRecord],
        cameras: dict[int, CameraMotion],
        frame_width: int,
        frame_height: int,
        metric_calibration: bool,
    ) -> list[ActivityInterval]:
        full_label, full_score, full_reasons = decide_summary(summary, self.parameters, self.formula)
        windows = _windows(
            summary.samples,
            self.parameters.window_sec,
            self.parameters.min_window_sec,
            self.parameters.min_observations,
        )
        if not windows:
            return [
                _interval(
                    analysis_id,
                    summary,
                    full_label if full_label == "unknown" else "unknown",
                    0.0,
                    full_reasons or summary.reasons or ["The track segment is too short to commit an activity."],
                    self.version,
                )
            ]
        raw: list[str] = []
        scores: list[float] = []
        for begin, end in windows:
            window = summarize_segment(
                summary.track_id,
                summary.class_name,
                summary.samples[begin:end],
                cameras,
                zones,
                frame_width=frame_width,
                frame_height=frame_height,
                metric_calibration=metric_calibration,
                parameters=self.parameters,
                formula=self.formula,
                estimator=self.estimator,
            )
            label, score, _reasons = decide_summary(window, self.parameters, self.formula)
            raw.append(label)
            scores.append(score)
        votes = sum(label == full_label for label in raw)
        if (
            full_label != "unknown"
            and votes >= self.parameters.confirm_windows
            and votes / len(raw) >= 0.8
            and summary.duration_sec + 1e-9 >= minimum_duration(full_label, self.parameters)
            and full_score + 1e-12 >= class_threshold(full_label, self.parameters)
        ):
            return [_interval(analysis_id, summary, full_label, full_score, _evidence_lines(summary, full_label, full_reasons), self.version)]
        committed = commit_activities(
            raw,
            scores,
            [summary.samples[begin].timestamp_sec for begin, _end in windows],
            [summary.samples[end - 1].timestamp_sec for _begin, end in windows],
            self.parameters,
        )
        return _runs(analysis_id, summary, windows, committed, raw, scores, full_reasons, self.version)


def decide_summary(
    summary: TrajectorySummary,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
) -> tuple[str, float, list[str]]:
    """Return ``(activity, score, reasons)``. Insufficient evidence is ``unknown``."""

    if not summary.aircraft:
        return "unknown", 0.0, ["Track label is not an aircraft class."]
    if summary.camera_status == "invalid":
        return "unknown", 0.0, ["Camera motion estimate was rejected."]
    if summary.invalid_timestamp_ratio > 0.2:
        return "unknown", 0.0, ["Timestamps are invalid, so speed is not trusted."]
    if len(summary.samples) < parameters.min_observations or summary.duration_sec + 1e-9 < parameters.min_window_sec:
        return "unknown", 0.0, ["The track segment is too short to commit an activity."]
    hypotheses = activity_hypotheses(summary, parameters)
    decision = fuse_activities(hypotheses, parameters, formula)
    if decision.abstained or decision.activity is None:
        reasons = decision.reasons or ["Activity evidence is below the threshold."]
        if summary.zone is None or not summary.zone.operator_zones:
            reasons = ["No operator zone is confirmed.", *reasons]
        return "unknown", 0.0 if decision.confidence is None else decision.confidence, reasons
    return decision.activity, decision.confidence or 0.0, decision.reasons


def activity_hypotheses(
    summary: TrajectorySummary,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> list[Hypothesis]:
    """Four activity hypotheses. A required term is omitted as None when its input is missing."""

    zone = summary.zone
    zones_present = bool(zone and zone.operator_zones)
    parking = None if not zones_present or zone is None else zone.parking_occupancy
    taxi = None if not zones_present or zone is None else zone.taxi_occupancy
    runway = None if not zones_present or zone is None else zone.runway_occupancy
    alignment = None if zone is None else zone.runway_alignment
    entered = bool(zone and zone.entered_runway)
    stationary = _parked_motion(summary, parameters)
    moving = summary.moving_likelihood
    band = summary.taxi_band
    taxi_motion = None if moving is None or band is None else max(0.0, min(1.0, moving * band))
    accel = summary.acceleration_frame_widths_per_s2
    heading = summary.heading_stability
    takeoff_motion = _directed_motion(moving, heading, accel, parameters.accel_ref_frame_widths_per_s2, positive=True)
    landing_motion = _landing_motion(moving, heading, accel, parameters.accel_ref_frame_widths_per_s2, entered)
    duration = _duration_support(summary.duration_sec, parameters.min_runway_sec)
    camera = summary.camera_reliability if summary.camera_status == "estimated" else None
    parked_conflict = 0.0 if moving is None else moving
    taxi_conflict = 0.0 if summary.stationary_likelihood is None else summary.stationary_likelihood
    takeoff_conflict = _positive_part(None if accel is None else -accel, parameters.accel_ref_frame_widths_per_s2)
    landing_conflict = _positive_part(accel, parameters.accel_ref_frame_widths_per_s2)
    return [
        Hypothesis(
            name="parked",
            terms=[
                EvidenceTerm(name="stationary-motion", support=stationary, conflict=parked_conflict, weight=2.0, required=True),
                EvidenceTerm(name="parking-zone", support=parking, weight=1.5, required=True),
                EvidenceTerm(name="scale-stability", support=summary.scale_stability, weight=1.0, required=True),
                EvidenceTerm(name="continuity", support=summary.continuity, weight=1.0, required=True),
                EvidenceTerm(name="observation-reliability", support=summary.observation_reliability, weight=0.5, required=False),
            ],
        ),
        Hypothesis(
            name="taxiing",
            terms=[
                EvidenceTerm(name="taxi-motion", support=taxi_motion, conflict=taxi_conflict, weight=2.0, required=True),
                EvidenceTerm(name="heading-stability", support=heading, weight=1.5, required=True),
                EvidenceTerm(
                    name="taxi-zone",
                    support=taxi,
                    conflict=0.0 if runway is None else runway,
                    weight=1.5,
                    required=True,
                ),
                EvidenceTerm(name="smoothness", support=summary.smoothness, weight=1.0, required=True),
                EvidenceTerm(name="continuity", support=summary.continuity, weight=1.0, required=True),
            ],
        ),
        Hypothesis(
            name="takeoff",
            terms=[
                EvidenceTerm(name="runway-zone", support=runway, weight=2.0, required=True),
                EvidenceTerm(name="accelerating-motion", support=takeoff_motion, conflict=takeoff_conflict, weight=2.0, required=True),
                EvidenceTerm(name="runway-alignment", support=alignment, weight=1.5, required=True),
                EvidenceTerm(name="camera-reliability", support=camera, weight=1.5, required=True),
                EvidenceTerm(name="duration", support=duration, weight=1.0, required=True),
                EvidenceTerm(name="continuity", support=summary.continuity, weight=1.0, required=True),
            ],
        ),
        Hypothesis(
            name="landing",
            terms=[
                EvidenceTerm(name="runway-zone", support=runway, weight=2.0, required=True),
                EvidenceTerm(name="arrival-or-deceleration", support=landing_motion, conflict=landing_conflict, weight=2.0, required=True),
                EvidenceTerm(name="runway-alignment", support=alignment, weight=1.5, required=True),
                EvidenceTerm(name="camera-reliability", support=camera, weight=1.5, required=True),
                EvidenceTerm(name="duration", support=duration, weight=1.0, required=True),
                EvidenceTerm(name="continuity", support=summary.continuity, weight=1.0, required=True),
            ],
        ),
    ]


def fuse_activities(
    hypotheses: list[Hypothesis],
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
) -> ActivityDecision:
    """Keep a hypothesis only when its score clears that activity's own threshold.

    Takeoff and landing use ``runway_threshold``, which is higher than the taxi
    and parked thresholds. ``decide_activity`` then applies the shared tie and
    abstention rules.
    """

    scores: list[HypothesisScore] = []
    eligible: list[Hypothesis] = []
    failures: list[str] = []
    for hypothesis in hypotheses:
        value, reason = score_hypothesis(hypothesis.terms, formula)
        scores.append(
            HypothesisScore(
                name=hypothesis.name,
                confidence=value,
                abstained=value is None,
                reason=reason or "scored",
            )
        )
        if value is None:
            failures.append(f"{hypothesis.name}: {reason}")
            continue
        minimum = class_threshold(hypothesis.name, parameters)
        if value + 1e-12 < minimum:
            failures.append(f"{hypothesis.name}: score {value:.3f} is below {minimum:.3f}")
            continue
        eligible.append(hypothesis)
    if not eligible:
        return ActivityDecision(
            abstained=True,
            reasons=failures or ["Activity evidence is below the threshold."],
            hypotheses=scores,
        )
    decision = decide_activity(eligible, formula)
    if decision.abstained:
        return decision.model_copy(update={"hypotheses": scores, "reasons": decision.reasons or failures})
    return decision.model_copy(update={"hypotheses": scores})


def commit_activities(
    labels: list[str],
    scores: list[float],
    starts: list[float],
    ends: list[float],
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> list[str]:
    """Hold the current activity until a legal alternative persists long enough.

    A label that is not in ``ALLOWED_TRANSITIONS`` is rewritten to unknown before
    the run-length test. One window cannot replace the committed activity.
    """

    committed = "unknown"
    pending: str | None = None
    pending_run = 0
    pending_started = starts[0] if starts else 0.0
    output: list[str] = []
    for label, score, start, end in zip(labels, scores, starts, ends):
        if label != "unknown" and label not in ALLOWED_TRANSITIONS[committed]:
            proposed = committed
        else:
            proposed = label
        if proposed != "unknown" and score + 1e-12 < class_threshold(proposed, parameters):
            proposed = "unknown"
        if proposed == pending:
            pending_run += 1
        else:
            pending = proposed
            pending_run = 1
            pending_started = start
        lasted = end - pending_started
        if pending_run >= parameters.confirm_windows and lasted + 1e-9 >= minimum_duration(pending, parameters):
            committed = pending
        output.append(committed)
    return output


def cameras_for_tracks(
    video_path: Path | str,
    tracks: list[TrackObservation],
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> dict[int, CameraMotion]:
    """Background motion at the frames ByteTrack reported. Aircraft boxes are masked."""

    boxes: dict[int, list[tuple[float, float, float, float]]] = {}
    frames: list[int] = []
    for track in tracks:
        if track.source != "tracker":
            continue
        frames.append(track.frame_index)
        boxes.setdefault(track.frame_index, []).append(
            (track.bbox.x1, track.bbox.y1, track.bbox.x2, track.bbox.y2)
        )
    if len(set(frames)) < 2:
        return {}
    try:
        return estimate_video_motion(video_path, frames, boxes, parameters)
    except (cv2.error, OSError, ValueError):
        return {}


def run_ablations(
    tracks: list[TrackObservation],
    zones: list[ZoneRecord],
    cameras: dict[int, CameraMotion],
    *,
    analysis_id: str,
    frame_width: int,
    frame_height: int,
    metric_calibration: bool = False,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> dict[str, list[ActivityInterval]]:
    """A baseline, B camera compensation, C trajectory veto, D full fusion. Same inputs."""

    motions = extract_motions(tracks, zones, frame_width=frame_width, frame_height=frame_height, gap_sec=parameters.gap_sec)
    classifier = RuleActivityClassifier()
    baseline, _events = classifier.classify(motions, analysis_id)
    compensated = _apply_camera(copy.deepcopy(motions), cameras, frame_width, frame_height)
    with_camera, _events = classifier.classify(compensated, analysis_id)
    with_trajectory = _apply_trajectory_veto(
        [item.model_copy(deep=True) for item in baseline],
        tracks,
        zones,
        frame_width,
        frame_height,
        parameters,
    )
    full, _events = SceneActivityEngine(parameters).classify(
        tracks,
        zones,
        analysis_id,
        frame_width=frame_width,
        frame_height=frame_height,
        cameras=cameras,
        metric_calibration=metric_calibration,
    )
    return {"A": baseline, "B": with_camera, "C": with_trajectory, "D": full}


def evaluate_against_annotations(
    intervals_by_method: dict[str, list[ActivityInterval]],
    annotations: list[dict],
) -> dict:
    """Score each ablation on the same annotations.

    ``accuracy_established`` stays false unless a caller has already met the
    repository gate of 20 independent real labels. This function does not set
    that flag. A single annotator, a null track id, or an empty file is reported
    as a limitation rather than an accuracy.
    """

    methods = {}
    for name, intervals in intervals_by_method.items():
        methods[name] = _score_method(intervals, annotations)
    annotators = {item.get("annotator_id") for item in annotations if item.get("annotator_id")}
    note = _ground_truth_note(annotations, annotators)
    return {
        "methods": methods,
        "accuracy_established": False,
        "ground_truth_note": note,
        "annotation_count": len(annotations),
        "annotator_count": len(annotators),
        "identical_inputs": True,
    }


def transition_stability(intervals: list[ActivityInterval]) -> dict[str, float | int]:
    grouped: dict[str, list[ActivityInterval]] = {}
    for interval in sorted(intervals, key=lambda item: (item.track_id, item.start_timestamp_sec)):
        grouped.setdefault(interval.track_id, []).append(interval)
    changes = 0
    illegal = 0
    for items in grouped.values():
        for left, right in zip(items, items[1:]):
            if left.activity == right.activity:
                continue
            changes += 1
            if right.activity not in ALLOWED_TRANSITIONS.get(left.activity, frozenset()):
                illegal += 1
    stability = 1.0 if changes == 0 else 1.0 - illegal / changes
    return {"changes": changes, "illegal": illegal, "stability": stability}


def _score_method(intervals: list[ActivityInterval], annotations: list[dict]) -> dict:
    rows = []
    truth_duration = 0.0
    covered = 0.0
    for item in annotations:
        start = float(item["start_timestamp_sec"])
        end = float(item["end_timestamp_sec"])
        truth = str(item.get("activity") or "unknown")
        track_id = item.get("track_id")
        truth_duration += max(0.0, end - start)
        best: ActivityInterval | None = None
        best_overlap = 0.0
        for interval in intervals:
            if track_id and interval.track_id != track_id:
                continue
            overlap = _overlap(start, end, interval.start_timestamp_sec, interval.end_timestamp_sec)
            if overlap > best_overlap:
                best_overlap = overlap
                best = interval
        predicted = "unknown" if best is None else best.activity
        if best is not None and best.activity != "unknown":
            covered += best_overlap
        rows.append(
            {
                "track_id": track_id or "",
                "predicted": predicted,
                "truth": truth,
                "start_error_sec": None if best is None else best.start_timestamp_sec - start,
                "origin": "annotation",
            }
        )
    scored = score_labels(rows, split="annotation")
    scored["coverage"] = (covered / truth_duration) if truth_duration > 0 else None
    scored["transition_stability"] = transition_stability(intervals)
    scored["accuracy_established"] = False
    return scored


def _ground_truth_note(annotations: list[dict], annotators: set[object]) -> str:
    if not annotations:
        return "No activity annotations were available. No accuracy is claimed."
    if len(annotators) < 2:
        return "Fewer than two annotators labeled these intervals. The scores are not a validated accuracy."
    if len(annotations) < 20:
        return "Fewer than 20 labels are available. The scores are not a validated accuracy."
    return "Labels exist, and this report still does not mark accuracy established."


def _apply_camera(
    motions: list[TrackMotion],
    cameras: dict[int, CameraMotion],
    frame_width: int,
    frame_height: int,
) -> list[TrackMotion]:
    from app.research.formulas import compensate_motion

    for motion in motions:
        rejected = False
        compensated = False
        for index, step in enumerate(motion.steps):
            if step.dt_sec is None or index + 1 >= len(motion.samples):
                continue
            current = motion.samples[index + 1]
            previous = motion.samples[index]
            camera = cameras.get(current.frame_index)
            if camera is None or camera.status == "unavailable":
                continue
            if camera.status != "estimated" or frame_width <= 0 or frame_height <= 0:
                rejected = True
                continue
            evidence = compensate_motion(
                (previous.center_x * frame_width, previous.center_y * frame_height),
                (current.center_x * frame_width, current.center_y * frame_height),
                camera,
                step.dt_sec,
                frame_width,
                frame_height,
            )
            if evidence.status != "compensated" or evidence.compensated_velocity_px_s is None:
                rejected = True
                continue
            vx, vy = evidence.compensated_velocity_px_s
            step.pixel_speed = math.hypot(vx, vy)
            step.norm_speed = step.pixel_speed / frame_width
            step.direction = math.atan2(vy, vx)
            compensated = True
        if rejected:
            motion.camera_motion = True
            motion.warnings.append("Camera compensation was rejected, so the baseline keeps the camera-motion caution.")
        elif compensated:
            motion.camera_motion = False
        smoothed = _median_smooth([step.norm_speed for step in motion.steps])
        for sample_index, speed in enumerate(smoothed, start=1):
            if sample_index < len(motion.samples):
                motion.samples[sample_index].smoothed_speed = speed
    return motions


def _apply_trajectory_veto(
    intervals: list[ActivityInterval],
    tracks: list[TrackObservation],
    zones: list[ZoneRecord],
    frame_width: int,
    frame_height: int,
    parameters: SceneParameters,
) -> list[ActivityInterval]:
    summaries = split_tracks(
        tracks,
        zones,
        {},
        frame_width=frame_width,
        frame_height=frame_height,
        metric_calibration=False,
        parameters=parameters,
        estimator="raw",
    )
    vetoed: list[ActivityInterval] = []
    for interval in intervals:
        summary = _overlapping_summary(summaries, interval)
        reason = None if summary is None else _veto_reason(interval.activity, summary)
        if reason is None:
            vetoed.append(interval)
            continue
        vetoed.append(
            interval.model_copy(
                update={
                    "activity": "unknown",
                    "status": "unknown",
                    "evidence_score": min(interval.evidence_score, 0.4),
                    "evidence": [*interval.evidence, reason],
                    "unknown_reason": reason,
                }
            )
        )
    return vetoed


def _veto_reason(activity: str, summary: TrajectorySummary) -> str | None:
    if summary.invalid_timestamp_ratio > 0.2:
        return "Trajectory evidence rejected the baseline label because timestamps are invalid."
    if summary.continuity is not None and summary.continuity < 0.45 and activity != "unknown":
        return "Trajectory evidence rejected the baseline label because the track is not continuous."
    if activity == "taxiing" and summary.stationary_likelihood is not None and summary.stationary_likelihood > 0.75:
        return "Trajectory evidence rejected taxiing because the stationary likelihood is high."
    if activity == "parked" and summary.stationary_likelihood is not None and summary.stationary_likelihood < 0.3:
        return "Trajectory evidence rejected parked because the track is not stationary."
    if activity == "takeoff" and (summary.acceleration_frame_widths_per_s2 is None or summary.acceleration_frame_widths_per_s2 <= 0):
        return "Trajectory evidence rejected takeoff because acceleration is missing or not positive."
    if activity == "landing" and not (summary.zone and summary.zone.entered_runway) and (
        summary.acceleration_frame_widths_per_s2 is None or summary.acceleration_frame_widths_per_s2 >= 0
    ):
        return "Trajectory evidence rejected landing because the track is not decelerating onto a runway."
    return None


def _overlapping_summary(summaries: list[TrajectorySummary], interval: ActivityInterval) -> TrajectorySummary | None:
    best = None
    best_overlap = 0.0
    for summary in summaries:
        if summary.track_id != interval.track_id:
            continue
        overlap = _overlap(summary.start_sec, summary.end_sec, interval.start_timestamp_sec, interval.end_timestamp_sec)
        if overlap > best_overlap:
            best_overlap = overlap
            best = summary
    return best


def _parked_motion(summary: TrajectorySummary, parameters: SceneParameters) -> float | None:
    if summary.stationary_likelihood is None:
        return None
    path = exponential_decay_path(summary.path_frame_widths, parameters.path_ref_frame_widths)
    if path is None:
        return None
    return min(summary.stationary_likelihood, path)


def exponential_decay_path(path: float, reference: float) -> float | None:
    from app.research.formulas import exponential_decay

    return exponential_decay(path, reference)


def _directed_motion(
    moving: float | None,
    heading: float | None,
    acceleration: float | None,
    reference: float,
    *,
    positive: bool,
) -> float | None:
    if moving is None or heading is None or acceleration is None or reference <= 0:
        return None
    part = _positive_part(acceleration if positive else -acceleration, reference)
    return max(0.0, min(1.0, moving * heading * part))


def _landing_motion(
    moving: float | None,
    heading: float | None,
    acceleration: float | None,
    reference: float,
    entered_runway: bool,
) -> float | None:
    if moving is None or heading is None:
        return None
    decel = None if acceleration is None else _positive_part(-acceleration, reference)
    if decel is None and not entered_runway:
        return None
    arrival = 1.0 if entered_runway else 0.0
    strength = arrival if decel is None else max(decel, arrival)
    return max(0.0, min(1.0, moving * heading * strength))


def _positive_part(value: float | None, reference: float) -> float:
    if value is None or reference <= 0 or not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value / reference))


def _duration_support(duration: float, minimum: float) -> float | None:
    if minimum <= 0 or not math.isfinite(duration):
        return None
    return max(0.0, min(1.0, duration / minimum))


def _windows(
    samples: list[Sample],
    window_sec: float,
    min_window_sec: float,
    min_samples: int,
) -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    required = max(3, min_samples)
    for end, sample in enumerate(samples):
        begin = end
        while begin > 0 and sample.timestamp_sec - samples[begin - 1].timestamp_sec <= window_sec:
            begin -= 1
        if end - begin + 1 >= required and sample.timestamp_sec - samples[begin].timestamp_sec >= min_window_sec:
            windows.append((begin, end + 1))
    return windows


def _runs(
    analysis_id: str,
    summary: TrajectorySummary,
    windows: list[tuple[int, int]],
    committed: list[str],
    raw: list[str],
    scores: list[float],
    full_reasons: list[str],
    version: str,
) -> list[ActivityInterval]:
    """Turn overlapping window decisions into non-overlapping time ranges.

    Each committed run ends at the last window's timestamp and the next run
    starts there. The score is the lowest score among windows that actually
    voted for the committed label.
    """

    if not committed:
        return [_interval(analysis_id, summary, "unknown", 0.0, full_reasons, version)]
    intervals: list[ActivityInterval] = []
    start = 0
    cursor = summary.start_sec
    for index in range(1, len(committed) + 1):
        if index < len(committed) and committed[index] == committed[start]:
            continue
        label = committed[start]
        end_time = summary.samples[windows[index - 1][1] - 1].timestamp_sec
        if end_time <= cursor + 1e-9:
            start = index
            continue
        agreeing = [score for raw_label, score in zip(raw[start:index], scores[start:index]) if raw_label == label]
        score = min(agreeing) if agreeing and label != "unknown" else 0.0
        reasons = list(full_reasons) if label == "unknown" or label == raw[start] else [f"Committed {label} after the transition constraint."]
        if label != "unknown" and (end_time - cursor) + 1e-9 < minimum_duration(label):
            reasons = [f"Observation is shorter than the minimum for {label}."]
            label = "unknown"
            score = 0.0
        covered = _slice_summary_time(summary, cursor, end_time)
        intervals.append(_interval(analysis_id, covered, label, score, reasons, version))
        cursor = end_time
        start = index
    return intervals or [_interval(analysis_id, summary, "unknown", 0.0, full_reasons, version)]


def _slice_summary_time(summary: TrajectorySummary, start_sec: float, end_sec: float) -> TrajectorySummary:
    samples = [sample for sample in summary.samples if start_sec - 1e-9 <= sample.timestamp_sec <= end_sec + 1e-9]
    if len(samples) < 2:
        samples = summary.samples
    first = samples[0].timestamp_sec
    last = samples[-1].timestamp_sec
    steps = [step for step in summary.steps if first - 1e-9 <= step.timestamp_sec <= last + 1e-9]
    return TrajectorySummary(
        track_id=summary.track_id,
        class_name=summary.class_name,
        aircraft=summary.aircraft,
        frame_width=summary.frame_width,
        frame_height=summary.frame_height,
        start_sec=start_sec,
        end_sec=end_sec,
        duration_sec=max(0.0, end_sec - start_sec),
        samples=samples,
        steps=steps,
        camera_status=summary.camera_status,
        camera_reliability=summary.camera_reliability,
        displacement_px=summary.displacement_px,
        raw_displacement_px=summary.raw_displacement_px,
        estimator_path_px=summary.estimator_path_px,
        median_speed_px_s=summary.median_speed_px_s,
        median_speed_frame_widths_per_sec=summary.median_speed_frame_widths_per_sec,
        acceleration_frame_widths_per_s2=summary.acceleration_frame_widths_per_s2,
        heading_rad=summary.heading_rad,
        heading_stability=summary.heading_stability,
        smoothness=summary.smoothness,
        stationary_likelihood=summary.stationary_likelihood,
        moving_likelihood=summary.moving_likelihood,
        taxi_band=summary.taxi_band,
        scale_stability=summary.scale_stability,
        continuity=summary.continuity,
        observation_reliability=summary.observation_reliability,
        invalid_timestamp_ratio=summary.invalid_timestamp_ratio,
        path_frame_widths=summary.path_frame_widths,
        metric_speed_mps=None,
        metric_reason=summary.metric_reason,
        zone=summary.zone,
        reasons=list(summary.reasons),
        trajectory_estimator=summary.trajectory_estimator,
        raw_heading_stability=summary.raw_heading_stability,
        raw_smoothness=summary.raw_smoothness,
        raw_median_speed_px_s=summary.raw_median_speed_px_s,
        raw_acceleration_frame_widths_per_s2=summary.raw_acceleration_frame_widths_per_s2,
        heading_reliability=summary.heading_reliability,
        position_noise_px=summary.position_noise_px,
        meaningful_steps=summary.meaningful_steps,
        estimator_reason=summary.estimator_reason,
    )


def _interval(
    analysis_id: str,
    summary: TrajectorySummary,
    activity: str,
    score: float,
    reasons: list[str],
    version: str,
) -> ActivityInterval:
    if activity != "unknown" and summary.duration_sec + 1e-9 < minimum_duration(activity):
        reasons = [*reasons, f"Observation is shorter than the minimum for {activity}."]
        activity = "unknown"
        score = min(score, 0.4)
    status = "unknown" if activity == "unknown" else "confirmed"
    unknown = None if activity != "unknown" else "; ".join(dict.fromkeys(reason for reason in reasons if reason))
    ground = "supporting" if activity in {"parked", "taxiing"} and status == "confirmed" else "insufficient"
    zone_line = summary.zone.reason if summary.zone is not None else "No operator zone is confirmed."
    evidence = [line for line in dict.fromkeys([*reasons, zone_line, summary.metric_reason, *ENGINE_NOTES]) if line]
    return ActivityInterval(
        analysis_id=analysis_id,
        track_id=summary.track_id,
        start_timestamp_sec=summary.start_sec,
        end_timestamp_sec=summary.end_sec,
        activity=activity,  # type: ignore[arg-type]
        evidence_score=max(0.0, min(0.95, score if activity != "unknown" else min(score, 0.4))),
        evidence=evidence[:12],
        warnings=_warnings(summary),
        status=status,  # type: ignore[arg-type]
        classifier_version=version,
        ground_contact_evidence=ground,  # type: ignore[arg-type]
        trail=_trail(summary.samples, summary.frame_width, summary.frame_height),
        reliability=summary.camera_reliability if summary.camera_reliability is not None else summary.observation_reliability,
        unknown_reason=unknown,
        motion_features=_motion_lines(summary),
        camera_motion_status=summary.camera_status,  # type: ignore[arg-type]
        metric_speed_mps=None,
    )


def _warnings(summary: TrajectorySummary) -> list[str]:
    warnings = ["Image speed is not ground speed. Metric aircraft velocity is not reported."]
    if summary.camera_status == "invalid":
        warnings.append("Camera motion estimate was rejected.")
    elif summary.camera_status == "unavailable":
        warnings.append("Camera motion was not estimated, so image speed is not separated from camera motion.")
    if summary.zone is None or not summary.zone.operator_zones:
        warnings.append("No operator zone is confirmed.")
    warnings.append("This estimate does not approve ground contact or a map projection.")
    return list(dict.fromkeys(warnings))


def _motion_lines(summary: TrajectorySummary) -> list[str]:
    def num(value: float | None, digits: int = 3) -> str:
        return "undefined" if value is None else f"{value:.{digits}f}"

    def pair(value: tuple[float, float] | None) -> str:
        return "undefined" if value is None else f"{value[0]:.1f} px, {value[1]:.1f} px"

    frame = (
        "camera-compensated image pixels"
        if summary.camera_status == "estimated"
        else "uncompensated image pixels"
    )
    zone = "none" if summary.zone is None or summary.zone.majority_type is None else summary.zone.majority_type
    occupancy = None if summary.zone is None else summary.zone.occupancy
    return [
        (
            f"Trajectory estimator {summary.trajectory_estimator}. Median speed, acceleration, heading, "
            "heading stability, smoothness, stationary likelihood, and estimator displacement use this estimator."
        ),
        f"Estimator displacement {pair(summary.displacement_px)} in {frame}.",
        f"Raw displacement {pair(summary.raw_displacement_px)} integrates unfiltered step velocities in {frame}.",
        (
            f"Observed center path {num(summary.path_frame_widths)} frame-widths. "
            "This is the uncompensated box-center path, not the filtered series."
        ),
        f"Estimator path {num(summary.estimator_path_px, 1)} px. This sums the estimator's step lengths.",
        f"Median speed {num(summary.median_speed_px_s, 1)} px/s.",
        f"Raw median speed {num(summary.raw_median_speed_px_s, 1)} px/s.",
        f"Acceleration trend {num(summary.acceleration_frame_widths_per_s2, 4)} frame-widths/s^2.",
        f"Raw acceleration {num(summary.raw_acceleration_frame_widths_per_s2, 4)} frame-widths/s^2.",
        f"Heading stability {num(summary.heading_stability)}. This is the fusion term named heading-stability.",
        f"Raw heading stability {num(summary.raw_heading_stability)}.",
        (
            f"Heading reliability {num(summary.heading_reliability)}. "
            "It is direction score times camera reliability times continuity. "
            "It is a diagnostic and is not a separate fusion weight."
        ),
        f"Smoothness {num(summary.smoothness)}.",
        f"Raw smoothness {num(summary.raw_smoothness)}.",
        f"Position noise {num(summary.position_noise_px, 2)} px.",
        f"Stationary likelihood {num(summary.stationary_likelihood)}.",
        f"Continuity {num(summary.continuity)}. This is a timestamp-gap score, not a filtered-velocity score.",
        f"Observation reliability {num(summary.observation_reliability)}.",
        f"Zone {zone} occupancy {num(occupancy)}.",
        "Displacement, path, speed, and heading figures describe the uninterrupted track segment. A shorter committed window repeats those segment figures.",
        summary.metric_reason,
    ]


def _evidence_lines(summary: TrajectorySummary, activity: str, reasons: list[str]) -> list[str]:
    lines = list(reasons)
    if activity == "parked":
        lines.append("Stationary image motion, stable box scale, and a stand or apron zone support parked.")
    elif activity == "taxiing":
        lines.append("Steady image motion inside a taxiway or apron zone supports taxiing.")
    elif activity == "takeoff":
        lines.append("Runway occupancy, alignment, and positive acceleration support a takeoff candidate.")
    elif activity == "landing":
        lines.append("Runway occupancy and deceleration or a runway arrival support a landing candidate.")
    if summary.zone is not None and summary.zone.transitions:
        lines.append(f"Zone transitions recorded: {len(summary.zone.transitions)}.")
    return lines


def _trail(samples: list[Sample], frame_width: int, frame_height: int) -> list[TrailPoint]:
    if not samples:
        return []
    chosen = samples if len(samples) <= 32 else [samples[min(len(samples) - 1, int(index * len(samples) / 32))] for index in range(32)]
    width = frame_width if frame_width > 0 else 1
    height = frame_height if frame_height > 0 else 1
    return [
        TrailPoint(
            timestamp_sec=sample.timestamp_sec,
            x=sample.center_x / width,
            y=sample.center_y / height,
        )
        for sample in chosen
    ]


def _overlap(left_start: float, left_end: float, right_start: float, right_end: float) -> float:
    return max(0.0, min(left_end, right_end) - max(left_start, right_start))
