"""Interval matching for activity labels. Abstention is not a positive class hit."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from app.research.scene_parameters import SCENE_VERSION
from app.schemas.evaluation import (
    MATCH_IOU,
    METRIC_DEFINITIONS,
    MINIMUM_INDEPENDENT_LABELS,
    PROTOCOL_VERSION,
    ClassMetric,
    EvaluationError,
    FailureRecord,
    FragmentationReport,
    StatusMetrics,
)
from app.services.activity_classifier import ActivityThresholds

NAMED = ("parked", "taxiing", "takeoff", "landing")
SCORED = (*NAMED, "unknown")
FAILURE_CATEGORIES = (
    "missed-detection",
    "false-positive-detection",
    "track-fragmentation",
    "incorrect-zone",
    "camera-motion",
    "insufficient-evidence",
    "incorrect-activity",
    "ambiguous-ground-truth",
)
CATEGORY_FOR_KIND = {
    "abstention": "insufficient-evidence",
    "miss": "insufficient-evidence",
    "label-mismatch": "incorrect-activity",
    "false-positive": "incorrect-activity",
}


@dataclass
class Span:
    video_id: str
    track_id: str | None
    start: float
    end: float
    activity: str
    status: str
    annotation_id: str = ""
    independent: bool = False
    real_video: bool = False
    aircraft_visible: bool | None = None
    expected_zone: str | None = None


@dataclass
class Pair:
    truth: Span | None
    prediction: Span | None
    iou: float


def temporal_iou(start_a: float, end_a: float, start_b: float, end_b: float) -> float:
    overlap = max(0.0, min(end_a, end_b) - max(start_a, start_b))
    union = max(end_a, end_b) - min(start_a, start_b)
    if union <= 1e-9:
        return 0.0
    return overlap / union


def match_intervals(predictions: list[Span], truths: list[Span], minimum_iou: float = MATCH_IOU) -> list[Pair]:
    candidates: list[tuple[float, int, int]] = []
    for prediction_index, prediction in enumerate(predictions):
        for truth_index, truth in enumerate(truths):
            if prediction.video_id != truth.video_id:
                continue
            if prediction.track_id and truth.track_id and prediction.track_id != truth.track_id:
                continue
            score = temporal_iou(prediction.start, prediction.end, truth.start, truth.end)
            if score >= minimum_iou:
                candidates.append((score, prediction_index, truth_index))
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_predictions: set[int] = set()
    used_truths: set[int] = set()
    pairs: list[Pair] = []
    for score, prediction_index, truth_index in candidates:
        if prediction_index in used_predictions or truth_index in used_truths:
            continue
        used_predictions.add(prediction_index)
        used_truths.add(truth_index)
        pairs.append(Pair(truths[truth_index], predictions[prediction_index], score))
    for index, prediction in enumerate(predictions):
        if index not in used_predictions:
            pairs.append(Pair(None, prediction, 0.0))
    for index, truth in enumerate(truths):
        if index not in used_truths:
            pairs.append(Pair(truth, None, 0.0))
    return pairs


def metrics_for(predictions: list[Span], truths: list[Span]) -> tuple[StatusMetrics, list[EvaluationError]]:
    ambiguous = [item for item in truths if item.activity == "ambiguous"]
    withheld_pairs = match_intervals(predictions, ambiguous)
    withheld_predictions = {id(pair.prediction) for pair in withheld_pairs if pair.prediction is not None and pair.truth is not None}
    remaining = [item for item in predictions if id(item) not in withheld_predictions]
    scored_truths = [item for item in truths if item.activity != "ambiguous"]
    pairs = match_intervals(remaining, scored_truths)
    matrix = {truth: {predicted: 0 for predicted in SCORED} for truth in SCORED}
    extra = {name: 0 for name in NAMED}
    timing: list[float] = []
    matched = 0
    covered = 0
    errors: list[EvaluationError] = []
    for pair in pairs:
        if pair.truth is not None and pair.prediction is not None:
            covered += 1
            matched += 1
            predicted = _predicted_name(pair.prediction)
            truth = pair.truth.activity if pair.truth.activity in SCORED else "unknown"
            matrix[truth][predicted] += 1
            if truth in NAMED and predicted == truth:
                timing.append(abs(pair.prediction.start - pair.truth.start))
            elif predicted == "unknown" and truth in NAMED:
                errors.append(_error(pair, "abstention"))
            elif truth != predicted:
                errors.append(_error(pair, "label-mismatch"))
        elif pair.truth is not None:
            truth = pair.truth.activity if pair.truth.activity in SCORED else "unknown"
            matrix[truth]["unknown"] += 1
            errors.append(_error(pair, "miss"))
        elif pair.prediction is not None and _predicted_name(pair.prediction) in NAMED:
            extra[_predicted_name(pair.prediction)] += 1
            errors.append(_error(pair, "false-positive"))
    per_class = {name: _class_metric(matrix, name, extra.get(name, 0)) for name in SCORED}
    named_predictions = [item for item in remaining if _predicted_name(item) in NAMED]
    unmatched_named = sum(extra.values())
    abstentions = sum(1 for item in remaining if _predicted_name(item) == "unknown")
    f1_values = [metric.f1 for name, metric in per_class.items() if name in NAMED and metric.support > 0 and metric.f1 is not None]
    return StatusMetrics(
        count=len(remaining),
        confusion=matrix,
        per_class=per_class,
        macro_f1=(sum(f1_values) / len(f1_values)) if f1_values else None,
        abstention_rate=(abstentions / len(remaining)) if remaining else None,
        prediction_coverage=(covered / len(scored_truths)) if scored_truths else None,
        false_positive_event_rate=(unmatched_named / len(named_predictions)) if named_predictions else None,
        median_start_error_sec=_median(timing),
        matched_count=matched,
        withheld_ambiguous=len(ambiguous),
    ), errors


def fragmentation(observations: list[tuple[str, float]], gap_sec: float = 1.0) -> FragmentationReport:
    grouped: dict[str, list[float]] = {}
    for track_id, timestamp in observations:
        grouped.setdefault(track_id, []).append(timestamp)
    gaps = 0
    fragmented = 0
    for stamps in grouped.values():
        ordered = sorted(stamps)
        count = sum(1 for index in range(1, len(ordered)) if ordered[index] - ordered[index - 1] > gap_sec)
        gaps += count
        if count:
            fragmented += 1
    count = len(grouped)
    return FragmentationReport(
        track_count=count,
        fragmented_tracks=fragmented,
        gap_count=gaps,
        mean_gaps_per_track=(gaps / count) if count else None,
    )


def dataset_fingerprint(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def threshold_snapshot() -> dict[str, float | int]:
    values = ActivityThresholds()
    return {key: getattr(values, key) for key in values.__dataclass_fields__}


def accuracy_gate(truths: list[Span], split: str) -> bool:
    eligible = [item for item in truths if item.independent and item.real_video and item.activity != "ambiguous"]
    return split == "test" and len(eligible) >= MINIMUM_INDEPENDENT_LABELS


def render_report_text(report) -> str:
    lines = [
        "AirportVision activity evaluation",
        f"Protocol {report.protocol_version}",
        f"Dataset {report.dataset_id} split {report.dataset_split}",
        f"Video {report.video_id}",
        f"Analysis {report.analysis_id}",
        f"Fingerprint {report.fingerprint}",
        f"Detector {report.detector_weights} ({report.detector_version})",
        f"Tracker {report.tracker}",
        f"Classifier {report.classifier_version}",
        f"Evaluated {report.evaluated_at}",
        f"Labels {report.label_count}",
        f"Predictions {report.prediction_count}",
        f"Accuracy established: {str(report.accuracy_established).lower()}",
        f"Statistically meaningful: false",
        report.limitation,
        "Metric definitions:",
        *METRIC_DEFINITIONS,
        "Confirmed macro F1: " + _fmt(report.confirmed.macro_f1),
        "Provisional macro F1: " + _fmt(report.provisional.macro_f1),
        "Combined macro F1: " + _fmt(report.combined.macro_f1),
        "Combined abstention: " + _fmt(report.combined.abstention_rate),
        "Failure counts: " + ", ".join(f"{name} {report.failure_counts.get(name, 0)}" for name in FAILURE_CATEGORIES),
    ]
    return "\n".join(lines) + "\n"


def failure_records(
    errors: list[EvaluationError],
    truths: list[Span],
    *,
    detection_times: list[float],
    track_times: list[tuple[str, float]],
    zone_hits: list[tuple[str, float, str | None]] | None,
    camera_motion: bool,
) -> tuple[list[FailureRecord], dict[str, int]]:
    """Separate detection, tracking, zone, and activity failures.

    A missing detector box is recorded only when the human label says an aircraft is visible.
    """
    records: list[FailureRecord] = []
    for error in errors:
        category = CATEGORY_FOR_KIND[error.kind]
        records.append(
            FailureRecord(
                video_id=error.video_id,
                track_id=error.track_id,
                category=category,  # type: ignore[arg-type]
                truth=error.truth,
                predicted=error.predicted,
                start_timestamp_sec=error.start_timestamp_sec,
                end_timestamp_sec=error.end_timestamp_sec,
                evidence=_activity_evidence(category),
            )
        )
    for truth in truths:
        if truth.activity == "ambiguous":
            records.append(_record(truth, "ambiguous-ground-truth", None, "Ambiguous label withheld from precision and recall."))
        detections = _in_window(detection_times, truth.start, truth.end)
        if truth.aircraft_visible is True and not detections:
            records.append(_record(truth, "missed-detection", None, "No stored detector box overlaps this labeled interval."))
        if truth.aircraft_visible is False and detections:
            records.append(
                _record(
                    truth,
                    "false-positive-detection",
                    None,
                    f"{len(detections)} stored detector boxes overlap an interval marked empty.",
                )
            )
        if truth.track_id and _gap_overlaps(track_times, truth.track_id, truth.start, truth.end):
            records.append(_record(truth, "track-fragmentation", truth.track_id, "Stored track has a gap longer than 1s inside this label."))
        if truth.expected_zone and zone_hits is not None and _zone_mismatch(zone_hits, truth):
            records.append(_record(truth, "incorrect-zone", truth.track_id, "Stored zone association does not match the human expected zone."))
    if camera_motion and any(item.category in {"insufficient-evidence", "incorrect-activity"} for item in records):
        start = min(item.start_timestamp_sec for item in records)
        end = max(item.end_timestamp_sec for item in records)
        sample = records[0]
        records.append(
            FailureRecord(
                video_id=sample.video_id,
                track_id=None,
                category="camera-motion",
                start_timestamp_sec=start,
                end_timestamp_sec=end,
                evidence="Camera diagnostic reported motion. No compensation was applied.",
            )
        )
    records = [_with_context(item, track_times, zone_hits) for item in records]
    counts = {name: 0 for name in FAILURE_CATEGORIES}
    for item in records:
        counts[item.category] += 1
    return records, counts


def _class_metric(matrix: dict[str, dict[str, int]], name: str, extra_predictions: int = 0) -> ClassMetric:
    support = sum(matrix[name].values())
    predicted_count = sum(row[name] for row in matrix.values()) + extra_predictions
    if support == 0:
        return ClassMetric(support=0, predicted_count=predicted_count, precision=None, recall=None, f1=None)
    hit = matrix[name][name]
    precision = hit / predicted_count if predicted_count else None
    recall = hit / support
    f1 = None
    if precision is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    return ClassMetric(support=support, predicted_count=predicted_count, precision=precision, recall=recall, f1=f1)


def _predicted_name(span: Span) -> str:
    if span.status == "unknown" or span.activity == "unknown":
        return "unknown"
    return span.activity if span.activity in SCORED else "unknown"


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _error(pair: Pair, kind: str) -> EvaluationError:
    span = pair.prediction or pair.truth
    assert span is not None
    return EvaluationError(
        video_id=span.video_id,
        track_id=span.track_id,
        kind=kind,  # type: ignore[arg-type]
        category=CATEGORY_FOR_KIND[kind],  # type: ignore[arg-type]
        truth=None if pair.truth is None else pair.truth.activity,
        predicted=None if pair.prediction is None else _predicted_name(pair.prediction),
        start_timestamp_sec=span.start,
        end_timestamp_sec=span.end,
    )


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _activity_evidence(category: str) -> str:
    if category == "insufficient-evidence":
        return "The classifier abstained or had no overlapping interval. Abstention is not a true positive."
    return "The named prediction does not match the human label."


def _record(truth: Span, category: str, track_id: str | None, evidence: str) -> FailureRecord:
    return FailureRecord(
        video_id=truth.video_id,
        track_id=track_id if track_id is not None else truth.track_id,
        category=category,  # type: ignore[arg-type]
        truth=truth.activity,
        start_timestamp_sec=truth.start,
        end_timestamp_sec=truth.end,
        evidence=evidence,
        annotation_id=truth.annotation_id or None,
    )


def _with_context(
    record: FailureRecord,
    track_times: list[tuple[str, float]],
    zone_hits: list[tuple[str, float, str | None]] | None,
) -> FailureRecord:
    observations = [
        stamp
        for track_id, stamp in track_times
        if (record.track_id is None or track_id == record.track_id) and record.start_timestamp_sec - 1e-6 <= stamp <= record.end_timestamp_sec + 1e-6
    ]
    zone = None
    if zone_hits is not None and record.track_id is not None:
        zones = [
            zone_id
            for track_id, stamp, zone_id in zone_hits
            if track_id == record.track_id and zone_id and record.start_timestamp_sec - 1e-6 <= stamp <= record.end_timestamp_sec + 1e-6
        ]
        zone = zones[0] if zones else None
    return record.model_copy(update={"track_observations": len(observations), "associated_zone": zone})


def _in_window(times: list[float], start: float, end: float) -> list[float]:
    return [item for item in times if start - 1e-6 <= item <= end + 1e-6]


def _gap_overlaps(track_times: list[tuple[str, float]], track_id: str, start: float, end: float) -> bool:
    stamps = sorted(stamp for item_id, stamp in track_times if item_id == track_id)
    for previous, current in zip(stamps, stamps[1:]):
        if current - previous > 1.0 and previous < end and current > start:
            return True
    return False


def _zone_mismatch(zone_hits: list[tuple[str, float, str | None]], truth: Span) -> bool:
    if not truth.track_id:
        return False
    hits = [zone_id for track_id, stamp, zone_id in zone_hits if track_id == truth.track_id and truth.start - 1e-6 <= stamp <= truth.end + 1e-6]
    if not hits:
        return False
    return all(zone_id != truth.expected_zone for zone_id in hits)


PROTOCOL = PROTOCOL_VERSION
CLASSIFIER = SCENE_VERSION
