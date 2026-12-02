"""Compare YOLO aircraft detectors without writing an analysis job.

The production detector, tracker, activity classifier, and stored evaluation files
stay in place. Each experiment is a separate diagnostic record.
"""

from __future__ import annotations

import gc
import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.schemas.analysis import TrackObservation
from app.schemas.detection_benchmark import (
    BenchmarkManifest,
    ComparisonRow,
    ConfidenceSummary,
    DiagnosticBox,
    ExperimentFrames,
    ExperimentRecord,
    FrameRecord,
    GapRun,
    GapSummary,
    GpuSummary,
    HistogramBin,
    LibraryVersions,
    LocalizationSummary,
    PriorityProbe,
    RawFrameShift,
    Recommendation,
    ReviewFrame,
    RuntimeSummary,
    StabilitySummary,
    TrackDiagnostic,
    TrackerSettingsSnapshot,
)
from app.schemas.pipeline import Detection
from app.services.camera_diagnostics import NOTE, diagnose_frames, diagnose_tracks
from app.services.detector import YoloAircraftDetector, allowed_name_set, parse_detections, resolve_weights
from app.services.evaluation_engine import fragmentation
from app.services.tracker import ByteTrackAircraftTracker

FULL_WIDTH_RATIO = 0.85
OVERLAP_IOU = 0.15
ISOLATED_IOU = 0.05
LINK_IOU = 0.1
LOW_LINK_IOU = 0.3
SHORT_TRACK_OBSERVATIONS = 5
PRIORITY_TIMESTAMPS = (3.5, 4.6, 6.6)
PRODUCTION_CONFIDENCE_EDGES = (0.25, 0.35, 0.5, 0.7, 0.9, 1.0)
BELOW_CONFIDENCE_EDGES = (0.1, 0.15, 0.2, 0.25)
MODEL_RANK = {"yolo11n": 0, "yolo11s": 1, "yolo11m": 2}
MODEL_COLORS = {
    "yolo11n": (40, 140, 255),
    "yolo11s": (80, 200, 90),
    "yolo11m": (230, 150, 40),
}
REASON_LIMITS = {
    "detection-disappears": 8,
    "model-disagreement": 3,
    "full-width-box": 4,
    "isolated-extra-box": 3,
    "overlapping-or-nested-boxes": 4,
}
REVIEW_LIMIT = 16
SELECTION_RULE = (
    "Lower score is the next experiment. "
    "score = internal gap frames / detection span + full-width detections / production detections "
    "+ 0.5 * (1 - median linked IoU). "
    "A finished model with no production detections scores 3. "
    "Detection count is excluded. "
    "When scores are within 0.02, the smaller input size is kept, then the smaller model. "
    "The result is a configuration to try next. It does not deploy the model."
)
LEGEND = "Solid boxes meet the production confidence. Gray boxes are below it and are drawn only when that panel has no production box."

Progress = Callable[[str, int, int], None]


@dataclass(frozen=True)
class ExperimentSpec:
    model_name: str
    weights: str
    image_size: int
    confidence: float
    iou: float
    class_names: tuple[str, ...]
    frame_stride: int = 1
    device_requested: str = "auto"
    tracker_high: float = 0.25
    tracker_low: float = 0.1
    tracker_new: float = 0.25
    tracker_buffer: int = 30
    tracker_match: float = 0.8
    tracker_fuse_score: bool = True

    @property
    def experiment_id(self) -> str:
        return f"{self.model_name}-{self.image_size}"


@dataclass
class Panel:
    model_name: str
    title: str
    color: tuple[int, int, int]
    detections: list[DiagnosticBox]
    below: list[DiagnosticBox]


@dataclass
class ExperimentOutput:
    summary: ExperimentRecord
    frames: ExperimentFrames


class BenchmarkDetector(YoloAircraftDetector):
    """Production detector that keeps the unfiltered aircraft batch for diagnostics."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._last_batch = None
        self._last_names: dict[int, str] = {}

    def _infer(self, frame: object, device: str):
        batch, names = super()._infer(frame, device)
        self._last_batch = batch
        self._last_names = names
        return batch, names


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = min(1.0, max(0.0, quantile)) * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def histogram(values: list[float], edges: tuple[float, ...]) -> list[HistogramBin]:
    counts = [0 for _ in range(len(edges) - 1)]
    for value in values:
        for index in range(len(edges) - 1):
            start = edges[index]
            end = edges[index + 1]
            last = index == len(edges) - 2
            if value >= start and (value < end or (last and value <= end)):
                counts[index] += 1
                break
    return [HistogramBin(start=edges[index], end=edges[index + 1], count=counts[index]) for index in range(len(counts))]


def confidence_summary(values: list[float], edges: tuple[float, ...]) -> ConfidenceSummary:
    if not values:
        return ConfidenceSummary(histogram=histogram([], edges))
    return ConfidenceSummary(
        count=len(values),
        minimum=min(values),
        p25=percentile(values, 0.25),
        median=percentile(values, 0.5),
        p75=percentile(values, 0.75),
        p95=percentile(values, 0.95),
        maximum=max(values),
        mean=sum(values) / len(values),
        histogram=histogram(values, edges),
    )


def box_area(box: DiagnosticBox) -> float:
    return max(0.0, box.x2 - box.x1) * max(0.0, box.y2 - box.y1)


def box_center(box: DiagnosticBox) -> tuple[float, float]:
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def iou(left: DiagnosticBox, right: DiagnosticBox) -> float:
    overlap_w = min(left.x2, right.x2) - max(left.x1, right.x1)
    overlap_h = min(left.y2, right.y2) - max(left.y1, right.y1)
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    intersection = overlap_w * overlap_h
    union = box_area(left) + box_area(right) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def center_inside(inner: DiagnosticBox, outer: DiagnosticBox) -> bool:
    x_coord, y_coord = box_center(inner)
    return outer.x1 <= x_coord <= outer.x2 and outer.y1 <= y_coord <= outer.y2


def is_full_width(box: DiagnosticBox, frame_width: int) -> bool:
    if frame_width <= 0:
        return False
    return (box.x2 - box.x1) / frame_width >= FULL_WIDTH_RATIO


def boxes_conflict(left: DiagnosticBox, right: DiagnosticBox) -> bool:
    return iou(left, right) >= OVERLAP_IOU or center_inside(left, right) or center_inside(right, left)


def is_isolated(box: DiagnosticBox, primary: DiagnosticBox) -> bool:
    if iou(box, primary) >= ISOLATED_IOU:
        return False
    if center_inside(box, primary) or center_inside(primary, box):
        return False
    return True


def pair_boxes(boxes: list[DiagnosticBox]):
    for index, left in enumerate(boxes):
        for right in boxes[index + 1 :]:
            yield left, right


def contiguous_runs(indexes: list[int], timestamps: list[float]) -> list[GapRun]:
    if not indexes:
        return []
    runs: list[GapRun] = []
    start = previous = indexes[0]
    for index in indexes[1:]:
        if index == previous + 1:
            previous = index
            continue
        runs.append(
            GapRun(
                start_frame=start,
                end_frame=previous,
                length=previous - start + 1,
                start_timestamp_sec=timestamps[start],
            )
        )
        start = previous = index
    runs.append(
        GapRun(
            start_frame=start,
            end_frame=previous,
            length=previous - start + 1,
            start_timestamp_sec=timestamps[start],
        )
    )
    return runs


def longest_true_run(flags: list[bool]) -> int:
    best = current = 0
    for flag in flags:
        current = current + 1 if flag else 0
        if current > best:
            best = current
    return best


def gap_summary(flags: list[bool], timestamps: list[float]) -> GapSummary:
    processed = len(flags)
    present = [index for index, flag in enumerate(flags) if flag]
    if not present:
        return GapSummary(
            frames_processed=processed,
            frames_without_aircraft=processed,
            leading_empty_frames=processed,
        )
    first = present[0]
    last = present[-1]
    missing = [index for index in range(first, last + 1) if not flags[index]]
    return GapSummary(
        frames_processed=processed,
        frames_with_aircraft=len(present),
        frames_without_aircraft=processed - len(present),
        first_detection_frame=first,
        last_detection_frame=last,
        leading_empty_frames=first,
        trailing_empty_frames=processed - 1 - last,
        internal_gap_frames=len(missing),
        internal_gap_runs=contiguous_runs(missing, timestamps),
        longest_run_frames=longest_true_run(flags),
    )


def chain_primary(per_frame: list[list[DiagnosticBox]]) -> list[DiagnosticBox | None]:
    previous: DiagnosticBox | None = None
    chosen: list[DiagnosticBox | None] = []
    for boxes in per_frame:
        if not boxes:
            chosen.append(None)
            continue
        if previous is None:
            pick = max(boxes, key=lambda box: box.confidence)
        else:
            best = max(boxes, key=lambda box: (iou(previous, box), box.confidence))
            pick = best if iou(previous, best) >= LINK_IOU else max(boxes, key=lambda box: box.confidence)
        chosen.append(pick)
        previous = pick
    return chosen


def stability_summary(chain: list[DiagnosticBox | None]) -> StabilitySummary:
    scores: list[float] = []
    shifts: list[float] = []
    scales: list[float] = []
    low_links = 0
    for previous, current in zip(chain, chain[1:], strict=False):
        if previous is None or current is None:
            continue
        score = iou(previous, current)
        scores.append(score)
        if score < LOW_LINK_IOU:
            low_links += 1
        previous_center = box_center(previous)
        current_center = box_center(current)
        shifts.append(math.hypot(current_center[0] - previous_center[0], current_center[1] - previous_center[1]))
        scales.append(box_area(current) / max(box_area(previous), 1e-6))
    return StabilitySummary(
        linked_steps=len(scores),
        median_link_iou=percentile(scores, 0.5),
        p05_link_iou=percentile(scores, 0.05),
        median_center_shift_px=percentile(shifts, 0.5),
        p95_center_shift_px=percentile(shifts, 0.95),
        median_scale_ratio=percentile(scales, 0.5),
        low_iou_links=low_links,
    )


def localization_summary(
    per_frame: list[list[DiagnosticBox]],
    frame_width: int,
    frame_height: int,
) -> LocalizationSummary:
    widths: list[float] = []
    heights: list[float] = []
    centers_x: list[float] = []
    centers_y: list[float] = []
    full_width = 0
    overlap_frames = 0
    isolated = 0
    for boxes in per_frame:
        if len(boxes) >= 2 and any(boxes_conflict(left, right) for left, right in pair_boxes(boxes)):
            overlap_frames += 1
        primary_index = max(range(len(boxes)), key=lambda index: boxes[index].confidence) if boxes else None
        for index, box in enumerate(boxes):
            widths.append(box.x2 - box.x1)
            heights.append(box.y2 - box.y1)
            center_x, center_y = box_center(box)
            centers_x.append(center_x)
            centers_y.append(center_y)
            if is_full_width(box, frame_width):
                full_width += 1
            if primary_index is not None and index != primary_index and is_isolated(box, boxes[primary_index]):
                isolated += 1
    del frame_height
    return LocalizationSummary(
        full_width_detections=full_width,
        overlapping_or_nested_frames=overlap_frames,
        isolated_extra_detections=isolated,
        median_width_px=percentile(widths, 0.5),
        median_height_px=percentile(heights, 0.5),
        median_center_x=percentile(centers_x, 0.5),
        median_center_y=percentile(centers_y, 0.5),
    )


def nearest_frame_index(timestamp: float, fps: float, frame_count: int) -> int:
    if frame_count <= 0:
        raise ValueError("Frame count must be positive")
    if fps <= 0:
        return 0
    index = int(round(timestamp * fps))
    return min(frame_count - 1, max(0, index))


def spread_indexes(indexes: list[int], count: int) -> list[int]:
    ordered = sorted(set(indexes))
    if count <= 0 or not ordered:
        return []
    if len(ordered) <= count:
        return ordered
    if count == 1:
        return [ordered[len(ordered) // 2]]
    picked = [ordered[round(step * (len(ordered) - 1) / (count - 1))] for step in range(count)]
    return sorted(set(picked))


def select_review_frames(
    frame_count: int,
    fps: float,
    boxes_by_experiment: dict[str, list[list[DiagnosticBox]]],
    *,
    frame_width: int,
    limit: int = REVIEW_LIMIT,
) -> list[ReviewFrame]:
    for experiment_id, boxes in boxes_by_experiment.items():
        if len(boxes) != frame_count:
            raise ValueError(f"{experiment_id} does not cover every decoded frame")
    reasons: dict[int, list[str]] = {}

    def add(index: int, reason: str) -> None:
        if index < 0 or index >= frame_count:
            return
        labels = reasons.setdefault(index, [])
        if reason not in labels:
            labels.append(reason)

    for timestamp in PRIORITY_TIMESTAMPS:
        add(nearest_frame_index(timestamp, fps, frame_count), f"priority-{timestamp:.1f}s")

    gap_candidates: list[tuple[int, int]] = []
    for boxes in boxes_by_experiment.values():
        flags = [bool(items) for items in boxes]
        summary = gap_summary(flags, [index / fps if fps > 0 else 0.0 for index in range(frame_count)])
        for run in summary.internal_gap_runs:
            gap_candidates.append((run.length, run.start_frame))
            if run.start_frame > 0:
                gap_candidates.append((run.length, run.start_frame - 1))
    gap_candidates.sort(key=lambda item: (-item[0], item[1]))
    kept_gaps: list[int] = []
    for _, index in gap_candidates:
        if index not in kept_gaps:
            kept_gaps.append(index)
        if len(kept_gaps) == REASON_LIMITS["detection-disappears"]:
            break
    for index in kept_gaps:
        add(index, "detection-disappears")

    disagreement: list[int] = []
    experiment_boxes = list(boxes_by_experiment.values())
    for index in range(frame_count):
        present = [bool(boxes[index]) for boxes in experiment_boxes]
        if present and any(present) and not all(present):
            disagreement.append(index)
    for index in spread_indexes(disagreement, REASON_LIMITS["model-disagreement"]):
        add(index, "model-disagreement")

    full_width_frames: list[int] = []
    isolated_frames: list[int] = []
    overlap_frames: list[int] = []
    for boxes in experiment_boxes:
        for index, items in enumerate(boxes):
            if any(is_full_width(item, frame_width) for item in items):
                full_width_frames.append(index)
            if len(items) >= 2 and any(boxes_conflict(left, right) for left, right in pair_boxes(items)):
                overlap_frames.append(index)
            if items:
                primary = max(items, key=lambda box: box.confidence)
                if any(is_isolated(item, primary) for item in items if item is not primary):
                    isolated_frames.append(index)
    for index in spread_indexes(full_width_frames, REASON_LIMITS["full-width-box"]):
        add(index, "full-width-box")
    for index in spread_indexes(isolated_frames, REASON_LIMITS["isolated-extra-box"]):
        add(index, "isolated-extra-box")
    for index in spread_indexes(overlap_frames, REASON_LIMITS["overlapping-or-nested-boxes"]):
        add(index, "overlapping-or-nested-boxes")

    priority = [index for index, labels in reasons.items() if any(label.startswith("priority-") for label in labels)]
    others = [index for index in reasons if index not in priority]
    others.sort(key=lambda index: (min(reason_rank(label) for label in reasons[index]), index))
    selected = set(priority)
    for index in others:
        if len(selected) >= limit:
            break
        selected.add(index)
    return [
        ReviewFrame(
            frame_index=index,
            timestamp_sec=(index / fps) if fps > 0 else 0.0,
            reasons=reasons[index],
            image=f"review/f{index:04d}.png",
        )
        for index in sorted(selected)
    ]


def reason_rank(label: str) -> int:
    order = (
        "detection-disappears",
        "model-disagreement",
        "full-width-box",
        "isolated-extra-box",
        "overlapping-or-nested-boxes",
    )
    return order.index(label) if label in order else 9


def diagnostic_score(record: ExperimentRecord) -> float | None:
    if record.runtime.frames == 0:
        return None
    gaps = record.gaps
    if gaps.first_detection_frame is None or gaps.last_detection_frame is None or gaps.frames_with_aircraft == 0:
        return 3.0
    span = gaps.last_detection_frame - gaps.first_detection_frame + 1
    internal = gaps.internal_gap_frames / span
    count = record.confidence_summary.count
    full_width = (record.localization.full_width_detections / count) if count else 1.0
    link = record.stability.median_link_iou
    instability = 1.0 if link is None else 1.0 - link
    return internal + full_width + 0.5 * instability


def select_next(records: list[ExperimentRecord]) -> ExperimentRecord | None:
    ranked: list[tuple[float, int, int, ExperimentRecord]] = []
    for record in records:
        if record.error:
            continue
        score = diagnostic_score(record)
        if score is None:
            continue
        ranked.append((score, record.image_size, MODEL_RANK.get(record.model_name, 9), record))
    if not ranked:
        return None
    best_score = min(item[0] for item in ranked)
    close = [item for item in ranked if item[0] <= best_score + 0.02]
    close.sort(key=lambda item: (item[1], item[2], item[0]))
    return close[0][3]


def build_recommendation(records: list[ExperimentRecord], frame_shift: RawFrameShift) -> Recommendation:
    chosen = select_next(records)
    evidence, hypotheses = classify_causes(records, frame_shift)
    if chosen is None:
        rationale = "No finished experiment is available, so there is no next configuration to run."
        return Recommendation(
            next_experiment="",
            rationale=rationale,
            selection_rule=SELECTION_RULE,
            observed_evidence=evidence,
            hypotheses=hypotheses,
        )
    score = diagnostic_score(chosen)
    link = "unavailable" if chosen.stability.median_link_iou is None else f"{chosen.stability.median_link_iou:.3f}"
    score_text = "unavailable" if score is None else f"{score:.3f}"
    rationale = (
        f"Next experiment: {chosen.experiment_id}. "
        f"Diagnostic score {score_text}. "
        f"Internal gap frames {chosen.gaps.internal_gap_frames}, "
        f"full-width detections {chosen.localization.full_width_detections}, "
        f"median linked IoU {link}. "
        "Run that configuration next. Leave the production weights unchanged."
    )
    return Recommendation(
        next_experiment=chosen.experiment_id,
        rationale=rationale,
        selection_rule=SELECTION_RULE,
        observed_evidence=evidence,
        hypotheses=hypotheses,
    )


def classify_causes(
    records: list[ExperimentRecord],
    frame_shift: RawFrameShift,
) -> tuple[list[str], list[str]]:
    finished = [record for record in records if record.runtime.frames and not record.error]
    evidence: list[str] = []
    hypotheses = [
        "Occlusion of the aircraft was not measured. Review frames still need a person to check the deck, wake, and frame edge.",
    ]
    if frame_shift.translation == "low":
        evidence.append(
            f"The frame-shift diagnostic rated translation low on {frame_shift.frame_samples} samples. "
            "A large global image shift was not measured, and no compensation was applied."
        )
        hypotheses.append("Camera motion smaller than the phase-correlation threshold can still move a distant aircraft.")
    elif frame_shift.translation in {"moderate", "high"}:
        evidence.append(
            f"The frame-shift diagnostic rated translation {frame_shift.translation} on {frame_shift.frame_samples} samples. "
            "That measurement is an image shift. It does not establish a moving camera, and no compensation was applied."
        )
    else:
        hypotheses.append("Camera motion stays unresolved because the frame-shift diagnostic was uncertain.")

    if not finished:
        hypotheses.append("Model capacity and input size were not compared because no experiment finished.")
        return evidence, hypotheses

    found = {record.experiment_id: record for record in finished}
    evidence.extend(_continuity_notes(found, (("yolo11n-640", "yolo11s-640"), ("yolo11n-640", "yolo11m-640")), "capacity"))
    resolution_pairs = tuple((f"{name}-640", f"{name}-960") for name in ("yolo11n", "yolo11s", "yolo11m"))
    evidence.extend(_continuity_notes(found, resolution_pairs, "resolution"))

    for record in finished:
        count = record.confidence_summary.count
        if count and record.localization.full_width_detections / count >= 0.15:
            evidence.append(
                f"{record.experiment_id} produced {record.localization.full_width_detections} full-width boxes "
                f"out of {count} production detections. Those boxes are suspected localization candidates."
            )
        if record.tracks.max_simultaneous_tracks >= 2 and record.localization.overlapping_or_nested_frames >= 5:
            evidence.append(
                f"{record.experiment_id} kept up to {record.tracks.max_simultaneous_tracks} simultaneous track ids "
                f"across {record.localization.overlapping_or_nested_frames} frames with overlapping or nested boxes. "
                "The tracker is associating more than one box. It is unresolved whether those ids are different aircraft."
            )

    weak_at_approach = [
        record.experiment_id
        for record in finished
        for probe in record.priority_probes
        if probe.label == "3.5s" and probe.production_detections == 0 and probe.below_threshold > 0
    ]
    if weak_at_approach:
        evidence.append(
            "At 3.5 seconds these models had no production detection and at least one box below 0.25: "
            + ", ".join(weak_at_approach)
            + ". The production threshold is removing those boxes. Whether they contain the aircraft is unresolved."
        )

    medians = [record.confidence_summary.median for record in finished if record.confidence_summary.median is not None]
    if medians and max(medians) < 0.5:
        evidence.append(
            f"The highest median production confidence among finished models is {max(medians):.3f}. "
            "Scores sit close to the 0.25 operating point."
        )
    leading = [record.gaps.leading_empty_frames for record in finished]
    evidence.append(
        f"Leading empty frames range from {min(leading)} to {max(leading)}. "
        "No label says whether an aircraft is visible in that prefix."
    )
    hypotheses.append(
        "The opening of the clip may be an empty deck, a distant aircraft, or an aircraft smaller than the model can place."
    )
    return evidence, hypotheses


def _gap_relation(left: ExperimentRecord, right: ExperimentRecord) -> str:
    before = left.gaps.internal_gap_frames
    after = right.gaps.internal_gap_frames
    if before == 0:
        return "similar" if after == 0 else "worse"
    ratio = after / before
    if ratio <= 0.8:
        return "improved"
    if ratio >= 1.2:
        return "worse"
    return "similar"


def _continuity_notes(
    found: dict[str, ExperimentRecord],
    pairs: tuple[tuple[str, str], ...],
    kind: str,
) -> list[str]:
    notes: list[str] = []
    relations: list[str] = []
    for left_id, right_id in pairs:
        left = found.get(left_id)
        right = found.get(right_id)
        if left is None or right is None:
            continue
        relation = _gap_relation(left, right)
        relations.append(relation)
        if relation != "improved":
            continue
        before_count = left.confidence_summary.count
        after_count = right.confidence_summary.count
        before_fraction = (left.localization.full_width_detections / before_count) if before_count else 1.0
        after_fraction = (right.localization.full_width_detections / after_count) if after_count else 1.0
        if after_fraction > before_fraction + 0.05:
            notes.append(
                f"{right_id} reduced internal gap frames from {left.gaps.internal_gap_frames} "
                f"on {left_id} to {right.gaps.internal_gap_frames}, and the full-width fraction rose by more than 0.05."
            )
            continue
        notes.append(
            f"{right_id} reduced internal gap frames from {left.gaps.internal_gap_frames} "
            f"on {left_id} to {right.gaps.internal_gap_frames} while the full-width fraction stayed within 0.05. "
            "That continuity change was observed on this clip."
        )
    if notes or not relations:
        return notes
    if all(relation == "similar" for relation in relations):
        subject = "A capacity change" if kind == "capacity" else "A resolution change"
        return [f"{subject} kept internal gap frames within 20% on the compared runs."]
    return notes


def comparison_row(record: ExperimentRecord) -> ComparisonRow:
    peak = record.gpu.peak_allocated_bytes
    return ComparisonRow(
        experiment_id=record.experiment_id,
        model_name=record.model_name,
        image_size=record.image_size,
        frames_processed=record.gaps.frames_processed,
        frames_with_aircraft=record.gaps.frames_with_aircraft,
        leading_empty_frames=record.gaps.leading_empty_frames,
        internal_gap_frames=record.gaps.internal_gap_frames,
        longest_run_frames=record.gaps.longest_run_frames,
        detection_count=record.confidence_summary.count,
        median_confidence=record.confidence_summary.median,
        maximum_confidence=record.confidence_summary.maximum,
        below_threshold_count=record.below_threshold_summary.count,
        median_link_iou=record.stability.median_link_iou,
        full_width_detections=record.localization.full_width_detections,
        overlapping_or_nested_frames=record.localization.overlapping_or_nested_frames,
        isolated_extra_detections=record.localization.isolated_extra_detections,
        track_count=record.tracks.track_count,
        short_tracks=record.tracks.short_tracks,
        fragmented_tracks=record.tracks.fragmentation.fragmented_tracks,
        max_simultaneous_tracks=record.tracks.max_simultaneous_tracks,
        mean_processing_ms=record.runtime.mean_processing_ms,
        p95_processing_ms=record.runtime.p95_processing_ms,
        peak_gpu_megabytes=(peak / (1024 * 1024)) if peak is not None else None,
        diagnostic_score=diagnostic_score(record),
    )


def format_comparison_table(rows: list[ComparisonRow]) -> str:
    headers = [
        "experiment",
        "frames",
        "with aircraft",
        "leading empty",
        "internal gaps",
        "longest run",
        "detections",
        "median conf",
        "max conf",
        "below 0.25",
        "link IoU",
        "full-width",
        "overlap frames",
        "isolated",
        "tracks",
        "short tracks",
        "fragmented",
        "mean ms",
        "p95 ms",
        "GPU MB",
        "score",
    ]
    body = [
        [
            row.experiment_id,
            str(row.frames_processed),
            str(row.frames_with_aircraft),
            str(row.leading_empty_frames),
            str(row.internal_gap_frames),
            str(row.longest_run_frames),
            str(row.detection_count),
            _fmt(row.median_confidence),
            _fmt(row.maximum_confidence),
            str(row.below_threshold_count),
            _fmt(row.median_link_iou),
            str(row.full_width_detections),
            str(row.overlapping_or_nested_frames),
            str(row.isolated_extra_detections),
            str(row.track_count),
            str(row.short_tracks),
            str(row.fragmented_tracks),
            _fmt(row.mean_processing_ms),
            _fmt(row.p95_processing_ms),
            _fmt(row.peak_gpu_megabytes),
            _fmt(row.diagnostic_score),
        ]
        for row in rows
    ]
    widths = [len(header) for header in headers]
    for values in body:
        widths = [max(widths[index], len(value)) for index, value in enumerate(values)]

    def line(values: list[str]) -> str:
        return "  ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    divider = ["-" * width for width in widths]
    return "\n".join([line(headers), line(divider), *(line(values) for values in body)])


def _fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


def diagnostic_box(item: Detection) -> DiagnosticBox:
    return DiagnosticBox(
        x1=item.bbox.x1,
        y1=item.bbox.y1,
        x2=item.bbox.x2,
        y2=item.bbox.y2,
        confidence=item.confidence,
        class_name=item.class_name,
        class_id=item.class_id,
    )


def tracker_snapshot(spec: ExperimentSpec) -> TrackerSettingsSnapshot:
    return TrackerSettingsSnapshot(
        track_high_thresh=spec.tracker_high,
        track_low_thresh=spec.tracker_low,
        new_track_thresh=spec.tracker_new,
        track_buffer=spec.tracker_buffer,
        match_thresh=spec.tracker_match,
        fuse_score=spec.tracker_fuse_score,
    )


def runtime_summary(times_ms: list[float]) -> RuntimeSummary:
    if not times_ms:
        return RuntimeSummary()
    steady = times_ms[1:]
    return RuntimeSummary(
        frames=len(times_ms),
        total_processing_sec=sum(times_ms) / 1000,
        mean_processing_ms=sum(times_ms) / len(times_ms),
        median_processing_ms=percentile(times_ms, 0.5) or 0,
        p95_processing_ms=percentile(times_ms, 0.95) or 0,
        first_frame_ms=times_ms[0],
        steady_mean_processing_ms=(sum(steady) / len(steady)) if steady else None,
    )


def priority_probe_list(frames: list[FrameRecord], fps: float) -> list[PriorityProbe]:
    probes: list[PriorityProbe] = []
    for timestamp in PRIORITY_TIMESTAMPS:
        index = nearest_frame_index(timestamp, fps, len(frames))
        frame = frames[index]
        probes.append(
            PriorityProbe(
                label=f"{timestamp:.1f}s",
                timestamp_sec=timestamp,
                frame_index=index,
                frame_timestamp_sec=frame.timestamp_sec,
                production_detections=len(frame.detections),
                max_confidence=max((item.confidence for item in frame.detections), default=None),
                below_threshold=len(frame.below_threshold),
                max_below_confidence=max((item.confidence for item in frame.below_threshold), default=None),
            )
        )
    return probes


def track_report(frames: list[FrameRecord]) -> TrackDiagnostic:
    grouped: dict[str, int] = {}
    observations: list[tuple[str, float]] = []
    frames_with = 0
    simultaneous = 0
    for frame in frames:
        if frame.tracks:
            frames_with += 1
        simultaneous = max(simultaneous, len(frame.tracks))
        for track in frame.tracks:
            grouped[track.track_id] = grouped.get(track.track_id, 0) + 1
            observations.append((track.track_id, track.timestamp_sec))
    return TrackDiagnostic(
        observation_count=len(observations),
        track_count=len(grouped),
        frames_with_tracks=frames_with,
        longest_track_observations=max(grouped.values()) if grouped else 0,
        short_tracks=sum(1 for count in grouped.values() if count < SHORT_TRACK_OBSERVATIONS),
        max_simultaneous_tracks=simultaneous,
        short_track_limit=SHORT_TRACK_OBSERVATIONS,
        fragmentation=fragmentation(observations),
    )


def sync_device(device: str) -> None:
    if device != "cuda":
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_gpu_peak() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def read_gpu() -> GpuSummary:
    try:
        import torch
    except ImportError:
        return GpuSummary(available=False)
    if not torch.cuda.is_available():
        return GpuSummary(available=False)
    torch.cuda.synchronize()
    return GpuSummary(
        available=True,
        name=torch.cuda.get_device_name(0),
        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
        peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
    )


def release_models(detector: object | None = None) -> None:
    if detector is not None and hasattr(detector, "_model"):
        detector._model = None
    from app.services import detector as detector_module

    detector_module._MODELS.clear()
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def below_threshold_boxes(
    detector: object,
    frame: np.ndarray,
    frame_index: int,
    timestamp: float,
    spec: ExperimentSpec,
) -> list[DiagnosticBox]:
    batch = getattr(detector, "_last_batch", None)
    if batch is None:
        return []
    names = getattr(detector, "_last_names", {})
    height, width = int(frame.shape[0]), int(frame.shape[1])
    parsed = parse_detections(
        batch.xyxy,
        batch.conf,
        batch.cls,
        names,
        frame_index,
        timestamp,
        width,
        height,
        allowed_name_set(list(spec.class_names)),
    )
    return [diagnostic_box(item) for item in parsed if item.confidence + 1e-6 < spec.confidence]


def execute_experiment(
    frames: list[np.ndarray],
    fps: float,
    detector: object,
    spec: ExperimentSpec,
    *,
    video_sha256: str,
    video_file: str,
    upload_id: str,
    measure_gpu: bool = False,
    on_progress: Progress | None = None,
) -> ExperimentOutput:
    if not frames:
        raise ValueError("The benchmark needs at least one frame")
    if measure_gpu:
        reset_gpu_peak()
    height, width = int(frames[0].shape[0]), int(frames[0].shape[1])
    records: list[FrameRecord] = []
    times_ms: list[float] = []
    for index, frame in enumerate(frames):
        timestamp = index / fps if fps > 0 else 0.0
        device_name = str(getattr(detector, "device", ""))
        sync_device(device_name)
        started = time.perf_counter()
        observed = detector.observe(frame, index, timestamp)  # type: ignore[attr-defined]
        device_name = str(getattr(detector, "device", device_name))
        sync_device(device_name)
        elapsed_ms = (time.perf_counter() - started) * 1000
        times_ms.append(elapsed_ms)
        detections = [diagnostic_box(item) for item in observed.detections]
        tracks = [item if isinstance(item, TrackObservation) else TrackObservation.model_validate(item) for item in observed.tracks]
        records.append(
            FrameRecord(
                frame_index=index,
                timestamp_sec=timestamp,
                processing_ms=elapsed_ms,
                detections=detections,
                below_threshold=below_threshold_boxes(detector, frame, index, timestamp, spec),
                tracks=tracks,
            )
        )
        if on_progress is not None and (index % 50 == 0 or index == len(frames) - 1):
            on_progress(spec.experiment_id, index + 1, len(frames))
    per_frame = [frame.detections for frame in records]
    flags = [bool(items) for items in per_frame]
    timestamps = [frame.timestamp_sec for frame in records]
    summary = ExperimentRecord(
        experiment_id=spec.experiment_id,
        model_name=spec.model_name,
        weights=spec.weights,
        video_sha256=video_sha256,
        video_file=video_file,
        upload_id=upload_id,
        image_size=spec.image_size,
        confidence=spec.confidence,
        iou=spec.iou,
        class_names=list(spec.class_names),
        device_requested=spec.device_requested,
        device=str(getattr(detector, "device", spec.device_requested)),
        frame_width=width,
        frame_height=height,
        tracker_settings=tracker_snapshot(spec),
        runtime=runtime_summary(times_ms),
        gpu=read_gpu() if measure_gpu else GpuSummary(available=False),
        confidence_summary=confidence_summary(
            [item.confidence for frame in records for item in frame.detections],
            PRODUCTION_CONFIDENCE_EDGES,
        ),
        below_threshold_summary=confidence_summary(
            [item.confidence for frame in records for item in frame.below_threshold],
            BELOW_CONFIDENCE_EDGES,
        ),
        gaps=gap_summary(flags, timestamps),
        stability=stability_summary(chain_primary(per_frame)),
        localization=localization_summary(per_frame, width, height),
        tracks=track_report(records),
        priority_probes=priority_probe_list(records, fps),
    )
    return ExperimentOutput(summary=summary, frames=ExperimentFrames(experiment_id=spec.experiment_id, frames=records))


def failed_output(
    spec: ExperimentSpec,
    message: str,
    *,
    video_sha256: str,
    video_file: str,
    upload_id: str,
    frame_width: int,
    frame_height: int,
) -> ExperimentOutput:
    summary = ExperimentRecord(
        experiment_id=spec.experiment_id,
        model_name=spec.model_name,
        weights=spec.weights,
        video_sha256=video_sha256,
        video_file=video_file,
        upload_id=upload_id,
        image_size=spec.image_size,
        confidence=spec.confidence,
        iou=spec.iou,
        class_names=list(spec.class_names),
        device_requested=spec.device_requested,
        frame_width=frame_width,
        frame_height=frame_height,
        tracker_settings=tracker_snapshot(spec),
        error=message,
    )
    return ExperimentOutput(summary=summary, frames=ExperimentFrames(experiment_id=spec.experiment_id, frames=[]))


def production_specs(settings: object) -> list[ExperimentSpec]:
    class_names = tuple(settings.class_name_list)  # type: ignore[attr-defined]
    specs: list[ExperimentSpec] = []
    for image_size in (640, 960):
        for weights in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"):
            specs.append(
                ExperimentSpec(
                    model_name=Path(weights).stem,
                    weights=weights,
                    image_size=image_size,
                    confidence=settings.yolo_confidence,  # type: ignore[attr-defined]
                    iou=settings.yolo_iou,  # type: ignore[attr-defined]
                    class_names=class_names,
                    device_requested=settings.yolo_device,  # type: ignore[attr-defined]
                    tracker_high=settings.track_high_thresh,  # type: ignore[attr-defined]
                    tracker_low=settings.track_low_thresh,  # type: ignore[attr-defined]
                    tracker_new=settings.track_new_thresh,  # type: ignore[attr-defined]
                    tracker_buffer=settings.track_buffer,  # type: ignore[attr-defined]
                    tracker_match=settings.track_match_thresh,  # type: ignore[attr-defined]
                    tracker_fuse_score=settings.track_fuse_score,  # type: ignore[attr-defined]
                )
            )
    return specs


def build_benchmark_detector(settings: object, spec: ExperimentSpec) -> BenchmarkDetector:
    return BenchmarkDetector(
        weights=spec.weights,
        device=spec.device_requested,
        confidence=spec.confidence,
        iou=spec.iou,
        image_size=spec.image_size,
        class_names=list(spec.class_names),
        models_dir=settings.models_path,  # type: ignore[attr-defined]
        tracker=ByteTrackAircraftTracker(
            high=spec.tracker_high,
            low=spec.tracker_low,
            new=spec.tracker_new,
            buffer=spec.tracker_buffer,
            match=spec.tracker_match,
            fuse_score=spec.tracker_fuse_score,
        ),
    )


def assert_consistent_settings(specs: list[ExperimentSpec]) -> None:
    if not specs:
        raise ValueError("At least one experiment is required")
    if len({spec.confidence for spec in specs}) != 1 or len({spec.iou for spec in specs}) != 1:
        raise ValueError("Confidence and IoU must be the same for every experiment")
    if {spec.frame_stride for spec in specs} != {1}:
        raise ValueError("Benchmark frames must be sequential")
    identifiers = [spec.experiment_id for spec in specs]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Experiment ids must be unique")


def assert_output_isolated(output_dir: Path, protected_dirs: list[Path]) -> None:
    target = output_dir.resolve()
    for root in protected_dirs:
        protected = root.resolve()
        if target == protected or protected in target.parents or target in protected.parents:
            raise RuntimeError(f"Benchmark output must stay outside {protected}")


def fingerprint_weights(detector: object, models_dir: Path, weights: str) -> tuple[str, str]:
    candidates: list[Path] = []
    model = getattr(detector, "_model", None)
    checkpoint = getattr(model, "ckpt_path", None) if model is not None else None
    if checkpoint:
        candidates.append(Path(str(checkpoint)))
    candidates.append(Path(resolve_weights(weights, models_dir)))
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path.name, sha256_file(path)
    return Path(weights).name, ""


def decode_video(path: Path) -> tuple[list[np.ndarray], float, int | None]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError("OpenCV could not read the benchmark video.")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frames: list[np.ndarray] = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    if not frames:
        raise RuntimeError("The benchmark video did not contain a readable frame.")
    return frames, fps, reported or None


def sample_indexes(total: int, samples: int) -> list[int]:
    if total <= 0:
        return []
    if total <= samples:
        return list(range(total))
    return [int(round(step * (total - 1) / (samples - 1))) for step in range(samples)]


def measure_frame_shift(frames: list[np.ndarray]) -> RawFrameShift:
    chosen = [frames[index] for index in sample_indexes(len(frames), 8)]
    if len(chosen) < 2:
        return RawFrameShift(frame_samples=len(chosen))
    translation, pan, tilt, zoom = diagnose_frames(chosen)
    return RawFrameShift(
        translation=translation,  # type: ignore[arg-type]
        possible_pan=pan,
        possible_tilt=tilt,
        possible_zoom=zoom,
        frame_samples=len(chosen),
    )


def camera_diagnostic(tracks: list[TrackObservation], upload_id: str, width: int, height: int, shift: RawFrameShift):
    base = diagnose_tracks(tracks, upload_id=upload_id, frame_width=width, frame_height=height)
    agreed = base.cross_track_consistency is not None and base.cross_track_consistency >= 0.85
    return base.model_copy(
        update={
            "translation": shift.translation,
            "possible_pan": shift.possible_pan and agreed,
            "possible_tilt": shift.possible_tilt and agreed,
            "possible_zoom": shift.possible_zoom,
            "frame_samples": shift.frame_samples,
            "note": NOTE + " Frame shift is reported only as a diagnostic.",
        }
    )


def flatten_tracks(output: ExperimentOutput) -> list[TrackObservation]:
    tracks: list[TrackObservation] = []
    for frame in output.frames.frames:
        tracks.extend(frame.tracks)
    return tracks


def library_versions() -> LibraryVersions:
    torch_version = cuda_version = ultralytics_version = opencv_version = None
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
    except ImportError:
        pass
    try:
        import ultralytics

        ultralytics_version = ultralytics.__version__
    except ImportError:
        pass
    try:
        import cv2

        opencv_version = cv2.__version__
    except ImportError:
        pass
    return LibraryVersions(
        torch=torch_version,
        cuda=cuda_version,
        ultralytics=ultralytics_version,
        opencv=opencv_version,
    )


def write_model(path: Path, model: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model.model_dump_json(by_alias=True, indent=2), encoding="utf-8")  # type: ignore[attr-defined]


def clip_rect(box: DiagnosticBox, width: int, height: int, scale_x: float, scale_y: float):
    x1 = int(round(box.x1 * scale_x))
    y1 = int(round(box.y1 * scale_y))
    x2 = int(round(box.x2 * scale_x))
    y2 = int(round(box.y2 * scale_y))
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = min(max(x1, 0), width - 1)
    x2 = min(max(x2, 0), width - 1)
    y1 = min(max(y1, 0), height - 1)
    y2 = min(max(y2, 0), height - 1)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def draw_boxes(
    image: np.ndarray,
    boxes: list[DiagnosticBox],
    color: tuple[int, int, int],
    prefix: str,
    scale_x: float,
    scale_y: float,
    thickness: int,
) -> None:
    import cv2

    height, width = image.shape[:2]
    for box in boxes:
        rect = clip_rect(box, width, height, scale_x, scale_y)
        if rect is None:
            continue
        x1, y1, x2, y2 = rect
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
        label = f"{prefix} {box.confidence:.2f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        text_size, _ = cv2.getTextSize(label, font, 0.45, 1)
        text_w, text_h = text_size
        text_y = y1 - 4 if y1 - text_h - 6 >= 0 else min(height - 2, y1 + text_h + 4)
        text_x = min(x1, max(0, width - text_w - 2))
        cv2.rectangle(image, (text_x, text_y - text_h - 2), (min(width - 1, text_x + text_w + 2), text_y + 2), color, -1)
        cv2.putText(image, label, (text_x + 1, text_y), font, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def render_montage(
    frame: np.ndarray,
    panels: list[Panel],
    banner_lines: list[str],
    *,
    panel_width: int = 640,
) -> np.ndarray:
    import cv2

    frame_height, frame_width = frame.shape[:2]
    panel_width = max(32, panel_width)
    panel_height = max(24, int(round(frame_height * (panel_width / frame_width))))
    header = 32
    banner_h = 8 + 18 * max(1, len(banner_lines))
    columns = 3
    rows = max(1, math.ceil(len(panels) / columns)) if panels else 1
    canvas = np.zeros((banner_h + rows * (header + panel_height), columns * panel_width, 3), dtype=np.uint8)
    for line_index, line in enumerate(banner_lines):
        cv2.putText(
            canvas,
            line[:180],
            (8, 18 + 18 * line_index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
    for index, panel in enumerate(panels):
        row, column = divmod(index, columns)
        origin_x = column * panel_width
        origin_y = banner_h + row * (header + panel_height)
        cv2.rectangle(canvas, (origin_x, origin_y), (origin_x + panel_width - 1, origin_y + header - 1), (24, 24, 24), -1)
        cv2.putText(
            canvas,
            panel.title[:80],
            (origin_x + 6, origin_y + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        image = cv2.resize(frame, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
        scale_x = panel_width / frame_width
        scale_y = panel_height / frame_height
        draw_boxes(image, panel.detections, panel.color, panel.model_name, scale_x, scale_y, 2)
        if not panel.detections:
            draw_boxes(image, panel.below, (170, 170, 170), f"{panel.model_name} below", scale_x, scale_y, 1)
        canvas[origin_y + header : origin_y + header + panel_height, origin_x : origin_x + panel_width] = image
    return canvas


def panels_at(outputs: list[ExperimentOutput], frame_index: int) -> list[Panel]:
    panels: list[Panel] = []
    for output in outputs:
        summary = output.summary
        color = MODEL_COLORS.get(summary.model_name, (200, 200, 200))
        frames = output.frames.frames
        if frame_index >= len(frames):
            panels.append(
                Panel(
                    model_name=summary.model_name,
                    title=f"{summary.model_name} {summary.image_size}  unavailable",
                    color=color,
                    detections=[],
                    below=[],
                )
            )
            continue
        frame = frames[frame_index]
        panels.append(
            Panel(
                model_name=summary.model_name,
                title=(
                    f"{summary.model_name} {summary.image_size}  det={len(frame.detections)}  "
                    f"low={len(frame.below_threshold)}  {frame.processing_ms:.1f}ms"
                ),
                color=color,
                detections=frame.detections,
                below=frame.below_threshold,
            )
        )
    return panels


def write_review_images(
    frames: list[np.ndarray],
    outputs: list[ExperimentOutput],
    review_frames: list[ReviewFrame],
    output_dir: Path,
    *,
    panel_width: int = 640,
) -> None:
    import cv2

    for review in review_frames:
        image = render_montage(
            frames[review.frame_index],
            panels_at(outputs, review.frame_index),
            [LEGEND, f"frame {review.frame_index}  t={review.timestamp_sec:.3f}s  {', '.join(review.reasons)}"],
            panel_width=panel_width,
        )
        path = output_dir / review.image
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Could not write the review image {path}")


def _even_frame(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    pad_h = height % 2
    pad_w = width % 2
    if pad_h == 0 and pad_w == 0:
        return image
    padded = np.zeros((height + pad_h, width + pad_w, 3), dtype=np.uint8)
    padded[:height, :width] = image
    return padded


def write_comparison_video(
    frames: list[np.ndarray],
    outputs: list[ExperimentOutput],
    output_dir: Path,
    fps: float,
    *,
    panel_width: int = 480,
) -> str | None:
    import cv2

    if not frames:
        return None
    relative = "comparison.mp4"
    path = output_dir / relative
    first = _even_frame(
        render_montage(
            frames[0],
            panels_at(outputs, 0),
            [LEGEND, "frame 0  t=0.000s"],
            panel_width=panel_width,
        )
    )
    height, width = first.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps > 0 else 10.0, (width, height))
    if not writer.isOpened():
        return None
    try:
        writer.write(first)
        for index, frame in enumerate(frames[1:], start=1):
            timestamp = index / fps if fps > 0 else 0.0
            image = _even_frame(
                render_montage(
                    frame,
                    panels_at(outputs, index),
                    [LEGEND, f"frame {index}  t={timestamp:.3f}s"],
                    panel_width=panel_width,
                )
            )
            if image.shape[1] != width or image.shape[0] != height:
                fitted = np.zeros((height, width, 3), dtype=np.uint8)
                fitted[: image.shape[0], : image.shape[1]] = image[:height, :width]
                image = fitted
            writer.write(image)
    finally:
        writer.release()
    if not path.is_file() or path.stat().st_size == 0:
        return None
    return relative


def hash_preserved(files: dict[str, Path]) -> dict[str, str]:
    return {name: sha256_file(path) for name, path in files.items()}


def assert_preserved(files: dict[str, Path], expected: dict[str, str]) -> None:
    current = hash_preserved(files)
    for name, digest in expected.items():
        if current.get(name) != digest:
            raise RuntimeError(f"Protected file changed during the benchmark: {name}")


def baseline_tracks(outputs: list[ExperimentOutput]) -> list[TrackObservation]:
    for output in outputs:
        if output.summary.experiment_id == "yolo11n-640" and output.frames.frames:
            return flatten_tracks(output)
    for output in outputs:
        if output.frames.frames:
            return flatten_tracks(output)
    return []


def assemble_manifest(
    outputs: list[ExperimentOutput],
    *,
    frames: list[np.ndarray],
    fps: float,
    upload_id: str,
    video_file: str,
    video_sha256: str,
    confidence: float,
    iou: float,
    decode_sec: float,
    reported_frame_count: int | None,
    preserved_files: dict[str, str],
    preserved_analysis_id: str,
    review_frames: list[ReviewFrame],
    comparison_video: str | None,
) -> BenchmarkManifest:
    height, width = int(frames[0].shape[0]), int(frames[0].shape[1])
    shift = measure_frame_shift(frames)
    finished = [output for output in outputs if output.summary.runtime.frames and not output.summary.error]
    failed = [output.summary.experiment_id for output in outputs if output.summary.error or output.summary.runtime.frames == 0]
    return BenchmarkManifest(
        created_at=datetime.now(timezone.utc).isoformat(),
        upload_id=upload_id,
        video_file=video_file,
        video_sha256=video_sha256,
        video_fps=fps,
        frame_width=width,
        frame_height=height,
        frames_decoded=len(frames),
        reported_frame_count=reported_frame_count,
        decode_sec=decode_sec,
        preserved_analysis_id=preserved_analysis_id,
        preserved_files=preserved_files,
        confidence=confidence,
        iou=iou,
        camera=camera_diagnostic(baseline_tracks(outputs), upload_id, width, height, shift),
        frame_shift=shift,
        libraries=library_versions(),
        experiments=[output.summary.experiment_id for output in outputs],
        failed_experiments=failed,
        comparison=[comparison_row(output.summary) for output in finished],
        review_frames=review_frames,
        comparison_video=comparison_video,
        recommendation=build_recommendation([output.summary for output in outputs], shift),
    )


def boxes_for_review(outputs: list[ExperimentOutput], frame_count: int) -> dict[str, list[list[DiagnosticBox]]]:
    selected: dict[str, list[list[DiagnosticBox]]] = {}
    for output in outputs:
        frames = output.frames.frames
        if len(frames) != frame_count:
            continue
        selected[output.summary.experiment_id] = [frame.detections for frame in frames]
    return selected


def run_benchmark_frames(
    frames: list[np.ndarray],
    fps: float,
    experiments: list[tuple[ExperimentSpec, Callable[[], object]]],
    output_dir: Path,
    *,
    upload_id: str,
    video_file: str,
    video_sha256: str,
    protected_dirs: list[Path],
    preserved_files: dict[str, Path] | None = None,
    preserved_analysis_id: str = "",
    decode_sec: float = 0.0,
    reported_frame_count: int | None = None,
    measure_gpu: bool = False,
    require_weights_fingerprint: bool = False,
    models_dir: Path | None = None,
    on_progress: Progress | None = None,
    write_video: bool = True,
) -> BenchmarkManifest:
    specs = [spec for spec, _factory in experiments]
    assert_consistent_settings(specs)
    assert_output_isolated(output_dir, protected_dirs)
    preserved = preserved_files or {}
    expected = hash_preserved(preserved)
    if not frames:
        raise ValueError("The benchmark needs at least one frame")
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        outputs: list[ExperimentOutput] = []
        width = int(frames[0].shape[1])
        height = int(frames[0].shape[0])
        for spec, factory in experiments:
            detector: object | None = None
            output: ExperimentOutput | None = None
            try:
                detector = factory()
                output = execute_experiment(
                    frames,
                    fps,
                    detector,
                    spec,
                    video_sha256=video_sha256,
                    video_file=video_file,
                    upload_id=upload_id,
                    measure_gpu=measure_gpu,
                    on_progress=on_progress,
                )
                if require_weights_fingerprint:
                    if models_dir is None:
                        raise RuntimeError("A models directory is required to fingerprint weights")
                    weights_file, digest = fingerprint_weights(detector, models_dir, spec.weights)
                    output.summary.weights_file = weights_file
                    output.summary.weights_sha256 = digest
                    if not digest:
                        output.summary.error = f"Weights file for {spec.weights} was not available to fingerprint."
            except Exception as exc:
                if output is None:
                    output = failed_output(
                        spec,
                        str(exc),
                        video_sha256=video_sha256,
                        video_file=video_file,
                        upload_id=upload_id,
                        frame_width=width,
                        frame_height=height,
                    )
                else:
                    output.summary.error = str(exc)
            finally:
                release_models(detector)
            experiment_dir = output_dir / "experiments" / spec.experiment_id
            write_model(experiment_dir / "summary.json", output.summary)
            write_model(experiment_dir / "frames.json", output.frames)
            outputs.append(output)

        review_frames = select_review_frames(
            len(frames),
            fps,
            boxes_for_review(outputs, len(frames)),
            frame_width=width,
        )
        write_review_images(frames, outputs, review_frames, output_dir)
        comparison_video = write_comparison_video(frames, outputs, output_dir, fps) if write_video else None
        manifest = assemble_manifest(
            outputs,
            frames=frames,
            fps=fps,
            upload_id=upload_id,
            video_file=video_file,
            video_sha256=video_sha256,
            confidence=specs[0].confidence,
            iou=specs[0].iou,
            decode_sec=decode_sec,
            reported_frame_count=reported_frame_count,
            preserved_files=expected,
            preserved_analysis_id=preserved_analysis_id,
            review_frames=review_frames,
            comparison_video=comparison_video,
        )
        write_model(output_dir / "manifest.json", manifest)
        write_model(output_dir / "comparison.json", manifest)
        return manifest
    finally:
        assert_preserved(preserved, expected)


def run_stored_video(
    video_path: Path,
    settings: object,
    output_dir: Path,
    *,
    upload_id: str,
    protected_dirs: list[Path],
    preserved_files: dict[str, Path],
    preserved_analysis_id: str = "",
    on_progress: Progress | None = None,
) -> BenchmarkManifest:
    started = time.perf_counter()
    frames, fps, reported = decode_video(video_path)
    decode_sec = time.perf_counter() - started
    specs = production_specs(settings)
    experiments = [
        (spec, lambda spec=spec: build_benchmark_detector(settings, spec))
        for spec in specs
    ]
    return run_benchmark_frames(
        frames,
        fps,
        experiments,
        output_dir,
        upload_id=upload_id,
        video_file=video_path.name,
        video_sha256=sha256_file(video_path),
        protected_dirs=protected_dirs,
        preserved_files=preserved_files,
        preserved_analysis_id=preserved_analysis_id,
        decode_sec=decode_sec,
        reported_frame_count=reported,
        measure_gpu=True,
        require_weights_fingerprint=True,
        models_dir=settings.models_path,  # type: ignore[attr-defined]
        on_progress=on_progress,
    )


def refresh_manifest(output_dir: Path) -> BenchmarkManifest:
    manifest_path = output_dir / "manifest.json"
    manifest = BenchmarkManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    records = [
        ExperimentRecord.model_validate_json(
            (output_dir / "experiments" / experiment_id / "summary.json").read_text(encoding="utf-8")
        )
        for experiment_id in manifest.experiments
    ]
    manifest.recommendation = build_recommendation(records, manifest.frame_shift)
    manifest.comparison = [comparison_row(record) for record in records if record.runtime.frames and not record.error]
    manifest.failed_experiments = [record.experiment_id for record in records if record.error or record.runtime.frames == 0]
    write_model(manifest_path, manifest)
    write_model(output_dir / "comparison.json", manifest)
    return manifest
