"""Continuity proxies for a stored analysis. This does not score detection accuracy."""

from __future__ import annotations

from collections import Counter
from datetime import datetime

from app.schemas.analysis import AnalysisJob, ContinuityReport, TrackObservation
from app.schemas.detection_benchmark import DiagnosticBox
from app.schemas.pipeline import Detection
from app.services.detection_benchmark import gap_summary, localization_summary
from app.services.evaluation_engine import fragmentation


def continuity_for(
    job: AnalysisJob,
    detections: list[Detection],
    tracks: list[TrackObservation],
) -> ContinuityReport:
    indexes = _inferred_indexes(job)
    present = {item.frame_index for item in detections}
    flags = [index in present for index in indexes]
    fps = job.fps or 0
    timestamps = [index / fps if fps > 0 else 0.0 for index in indexes]
    gaps = gap_summary(flags, timestamps)
    grouped: dict[int, list[DiagnosticBox]] = {}
    for item in detections:
        grouped.setdefault(item.frame_index, []).append(
            DiagnosticBox(
                x1=item.bbox.x1,
                y1=item.bbox.y1,
                x2=item.bbox.x2,
                y2=item.bbox.y2,
                confidence=item.confidence,
                class_name=item.class_name,
                class_id=item.class_id,
            )
        )
    per_frame = [grouped.get(index, []) for index in indexes]
    localization = localization_summary(per_frame, job.frame_width or 0, job.frame_height or 0)
    observations = [(item.track_id, item.timestamp_sec) for item in tracks]
    fragments = fragmentation(observations)
    simultaneous = Counter(item.frame_index for item in tracks)
    return ContinuityReport(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        weights=job.weights,
        image_size=job.image_size,
        confidence=job.confidence,
        iou=job.iou,
        tracker=job.tracker,
        frames_processed=len(indexes),
        frames_with_aircraft=gaps.frames_with_aircraft,
        leading_empty_frames=gaps.leading_empty_frames,
        internal_gap_frames=gaps.internal_gap_frames,
        internal_gap_runs=len(gaps.internal_gap_runs),
        longest_run_frames=gaps.longest_run_frames,
        full_width_detections=localization.full_width_detections,
        overlapping_or_nested_frames=localization.overlapping_or_nested_frames,
        isolated_extra_detections=localization.isolated_extra_detections,
        track_count=fragments.track_count,
        fragmented_tracks=fragments.fragmented_tracks,
        fragmentation_gaps=fragments.gap_count,
        max_simultaneous_tracks=max(simultaneous.values()) if simultaneous else 0,
        processing_sec=_processing_sec(job),
    )


def _inferred_indexes(job: AnalysisJob) -> list[int]:
    if job.frames_read <= 0:
        return []
    stride = max(1, job.frame_stride)
    output = max(1, job.output_stride)
    return [index for index in range(0, job.frames_read, stride) if index % output == 0]


def _processing_sec(job: AnalysisJob) -> float | None:
    if not job.started_at or not job.finished_at:
        return None
    started = datetime.fromisoformat(job.started_at)
    finished = datetime.fromisoformat(job.finished_at)
    return max(0.0, (finished - started).total_seconds())
