"""Activity reports from stored tracks. Detection and tracking are not run again."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime

from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas.activity import (
    LIMITATION,
    ActivityEventList,
    ActivityList,
    ActivityReport,
    ActivityStatistics,
    ActivityTimeline,
)
from app.schemas.analysis import AnalysisJob, TrackObservation
from app.schemas.zones import ZoneRecord
from app.research.camera_motion import plan_camera_samples
from app.research.robust_trajectory import PRODUCTION_ESTIMATOR
from app.research.scene_engine import SceneActivityEngine
from app.research.scene_parameters import SCENE_VERSION
from app.services.uploads import UUID_RE
from app.services.zones import load_zones

ENGINE = SceneActivityEngine()


def activity_report(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation]) -> ActivityReport:
    zones = _zones(settings, job)
    fingerprint = _fingerprint(settings, job, tracks, zones)
    cached = _read(settings, job.id)
    if (
        cached is not None
        and cached.fingerprint == fingerprint
        and cached.analysis_id == job.id
        and cached.statistics.classifier_version == SCENE_VERSION
        and cached.statistics.trajectory_estimator == PRODUCTION_ESTIMATOR
    ):
        return cached
    started = time.perf_counter()
    video_path = _video_path(settings, job.upload_id)
    intervals, events = ENGINE.classify(
        tracks,
        zones,
        job.id,
        frame_width=job.frame_width or 0,
        frame_height=job.frame_height or 0,
        video_path=video_path,
        metric_calibration=_metric_calibration(settings, job.upload_id),
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    sampling = plan_camera_samples([item.frame_index for item in tracks if item.source == "tracker"])
    track_ids = {item.track_id for item in tracks if item.source == "tracker"}
    unknown_tracks = {
        track_id
        for track_id in track_ids
        if track_id not in {item.track_id for item in intervals if item.activity != "unknown"}
    }
    counts: dict[str, int] = {name: 0 for name in ("parked", "taxiing", "takeoff", "landing", "unknown")}
    for interval in intervals:
        counts[interval.activity] = counts.get(interval.activity, 0) + 1
    statistics = ActivityStatistics(
        analysis_id=job.id,
        upload_id=job.upload_id,
        classifier_version=ENGINE.version,
        track_count=len(track_ids),
        interval_count=len(intervals),
        confirmed_count=sum(item.status == "confirmed" for item in intervals),
        provisional_count=sum(item.status == "provisional" for item in intervals),
        unknown_count=sum(item.activity == "unknown" for item in intervals),
        abstention_rate=(len(unknown_tracks) / len(track_ids)) if track_ids else None,
        activity_counts=counts,
        classification_ms=elapsed_ms,
        inference_wall_ms=_inference_wall_ms(job),
        trajectory_estimator=ENGINE.estimator,
        activity_state="completed",
        camera_frames_requested=sampling.requested_frames,
        camera_frames_sampled=sampling.sampled_frames,
        camera_pair_cap=sampling.pair_cap,
        camera_sampling_capped=sampling.capped,
        camera_sampling_note=sampling.note,
        limitation=LIMITATION,
    )
    report = ActivityReport(
        analysis_id=job.id,
        upload_id=job.upload_id,
        fingerprint=fingerprint,
        classification_ms=elapsed_ms,
        inference_wall_ms=statistics.inference_wall_ms,
        activities=intervals,
        events=events,
        statistics=statistics,
    )
    _write(settings, report)
    return report


def activity_list(report: ActivityReport, track_id: str | None, at: float | None) -> ActivityList:
    return ActivityList(
        analysis_id=report.analysis_id,
        upload_id=report.upload_id,
        classifier_version=report.statistics.classifier_version,
        classification_ms=report.classification_ms,
        trajectory_estimator=report.statistics.trajectory_estimator,
        activity_state="completed",
        camera_sampling_note=report.statistics.camera_sampling_note,
        camera_sampling_capped=report.statistics.camera_sampling_capped,
        activities=_filter(report.activities, track_id, at),
        limitation=LIMITATION,
    )


def activity_timeline(report: ActivityReport, track_id: str | None) -> ActivityTimeline:
    entries = [item for item in report.activities if track_id is None or item.track_id == track_id]
    return ActivityTimeline(
        analysis_id=report.analysis_id,
        upload_id=report.upload_id,
        classifier_version=report.statistics.classifier_version,
        entries=entries,
    )


def activity_events(report: ActivityReport, track_id: str | None) -> ActivityEventList:
    events = [item for item in report.events if track_id is None or item.track_id == track_id]
    return ActivityEventList(
        analysis_id=report.analysis_id,
        upload_id=report.upload_id,
        classifier_version=report.statistics.classifier_version,
        events=events,
        limitation=LIMITATION,
    )


def _filter(intervals, track_id: str | None, at: float | None):
    chosen = []
    for item in intervals:
        if track_id is not None and item.track_id != track_id:
            continue
        if at is not None and not (item.start_timestamp_sec <= at <= item.end_timestamp_sec):
            continue
        chosen.append(item)
    return chosen


def _video_path(settings: Settings, upload_id: str):
    try:
        from app.services.analysis_jobs import upload_video_path

        return upload_video_path(settings, upload_id)
    except HTTPException:
        return None


def _video_bytes(settings: Settings, upload_id: str) -> int:
    path = _video_path(settings, upload_id)
    if path is None or not path.is_file():
        return 0
    return path.stat().st_size


def _metric_calibration(settings: Settings, upload_id: str) -> bool:
    """True only for a verified homography that the schema marks as surveyed.

    The current homography session hard-codes ``surveyed`` to false. Pixel speed
    is therefore never reported as meters per second.
    """

    try:
        from app.services.homography import load_session

        session = load_session(settings, upload_id)
    except HTTPException:
        return False
    return bool(session.state == "verified" and session.surveyed)


def _zones(settings: Settings, job: AnalysisJob) -> list[ZoneRecord]:
    try:
        config = load_zones(settings, job.upload_id)
    except HTTPException:
        return []
    return [zone for zone in config.zones if zone.visible]


def _fingerprint(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation], zones: list[ZoneRecord]) -> str:
    payload = {
        "version": SCENE_VERSION,
        "estimator": ENGINE.estimator,
        "trajectory_report": "estimator-and-raw-displacement-1",
        "video_bytes": _video_bytes(settings, job.upload_id),
        "width": job.frame_width,
        "height": job.frame_height,
        "tracks": [
            (
                item.track_id,
                item.frame_index,
                round(item.timestamp_sec, 4),
                round(item.bbox.x1, 2),
                round(item.bbox.y1, 2),
                round(item.bbox.x2, 2),
                round(item.bbox.y2, 2),
                item.class_name,
            )
            for item in tracks
        ],
        "zones": [
            (zone.id, zone.zone_type, tuple((point.x, point.y) for point in zone.vertices))
            for zone in zones
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _inference_wall_ms(job: AnalysisJob) -> float | None:
    if not job.started_at or not job.finished_at:
        return None
    try:
        started = datetime.fromisoformat(job.started_at)
        finished = datetime.fromisoformat(job.finished_at)
    except ValueError:
        return None
    return max(0.0, (finished - started).total_seconds() * 1000)


def _path(settings: Settings, job_id: str):
    if not UUID_RE.fullmatch(job_id):
        raise HTTPException(status_code=400, detail="Analysis id must be a UUID")
    base = settings.activity_path.resolve()
    path = (base / f"{job_id}.json").resolve()
    if path.parent != base:
        raise HTTPException(status_code=400, detail="Invalid activity path")
    return path


def _read(settings: Settings, job_id: str) -> ActivityReport | None:
    path = _path(settings, job_id)
    if not path.is_file():
        return None
    try:
        return ActivityReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def _write(settings: Settings, report: ActivityReport) -> None:
    path = _path(settings, report.analysis_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _archive_previous(path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(report.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)


def _archive_previous(path) -> None:
    """Keep a prior engine's file beside the new one. A Scene Intelligence refresh is not archived."""

    if not path.is_file():
        return
    version, estimator = _file_identity(path)
    if version == SCENE_VERSION and estimator == PRODUCTION_ESTIMATOR:
        return
    label = version or "legacy"
    safe = "".join(char if char.isalnum() or char in ".-" else "-" for char in label)
    archive = path.with_name(f"{path.stem}.{safe}.json")
    if archive.exists():
        return
    archive.write_bytes(path.read_bytes())


def _file_identity(path) -> tuple[str | None, str | None]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None, None
    stats = raw.get("statistics") if isinstance(raw, dict) else None
    if not isinstance(stats, dict):
        return None, None
    version = stats.get("classifierVersion") or stats.get("classifier_version")
    estimator = stats.get("trajectoryEstimator") or stats.get("trajectory_estimator")
    return (str(version) if version else None, str(estimator) if estimator else None)
