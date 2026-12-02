"""Single-worker analysis queue. Only one video is inferred at a time."""

from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from queue import Empty, Queue
from threading import Event, Lock, Thread
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas.analysis import (
    AnalysisDiagnostics,
    AnalysisJob,
    AnalysisRequest,
    DetectionStatistics,
    StoredAnalysis,
    TileEvent,
    TrackHistory,
    TrackObservation,
    TrackStatistics,
    TrackTrajectory,
)
from app.schemas.pipeline import Detection
from app.services.aerial_segmentation import (
    AEROSCAPES_CLASSES,
    CHECKPOINT_NAME,
    LEGEND_NOTE,
    SegmentationMap,
    mask_directory,
    resolve_segmentation_checkpoint,
    write_index,
    write_mask,
)
from app.services.analysis_runner import AnalysisCancelled, analyze_video
from app.services.detector import YoloAircraftDetector
from app.services.tracker import ByteTrackAircraftTracker
from app.services.uploads import UUID_RE

ACTIVE_STATUSES = {"queued", "running"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def progress_value(frames_read: int, total_frames: int | None, done: bool) -> float:
    if done:
        return 1.0
    if total_frames is None or total_frames <= 0:
        return 0.0
    return min(1.0, max(0.0, frames_read / total_frames))


def statistics_for(job: AnalysisJob, detections: list[Detection]) -> DetectionStatistics:
    confidences = [item.confidence for item in detections]
    counts: dict[str, int] = {}
    frames: set[int] = set()
    for item in detections:
        counts[item.class_name] = counts.get(item.class_name, 0) + 1
        frames.add(item.frame_index)
    mean = sum(confidences) / len(confidences) if confidences else None
    return DetectionStatistics(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        detection_count=len(detections),
        frames_with_aircraft=len(frames),
        frames_processed=job.processed_frames,
        frames_read=job.frames_read,
        max_confidence=max(confidences) if confidences else None,
        mean_confidence=mean,
        class_counts=counts,
    )


def upload_video_path(settings: Settings, upload_id: str):
    if not UUID_RE.fullmatch(upload_id):
        raise HTTPException(status_code=400, detail="Upload id must be a UUID")
    root = settings.upload_path.resolve()
    path = (root / f"{upload_id}.mp4").resolve()
    if path.parent != root:
        raise HTTPException(status_code=400, detail="Invalid upload path")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Upload not found")
    return path


def build_yolo_detector(settings: Settings, job: AnalysisJob) -> YoloAircraftDetector:
    from app.services.tiling import parse_rois
    tracker = None
    if job.enable_tracking:
        tracker = ByteTrackAircraftTracker(
            high=job.track_high_thresh,
            low=job.track_low_thresh,
            new=job.track_new_thresh,
            buffer=job.track_buffer,
            match=job.track_match_thresh,
            fuse_score=settings.track_fuse_score,
        )
    return YoloAircraftDetector(
        weights=job.weights,
        device=job.requested_device,
        confidence=job.confidence,
        iou=job.iou,
        image_size=job.image_size,
        class_names=settings.class_name_list,
        models_dir=settings.models_path,
        categories=job.categories,
        tiling=job.tiling,
        max_det=job.max_det,
        use_amp=job.use_amp,
        tracking=job.enable_tracking,
        tracker=tracker,
        tiling_interval=job.tiling_interval,
        tiling_rois=parse_rois(job.tiling_roi),
        tiling_contrast_max=job.tiling_contrast_max,
        profile=job.profile,
    )


def tracks_at_time(job: AnalysisJob, tracks: list[TrackObservation], at: float | None) -> list[TrackObservation]:
    if at is None:
        return tracks
    if not tracks:
        return []
    fps = job.fps or 0
    step = max(job.frame_stride, job.output_stride)
    tolerance = step / fps if fps > 0 else 0.5
    nearest = min(tracks, key=lambda item: abs(item.timestamp_sec - at)).timestamp_sec
    if abs(nearest - at) > tolerance:
        return []
    return [item for item in tracks if abs(item.timestamp_sec - nearest) < 0.0001]


def track_statistics_for(job: AnalysisJob, tracks: list[TrackObservation]) -> TrackStatistics:
    counts: dict[str, int] = {}
    frames: set[int] = set()
    lengths: dict[str, int] = {}
    for item in tracks:
        counts[item.class_name] = counts.get(item.class_name, 0) + 1
        frames.add(item.frame_index)
        lengths[item.track_id] = lengths.get(item.track_id, 0) + 1
    longest = max(lengths.values()) if lengths else 0
    mean = (len(tracks) / len(lengths)) if lengths else None
    return TrackStatistics(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        observation_count=len(tracks),
        track_count=len(lengths),
        frames_with_tracks=len(frames),
        frames_processed=job.processed_frames,
        frames_read=job.frames_read,
        longest_track_observations=longest,
        mean_observations_per_track=mean,
        class_counts=counts,
    )


def track_history_for(job: AnalysisJob, tracks: list[TrackObservation]) -> TrackHistory:
    grouped: dict[str, list[TrackObservation]] = {}
    for item in tracks:
        grouped.setdefault(item.track_id, []).append(item)
    trajectories: list[TrackTrajectory] = []
    gap = max(1, job.track_buffer) * max(1, job.frame_stride)
    for track_id, observations in grouped.items():
        ordered = sorted(observations, key=lambda item: (item.frame_index, item.timestamp_sec))
        starts = [0]
        for index in range(1, len(ordered)):
            if ordered[index].frame_index - ordered[index - 1].frame_index > gap:
                starts.append(index)
        trajectories.append(
            TrackTrajectory(
                track_id=track_id,
                class_name=ordered[-1].class_name,
                observations=ordered,
                segment_starts=starts,
            )
        )
    trajectories.sort(key=lambda item: item.track_id)
    return TrackHistory(
        job_id=job.id,
        upload_id=job.upload_id,
        status=job.status,
        track_count=len(trajectories),
        tracks=trajectories,
    )


class AnalysisCoordinator:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = Lock()
        self._jobs: dict[str, StoredAnalysis] = {}
        self._cancel: dict[str, Event] = {}
        self._queue: Queue[str | None] = Queue()
        self._stop = Event()
        self._threads: list[Thread] = []
        self._exports: object | None = None
        self._pending_exports: list[str] = []
        self._disk_seconds: dict[str, float] = {}

    def attach_exports(self, exports: object) -> None:
        self._exports = exports

    def start(self) -> None:
        if any(thread.is_alive() for thread in self._threads):
            return
        self._stop.clear()
        self._cleanup_temporary_files()
        self._recover()
        workers = max(1, int(self.settings.airportvision_max_concurrent_jobs))
        for index in range(workers):
            thread = Thread(target=self._loop, name=f"airportvision-analysis-{index}", daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._stop.set()
        for _ in self._threads:
            self._queue.put(None)
        for thread in self._threads:
            if thread.is_alive():
                thread.join(timeout=2)
        self._threads.clear()

    def submit(self, upload_id: str, request: AnalysisRequest | None = None) -> AnalysisJob:
        upload_video_path(self.settings, upload_id)
        resolved = _resolve(self.settings, request)
        if resolved["mode"] != "detection":
            try:
                resolve_segmentation_checkpoint(self.settings)
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        fingerprint = _fingerprint(resolved)
        with self._lock:
            active = self._active_for_upload(upload_id)
            if active is not None:
                return active.job
            if not resolved["force"]:
                completed = self._completed_match(upload_id, fingerprint)
                if completed is not None:
                    return completed.job
            job = _new_job(upload_id, resolved, fingerprint)
            stored = StoredAnalysis(job=job, detections=[])
            self._jobs[job.id] = stored
            self._cancel[job.id] = Event()
            self._write(stored)
        self._queue.put(job.id)
        return job

    def retry(self, job_id: str) -> AnalysisJob:
        stored = self.get(job_id)
        if stored.job.status != "failed":
            raise HTTPException(status_code=409, detail="Only a failed analysis can be retried.")
        with self._lock:
            active = self._active_for_upload(stored.job.upload_id)
            if active is not None:
                return active.job.model_copy(deep=True)
            if stored.job.config_fingerprint:
                completed = self._completed_match(stored.job.upload_id, stored.job.config_fingerprint)
                if completed is not None:
                    return completed.job.model_copy(deep=True)
        image_size = stored.job.image_size if stored.job.image_size in {640, 960} else None
        weights = stored.job.weights if stored.job.weights in {"yolo11n.pt", "yolo11s.pt", "yolo11m.pt"} else None
        tiling = stored.job.tiling if stored.job.tiling in {"off", "2x2", "scheduled", "roi", "adaptive"} else None
        return self.submit(
            stored.job.upload_id,
            AnalysisRequest(
                weights=weights,  # type: ignore[arg-type]
                confidence=stored.job.confidence,
                image_size=image_size,  # type: ignore[arg-type]
                frame_stride=stored.job.frame_stride,
                output_stride=stored.job.output_stride,
                device=stored.job.requested_device if stored.job.requested_device in {"auto", "cpu", "cuda"} else None,  # type: ignore[arg-type]
                categories=stored.job.categories,  # type: ignore[arg-type]
                tiling=tiling,  # type: ignore[arg-type]
                iou=stored.job.iou,
                analysis_mode=stored.job.analysis_mode,
                segmentation_stride=stored.job.segmentation_stride,
                segmentation_batch_size=stored.job.segmentation_batch_size,
                force=True,
            ),
        )

    def get(self, job_id: str) -> StoredAnalysis:
        self._require_job_id(job_id)
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None:
                stored = self._read(job_id)
                if stored is not None:
                    self._jobs[job_id] = stored
            if stored is None:
                raise HTTPException(status_code=404, detail="Analysis job not found")
            return stored.model_copy(deep=True)

    def list_jobs(self) -> list[AnalysisJob]:
        jobs: list[AnalysisJob] = []
        directory = self.settings.analysis_path
        if not directory.is_dir():
            return jobs
        for path in sorted(directory.glob("*.json")):
            if not UUID_RE.fullmatch(path.stem):
                continue
            try:
                stored = StoredAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValidationError, ValueError):
                continue
            jobs.append(stored.job.model_copy(deep=True))
        jobs.sort(key=lambda job: job.created_at, reverse=True)
        return jobs

    def cancel(self, job_id: str) -> AnalysisJob:
        self._require_job_id(job_id)
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None:
                raise HTTPException(status_code=404, detail="Analysis job not found")
            if stored.job.status in {"completed", "failed", "cancelled"}:
                return stored.job.model_copy(deep=True)
            flag = self._cancel.get(job_id)
            if flag is not None:
                flag.set()
            if stored.job.status == "queued":
                stored.job.status = "cancelled"
                stored.job.error = "Analysis was cancelled."
                stored.job.finished_at = now_iso()
                self._write(stored)
            return stored.job.model_copy(deep=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.2)
            except Empty:
                continue
            if job_id is None or self._stop.is_set():
                continue
            try:
                self._execute(job_id)
            except HTTPException as exc:
                self._fail(job_id, str(exc.detail))
            except Exception as exc:
                self._fail(job_id, str(exc))

    def _execute(self, job_id: str) -> None:
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None or stored.job.status != "queued":
                return
            stored.job.status = "running"
            stored.job.stage = "starting"
            stored.job.started_at = now_iso()
            self._write(stored)
            cancel = self._cancel.get(job_id, Event())
            stride = stored.job.frame_stride
            output_stride = stored.job.output_stride
        video = upload_video_path(self.settings, stored.job.upload_id)
        holder: dict[str, object] = {"rows": []}
        mode = stored.job.analysis_mode
        mask_dir = mask_directory(self.settings.analysis_path, job_id)

        def factory() -> object:
            detector = build_yolo_detector(self.settings, stored.job)
            holder["detector"] = detector
            return detector

        def segmenter_factory() -> object:
            from app.services.aerial_segmentation import AerialSegmenter

            segmenter = AerialSegmenter(
                resolve_segmentation_checkpoint(self.settings),
                device=stored.job.requested_device,
                batch_size=stored.job.segmentation_batch_size,
            )
            holder["segmenter"] = segmenter
            return segmenter

        def on_segmented(item: SegmentationMap) -> None:
            write_mask(mask_dir, item)
            rows = holder["rows"]
            assert isinstance(rows, list)
            rows.append(
                {
                    "frameIndex": item.frame_index,
                    "timestampSec": item.timestamp_sec,
                    "meanConfidence": item.mean_confidence,
                }
            )

        def on_progress(update) -> None:
            with self._lock:
                current = self._jobs.get(job_id)
                if current is None:
                    return
                current.job.frames_read = update.frames_read
                current.job.processed_frames = update.processed_frames
                current.job.total_frames = update.total_frames
                current.job.fps = update.fps
                current.job.frame_width = update.frame_width
                current.job.frame_height = update.frame_height
                current.job.stage = "segmenting" if current.job.analysis_mode == "segmentation" else "analyzing"
                current.job.progress = progress_value(update.frames_read, update.total_frames, done=False)
                detector = holder.get("detector")
                if detector is not None:
                    current.job.device = str(getattr(detector, "device", current.job.requested_device))
                    current.job.unsupported_categories = list(getattr(detector, "unsupported_categories", []))
                if update.new_detections:
                    current.detections.extend(update.new_detections)
                if update.new_tracks:
                    current.tracks.extend(update.new_tracks)
                self._write(current)

        started = time.perf_counter()
        _reset_gpu_peak()
        sampler = None
        if stored.job.profile:
            from app.services.pipeline_profile import GpuSampler

            sampler = GpuSampler()
            sampler.start()
        try:
            result = analyze_video(
                video,
                detector_factory=None if mode == "segmentation" else factory,
                frame_stride=stride,
                output_stride=output_stride,
                cancel=cancel,
                on_progress=on_progress,
                segmenter_factory=None if mode == "detection" else segmenter_factory,
                segmentation_stride=stored.job.segmentation_stride,
                segmentation_batch_size=stored.job.segmentation_batch_size,
                on_segmented=None if mode == "detection" else on_segmented,
                frame_batch_size=stored.job.frame_batch_size,
                profile=stored.job.profile,
            )
        except AnalysisCancelled:
            if sampler is not None:
                sampler.finish()
            self._finish(job_id, "cancelled", "Analysis was cancelled.")
            return
        except Exception as exc:
            if sampler is not None:
                sampler.finish()
            self._fail(job_id, str(exc))
            return
        with self._lock:
            current = self._jobs[job_id]
            current.detections = result.detections
            current.tracks = result.tracks
            rows = holder.get("rows")
            if isinstance(rows, list) and rows and current.job.segmentation_checkpoint:
                write_index(mask_dir, rows, current.job.segmentation_checkpoint)
            current.job.segmentation_frames = result.segmentation_frames
            current.job.segmentation_seconds = result.segmentation_seconds or None
            current.job.segmentation_mean_confidence = result.segmentation_mean_confidence
            current.job.segmentation_frames_per_second = result.segmentation_frames_per_second
            elapsed = time.perf_counter() - started
            measured_gpu = _gpu_peak_mb()
            current.job.gpu_peak_mb = _max_optional(result.gpu_peak_mb, measured_gpu)
            if result.device:
                current.job.device = result.device
            current.job.error = None
            current.job.progress = 1
            current.job.finished_at = now_iso()
            detector = holder.get("detector")
            if detector is not None:
                current.job.device = str(getattr(detector, "device", current.job.requested_device))
                if getattr(detector, "oom_fallback", False):
                    current.job.device_note = "CUDA ran out of memory. Inference continued on CPU."
            elif current.job.device is None:
                current.job.device = current.job.requested_device
            self._record_activity(current)
            current.job.diagnostics = build_diagnostics(
                current.job,
                current.detections,
                current.tracks,
                detector,
                elapsed,
                result.stage_seconds,
                result.stage_calls,
            )
            if sampler is not None:
                usage = sampler.finish()
                sampler = None
                current.job.diagnostics.gpu_util_mean_pct = usage.get("meanGpuPct")  # type: ignore[assignment]
                current.job.diagnostics.gpu_util_max_pct = usage.get("maxGpuPct")  # type: ignore[assignment]
            current.job.stage = "completed"
            current.job.status = "completed"
            if self.settings.airportvision_auto_export:
                current.job.export_status = "queued"
            else:
                current.job.export_status = "skipped"
            self._write(current)
            if current.job.profile and current.job.diagnostics is not None:
                disk = self._disk_seconds.pop(job_id, 0.0)
                current.job.diagnostics.stage_seconds["disk_io"] = round(disk, 4)
                self._write(current)
            job_id_for_export = current.job.id
        self._maybe_export(job_id_for_export)

    def _fail(self, job_id: str, message: str) -> None:
        self._finish(job_id, "failed", message)

    def _finish(self, job_id: str, status: str, message: str | None) -> None:
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None:
                return
            stored.job.status = status  # type: ignore[assignment]
            stored.job.stage = status
            stored.job.error = message
            stored.job.finished_at = now_iso()
            self._write(stored)

    def _record_activity(self, stored: StoredAnalysis) -> None:
        if not self.settings.airportvision_enable_activity_inference:
            stored.job.activity_state = "not_computed"
            stored.job.activity_engine = None
            stored.job.activity_estimator = None
            return
        stored.job.stage = "activity"
        try:
            from app.services.activity_jobs import activity_report

            report = activity_report(self.settings, stored.job, stored.tracks)
        except Exception as exc:
            stored.job.activity_error = str(exc)
            stored.job.activity_state = "failed"
            stored.job.activity_ran = False
            stored.job.activity_engine = None
            stored.job.activity_estimator = None
            return
        stored.job.activity_ran = True
        stored.job.activity_state = "completed"
        stored.job.activity_error = None
        stored.job.activity_engine = report.statistics.classifier_version
        stored.job.activity_estimator = report.statistics.trajectory_estimator
        stored.job.activity_interval_count = report.statistics.interval_count
        stored.job.activity_abstention_rate = report.statistics.abstention_rate

    def _maybe_export(self, job_id: str) -> None:
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None or stored.job.export_status != "queued":
                return
            mode = _export_mode(stored.job)
        if self._exports is None:
            self._mark_export(job_id, "failed", None, "Export worker is not attached. The analysis was kept.")
            return
        try:
            export = self._exports.submit(  # type: ignore[attr-defined]
                job_id,
                mode,
                opacity=self.settings.airportvision_segmentation_opacity,
                listener=self._on_export,
            )
        except HTTPException as exc:
            self._mark_export(job_id, "failed", None, str(exc.detail))
            return
        except Exception as exc:
            self._mark_export(job_id, "failed", None, str(exc))
            return
        self._mark_export(job_id, "queued", export.id, None)

    def _merge_stage_seconds(self, job_id: str, extra: dict[str, float]) -> None:
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None or stored.job.diagnostics is None:
                return
            for key, value in extra.items():
                stored.job.diagnostics.stage_seconds[key] = round(float(value), 4)
            self._write(stored)

    def _on_export(self, export_job: object) -> None:
        analysis_id = str(getattr(export_job, "analysis_id"))
        status = str(getattr(export_job, "status"))
        error = getattr(export_job, "error", None)
        export_id = str(getattr(export_job, "id"))
        mapped = status if status in {"queued", "running", "completed", "failed"} else "failed"
        self._mark_export(analysis_id, mapped, export_id, None if error is None else str(error))
        extra = getattr(export_job, "stage_seconds", None) or {}
        if extra:
            self._merge_stage_seconds(analysis_id, extra)

    def _mark_export(self, job_id: str, status: str, export_id: str | None, error: str | None) -> None:
        with self._lock:
            stored = self._jobs.get(job_id)
            if stored is None:
                stored = self._read(job_id)
                if stored is not None:
                    self._jobs[job_id] = stored
            if stored is None:
                return
            if stored.job.export_status in {"completed", "failed"} and status in {"queued", "running"}:
                if export_id is not None:
                    stored.job.export_id = export_id
                self._write(stored)
                return
            stored.job.export_status = status  # type: ignore[assignment]
            if export_id is not None:
                stored.job.export_id = export_id
            stored.job.export_error = error
            self._write(stored)

    def resume_exports(self) -> None:
        for job_id in list(self._pending_exports):
            self._maybe_export(job_id)
        self._pending_exports.clear()

    def _recover(self) -> None:
        directory = self.settings.analysis_path
        if not directory.is_dir():
            return
        for path in sorted(directory.glob("*.json")):
            if not UUID_RE.fullmatch(path.stem):
                continue
            try:
                stored = StoredAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValidationError, ValueError):
                continue
            if stored.job.status == "running":
                stored.job.status = "queued"
                stored.job.stage = "recovered"
                stored.job.recovered = True
                stored.job.error = None
                self._jobs[stored.job.id] = stored
                self._cancel[stored.job.id] = Event()
                self._write(stored)
                self._queue.put(stored.job.id)
            elif stored.job.status == "queued":
                self._jobs[stored.job.id] = stored
                self._cancel[stored.job.id] = Event()
                self._queue.put(stored.job.id)
            elif stored.job.status == "completed" and stored.job.export_status in {"queued", "running"}:
                stored.job.export_status = "queued"
                self._jobs[stored.job.id] = stored
                self._write(stored)
                self._pending_exports.append(stored.job.id)

    def _cleanup_temporary_files(self) -> None:
        for directory, pattern in (
            (self.settings.analysis_path, "*.json.tmp"),
            (self.settings.export_path, "*.tmp.mp4"),
        ):
            if not directory.is_dir():
                continue
            for path in directory.glob(pattern):
                path.unlink(missing_ok=True)

    def _completed_match(self, upload_id: str, fingerprint: str) -> StoredAnalysis | None:
        for stored in self._jobs.values():
            if (
                stored.job.upload_id == upload_id
                and stored.job.status == "completed"
                and stored.job.config_fingerprint == fingerprint
            ):
                return stored
        directory = self.settings.analysis_path
        if not directory.is_dir():
            return None
        for path in directory.glob("*.json"):
            if not UUID_RE.fullmatch(path.stem):
                continue
            try:
                stored = StoredAnalysis.model_validate_json(path.read_text(encoding="utf-8"))
            except (OSError, ValidationError, ValueError):
                continue
            if (
                stored.job.upload_id == upload_id
                and stored.job.status == "completed"
                and stored.job.config_fingerprint == fingerprint
            ):
                self._jobs[stored.job.id] = stored
                return stored
        return None

    def _active_for_upload(self, upload_id: str) -> StoredAnalysis | None:
        for stored in self._jobs.values():
            if stored.job.upload_id == upload_id and stored.job.status in ACTIVE_STATUSES:
                return stored
        return None

    def _write(self, stored: StoredAnalysis) -> None:
        directory = self.settings.analysis_path
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{stored.job.id}.json"
        temporary = target.with_suffix(".json.tmp")
        started = time.perf_counter()
        temporary.write_text(stored.model_dump_json(by_alias=True), encoding="utf-8")
        if stored.job.profile:
            self._disk_seconds[stored.job.id] = self._disk_seconds.get(stored.job.id, 0.0) + (time.perf_counter() - started)
        temporary.replace(target)

    def _read(self, job_id: str) -> StoredAnalysis | None:
        path = self.settings.analysis_path / f"{job_id}.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return StoredAnalysis.model_validate(data)

    @staticmethod
    def _require_job_id(job_id: str) -> None:
        if not UUID_RE.fullmatch(job_id):
            raise HTTPException(status_code=400, detail="Analysis id must be a UUID")


def _resolve(settings: Settings, request: AnalysisRequest | None) -> dict[str, object]:
    body = request or AnalysisRequest()
    mode = body.analysis_mode or settings.airportvision_analysis_mode
    if mode in {"segmentation", "combined"} and not settings.airportvision_enable_segmentation:
        raise HTTPException(status_code=409, detail="Segmentation is disabled in the server configuration.")
    confidence = settings.airportvision_detection_conf if body.confidence is None else body.confidence
    device = settings.pipeline_device(body.device)
    return {
        "weights": body.weights or settings.airportvision_detection_model,
        "confidence": confidence,
        "iou": settings.airportvision_detection_iou if body.iou is None else body.iou,
        "image_size": settings.airportvision_detection_imgsz if body.image_size is None else body.image_size,
        "frame_stride": settings.yolo_frame_stride if body.frame_stride is None else body.frame_stride,
        "output_stride": settings.yolo_output_stride if body.output_stride is None else body.output_stride,
        "device": device,
        "categories": body.categories,
        "tiling": body.tiling or _selected_tiling(settings)[0],
        "mode": mode,
        "segmentation_stride": (
            settings.airportvision_segmentation_stride if body.segmentation_stride is None else body.segmentation_stride
        ),
        "segmentation_batch_size": (
            settings.airportvision_frame_batch_size
            if body.segmentation_batch_size is None
            else body.segmentation_batch_size
        ),
        "max_det": settings.airportvision_detection_max_det,
        "track_buffer": settings.airportvision_track_buffer,
        "track_high": settings.tracker_high(confidence),
        "track_low": settings.tracker_low(confidence),
        "track_new": settings.tracker_new(confidence),
        "track_match": settings.track_match_thresh,
        "use_amp": bool(settings.airportvision_use_amp and device != "cpu"),
        "frame_batch_size": settings.airportvision_frame_batch_size,
        "enable_tracking": settings.airportvision_enable_tracking,
        "tiling_interval": _selected_tiling(settings)[1],
        "tiling_contrast_max": settings.airportvision_tiling_contrast_max,
        "tiling_roi": settings.airportvision_tiling_roi,
        "profile": settings.airportvision_profile,
        "force": body.force,
    }


def _selected_tiling(settings: Settings) -> tuple[str, int]:
    from app.services.detection_quality import select_pipeline_tiling

    return select_pipeline_tiling(settings)


def _fingerprint(resolved: dict[str, object]) -> str:
    payload = {key: resolved[key] for key in sorted(resolved) if key not in {"force", "profile"}}
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _new_job(upload_id: str, resolved: dict[str, object], fingerprint: str) -> AnalysisJob:
    mode = str(resolved["mode"])
    frame_stride = int(resolved["frame_stride"])
    return AnalysisJob(
        id=str(uuid4()),
        upload_id=upload_id,
        status="queued",
        progress=0,
        stage="queued",
        requested_device=str(resolved["device"]),
        weights=str(resolved["weights"]),
        confidence=float(resolved["confidence"]),
        iou=float(resolved["iou"]),
        categories=resolved["categories"],  # type: ignore[arg-type]
        tiling=resolved["tiling"],  # type: ignore[arg-type]
        max_det=int(resolved["max_det"]),
        use_amp=bool(resolved["use_amp"]),
        frame_batch_size=int(resolved["frame_batch_size"]),
        enable_tracking=bool(resolved["enable_tracking"]),
        tiling_interval=int(resolved["tiling_interval"]),
        tiling_contrast_max=float(resolved["tiling_contrast_max"]),
        tiling_roi=str(resolved["tiling_roi"]),
        profile=bool(resolved["profile"]),
        image_size=int(resolved["image_size"]),
        frame_stride=frame_stride,
        output_stride=int(resolved["output_stride"]),
        track_buffer=int(resolved["track_buffer"]),
        track_high_thresh=float(resolved["track_high"]),
        track_low_thresh=float(resolved["track_low"]),
        track_new_thresh=float(resolved["track_new"]),
        track_match_thresh=float(resolved["track_match"]),
        tracker="bytetrack",
        tracker_warning=(
            "Inference stride is above 1, so ByteTrack is not seeing consecutive frames."
            if mode != "segmentation" and frame_stride > 1
            else None
        ),
        analysis_mode=mode,  # type: ignore[arg-type]
        segmentation_stride=int(resolved["segmentation_stride"]),
        segmentation_batch_size=int(resolved["segmentation_batch_size"]),
        segmentation_checkpoint=None if mode == "detection" else CHECKPOINT_NAME,
        segmentation_classes=[] if mode == "detection" else list(AEROSCAPES_CLASSES),
        segmentation_note=None if mode == "detection" else LEGEND_NOTE,
        config_fingerprint=fingerprint,
        created_at=now_iso(),
    )


def _export_mode(job: AnalysisJob) -> str:
    if job.segmentation_frames > 0 and job.enable_tracking and job.analysis_mode == "combined":
        return "combined"
    if job.segmentation_frames > 0 and job.analysis_mode == "segmentation":
        return "segmentation"
    if job.segmentation_frames > 0:
        return "combined"
    if job.enable_tracking:
        return "tracks"
    return "detections"


def build_diagnostics(
    job,
    detections,
    tracks,
    detector,
    elapsed: float,
    stage_seconds: dict[str, float] | None = None,
    stage_calls: dict[str, int] | None = None,
) -> AnalysisDiagnostics:
    small_side = 48
    small = 0
    histogram = {"0.00-0.20": 0, "0.20-0.40": 0, "0.40-0.60": 0, "0.60-0.80": 0, "0.80-1.00": 0}
    counts = [0] * max(job.frames_read, 0)
    for item in detections:
        width = item.bbox.x2 - item.bbox.x1
        height = item.bbox.y2 - item.bbox.y1
        if min(width, height) < small_side:
            small += 1
        if item.confidence < 0.2:
            histogram["0.00-0.20"] += 1
        elif item.confidence < 0.4:
            histogram["0.20-0.40"] += 1
        elif item.confidence < 0.6:
            histogram["0.40-0.60"] += 1
        elif item.confidence < 0.8:
            histogram["0.60-0.80"] += 1
        else:
            histogram["0.80-1.00"] += 1
        if 0 <= item.frame_index < len(counts):
            counts[item.frame_index] += 1
    stride = max(1, job.frame_stride)
    series = [(index, counts[index]) for index in range(0, len(counts), stride)]
    if len(series) > 120:
        width = math.ceil(len(series) / 120)
        buckets: list[tuple[int, int]] = []
        for start in range(0, len(series), width):
            chunk = series[start : start + width]
            buckets.append((chunk[-1][0], sum(item[1] for item in chunk)))
        series = buckets
    last_by_track: dict[str, int] = {}
    for item in tracks:
        last_by_track[item.track_id] = max(last_by_track.get(item.track_id, item.frame_index), item.frame_index)
    end_frame = max(job.frames_read - 1, 0)
    gap = max(1, job.track_buffer) * stride
    ended = sum(1 for frame in last_by_track.values() if end_frame - frame > gap)
    from app.services.detection_continuity import continuity_for

    continuity = continuity_for(job, detections, tracks)
    initiated = sum(1 for item in tracks if item.status == "new")
    if initiated == 0:
        initiated = len(last_by_track)
    processed = job.processed_frames or job.frames_read
    return AnalysisDiagnostics(
        detection_count=len(detections),
        small_object_count=small,
        small_object_max_side_px=small_side,
        confidence_histogram=histogram,
        sampled_frame_indexes=[index for index, _count in series],
        sampled_detection_counts=[count for _index, count in series],
        tracks_initiated=initiated,
        tracks_ended_before_last_frame=ended,
        fragmented_tracks=continuity.fragmented_tracks,
        fragmentation_gaps=continuity.fragmentation_gaps,
        tiled_frames=int(getattr(detector, "tiled_frames", 0) or 0),
        enhanced_frames=int(getattr(detector, "enhanced_frames", 0) or 0),
        enhanced_frames_kept=int(getattr(detector, "enhanced_frames_kept", 0) or 0),
        inference_seconds=elapsed,
        inference_fps=(processed / elapsed) if elapsed > 0 else None,
        gpu_peak_mb=job.gpu_peak_mb,
        tile_events=[
            TileEvent(frame_index=int(item["frameIndex"]), reason=str(item["reason"]), windows=int(item["windows"]))
            for item in getattr(detector, "tile_events", []) or []
        ],
        stage_seconds={key: round(float(value), 4) for key, value in (stage_seconds or {}).items()},
        stage_calls={key: int(value) for key, value in (stage_calls or {}).items()},
    )


def _reset_gpu_peak() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _gpu_peak_mb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    return float(torch.cuda.max_memory_allocated()) / (1024 * 1024)


def _max_optional(left: float | None, right: float | None) -> float | None:
    values = [value for value in (left, right) if value is not None]
    if not values:
        return None
    return max(values)
