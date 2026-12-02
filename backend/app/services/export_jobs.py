"""Background export of one stored analysis. This worker does not call YOLO."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from uuid import uuid4

from fastapi import HTTPException

from app.config import Settings
from app.schemas.export import ExportJob, ExportMode
from app.services.analysis_jobs import AnalysisCoordinator
from app.services.aerial_segmentation import mask_directory, read_index, read_mask
from app.services.annotated_export import boxes_for_export, render_annotated_mp4
from app.services.zones import load_zones
from app.services.uploads import UUID_RE


@dataclass
class _ExportState:
    job: ExportJob
    path: Path | None = None


class ExportCoordinator:
    def __init__(self, settings: Settings, analyses: AnalysisCoordinator) -> None:
        self.settings = settings
        self.analyses = analyses
        self._lock = Lock()
        self._jobs: dict[str, _ExportState] = {}
        self._queue: Queue[str | None] = Queue()
        self._stop = False
        self._thread: Thread | None = None
        self._listeners: dict[str, Callable[[ExportJob], None]] = {}

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._thread = Thread(target=self._loop, name="airportvision-export", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True
        self._queue.put(None)
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)

    def submit(
        self,
        analysis_id: str,
        mode: ExportMode,
        include_zones: bool = False,
        opacity: float = 0.45,
        listener: Callable[[ExportJob], None] | None = None,
    ) -> ExportJob:
        stored = self.analyses.get(analysis_id)
        if stored.job.status != "completed":
            raise HTTPException(status_code=409, detail="Export uses a completed analysis. This job is not complete.")
        if mode in {"segmentation", "combined"} and stored.job.segmentation_frames <= 0:
            raise HTTPException(status_code=409, detail="This analysis has no AirportVision-Seg masks.")
        export_id = str(uuid4())
        stem = Path(stored.job.weights).stem or "detector"
        filename = f"{stem}-{mode}-{stored.job.id[:8]}.mp4"
        job = ExportJob(
            id=export_id,
            analysis_id=stored.job.id,
            upload_id=stored.job.upload_id,
            mode=mode,
            status="queued",
            progress=0,
            weights=stored.job.weights,
            filename=filename,
            include_zones=include_zones,
            opacity=opacity,
        )
        with self._lock:
            self._jobs[export_id] = _ExportState(job=job)
            if listener is not None:
                self._listeners[export_id] = listener
        self._queue.put(export_id)
        return job.model_copy(deep=True)

    def get(self, export_id: str) -> ExportJob:
        self._require_id(export_id)
        with self._lock:
            state = self._jobs.get(export_id)
            if state is None:
                raise HTTPException(status_code=404, detail="Export not found")
            return state.job.model_copy(deep=True)

    def file(self, export_id: str) -> tuple[Path, str]:
        self._require_id(export_id)
        with self._lock:
            state = self._jobs.get(export_id)
            if state is None or state.job.status != "completed" or state.path is None or not state.path.is_file():
                raise HTTPException(status_code=404, detail="Exported video is not ready")
            return state.path, state.job.filename or f"{export_id}.mp4"

    def _loop(self) -> None:
        while not self._stop:
            try:
                export_id = self._queue.get(timeout=0.2)
            except Empty:
                continue
            if export_id is None or self._stop:
                continue
            try:
                self._execute(export_id)
            except Exception as exc:
                self._fail(export_id, str(exc))

    def _execute(self, export_id: str) -> None:
        with self._lock:
            state = self._jobs.get(export_id)
            if state is None:
                return
            state.job.status = "running"
            analysis_id = state.job.analysis_id
            mode = state.job.mode
            filename = state.job.filename or f"{export_id}.mp4"
            include_zones = state.job.include_zones
            opacity = state.job.opacity
        stored = self.analyses.get(analysis_id)
        source = self.settings.upload_path / f"{stored.job.upload_id}.mp4"
        if not source.is_file():
            raise RuntimeError("Stored upload is missing. The analysis was not run again.")
        destination = self.settings.export_path / f"{export_id}.mp4"
        box_mode = "tracks" if mode == "combined" else "detections" if mode == "segmentation" else mode
        boxes = {} if mode == "segmentation" else boxes_for_export(box_mode, stored.detections, stored.tracks)
        zones = _zones_for_export(self.settings, stored.job.upload_id) if include_zones else []
        segmentation = _segmentation_for_export(self.settings, stored.job.id) if mode in {"segmentation", "combined"} else None

        def on_progress(written: int, total: int) -> None:
            with self._lock:
                current = self._jobs.get(export_id)
                if current is None:
                    return
                current.job.frames_written = written
                current.job.frame_count = total
                current.job.progress = 1.0 if total > 0 and written >= total else (written / total if total else 0.0)

        clock = None
        if getattr(stored.job, "profile", False):
            from app.services.pipeline_profile import StageClock

            clock = StageClock(True)
        rendered = render_annotated_mp4(
            source,
            destination,
            boxes,
            on_progress,
            zones,
            segmentation=segmentation,
            segmentation_opacity=opacity,
            draw_segmentation_legend=segmentation is not None,
            clock=clock,
        )
        try:
            _validate_playable(destination, rendered.width, rendered.height, rendered.frames)
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finished: ExportJob | None = None
        with self._lock:
            current = self._jobs[export_id]
            current.path = destination
            current.job.status = "completed"
            current.job.progress = 1
            current.job.frames_written = rendered.frames
            current.job.frame_count = rendered.frames
            current.job.width = rendered.width
            current.job.height = rendered.height
            current.job.fps = rendered.fps
            current.job.stage_seconds = dict(rendered.stage_seconds or {})
            current.job.filename = filename
            current.job.error = None
            finished = current.job.model_copy(deep=True)
            listener = self._listeners.pop(export_id, None)
        if listener is not None and finished is not None:
            listener(finished)

    def _fail(self, export_id: str, message: str) -> None:
        listener = None
        failed: ExportJob | None = None
        with self._lock:
            state = self._jobs.get(export_id)
            if state is None:
                return
            state.job.status = "failed"
            state.job.error = message
            failed = state.job.model_copy(deep=True)
            listener = self._listeners.pop(export_id, None)
        if listener is not None and failed is not None:
            listener(failed)

    @staticmethod
    def _require_id(export_id: str) -> None:
        if not UUID_RE.fullmatch(export_id):
            raise HTTPException(status_code=400, detail="Export id must be a UUID")


def _validate_playable(path: Path, width: int, height: int, frames: int) -> None:
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError("The annotated MP4 could not be opened. The analysis was kept.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError("The annotated MP4 has no readable frame. The analysis was kept.")
        decoded_height, decoded_width = frame.shape[:2]
        allowed_width = {width, width + (width % 2)}
        allowed_height = {height, height + (height % 2)}
        if decoded_width not in allowed_width or decoded_height not in allowed_height:
            raise RuntimeError(
                f"The annotated MP4 is {decoded_width}x{decoded_height}, not the source {width}x{height}. The analysis was kept."
            )
        if frames < 1:
            raise RuntimeError("The annotated MP4 did not record any frames. The analysis was kept.")
    finally:
        capture.release()


def _segmentation_for_export(settings: Settings, job_id: str) -> dict[int, tuple[object, object]]:
    directory = mask_directory(settings.analysis_path, job_id)
    index = read_index(directory)
    if index is None:
        raise RuntimeError("The segmentation index is missing. The original video was not changed.")
    frames = index.get("frames")
    if not isinstance(frames, list) or not frames:
        raise RuntimeError("The segmentation index has no frames. The original video was not changed.")
    loaded: dict[int, tuple[object, object]] = {}
    for row in frames:
        if not isinstance(row, dict) or "frameIndex" not in row:
            continue
        frame_index = int(row["frameIndex"])
        loaded[frame_index] = read_mask(directory, frame_index)
    if not loaded:
        raise RuntimeError("No segmentation masks could be read. The original video was not changed.")
    return loaded


def _zones_for_export(settings: Settings, upload_id: str) -> list[object]:
    try:
        stored = load_zones(settings, upload_id)
    except Exception:
        return []
    return [zone for zone in stored.zones if zone.visible]
