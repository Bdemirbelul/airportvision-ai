"""Read an uploaded video one frame at a time and run a detector on a stride."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import Detection


class AnalysisCancelled(Exception):
    """The caller asked the frame loop to stop."""


@dataclass
class FrameProgress:
    frames_read: int
    processed_frames: int
    total_frames: int | None
    fps: float | None
    frame_width: int | None
    frame_height: int | None
    new_detections: list[Detection] = field(default_factory=list)
    new_tracks: list[TrackObservation] = field(default_factory=list)


@dataclass
class AnalysisResult:
    detections: list[Detection]
    tracks: list[TrackObservation]
    segmentation_frames: int = 0
    segmentation_seconds: float = 0.0
    segmentation_mean_confidence: float | None = None
    segmentation_frames_per_second: float | None = None
    gpu_peak_mb: float | None = None
    device: str | None = None
    stage_seconds: dict[str, float] = field(default_factory=dict)
    stage_calls: dict[str, int] = field(default_factory=dict)


DetectorFactory = Callable[[], object]


def analyze_video(
    path: Path,
    *,
    detector_factory: DetectorFactory | None,
    frame_stride: int,
    output_stride: int = 1,
    cancel: Event | None = None,
    on_progress: Callable[[FrameProgress], None] | None = None,
    segmenter_factory: Callable[[], object] | None = None,
    segmentation_stride: int = 1,
    segmentation_batch_size: int = 1,
    on_segmented: Callable[[object], None] | None = None,
    frame_batch_size: int = 1,
    profile: bool = False,
) -> AnalysisResult:
    """Stream frames from disk. The detector is created only after a frame decodes.

    `frame_stride` is the inference interval. ByteTrack needs 1 so each call is the
    next video frame. `output_stride` only controls which of those results are stored.
    """
    import cv2

    from app.services.pipeline_profile import StageClock

    clock = StageClock(profile)
    if frame_stride < 1 or output_stride < 1 or segmentation_stride < 1 or segmentation_batch_size < 1:
        raise ValueError("Frame strides must be at least 1")
    capture = cv2.VideoCapture(str(path))
    detector: object | None = None
    segmenter: object | None = None
    detections: list[Detection] = []
    tracks: list[TrackObservation] = []
    pending_frames: list[object] = []
    pending_meta: list[tuple[int, float]] = []
    detect_frames: list[object] = []
    detect_meta: list[tuple[int, float]] = []
    segmentation_count = 0
    batch_size = max(1, frame_batch_size)
    try:
        if not capture.isOpened():
            raise RuntimeError("OpenCV could not read this upload. No detections were created.")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        total = frame_count if frame_count > 0 else None
        frames_read = 0
        processed = 0
        while True:
            if cancel is not None and cancel.is_set():
                raise AnalysisCancelled("Analysis was cancelled.")
            with clock.measure("video_decode"):
                ok, frame = capture.read()
            if not ok:
                break
            timestamp = frames_read / fps if fps > 0 else 0.0
            frame_index = frames_read
            frames_read += 1
            fresh: list[Detection] = []
            fresh_tracks: list[TrackObservation] = []
            ran = False
            if detector_factory is not None and frame_index % frame_stride == 0:
                if detector is None:
                    detector = detector_factory()
                    if profile and hasattr(detector, "clock"):
                        detector.clock = clock
                ran = True
                if batch_size > 1 and hasattr(detector, "observe_batch"):
                    detect_frames.append(frame.copy())
                    detect_meta.append((frame_index, timestamp))
                    if len(detect_frames) >= batch_size:
                        fresh, fresh_tracks = _flush_detection(detector, detect_frames, detect_meta, output_stride)
                        detections.extend(fresh)
                        tracks.extend(fresh_tracks)
                else:
                    observed_detections, observed_tracks = _observe_frame(detector, frame, frame_index, timestamp)
                    if frame_index % output_stride == 0:
                        fresh = observed_detections
                        fresh_tracks = observed_tracks
                        detections.extend(fresh)
                        tracks.extend(fresh_tracks)
            if segmenter_factory is not None and frame_index % segmentation_stride == 0:
                pending_frames.append(frame.copy())
                pending_meta.append((frame_index, timestamp))
                ran = True
                if len(pending_frames) >= segmentation_batch_size:
                    segmenter, produced = _flush_segmentation(
                        segmenter, segmenter_factory, pending_frames, pending_meta, on_segmented, clock
                    )
                    segmentation_count += produced
            if ran:
                processed += 1
            if on_progress is not None:
                on_progress(
                    FrameProgress(
                        frames_read=frames_read,
                        processed_frames=processed,
                        total_frames=total,
                        fps=fps if fps > 0 else None,
                        frame_width=width or None,
                        frame_height=height or None,
                        new_detections=fresh,
                        new_tracks=fresh_tracks,
                    )
                )
        if frames_read == 0:
            raise RuntimeError("The upload did not contain a readable video frame. No detections were created.")
        if detect_frames and detector is not None:
            flushed, flushed_tracks = _flush_detection(detector, detect_frames, detect_meta, output_stride)
            detections.extend(flushed)
            tracks.extend(flushed_tracks)
        if pending_frames and segmenter_factory is not None:
            segmenter, produced = _flush_segmentation(
                segmenter, segmenter_factory, pending_frames, pending_meta, on_segmented, clock
            )
            segmentation_count += produced
        return AnalysisResult(
            detections=detections,
            tracks=tracks,
            segmentation_frames=segmentation_count,
            segmentation_seconds=float(getattr(segmenter, "seconds", 0.0) or 0.0),
            segmentation_mean_confidence=getattr(segmenter, "mean_confidence", None),
            segmentation_frames_per_second=getattr(segmenter, "frames_per_second", None),
            gpu_peak_mb=getattr(segmenter, "gpu_peak_mb", None),
            device=None if segmenter is None else str(getattr(segmenter, "device_name", "")),
            stage_seconds=dict(clock.seconds),
            stage_calls=dict(clock.calls),
        )
    finally:
        if detector is not None and hasattr(detector, "reset"):
            detector.reset()
        capture.release()
        _release_cuda()


def _flush_segmentation(segmenter, factory, frames, meta, on_segmented, clock=None):
    from app.services.aerial_segmentation import SegmentationMap

    if segmenter is None:
        segmenter = factory()
    if clock is None:
        outputs = segmenter.segment_batch(frames)
    else:
        with clock.measure("segmentation"):
            outputs = segmenter.segment_batch(frames)
    for (frame_index, timestamp), (labels, confidence, mean_confidence) in zip(meta, outputs, strict=True):
        if on_segmented is not None:
            on_segmented(
                SegmentationMap(
                    frame_index=frame_index,
                    timestamp_sec=timestamp,
                    labels=labels,
                    confidence=confidence,
                    mean_confidence=mean_confidence,
                )
            )
    produced = len(outputs)
    frames.clear()
    meta.clear()
    return segmenter, produced


def _flush_detection(detector, frames, metas, output_stride: int):
    observations = detector.observe_batch(frames, metas)
    detections: list[Detection] = []
    tracks: list[TrackObservation] = []
    for (frame_index, _timestamp), observed in zip(metas, observations, strict=True):
        if frame_index % output_stride != 0:
            continue
        found, followed = _checked(list(observed.detections), list(observed.tracks))
        detections.extend(found)
        tracks.extend(followed)
    frames.clear()
    metas.clear()
    return detections, tracks


def _observe_frame(
    detector: object,
    frame: object,
    frame_index: int,
    timestamp: float,
) -> tuple[list[Detection], list[TrackObservation]]:
    if hasattr(detector, "observe"):
        observed = detector.observe(frame, frame_index, timestamp)  # type: ignore[attr-defined]
        detections = list(observed.detections)
        tracks = list(observed.tracks)
    else:
        detections = list(detector.detect(frame, frame_index, timestamp))  # type: ignore[attr-defined]
        tracks = []
    return _checked(detections, tracks)


def _checked(detections: list[Detection], tracks: list[TrackObservation]):
    for item in detections:
        if item.source != "detector":
            raise RuntimeError("Detector returned a result that is not source=detector")
    for item in tracks:
        if item.source != "tracker":
            raise RuntimeError("Tracker returned a result that is not source=tracker")
    return detections, tracks


def _release_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
