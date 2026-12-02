"""Camera-motion diagnostics. Correlation alone is not treated as a moving camera."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.config import Settings
from app.schemas.analysis import TrackObservation
from app.schemas.evaluation import CameraDiagnostic
from app.services.analysis_jobs import upload_video_path
from app.services.uploads import UUID_RE

NOTE = (
    "This is a diagnostic. Correlated tracks are not treated as proof of camera motion, "
    "and no compensation is applied to activity labels."
)


def diagnose_tracks(
    tracks: list[TrackObservation],
    *,
    analysis_id: str | None = None,
    upload_id: str | None = None,
    frame_width: int = 0,
    frame_height: int = 0,
) -> CameraDiagnostic:
    consistency = _consistency(tracks, frame_width, frame_height)
    return CameraDiagnostic(
        analysis_id=analysis_id,
        upload_id=upload_id,
        translation="uncertain",
        possible_pan=False,
        possible_tilt=False,
        possible_zoom=False,
        cross_track_consistency=consistency,
        frame_samples=0,
        note=NOTE,
    )


def diagnose_frames(frames: list[np.ndarray]) -> tuple[str, bool, bool, bool]:
    if len(frames) < 2:
        return "uncertain", False, False, False
    shifts: list[tuple[float, float]] = []
    scales: list[float] = []
    for previous, current in zip(frames, frames[1:], strict=False):
        left = _small_gray(previous)
        right = _small_gray(current)
        shift, _response = cv2.phaseCorrelate(left, right)
        shifts.append((float(shift[0]), float(shift[1])))
        scales.append(float(np.mean(right)) / max(1e-6, float(np.mean(left))))
    median_x = _median([item[0] for item in shifts])
    median_y = _median([item[1] for item in shifts])
    magnitude = math.hypot(median_x, median_y)
    if magnitude < 0.4:
        translation = "low"
    elif magnitude < 1.5:
        translation = "moderate"
    else:
        translation = "high"
    same_direction = all(item[0] * median_x >= -0.05 and item[1] * median_y >= -0.05 for item in shifts)
    possible_pan = same_direction and abs(median_x) >= 0.8
    possible_tilt = same_direction and abs(median_y) >= 0.8
    scale_delta = max(scales) - min(scales) if scales else 0.0
    possible_zoom = scale_delta >= 0.08
    return translation, possible_pan, possible_tilt, possible_zoom


def diagnose_upload(
    settings: Settings,
    upload_id: str | None,
    tracks: list[TrackObservation],
    *,
    analysis_id: str | None = None,
    frame_width: int = 0,
    frame_height: int = 0,
    sample_count: int = 6,
) -> CameraDiagnostic:
    base = diagnose_tracks(
        tracks,
        analysis_id=analysis_id,
        upload_id=upload_id,
        frame_width=frame_width,
        frame_height=frame_height,
    )
    if upload_id is None or not UUID_RE.fullmatch(upload_id):
        return base
    try:
        path = upload_video_path(settings, upload_id)
    except Exception:
        return base
    frames = _sample_frames(path, sample_count)
    if len(frames) < 2:
        return base
    translation, pan, tilt, zoom = diagnose_frames(frames)
    agreed = base.cross_track_consistency is not None and base.cross_track_consistency >= 0.85
    return base.model_copy(
        update={
            "translation": translation,
            "possible_pan": pan and agreed,
            "possible_tilt": tilt and agreed,
            "possible_zoom": zoom,
            "frame_samples": len(frames),
            "note": NOTE + " Frame shift is reported only as a diagnostic.",
        }
    )


def _consistency(tracks: list[TrackObservation], frame_width: int, frame_height: int) -> float | None:
    grouped: dict[str, list[TrackObservation]] = {}
    for track in tracks:
        if track.source != "tracker":
            continue
        grouped.setdefault(track.track_id, []).append(track)
    vectors: list[tuple[float, float]] = []
    width = frame_width or 1
    height = frame_height or 1
    for items in grouped.values():
        ordered = sorted(items, key=lambda item: item.timestamp_sec)
        if len(ordered) < 2:
            continue
        dx = ((ordered[-1].bbox.x1 + ordered[-1].bbox.x2) - (ordered[0].bbox.x1 + ordered[0].bbox.x2)) / 2 / width
        dy = ((ordered[-1].bbox.y1 + ordered[-1].bbox.y2) - (ordered[0].bbox.y1 + ordered[0].bbox.y2)) / 2 / height
        dt = ordered[-1].timestamp_sec - ordered[0].timestamp_sec
        if dt <= 1e-6:
            continue
        vectors.append((dx / dt, dy / dt))
    if len(vectors) < 2:
        return None
    scores: list[float] = []
    for index, (lx, ly) in enumerate(vectors):
        left = math.hypot(lx, ly)
        if left < 1e-6:
            continue
        for rx, ry in vectors[index + 1 :]:
            right = math.hypot(rx, ry)
            if right < 1e-6:
                continue
            scores.append((lx * rx + ly * ry) / (left * right))
    if not scores:
        return None
    return _median(scores)


def _sample_frames(path, count: int) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return []
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 2:
        capture.release()
        return []
    indexes = [int(step * (total - 1) / max(1, count - 1)) for step in range(count)]
    frames: list[np.ndarray] = []
    for index in indexes:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if ok and frame is not None:
            frames.append(frame)
    capture.release()
    return frames


def _small_gray(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA)
    return np.float32(small)


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[len(ordered) // 2]
