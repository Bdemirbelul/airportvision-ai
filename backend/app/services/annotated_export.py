"""Draw stored detector or tracker boxes onto a new H.264 file.

The original upload is opened read-only. Analysis JSON and annotations are not written.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.schemas.analysis import TrackObservation
from app.schemas.export import ExportMode
from app.schemas.pipeline import Detection

DETECTION_COLOR = (255, 225, 92)
TRACK_COLORS = (
    (255, 225, 92),
    (66, 185, 245),
    (140, 214, 61),
    (115, 93, 255),
    (255, 166, 185),
)


@dataclass(frozen=True)
class DrawnBox:
    frame_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    color: tuple[int, int, int]


@dataclass(frozen=True)
class RenderedVideo:
    frames: int
    width: int
    height: int
    fps: float
    stage_seconds: dict[str, float] | None = None


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg
    except ImportError:
        found = shutil.which("ffmpeg")
        if found:
            return found
        raise RuntimeError("ffmpeg is not available. Install imageio-ffmpeg to export H.264 video.") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def track_color(track_id: str) -> tuple[int, int, int]:
    index = sum(ord(char) for char in track_id) % len(TRACK_COLORS)
    return TRACK_COLORS[index]


def boxes_for_export(
    mode: ExportMode,
    detections: list[Detection],
    tracks: list[TrackObservation],
) -> dict[int, list[DrawnBox]]:
    grouped: dict[int, list[DrawnBox]] = {}
    if mode == "detections":
        for item in detections:
            if item.source != "detector":
                continue
            _append(
                grouped,
                DrawnBox(
                    frame_index=item.frame_index,
                    x1=item.bbox.x1,
                    y1=item.bbox.y1,
                    x2=item.bbox.x2,
                    y2=item.bbox.y2,
                    label=f"{item.class_name} {round(item.confidence * 100)}%",
                    color=DETECTION_COLOR,
                ),
            )
        return grouped
    for item in tracks:
        if item.source != "tracker":
            continue
        _append(
            grouped,
            DrawnBox(
                frame_index=item.frame_index,
                x1=item.bbox.x1,
                y1=item.bbox.y1,
                x2=item.bbox.x2,
                y2=item.bbox.y2,
                label=f"T{item.track_id} {item.class_name} {round(item.confidence * 100)}%",
                color=track_color(item.track_id),
            ),
        )
    return grouped


def draw_operator_zones(frame: np.ndarray, zones: list[object]) -> None:
    """Draw operator polygons. The label says they are operator zones, not detections."""
    height, width = frame.shape[:2]
    if width <= 1 or height <= 1:
        return
    color = (180, 80, 200)
    for zone in zones:
        if not getattr(zone, "visible", True):
            continue
        vertices = getattr(zone, "vertices", [])
        if len(vertices) < 3:
            continue
        points = np.array(
            [[int(round(point.x * (width - 1))), int(round(point.y * (height - 1)))] for point in vertices],
            dtype=np.int32,
        )
        cv2.polylines(frame, [points], True, color, 1)
        name = str(getattr(zone, "name", "zone"))
        cv2.putText(
            frame,
            f"operator zone {name}",
            (int(points[0][0]), max(12, int(points[0][1]) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_boxes(frame: np.ndarray, boxes: list[DrawnBox]) -> None:
    height, width = frame.shape[:2]
    thickness = max(1, round(height / 360))
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.4, height / 900)
    for box in boxes:
        x1 = int(round(min(max(box.x1, 0), width - 1)))
        y1 = int(round(min(max(box.y1, 0), height - 1)))
        x2 = int(round(min(max(box.x2, 0), width - 1)))
        y2 = int(round(min(max(box.y2, 0), height - 1)))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(frame, (x1, y1), (x2, y2), box.color, thickness)
        text_size, baseline = cv2.getTextSize(box.label, font, scale, thickness)
        text_width, text_height = text_size
        top = y1 - text_height - baseline - 4
        if top < 0:
            top = min(y1 + 2, height - text_height - baseline - 2)
        origin_x = min(x1, max(0, width - text_width - 4))
        cv2.rectangle(
            frame,
            (origin_x, max(0, top)),
            (min(width - 1, origin_x + text_width + 4), min(height - 1, top + text_height + baseline + 4)),
            box.color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            box.label,
            (origin_x + 2, top + text_height + 2),
            font,
            scale,
            (0, 0, 0),
            thickness,
            cv2.LINE_AA,
        )


def render_annotated_mp4(
    source: Path,
    destination: Path,
    boxes: dict[int, list[DrawnBox]],
    on_progress: Callable[[int, int], None] | None = None,
    zones: list[object] | None = None,
    segmentation: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    segmentation_opacity: float = 0.45,
    draw_segmentation_legend: bool = False,
    clock: object | None = None,
) -> RenderedVideo:
    """Read every source frame once and write a new yuv420p H.264 file."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("OpenCV could not read the stored upload. Nothing was exported.")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0 or fps <= 0:
            raise RuntimeError("The stored upload has no readable frame size or frame rate.")
        encoded_width = width + (width % 2)
        encoded_height = height + (height % 2)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".tmp.mp4")
        process = _start_encoder(temporary, encoded_width, encoded_height, fps)
        assert process.stdin is not None
        frames = 0
        held_mask: tuple[np.ndarray, np.ndarray] | None = None
        try:
            while True:
                with _measure(clock, "export_decode"):
                    ok, frame = capture.read()
                if not ok:
                    break
                with _measure(clock, "overlay"):
                    if segmentation is not None:
                        if frames in segmentation:
                            labels, confidence = segmentation[frames]
                            if labels.shape[:2] != (height, width):
                                labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
                                confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_NEAREST)
                            held_mask = (labels, confidence)
                        if held_mask is not None:
                            from app.services.aerial_segmentation import blend_segmentation

                            blend_segmentation(frame, held_mask[0], held_mask[1], segmentation_opacity)
                    present = boxes.get(frames, [])
                    if present:
                        draw_boxes(frame, present)
                    if zones:
                        draw_operator_zones(frame, zones)
                    if draw_segmentation_legend and segmentation:
                        from app.services.aerial_segmentation import draw_aeroscapes_legend

                        draw_aeroscapes_legend(frame)
                    if encoded_width != width or encoded_height != height:
                        frame = cv2.copyMakeBorder(
                            frame,
                            0,
                            encoded_height - height,
                            0,
                            encoded_width - width,
                            cv2.BORDER_REPLICATE,
                        )
                with _measure(clock, "mp4_encode"):
                    _write_frame(process, np.ascontiguousarray(frame).tobytes())
                frames += 1
                if on_progress is not None and (frames == reported or frames % 5 == 0):
                    on_progress(frames, reported or frames)
            process.stdin.close()
            process.stdin = None
        except Exception as exc:
            if process.stdin is not None:
                process.stdin.close()
            detail = _encoder_error(process)
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            temporary.unlink(missing_ok=True)
            raise RuntimeError(detail or str(exc)) from exc
        stderr = process.stderr.read() if process.stderr is not None else b""
        code = process.wait()
        if code != 0 or frames == 0 or not temporary.is_file():
            temporary.unlink(missing_ok=True)
            detail = stderr.decode("utf-8", errors="replace")[-600:]
            raise RuntimeError(detail or "ffmpeg did not write an H.264 file.")
        temporary.replace(destination)
        if on_progress is not None:
            on_progress(frames, frames)
        stage_seconds = dict(getattr(clock, "seconds", {}) or {}) if clock is not None else None
        return RenderedVideo(frames=frames, width=width, height=height, fps=fps, stage_seconds=stage_seconds)
    finally:
        capture.release()


def _measure(clock: object | None, name: str):
    measure = getattr(clock, "measure", None)
    if measure is None:
        from contextlib import nullcontext

        return nullcontext()
    return measure(name)


def _start_encoder(path: Path, width: int, height: int, fps: float) -> subprocess.Popen[bytes]:
    command = [
        ffmpeg_executable(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.8f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-g",
        "1",
        "-bf",
        "0",
        "-movflags",
        "+faststart",
        str(path),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _write_frame(process: subprocess.Popen[bytes], payload: bytes) -> None:
    assert process.stdin is not None
    view = memoryview(payload)
    while view:
        written = process.stdin.write(view)
        if written is None:
            raise RuntimeError(_encoder_error(process) or "ffmpeg stopped reading frames.")
        view = view[written:]


def _encoder_error(process: subprocess.Popen[bytes]) -> str:
    if process.stderr is None:
        return ""
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        return ""
    return process.stderr.read().decode("utf-8", errors="replace")[-600:]


def _append(grouped: dict[int, list[DrawnBox]], box: DrawnBox) -> None:
    grouped.setdefault(box.frame_index, []).append(box)
