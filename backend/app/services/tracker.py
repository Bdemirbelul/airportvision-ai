"""ByteTrack association for aircraft detections.

The tracker is Ultralytics BYTETracker. It only emits a box when a detection is
associated with an active track. Lost tracks stay internal and are not drawn.
Track ids restart for every tracker instance, so they are local to one job.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import BoundingBox


class DetectionBatch:
    """The small slice of the Ultralytics Boxes API that BYTETracker.update reads."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
        origin: list[str] | None = None,
        tile_index: list[int] | None = None,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)
        if not (len(self.xyxy) == len(self.conf) == len(self.cls)):
            raise ValueError("Detection arrays must have the same length")
        count = len(self.conf)
        self.origin = ["frame"] * count if origin is None else [str(item) for item in origin]
        self.tile_index = [-1] * count if tile_index is None else [int(item) for item in tile_index]
        if len(self.origin) != count or len(self.tile_index) != count:
            raise ValueError("Detection provenance must match the boxes")

    @property
    def xywh(self) -> np.ndarray:
        if len(self.xyxy) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        x1 = self.xyxy[:, 0]
        y1 = self.xyxy[:, 1]
        x2 = self.xyxy[:, 2]
        y2 = self.xyxy[:, 3]
        return np.stack(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1), axis=1).astype(np.float32)

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, mask: object) -> DetectionBatch:
        selector = np.asarray(mask)
        if selector.dtype == bool:
            chosen = np.flatnonzero(selector)
        else:
            chosen = selector.reshape(-1)
        return DetectionBatch(
            self.xyxy[selector],
            self.conf[selector],
            self.cls[selector],
            origin=[self.origin[int(index)] for index in chosen],
            tile_index=[self.tile_index[int(index)] for index in chosen],
        )


def empty_detections() -> DetectionBatch:
    return DetectionBatch(np.zeros((0, 4)), np.zeros((0,)), np.zeros((0,)))


def tracker_args(
    high: float,
    low: float,
    new: float,
    buffer: int,
    match: float,
    fuse_score: bool,
) -> SimpleNamespace:
    return SimpleNamespace(
        track_high_thresh=high,
        track_low_thresh=low,
        new_track_thresh=new,
        track_buffer=buffer,
        match_thresh=match,
        fuse_score=fuse_score,
    )


def parse_track_rows(
    rows: object,
    names: dict[int, str],
    frame_index: int,
    timestamp_sec: float,
    frame_width: int,
    frame_height: int,
    allowed_names: set[str],
    seen_ids: set[str],
) -> list[TrackObservation]:
    array = np.asarray(rows if rows is not None else [], dtype=np.float32)
    if array.size == 0:
        return []
    if array.ndim == 1:
        array = array.reshape(1, -1)
    observations: list[TrackObservation] = []
    for row in array:
        if len(row) < 7:
            continue
        class_id = int(row[6])
        class_name = names.get(class_id, str(class_id))
        if class_name.strip().lower() not in allowed_names:
            continue
        confidence = float(row[5])
        if confidence < 0 or confidence > 1:
            continue
        box = _clip_box(float(row[0]), float(row[1]), float(row[2]), float(row[3]), frame_width, frame_height)
        if box is None:
            continue
        track_id = str(int(row[4]))
        status = "tracked" if track_id in seen_ids else "new"
        seen_ids.add(track_id)
        observations.append(
            TrackObservation(
                track_id=track_id,
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                bbox=box,
                confidence=confidence,
                class_name=class_name,
                class_id=class_id,
                source="tracker",
                status=status,
            )
        )
    observations.sort(key=lambda item: item.track_id)
    return observations


class ByteTrackAircraftTracker:
    """One BYTETracker. Call reset() before a new video."""

    def __init__(
        self,
        high: float = 0.25,
        low: float = 0.1,
        new: float = 0.25,
        buffer: int = 30,
        match: float = 0.8,
        fuse_score: bool = True,
    ) -> None:
        self.args = tracker_args(high, low, new, buffer, match, fuse_score)
        self.buffer = buffer
        self._tracker: object | None = None
        self.seen_ids: set[str] = set()

    def reset(self) -> None:
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._tracker = BYTETracker(args=self.args)
        self.seen_ids = set()

    def update(
        self,
        detections: DetectionBatch,
        frame: object,
        frame_index: int,
        timestamp_sec: float,
        names: dict[int, str],
        allowed_names: set[str],
        frame_width: int,
        frame_height: int,
    ) -> list[TrackObservation]:
        if self._tracker is None:
            self.reset()
        assert self._tracker is not None
        rows = self._tracker.update(detections, frame)  # type: ignore[attr-defined]
        return parse_track_rows(
            rows,
            names,
            frame_index,
            timestamp_sec,
            frame_width,
            frame_height,
            allowed_names,
            self.seen_ids,
        )


def _clip_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    frame_width: int,
    frame_height: int,
) -> BoundingBox | None:
    if frame_width <= 0 or frame_height <= 0 or x2 <= x1 or y2 <= y1:
        return None
    left = min(max(x1, 0.0), float(frame_width))
    top = min(max(y1, 0.0), float(frame_height))
    right = min(max(x2, 0.0), float(frame_width))
    bottom = min(max(y2, 0.0), float(frame_height))
    if right - left < 1 or bottom - top < 1:
        return None
    return BoundingBox(x1=left, y1=top, x2=right, y2=bottom)
