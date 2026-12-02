"""Optional tiled inference. Boxes stay in the original frame coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.services.tracker import DetectionBatch, empty_detections


def tile_windows(width: int, height: int, grid: int = 2, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    if width <= 1 or height <= 1 or grid < 1:
        return [(0, 0, width, height)]
    if grid == 1:
        return [(0, 0, width, height)]
    tile_w = min(width, max(2, int(round(width / grid * (1 + overlap)))))
    tile_h = min(height, max(2, int(round(height / grid * (1 + overlap)))))
    if tile_w % 2:
        tile_w = min(width, tile_w + 1)
    if tile_h % 2:
        tile_h = min(height, tile_h + 1)
    xs = _starts(width, tile_w, grid)
    ys = _starts(height, tile_h, grid)
    return [(x, y, min(width, x + tile_w), min(height, y + tile_h)) for y in ys for x in xs]


def concat_batches(batches: list[DetectionBatch]) -> DetectionBatch:
    present = [batch for batch in batches if len(batch)]
    if not present:
        return empty_detections()
    return DetectionBatch(
        np.concatenate([batch.xyxy for batch in present], axis=0),
        np.concatenate([batch.conf for batch in present], axis=0),
        np.concatenate([batch.cls for batch in present], axis=0),
        origin=[item for batch in present for item in batch.origin],
        tile_index=[item for batch in present for item in batch.tile_index],
    )


def dedupe_batch(batch: DetectionBatch, iou_threshold: float) -> DetectionBatch:
    """Keep the higher-confidence box when the same class overlaps. Different classes stay."""
    if len(batch) <= 1:
        return batch
    order = list(np.argsort(-batch.conf))
    kept: list[int] = []
    for index in order:
        if any(
            float(batch.cls[index]) == float(batch.cls[previous])
            and _iou(batch.xyxy[index], batch.xyxy[previous]) >= iou_threshold
            for previous in kept
        ):
            continue
        kept.append(int(index))
    chosen = np.array(kept, dtype=int)
    return DetectionBatch(
        batch.xyxy[chosen],
        batch.conf[chosen],
        batch.cls[chosen],
        origin=[batch.origin[index] for index in kept],
        tile_index=[batch.tile_index[index] for index in kept],
    )


def shift_batch(batch: DetectionBatch, origin_x: int, origin_y: int) -> DetectionBatch:
    if len(batch) == 0:
        return batch
    shifted = batch.xyxy.copy()
    shifted[:, [0, 2]] += origin_x
    shifted[:, [1, 3]] += origin_y
    return DetectionBatch(shifted, batch.conf, batch.cls, origin=list(batch.origin), tile_index=list(batch.tile_index))


@dataclass(frozen=True)
class TileWindow:
    x1: int
    y1: int
    x2: int
    y2: int
    reason: str
    index: int


@dataclass(frozen=True)
class TilePlan:
    windows: tuple[TileWindow, ...] = ()

    @property
    def reason(self) -> str:
        ordered: list[str] = []
        for window in self.windows:
            if window.reason not in ordered:
                ordered.append(window.reason)
        return "+".join(ordered) if ordered else "none"


def parse_rois(value: str) -> list[tuple[float, float, float, float]]:
    """Parse `x,y,w,h;...` rectangles in normalized frame coordinates."""
    text = value.strip()
    if not text:
        return []
    rois: list[tuple[float, float, float, float]] = []
    for part in text.split(";"):
        piece = part.strip()
        if not piece:
            continue
        try:
            x, y, width, height = (float(item) for item in piece.split(","))
        except ValueError as exc:
            raise ValueError(f"AIRPORTVISION_TILING_ROI entry '{piece}' must be x,y,w,h.") from exc
        if min(x, y, width, height) < 0 or width <= 0 or height <= 0 or x + width > 1.001 or y + height > 1.001:
            raise ValueError(f"AIRPORTVISION_TILING_ROI entry '{piece}' is outside the frame.")
        rois.append((x, y, width, height))
    return rois


def cell_contrast(frame: object, width: int, height: int) -> list[float]:
    """Grayscale standard deviation for each 2x2 tile. This does not look at detections."""
    if not isinstance(frame, np.ndarray) or frame.ndim < 2 or width <= 1 or height <= 1:
        return []
    gray = cv2_gray(frame)
    if gray is None:
        return []
    values: list[float] = []
    for x1, y1, x2, y2 in tile_windows(width, height):
        cell = gray[y1:y2, x1:x2]
        values.append(float(cell.std()) if cell.size else 255.0)
    return values


def plan_tiles(
    policy: str,
    *,
    frame_index: int,
    interval: int,
    width: int,
    height: int,
    image_size: int,
    cell_contrast_values: list[float] | None = None,
    configured_rois: list[tuple[float, float, float, float]] | None = None,
    contrast_max: float = 28.0,
) -> TilePlan:
    """Choose tile windows without looking at detection boxes.

    `scheduled` scans the 2x2 grid on the interval. `roi` and `adaptive` scan only
    low-contrast cells and operator rectangles, on the same interval. A small box
    is not evidence that a tile is required.
    """
    if policy in {"", "off"} or width <= 1 or height <= 1 or max(width, height) <= image_size:
        return TilePlan()
    if policy == "2x2":
        return _window_plan(tile_windows(width, height), "explicit_2x2")
    if frame_index % max(1, interval) != 0:
        return TilePlan()
    if policy == "scheduled":
        return _window_plan(tile_windows(width, height), "schedule")
    if policy in {"roi", "adaptive"}:
        chosen: list[TileWindow] = []
        grid = tile_windows(width, height)
        contrasts = cell_contrast_values or []
        for index, (x1, y1, x2, y2) in enumerate(grid):
            if index < len(contrasts) and contrasts[index] < contrast_max:
                chosen.append(TileWindow(x1, y1, x2, y2, "low_contrast", index))
        for roi_index, roi in enumerate(configured_rois or []):
            rect = _roi_rect(roi, width, height)
            if rect is None:
                continue
            chosen.append(TileWindow(*rect, "configured_roi", 100 + roi_index))
        return TilePlan(tuple(_unique_windows(chosen)))
    return TilePlan()


def should_tile_frame(
    policy: str,
    width: int,
    height: int,
    image_size: int,
    boxes: list[tuple[float, float, float, float]] | None = None,
    frame_index: int = 0,
    interval: int = 1,
) -> bool:
    """Compatibility helper. `boxes` is ignored on purpose."""
    del boxes
    return bool(
        plan_tiles(
            policy,
            frame_index=frame_index,
            interval=interval,
            width=width,
            height=height,
            image_size=image_size,
            cell_contrast_values=[0.0, 0.0, 0.0, 0.0] if policy in {"roi", "adaptive"} else None,
        ).windows
    )


def should_enhance_frame(contrast: float, detection_count: int, smallest_side: float, max_confidence: float) -> bool:
    """CLAHE is reserved for low-contrast frames that do not already have a confident large detection."""
    if contrast >= 28:
        return False
    if detection_count > 0 and smallest_side >= 48 and max_confidence >= 0.45:
        return False
    return True


def enhancement_helps(before_count: int, before_max: float, after_count: int, after_max: float) -> bool:
    if after_count > before_count:
        return True
    return after_count > 0 and after_max >= before_max + 0.05


def cv2_gray(frame: np.ndarray) -> np.ndarray | None:
    try:
        import cv2
    except ImportError:
        return None
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] >= 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return None


def _window_plan(windows: list[tuple[int, int, int, int]], reason: str) -> TilePlan:
    return TilePlan(
        tuple(TileWindow(x1, y1, x2, y2, reason, index) for index, (x1, y1, x2, y2) in enumerate(windows))
    )


def _roi_rect(roi: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int] | None:
    x, y, roi_w, roi_h = roi
    x1 = max(0, min(width - 2, int(round(x * width))))
    y1 = max(0, min(height - 2, int(round(y * height))))
    x2 = max(x1 + 2, min(width, int(round((x + roi_w) * width))))
    y2 = max(y1 + 2, min(height, int(round((y + roi_h) * height))))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _unique_windows(windows: list[TileWindow]) -> list[TileWindow]:
    seen: set[tuple[int, int, int, int]] = set()
    chosen: list[TileWindow] = []
    for window in windows:
        key = (window.x1, window.y1, window.x2, window.y2)
        if key in seen:
            continue
        seen.add(key)
        chosen.append(window)
    return chosen


def _starts(length: int, tile: int, grid: int) -> list[int]:
    if tile >= length:
        return [0]
    span = length - tile
    return [int(round(index * span / (grid - 1))) for index in range(grid)]


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    x1 = max(float(left[0]), float(right[0]))
    y1 = max(float(left[1]), float(right[1]))
    x2 = min(float(left[2]), float(right[2]))
    y2 = min(float(left[3]), float(right[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    area_left = max(0.0, float(left[2] - left[0])) * max(0.0, float(left[3] - left[1]))
    area_right = max(0.0, float(right[2] - right[0])) * max(0.0, float(right[3] - right[1]))
    union = area_left + area_right - intersection
    if union <= 0:
        return 0.0
    return intersection / union
