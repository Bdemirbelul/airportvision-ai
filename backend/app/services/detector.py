"""YOLO aircraft detector.

Weights are configurable so a COCO pretrained model can be replaced later with
airport-specific fine-tuned weights. Only class names that exist on the loaded
model are requested. An empty model result stays empty.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import BoundingBox, Detection
from app.services.class_catalog import classes_missing_from_model, names_for_categories
from app.services.pipeline_profile import StageClock
from app.services.tiling import (
    TilePlan,
    cell_contrast,
    concat_batches,
    dedupe_batch,
    enhancement_helps,
    plan_tiles,
    shift_batch,
    should_enhance_frame,
)
from app.services.tracker import ByteTrackAircraftTracker, DetectionBatch, empty_detections

_MODEL_LOCK = Lock()
_MODELS: dict[tuple[str, str], object] = {}


def class_name_map(names: object) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(name) for index, name in enumerate(names)}
    return {}


def allowed_name_set(names: list[str]) -> set[str]:
    return {name.strip().lower() for name in names if name.strip()}


def resolve_device(requested: str) -> str:
    """Use CUDA only when it can allocate a tensor. Otherwise stay on CPU."""
    choice = requested if requested in {"auto", "cpu", "cuda"} else "cpu"
    if choice == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as exc:
        if choice == "cuda":
            raise RuntimeError("CUDA was requested but PyTorch is not installed") from exc
        return "cpu"
    if not torch.cuda.is_available():
        if choice == "cuda":
            raise RuntimeError("CUDA was requested but is not available")
        return "cpu"
    try:
        torch.zeros(1, device="cuda")
    except Exception as exc:
        if choice == "cuda":
            raise RuntimeError(f"CUDA was requested but could not be used: {exc}") from exc
        return "cpu"
    return "cuda"


def sanitize_detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    confidence: float,
    class_name: str,
    class_id: int | None,
    frame_index: int,
    timestamp_sec: float,
    frame_width: int,
    frame_height: int,
    allowed_names: set[str],
    origin: str = "frame",
    tile_index: int | None = None,
) -> Detection | None:
    if class_name.strip().lower() not in allowed_names:
        return None
    if confidence < 0 or confidence > 1:
        return None
    if frame_width <= 0 or frame_height <= 0 or x2 <= x1 or y2 <= y1:
        return None
    left = min(max(float(x1), 0.0), float(frame_width))
    top = min(max(float(y1), 0.0), float(frame_height))
    right = min(max(float(x2), 0.0), float(frame_width))
    bottom = min(max(float(y2), 0.0), float(frame_height))
    if right - left < 1 or bottom - top < 1:
        return None
    return Detection(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        bbox=BoundingBox(x1=left, y1=top, x2=right, y2=bottom),
        confidence=float(confidence),
        class_name=class_name,
        class_id=class_id,
        source="detector",
        origin=origin if origin in {"frame", "tile", "enhanced"} else "frame",
        tile_index=tile_index,
    )


def parse_detections(
    xyxy: object,
    confidences: object,
    class_ids: object,
    names: dict[int, str],
    frame_index: int,
    timestamp_sec: float,
    frame_width: int,
    frame_height: int,
    allowed_names: set[str],
    origins: list[str] | None = None,
    tile_indexes: list[int] | None = None,
) -> list[Detection]:
    detections: list[Detection] = []
    rows = list(xyxy) if xyxy is not None else []
    scores = list(confidences) if confidences is not None else []
    classes = list(class_ids) if class_ids is not None else []
    for index, raw_box in enumerate(rows):
        if index >= len(scores) or index >= len(classes):
            break
        box = list(raw_box)
        if len(box) < 4:
            continue
        class_id = int(classes[index])
        parsed = sanitize_detection(
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
            float(scores[index]),
            names.get(class_id, str(class_id)),
            class_id,
            frame_index,
            timestamp_sec,
            frame_width,
            frame_height,
            allowed_names,
            "frame" if origins is None or index >= len(origins) else origins[index],
            None if tile_indexes is None or index >= len(tile_indexes) or tile_indexes[index] < 0 else tile_indexes[index],
        )
        if parsed is not None:
            detections.append(parsed)
    return detections


def resolve_weights(weights: str, models_dir: Path) -> str:
    """Point a bare filename at the models directory so downloads stay out of the cwd."""
    candidate = Path(weights)
    if candidate.is_file():
        return str(candidate.resolve())
    if candidate.parent == Path("."):
        models_dir.mkdir(parents=True, exist_ok=True)
        return str((models_dir / candidate.name).resolve())
    if not candidate.is_absolute():
        local = (models_dir / candidate).resolve()
        local.parent.mkdir(parents=True, exist_ok=True)
        return str(local)
    return str(candidate)


def get_yolo_model(weights: str, device: str, models_dir: Path) -> object:
    key = (weights, device)
    with _MODEL_LOCK:
        cached = _MODELS.get(key)
        if cached is not None:
            return cached
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed") from exc
        models_dir.mkdir(parents=True, exist_ok=True)
        try:
            from ultralytics.utils import SETTINGS

            SETTINGS.update({"weights_dir": str(models_dir)})
        except Exception:
            pass
        model = YOLO(resolve_weights(weights, models_dir))
        _MODELS[key] = model
        return model


@dataclass
class FrameObservation:
    detections: list[Detection]
    tracks: list[TrackObservation]


class YoloAircraftDetector:
    """One loaded model per worker process. Call detect() once per sampled frame."""

    def __init__(
        self,
        weights: str,
        device: str,
        confidence: float,
        iou: float,
        image_size: int,
        class_names: list[str],
        models_dir: Path,
        tracker: ByteTrackAircraftTracker | None = None,
        categories: list[str] | None = None,
        tiling: str = "off",
        max_det: int = 300,
        use_amp: bool = False,
        tracking: bool = True,
        tiling_interval: int = 8,
        tiling_rois: list[tuple[float, float, float, float]] | None = None,
        tiling_contrast_max: float = 28.0,
        profile: bool = False,
        tile_batch: bool = False,
    ) -> None:
        self.weights = weights
        self.requested_device = device
        self.device = resolve_device(device)
        self.confidence = confidence
        self.iou = iou
        self.image_size = image_size
        self.max_det = max_det
        self.use_amp = use_amp
        self.categories = list(categories) if categories else None
        self.tiling = tiling if tiling in {"off", "2x2", "scheduled", "roi", "adaptive"} else "off"
        self.tiling_interval = max(1, int(tiling_interval))
        self.tiling_rois = list(tiling_rois or [])
        self.tiling_contrast_max = float(tiling_contrast_max)
        self.tile_batch = bool(tile_batch)
        self.clock = StageClock(profile)
        self.tile_events: list[dict[str, int | str]] = []
        self.tiled_frames = 0
        self.enhanced_frames = 0
        self.enhanced_frames_kept = 0
        self.oom_fallback = False
        self.class_names = list(names_for_categories(self.categories).names) if self.categories else class_names
        self.models_dir = models_dir
        self.unsupported_categories: list[str] = []
        self._model: object | None = None
        self._names: dict[int, str] = {}
        self._class_ids: list[int] = []
        self._allowed = allowed_name_set(self.class_names)
        if not tracking:
            self._tracker = None
        elif tracker is not None:
            self._tracker = tracker
        else:
            self._tracker = ByteTrackAircraftTracker()
        low = self._tracker.args.track_low_thresh if self._tracker is not None else self.confidence
        self._tracker_floor = min(self.confidence, low) if self._tracker is not None else self.confidence

    def load(self) -> None:
        if self._model is not None:
            return
        self._model = get_yolo_model(self.weights, self.device, self.models_dir)
        names = class_name_map(getattr(self._model, "names", {}))
        self._names = names
        self._class_ids = [class_id for class_id, name in names.items() if name.lower() in self._allowed]
        self.unsupported_categories = (
            classes_missing_from_model(self.categories, names) if self.categories else []
        )
        if not self._class_ids:
            available = ", ".join(names.values()) or "none"
            configured = ", ".join(self.class_names) or "none"
            if self.categories:
                raise RuntimeError(
                    "This model has none of the requested categories "
                    f"({', '.join(self.categories)}). Model classes: {available}."
                )
            raise RuntimeError(
                "This model has none of the configured aircraft classes "
                f"({configured}). Model classes: {available}."
            )

    def reset(self) -> None:
        if self._tracker is not None:
            self._tracker.reset()

    def detect(self, frame: object, frame_index: int, timestamp_sec: float) -> list[Detection]:
        return self.observe(frame, frame_index, timestamp_sec).detections

    def observe(self, frame: object, frame_index: int, timestamp_sec: float) -> FrameObservation:
        self.load()
        try:
            return self._observe(frame, frame_index, timestamp_sec, self.device)
        except Exception as exc:
            if self.device == "cpu":
                if _is_oom(exc):
                    raise RuntimeError(f"Inference ran out of memory: {exc}") from exc
                raise
            if _is_oom(exc):
                self.oom_fallback = True
                _empty_cuda()
            self.device = "cpu"
            self._model = None
            self.reset()
            self.load()
            try:
                return self._observe(frame, frame_index, timestamp_sec, "cpu")
            except Exception as retry_exc:
                if _is_oom(exc):
                    raise RuntimeError(f"CUDA ran out of memory and the CPU retry failed: {retry_exc}") from retry_exc
                raise

    def observe_batch(
        self,
        frames: list[object],
        metas: list[tuple[int, float]],
    ) -> list[FrameObservation]:
        """Run full frames in order. Tile frames stay on their own call so coordinates match that frame."""
        self.load()
        if not frames:
            return []
        output: list[FrameObservation | None] = [None] * len(frames)
        slots: list[int] = []
        chunk_frames: list[object] = []
        chunk_meta: list[tuple[int, float]] = []

        def flush() -> None:
            if not chunk_frames:
                return
            batches = self._predict_full_batch(chunk_frames)
            for slot, frame, meta, batch in zip(slots, chunk_frames, chunk_meta, batches, strict=True):
                output[slot] = self._from_batch(frame, meta[0], meta[1], batch)
            slots.clear()
            chunk_frames.clear()
            chunk_meta.clear()

        for slot, (frame, meta) in enumerate(zip(frames, metas, strict=True)):
            if self._plan_for(frame, meta[0]).windows:
                flush()
                output[slot] = self.observe(frame, meta[0], meta[1])
            else:
                slots.append(slot)
                chunk_frames.append(frame)
                chunk_meta.append(meta)
        flush()
        return [item if item is not None else FrameObservation(detections=[], tracks=[]) for item in output]

    def _predict_full_batch(self, frames: list[object]) -> list[DetectionBatch]:
        try:
            return self._infer_many(frames, self.device, "full_frame_yolo")
        except Exception as exc:
            if self.device == "cpu":
                if _is_oom(exc):
                    raise RuntimeError(f"Inference ran out of memory: {exc}") from exc
                raise
            if _is_oom(exc):
                self.oom_fallback = True
                _empty_cuda()
            self.device = "cpu"
            self._model = None
            self.reset()
            self.load()
            return self._infer_many(frames, "cpu", "full_frame_yolo")

    def _observe(
        self,
        frame: object,
        frame_index: int,
        timestamp_sec: float,
        device: str,
    ) -> FrameObservation:
        batch, _names = self._prepare_frame(frame, device, frame_index)
        return self._from_batch(frame, frame_index, timestamp_sec, batch)

    def _from_batch(
        self,
        frame: object,
        frame_index: int,
        timestamp_sec: float,
        batch: DetectionBatch,
    ) -> FrameObservation:
        height, width = _frame_size(frame)
        names = self._names
        detections = parse_detections(
            batch.xyxy,
            batch.conf,
            batch.cls,
            names,
            frame_index,
            timestamp_sec,
            width,
            height,
            self._allowed,
            batch.origin,
            batch.tile_index,
        )
        detections = [item for item in detections if item.confidence + 1e-6 >= self.confidence]
        tracks = []
        if self._tracker is not None:
            with self.clock.measure("bytetrack"):
                tracks = self._tracker.update(
                    batch,
                    frame,
                    frame_index,
                    timestamp_sec,
                    names,
                    self._allowed,
                    width,
                    height,
                )
        return FrameObservation(detections=detections, tracks=tracks)

    def _plan_for(self, frame: object, frame_index: int) -> TilePlan:
        height, width = _frame_size(frame)
        values = None
        if self.tiling in {"roi", "adaptive"} and frame_index % self.tiling_interval == 0:
            with self.clock.measure("preprocess"):
                values = cell_contrast(frame, width, height)
        return plan_tiles(
            self.tiling,
            frame_index=frame_index,
            interval=self.tiling_interval,
            width=width,
            height=height,
            image_size=self.image_size,
            cell_contrast_values=values,
            configured_rois=self.tiling_rois,
            contrast_max=self.tiling_contrast_max,
        )

    def _prepare_frame(self, frame: object, device: str, frame_index: int = 0) -> tuple[DetectionBatch, dict[int, str]]:
        full, names = self._infer(frame, device, "full_frame_yolo")
        full = _tag(full, "frame", -1)
        plan = self._plan_for(frame, frame_index)
        contrast = 255.0
        if plan.windows:
            self.tiled_frames += 1
            self.tile_events.append(
                {"frameIndex": frame_index, "reason": plan.reason, "windows": len(plan.windows)}
            )
            with self.clock.measure("preprocess"):
                crops = [frame[window.y1 : window.y2, window.x1 : window.x2] for window in plan.windows]
            names = self._names
            tile_batches = [full]
            predicted = self._infer_groups(crops, device, "tiled_yolo")
            for window, batch in zip(plan.windows, predicted, strict=True):
                if len(batch):
                    tile_batches.append(_tag(shift_batch(batch, window.x1, window.y1), "tile", window.index))
            with self.clock.measure("nms"):
                full = dedupe_batch(concat_batches(tile_batches), self.iou)
            with self.clock.measure("preprocess"):
                contrast = _contrast(frame)
        smallest = _smallest_side(full)
        strongest = float(full.conf.max()) if len(full) else 0.0
        if plan.windows and should_enhance_frame(contrast, len(full), smallest, strongest):
            self.enhanced_frames += 1
            with self.clock.measure("preprocess"):
                enhanced_frame = _clahe(frame)
            enhanced, names = self._infer(enhanced_frame, device, "preprocess_enhanced_yolo")
            enhanced = _tag(enhanced, "enhanced", -1)
            with self.clock.measure("nms"):
                candidate = dedupe_batch(concat_batches([full, enhanced]), self.iou)
            after_max = float(candidate.conf.max()) if len(candidate) else 0.0
            if enhancement_helps(len(full), strongest, len(candidate), after_max):
                full = candidate
                self.enhanced_frames_kept += 1
        return full, names

    def _infer_groups(self, frames: list[object], device: str, stage: str) -> list[DetectionBatch]:
        if not frames:
            return []
        grouped: dict[tuple[int, int], list[int]] = {}
        for index, frame in enumerate(frames):
            shape = getattr(frame, "shape", None)
            key = (int(shape[0]), int(shape[1])) if shape is not None and len(shape) >= 2 else (0, 0)
            grouped.setdefault(key, []).append(index)
        results: list[DetectionBatch] = [empty_detections() for _ in frames]
        for indexes in grouped.values():
            batches = self._infer_many([frames[index] for index in indexes], device, stage)
            for index, batch in zip(indexes, batches, strict=True):
                results[index] = batch
        return results

    def _infer_many(self, frames: list[object], device: str, stage: str = "full_frame_yolo") -> list[DetectionBatch]:
        # A list passed to Ultralytics predict autotunes a new batch shape and was slower
        # than one image at a time on this GPU for a short clip. The automatic pipeline
        # stays on the per-image call. tile_batch is only for a measured comparison.
        if not frames:
            return []
        if self.tile_batch and stage == "tiled_yolo" and len(frames) > 1:
            return self._infer_list(frames, device, stage)
        batches: list[DetectionBatch] = []
        for frame in frames:
            batch, _names = self._infer(frame, device, stage)
            batches.append(batch)
        return batches

    def _infer_list(self, frames: list[object], device: str, stage: str) -> list[DetectionBatch]:
        model = self._model
        if model is None:
            return [empty_detections() for _ in frames]
        with self.clock.measure(stage):
            results = model.predict(  # type: ignore[attr-defined]
                source=frames,
                conf=self._tracker_floor,
                iou=self.iou,
                imgsz=self.image_size,
                device=device,
                classes=self._class_ids,
                max_det=self.max_det,
                half=bool(self.use_amp and device == "cuda"),
                verbose=False,
                save=False,
                stream=False,
                batch=len(frames),
            )
        batches: list[DetectionBatch] = []
        for result in results or []:
            names = class_name_map(getattr(result, "names", self._names))
            self._names = names
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                batches.append(empty_detections())
                continue
            numpy_boxes = boxes.cpu().numpy() if hasattr(boxes, "cpu") else boxes
            xyxy = _as_rows(numpy_boxes.xyxy)
            confidences = _as_list(numpy_boxes.conf)
            class_ids = _as_list(numpy_boxes.cls)
            count = min(len(xyxy), len(confidences), len(class_ids))
            batches.append(
                empty_detections() if count == 0 else DetectionBatch(xyxy[:count], confidences[:count], class_ids[:count])
            )
        if len(batches) < len(frames):
            batches.extend(empty_detections() for _ in range(len(frames) - len(batches)))
        return batches[: len(frames)]

    def _infer(self, frame: object, device: str, stage: str = "full_frame_yolo") -> tuple[DetectionBatch, dict[int, str]]:
        model = self._model
        if model is None:
            return empty_detections(), {}
        with self.clock.measure(stage):
            results = model.predict(  # type: ignore[attr-defined]
                source=frame,
                conf=self._tracker_floor,
                iou=self.iou,
                imgsz=self.image_size,
                device=device,
                classes=self._class_ids,
                max_det=self.max_det,
                half=bool(self.use_amp and device == "cuda"),
                verbose=False,
                save=False,
                stream=False,
            )
        if not results:
            return empty_detections(), self._names
        result = results[0]
        names = class_name_map(getattr(result, "names", self._names))
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return empty_detections(), names
        numpy_boxes = boxes.cpu().numpy() if hasattr(boxes, "cpu") else boxes
        xyxy = _as_rows(numpy_boxes.xyxy)
        confidences = _as_list(numpy_boxes.conf)
        class_ids = _as_list(numpy_boxes.cls)
        count = min(len(xyxy), len(confidences), len(class_ids))
        if count == 0:
            return empty_detections(), names
        return DetectionBatch(xyxy[:count], confidences[:count], class_ids[:count]), names


def _frame_size(frame: object) -> tuple[int, int]:
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) < 2:
        return 0, 0
    return int(shape[0]), int(shape[1])


def _as_rows(value: object) -> list[list[float]]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    return [list(map(float, row)) for row in list(value)]


def _as_list(value: object) -> list[float]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()  # type: ignore[union-attr]
    return [float(item) for item in list(value)]


def _tag(batch: DetectionBatch, origin: str, tile_index: int) -> DetectionBatch:
    if len(batch) == 0:
        return batch
    return DetectionBatch(
        batch.xyxy,
        batch.conf,
        batch.cls,
        origin=[origin] * len(batch),
        tile_index=[tile_index] * len(batch),
    )


def _batch_from_result(result: object, _fallback_names: dict[int, str]) -> DetectionBatch:
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return empty_detections()
    numpy_boxes = boxes.cpu().numpy() if hasattr(boxes, "cpu") else boxes
    xyxy = _as_rows(numpy_boxes.xyxy)
    confidences = _as_list(numpy_boxes.conf)
    class_ids = _as_list(numpy_boxes.cls)
    count = min(len(xyxy), len(confidences), len(class_ids))
    if count == 0:
        return empty_detections()
    return DetectionBatch(xyxy[:count], confidences[:count], class_ids[:count])


def _smallest_side(batch: DetectionBatch) -> float:
    if len(batch) == 0:
        return 0.0
    return min(min(float(row[2] - row[0]), float(row[3] - row[1])) for row in batch.xyxy)


def _contrast(frame: object) -> float:
    try:
        import cv2
        import numpy as np
    except ImportError:
        return 255.0
    if not isinstance(frame, np.ndarray) or frame.ndim < 2:
        return 255.0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.std())


def _clahe(frame: object) -> object:
    import cv2

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, channel_a, channel_b = cv2.split(lab)
    lifted = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lifted, channel_a, channel_b)), cv2.COLOR_LAB2BGR)


def _is_oom(exc: BaseException) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return "out of memory" in str(exc).lower()


def _empty_cuda() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
