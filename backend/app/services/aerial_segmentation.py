"""AirportVision-Seg v2 inference for uploaded video.

The class order and 512 input match the AeroScapes training run. These labels are
not runway, apron, terminal, or aircraft-type classes.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from app.research.segmentation.infer import load_segmenter

CHECKPOINT_NAME = "airportvision-seg-aeroscapes-v2.pt"
INPUT_SIZE = 512
AEROSCAPES_CLASSES = (
    "background",
    "person",
    "bike",
    "car",
    "drone",
    "boat",
    "animal",
    "obstacle",
    "construction",
    "vegetation",
    "road",
    "sky",
)
PALETTE_RGB = np.array(
    [
        (0, 0, 0),
        (220, 20, 60),
        (0, 0, 142),
        (0, 0, 230),
        (119, 11, 32),
        (0, 80, 100),
        (0, 0, 70),
        (250, 170, 30),
        (102, 102, 156),
        (107, 142, 35),
        (128, 64, 128),
        (70, 130, 180),
    ],
    dtype=np.uint8,
)
PALETTE_BGR = PALETTE_RGB[:, ::-1].copy()
LEGEND_NOTE = "AeroScapes classes. Not runway, apron, or terminal."
_MODELS: dict[tuple[str, str], torch.nn.Module] = {}
_LOCK = threading.Lock()


@dataclass(frozen=True)
class SegmentationMap:
    frame_index: int
    timestamp_sec: float
    labels: np.ndarray
    confidence: np.ndarray
    mean_confidence: float


def checkpoint_file(models_dir: Path) -> Path:
    path = models_dir / CHECKPOINT_NAME
    if not path.is_file():
        raise RuntimeError(f"AirportVision-Seg v2 checkpoint is missing: {path}")
    return path


def resolve_segmentation_checkpoint(settings: object) -> Path:
    """Use the configured v2 checkpoint, then the models directory copy."""
    configured = Path(str(getattr(settings, "airportvision_segmentation_model")))
    if not configured.is_absolute():
        from app.config import BACKEND_ROOT

        configured = (BACKEND_ROOT / configured).resolve()
    if configured.is_file():
        return configured
    named = Path(getattr(settings, "models_path")) / configured.name
    if named.is_file():
        return named
    return checkpoint_file(Path(getattr(settings, "models_path")))


def resolve_torch_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for segmentation, but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cached_segmenter(checkpoint: Path, device: torch.device) -> torch.nn.Module:
    key = (str(checkpoint.resolve()), str(device))
    with _LOCK:
        model = _MODELS.get(key)
        if model is None:
            model = load_segmenter(checkpoint, len(AEROSCAPES_CLASSES), device)
            model.eval()
            _MODELS[key] = model
        return model


class AerialSegmenter:
    """One loaded v2 network. Frames are resized the same way as training."""

    def __init__(self, checkpoint: Path, device: str = "auto", batch_size: int = 2) -> None:
        if not checkpoint.is_file():
            raise RuntimeError(f"AirportVision-Seg v2 checkpoint is missing: {checkpoint}")
        self.checkpoint = checkpoint
        self.device = resolve_torch_device(device)
        self.batch_size = max(1, batch_size)
        self.model = cached_segmenter(self.checkpoint, self.device)
        self.seconds = 0.0
        self.frames = 0
        self.confidence_sum = 0.0
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    @property
    def device_name(self) -> str:
        return str(self.device)

    @property
    def frames_per_second(self) -> float | None:
        if self.seconds <= 0 or self.frames == 0:
            return None
        return self.frames / self.seconds

    @property
    def mean_confidence(self) -> float | None:
        if self.frames == 0:
            return None
        return self.confidence_sum / self.frames

    @property
    def gpu_peak_mb(self) -> float | None:
        if self.device.type != "cuda":
            return None
        return float(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024))

    def segment_batch(self, frames: list[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray, float]]:
        if not frames:
            return []
        if any(frame.shape != frames[0].shape for frame in frames):
            outputs = []
            for frame in frames:
                outputs.extend(self.segment_batch([frame]))
            return outputs
        import time

        clock = time.perf_counter()
        tensors = []
        for frame in frames:
            rgb = np.ascontiguousarray(frame[:, :, ::-1])
            tensors.append(torch.from_numpy(rgb).permute(2, 0, 1))
        batch = torch.stack(tensors).float().div(255.0)
        batch = F.interpolate(batch, size=(INPUT_SIZE, INPUT_SIZE), mode="bilinear", align_corners=False)
        batch = batch.to(self.device, non_blocking=self.device.type == "cuda")
        amp = self.device.type == "cuda"
        with torch.inference_mode():
            with torch.amp.autocast(device_type=self.device.type, enabled=amp):
                logits = self.model(batch)
            probabilities = torch.softmax(logits.float(), dim=1)
            confidence, prediction = probabilities.max(dim=1)
        prediction = prediction.to(dtype=torch.float32, device="cpu")
        confidence = confidence.to(dtype=torch.float32, device="cpu")
        elapsed = time.perf_counter() - clock
        self.seconds += elapsed
        self.frames += len(frames)
        outputs: list[tuple[np.ndarray, np.ndarray, float]] = []
        for index in range(len(frames)):
            labels = prediction[index].round().to(dtype=torch.uint8).numpy()
            scores = confidence[index].clamp(0, 1).numpy()
            mean = float(scores.mean())
            self.confidence_sum += mean
            outputs.append((labels, np.clip(np.round(scores * 255.0), 0, 255).astype(np.uint8), mean))
        return outputs


def mask_directory(analysis_dir: Path, job_id: str) -> Path:
    return analysis_dir / job_id


def write_mask(directory: Path, item: SegmentationMap) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{item.frame_index:06d}"
    if not cv2.imwrite(str(directory / f"{stem}.png"), item.labels):
        raise RuntimeError(f"Could not write the segmentation mask for frame {item.frame_index}.")
    if not cv2.imwrite(str(directory / f"{stem}.conf.png"), item.confidence):
        raise RuntimeError(f"Could not write the segmentation confidence for frame {item.frame_index}.")


def write_index(directory: Path, rows: list[dict[str, object]], checkpoint: str) -> None:
    payload = {
        "checkpoint": checkpoint,
        "inputSize": INPUT_SIZE,
        "classes": [
            {"id": index, "name": name, "color": f"#{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}"}
            for index, (name, color) in enumerate(zip(AEROSCAPES_CLASSES, PALETTE_RGB, strict=True))
        ],
        "note": LEGEND_NOTE,
        "frames": rows,
    }
    target = directory / "index.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)


def read_index(directory: Path) -> dict[str, object] | None:
    path = directory / "index.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_mask(directory: Path, frame_index: int) -> tuple[np.ndarray, np.ndarray]:
    stem = f"{frame_index:06d}"
    labels = cv2.imread(str(directory / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
    confidence = cv2.imread(str(directory / f"{stem}.conf.png"), cv2.IMREAD_UNCHANGED)
    if labels is None or confidence is None:
        raise RuntimeError(f"Segmentation frame {frame_index} is missing.")
    if labels.ndim == 3:
        labels = labels[:, :, 0]
    if confidence.ndim == 3:
        confidence = confidence[:, :, 0]
    return labels, confidence


def blend_segmentation(frame: np.ndarray, labels: np.ndarray, confidence: np.ndarray, opacity: float) -> None:
    height, width = frame.shape[:2]
    if labels.shape[:2] != (height, width):
        labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_NEAREST)
    color = PALETTE_BGR[np.clip(labels, 0, len(PALETTE_BGR) - 1)].astype(np.float32)
    base = frame.astype(np.float32)
    alpha = confidence.astype(np.float32)
    alpha *= np.float32(float(opacity) / 255.0)
    alpha = alpha[..., None]
    base *= 1.0 - alpha
    base += color * alpha
    frame[:] = base.astype(np.uint8)


def legend_swatch_origin(class_index: int) -> tuple[int, int]:
    return (12, 36 + class_index * 16)


def draw_aeroscapes_legend(frame: np.ndarray) -> None:
    height, width = frame.shape[:2]
    panel_width = min(width - 8, 360)
    panel_height = min(height - 8, 40 + 16 * len(AEROSCAPES_CLASSES))
    if panel_width < 40 or panel_height < 20:
        return
    cv2.rectangle(frame, (4, 4), (4 + panel_width, 4 + panel_height), (16, 16, 16), cv2.FILLED)
    cv2.putText(frame, "AeroScapes", (12, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, "Not runway, apron, or terminal", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1, cv2.LINE_AA)
    for index, name in enumerate(AEROSCAPES_CLASSES):
        origin_x, origin_y = legend_swatch_origin(index)
        if origin_y + 10 >= height:
            break
        color = tuple(int(value) for value in PALETTE_BGR[index])
        cv2.rectangle(frame, (origin_x, origin_y), (origin_x + 10, origin_y + 10), color, cv2.FILLED)
        cv2.putText(
            frame,
            name,
            (origin_x + 16, origin_y + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )


def color_png(labels: np.ndarray, confidence: np.ndarray) -> bytes:
    safe = np.clip(labels, 0, len(PALETTE_BGR) - 1)
    color = PALETTE_BGR[safe]
    bgra = np.dstack([color, confidence])
    ok, encoded = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError("The segmentation overlay could not be encoded.")
    return encoded.tobytes()
