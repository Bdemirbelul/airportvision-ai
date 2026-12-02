"""Measure the local YOLO11m checkpoint and write the frozen baseline record.

Run once from the backend directory:

    .\\.venv\\Scripts\\python -m app.research.detection.measure_baseline

This does not train and does not change the production runtime.
"""

from __future__ import annotations

import importlib.metadata
import time

import numpy as np
import torch
from ultralytics import YOLO

from app.config import get_settings
from app.research.detection.baseline import (
    BASELINE_ID,
    CONFIDENCE,
    IMAGE_SIZE,
    MAX_DETECTIONS,
    NMS_IOU,
    WEIGHTS_NAME,
    checkpoint_identity,
    write_measurement,
)


def _version(*names: str) -> str:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "not-installed"


def main() -> None:
    settings = get_settings()
    identity = checkpoint_identity(settings)
    if not identity["present"]:
        raise SystemExit(f"Missing checkpoint: {identity['path']}")
    model = YOLO(str(settings.models_path / WEIGHTS_NAME))
    parameters = sum(parameter.numel() for parameter in model.model.parameters())
    cuda = torch.cuda.is_available()
    device = 0 if cuda else "cpu"
    name = torch.cuda.get_device_name(0) if cuda else "cpu"
    image = np.zeros((1080, 1440, 3), dtype=np.uint8)
    predict = {
        "imgsz": IMAGE_SIZE,
        "conf": CONFIDENCE,
        "iou": NMS_IOU,
        "max_det": MAX_DETECTIONS,
        "device": device,
        "half": cuda,
        "verbose": False,
    }
    model.predict(image, **predict)
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    repeats = 10
    started = time.perf_counter()
    for _ in range(repeats):
        model.predict(image, **predict)
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    memory = torch.cuda.max_memory_allocated() if cuda else None
    payload = {
        "baselineId": BASELINE_ID,
        "customTrained": False,
        "role": "research-baseline-and-current-production-detector",
        "architecture": "Ultralytics YOLO11m",
        "weights": WEIGHTS_NAME,
        "sha256": identity["sha256"],
        "bytes": identity["bytes"],
        "parameters": parameters,
        "imageSize": IMAGE_SIZE,
        "confidence": CONFIDENCE,
        "nmsIou": NMS_IOU,
        "maxDetections": MAX_DETECTIONS,
        "device": name,
        "cuda": cuda,
        "precision": "fp16-amp" if cuda else "fp32",
        "measurement": {
            "input": "1440x1080 zeros",
            "warmup": 1,
            "repeats": repeats,
            "elapsedSec": elapsed,
            "meanLatencySec": elapsed / repeats,
            "framesPerSec": repeats / elapsed if elapsed else None,
            "peakGpuBytes": memory,
            "scope": "single-image YOLO predict, not the full video pipeline",
        },
        "dependencies": {
            "torch": _version("torch"),
            "torchvision": _version("torchvision"),
            "ultralytics": _version("ultralytics"),
            "opencv": _version("opencv-python-headless", "opencv-python"),
        },
    }
    path = write_measurement(payload)
    print(path)


if __name__ == "__main__":
    main()
