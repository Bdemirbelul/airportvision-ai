import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from app.config import get_settings
from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import BoundingBox
from app.services.aerial_segmentation import (
    AEROSCAPES_CLASSES,
    INPUT_SIZE,
    PALETTE_BGR,
    AerialSegmenter,
    cached_segmenter,
    legend_swatch_origin,
)
from app.services.analysis_runner import analyze_video
from app.services.annotated_export import track_color
from app.services.detector import FrameObservation
from tests.test_analysis import ScriptedDetector, use_detector, wait_for

BACKEND = Path(__file__).resolve().parents[1]
CHECKPOINT = BACKEND / "data" / "models" / "airportvision-seg-aeroscapes-v2.pt"
TRAINING_CONFIG = BACKEND / "data" / "research-experiments" / "aeroscapes-avseg-v2" / "training-config.json"


def _real_frame() -> np.ndarray:
    images = sorted((BACKEND / "data" / "external" / "aeroscapes" / "aeroscapes" / "JPEGImages").glob("*.jpg"))
    if not images:
        pytest.fail("AeroScapes JPEGImages were not found.")
    frame = cv2.imread(str(images[0]))
    if frame is None:
        pytest.fail(f"Could not read {images[0].name}.")
    return frame


def test_v2_checkpoint_loads_once_and_segments_a_real_frame(tmp_path):
    assert CHECKPOINT.is_file()
    config = json.loads(TRAINING_CONFIG.read_text(encoding="utf-8"))
    assert tuple(config["classNames"]) == AEROSCAPES_CLASSES
    assert config["imageSize"] == INPUT_SIZE
    segmenter = AerialSegmenter(CHECKPOINT, device="cuda" if torch.cuda.is_available() else "cpu", batch_size=2)
    again = AerialSegmenter(CHECKPOINT, device=segmenter.device_name, batch_size=2)
    assert again.model is segmenter.model
    assert cached_segmenter(CHECKPOINT, segmenter.device) is segmenter.model
    labels, confidence, mean = segmenter.segment_batch([_real_frame()])[0]
    values = set(int(value) for value in np.unique(labels))

    assert labels.shape == (INPUT_SIZE, INPUT_SIZE)
    assert confidence.shape == labels.shape
    assert values <= set(range(12))
    assert values
    assert 0 < mean <= 1
    report = {
        "checkpoint": str(CHECKPOINT),
        "experiment": "avseg-v2",
        "parameters": config["parameterCount"],
        "device": segmenter.device_name,
        "amp": segmenter.device.type == "cuda",
        "frames": segmenter.frames,
        "seconds": segmenter.seconds,
        "framesPerSecond": segmenter.frames_per_second,
        "meanConfidence": segmenter.mean_confidence,
        "gpuPeakMb": segmenter.gpu_peak_mb,
        "inputSize": INPUT_SIZE,
        "classes": list(AEROSCAPES_CLASSES),
    }
    destination = BACKEND / "data" / "research-experiments" / "aeroscapes-avseg-v2" / "inference-benchmark.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    if torch.cuda.is_available():
        assert report["device"] == "cuda"
        assert report["gpuPeakMb"] > 0
        assert report["framesPerSecond"] > 0


def test_real_video_export_keeps_duration_legend_and_track_boxes(client, tmp_path, monkeypatch):
    frame = _real_frame()
    height, width = frame.shape[:2]
    clip = tmp_path / "aerial.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable")
    for _ in range(4):
        writer.write(frame)
    writer.release()
    response = client.post("/api/uploads", files={"file": ("aerial.mp4", clip.read_bytes(), "video/mp4")})
    assert response.status_code == 201
    upload_id = response.json()["id"]
    settings = get_settings()
    shutil.copyfile(CHECKPOINT, settings.models_path / CHECKPOINT.name)
    upload_path = settings.upload_path / f"{upload_id}.mp4"
    before = hashlib.sha256(upload_path.read_bytes()).hexdigest()

    class Marked(ScriptedDetector):
        def observe(self, image, frame_index, timestamp):
            return FrameObservation(
                detections=[],
                tracks=[
                    TrackObservation(
                        track_id="7",
                        frame_index=frame_index,
                        timestamp_sec=timestamp,
                        bbox=BoundingBox(x1=width - 180, y1=height - 140, x2=width - 40, y2=height - 40),
                        confidence=0.77,
                        class_name="airplane",
                        source="tracker",
                    )
                ],
            )

    use_detector(monkeypatch, Marked())
    started = client.post(
        f"/api/uploads/{upload_id}/analysis",
        json={"analysisMode": "combined", "segmentationStride": 1, "segmentationBatchSize": 2, "device": "cuda" if torch.cuda.is_available() else "cpu"},
    )
    assert started.status_code == 202, started.text
    finished = wait_for(client, started.json()["id"], {"completed", "failed"}, timeout=180)
    assert finished["status"] == "completed", finished.get("error")
    assert finished["segmentationFrames"] == 4
    assert finished["segmentationClasses"] == list(AEROSCAPES_CLASSES)
    assert finished["frameWidth"] == width
    assert finished["frameHeight"] == height
    assert "runway" not in " ".join(finished["segmentationClasses"])
    if torch.cuda.is_available():
        assert finished["gpuPeakMb"] > 0
        assert finished["segmentationFramesPerSecond"] > 0

    exported = client.post(f"/api/analysis/{finished['id']}/export", json={"mode": "combined", "opacity": 0.55})
    assert exported.status_code == 202, exported.text
    export_id = exported.json()["id"]
    deadline = __import__("time").time() + 180
    body = None
    while __import__("time").time() < deadline:
        body = client.get(f"/api/exports/{export_id}").json()
        if body["status"] in {"completed", "failed"}:
            break
        __import__("time").sleep(0.05)
    assert body is not None and body["status"] == "completed", body
    assert body["width"] == width
    assert body["height"] == height
    assert body["frameCount"] == 4
    assert body["fps"] == pytest.approx(10.0, abs=0.05)
    assert hashlib.sha256(upload_path.read_bytes()).hexdigest() == before

    rendered = cv2.VideoCapture(str(settings.export_path / f"{export_id}.mp4"))
    ok, painted = rendered.read()
    rendered.release()
    assert ok and painted is not None
    assert painted.shape[1] == width and painted.shape[0] == height
    swatch_x, swatch_y = legend_swatch_origin(1)
    swatch = painted[swatch_y + 4, swatch_x + 4].astype(int)
    person = PALETTE_BGR[1].astype(int)
    assert abs(int(swatch[0]) - int(person[0])) < 40
    assert int(swatch[2]) > 160
    expected = np.array(track_color("7"), dtype=int)
    edge_y = height - 140
    edge_x = width - 180
    strip = painted[edge_y : edge_y + 3, edge_x : edge_x + 30].astype(int)
    distance = np.abs(strip - expected).sum(axis=2)
    assert int(distance.min()) < 120
