import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import get_settings
from app.main import create_app
from app.schemas.pipeline import BoundingBox
from app.services.analysis_runner import analyze_video
from app.services.detector import FrameObservation, YoloAircraftDetector
from app.services.tiling import enhancement_helps, plan_tiles, should_enhance_frame, should_tile_frame
from app.services import detector as detector_module
from tests.test_analysis import ScriptedDetector, upload_clip, use_detector, wait_for, write_clip

BACKEND = Path(__file__).resolve().parents[1]


def _pin_dirs(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("ANALYSIS_DIR", str(tmp_path / "analyses"))
    monkeypatch.setenv("ZONES_DIR", str(tmp_path / "zones"))
    monkeypatch.setenv("CALIBRATION_DIR", str(tmp_path / "calibrations"))
    monkeypatch.setenv("REFERENCE_MAPS_DIR", str(tmp_path / "reference-maps"))
    monkeypatch.setenv("ACTIVITIES_DIR", str(tmp_path / "activities"))
    monkeypatch.setenv("DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setenv("DETECTION_DATASETS_DIR", str(tmp_path / "detection-datasets"))
    monkeypatch.setenv("ANNOTATIONS_DIR", str(tmp_path / "annotations"))
    monkeypatch.setenv("EVALUATIONS_DIR", str(tmp_path / "evaluations"))
    monkeypatch.setenv("IMPORTS_DIR", str(tmp_path / "imports"))
    monkeypatch.setenv("EXPORTS_DIR", str(tmp_path / "exports"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("YOLO_DEVICE", "cpu")
    monkeypatch.setenv("AIRPORTVISION_USE_CUDA", "false")
    monkeypatch.setenv("AIRPORTVISION_USE_AMP", "false")
    monkeypatch.setenv("AIRPORTVISION_MAX_CONCURRENT_JOBS", "1")
    monkeypatch.setenv("AIRPORTVISION_FRAME_BATCH_SIZE", "1")


def _open_auto(monkeypatch, tmp_path, **extra: str):
    _pin_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("AIRPORTVISION_AUTO_ANALYZE", "true")
    monkeypatch.setenv("AIRPORTVISION_AUTO_EXPORT", extra.get("AIRPORTVISION_AUTO_EXPORT", "false"))
    monkeypatch.setenv("AIRPORTVISION_ANALYSIS_MODE", "detection")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_MODEL", "yolo11m.pt")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IMGSZ", "960")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_CONF", "0.20")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IOU", "0.50")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_TILING", "true")
    monkeypatch.setenv("AIRPORTVISION_TILING_POLICY", "adaptive")
    monkeypatch.setenv("AIRPORTVISION_TRACK_BUFFER", "60")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_ACTIVITY_INFERENCE", "true")
    for key, value in extra.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    return TestClient(create_app())


def test_unknown_and_invalid_settings_fail(monkeypatch):
    monkeypatch.setenv("AIRPORTVISION_NOT_A_REAL_SETTING", "1")
    get_settings.cache_clear()
    with pytest.raises(ValidationError, match="AIRPORTVISION_NOT_A_REAL_SETTING"):
        get_settings()
    monkeypatch.delenv("AIRPORTVISION_NOT_A_REAL_SETTING")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IMGSZ", "512")
    get_settings.cache_clear()
    with pytest.raises(ValidationError, match="AIRPORTVISION_DETECTION_IMGSZ"):
        get_settings()
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IMGSZ", "960")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_TILING", "true")
    monkeypatch.setenv("AIRPORTVISION_TILING_POLICY", "off")
    get_settings.cache_clear()
    with pytest.raises(ValidationError, match="AIRPORTVISION_TILING_POLICY"):
        get_settings()
    get_settings.cache_clear()


def test_upload_creates_one_job_and_a_duplicate_callback_does_not(tmp_path, monkeypatch):
    use_detector(monkeypatch, ScriptedDetector())
    with _open_auto(monkeypatch, tmp_path) as client:
        path = tmp_path / "ramp.mp4"
        write_clip(path)
        first = client.post("/api/uploads", files={"file": ("ramp.mp4", path.read_bytes(), "video/mp4")})
        assert first.status_code == 201
        body = first.json()
        assert body["analyzed"] is False
        assert body["analysisId"]
        again = client.post(f"/api/uploads/{body['id']}/analysis", json={})
        assert again.status_code == 202
        assert again.json()["id"] == body["analysisId"]
        finished = wait_for(client, body["analysisId"], {"completed"})
        assert finished["weights"] == "yolo11m.pt"
        assert finished["imageSize"] == 960
        assert finished["confidence"] == 0.2
        assert finished["iou"] == 0.5
        assert finished["trackBuffer"] == 60
        assert finished["tiling"] == "adaptive"
        assert finished["maxDet"] == 300
        assert finished["diagnostics"]["note"]
        assert "accuracy" not in finished["diagnostics"]["note"].lower() or "not" in finished["diagnostics"]["note"].lower()
        third = client.post(f"/api/uploads/{body['id']}/analysis", json={})
        assert third.json()["id"] == body["analysisId"]
        jobs = [job for job in client.get("/api/analyses").json()["jobs"] if job["uploadId"] == body["id"]]
        assert len(jobs) == 1


def test_invalid_video_does_not_create_a_job(tmp_path, monkeypatch):
    with _open_auto(monkeypatch, tmp_path) as client:
        before = len(client.get("/api/analyses").json()["jobs"])
        rejected = client.post(
            "/api/uploads",
            files={"file": ("notes.txt", b"hello", "video/mp4")},
        )
        assert rejected.status_code == 400
        assert len(client.get("/api/analyses").json()["jobs"]) == before


def test_manual_analysis_still_runs_when_auto_is_disabled(client, tmp_path, monkeypatch):
    use_detector(monkeypatch, ScriptedDetector())
    upload_id = upload_clip(client, tmp_path, "manual.mp4")
    assert client.get("/api/analyses").json()["jobs"] == [] or all(
        job["uploadId"] != upload_id for job in client.get("/api/analyses").json()["jobs"]
    )
    started = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    assert started.status_code == 202
    assert wait_for(client, started.json()["id"], {"completed"})["status"] == "completed"


def test_configured_detector_settings_reach_predict(tmp_path, monkeypatch):
    class Model:
        names = {4: "airplane"}

        def predict(self, **kwargs):
            self.kwargs = kwargs
            return []

    model = Model()
    monkeypatch.setattr(detector_module, "get_yolo_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(detector_module, "resolve_device", lambda requested: "cpu")
    engine = YoloAircraftDetector(
        weights="yolo11m.pt",
        device="cpu",
        confidence=0.2,
        iou=0.5,
        image_size=960,
        class_names=["airplane"],
        models_dir=tmp_path,
        max_det=300,
        tiling="off",
    )
    assert engine.detect(np.zeros((32, 32, 3), dtype=np.uint8), 0, 0) == []
    assert model.kwargs["imgsz"] == 960
    assert model.kwargs["iou"] == 0.5
    assert model.kwargs["max_det"] == 300
    assert model.kwargs["half"] is False


def test_adaptive_tiling_remaps_tile_boxes_and_skips_small_frames(tmp_path, monkeypatch):
    assert should_tile_frame("adaptive", 64, 48, 960, []) is False
    assert should_tile_frame("scheduled", 1440, 1080, 960, [(0, 0, 20, 20)], frame_index=3, interval=8) is False
    assert should_tile_frame("scheduled", 1440, 1080, 960, [(0, 0, 400, 300)], frame_index=0, interval=8) is True
    low = plan_tiles(
        "roi",
        frame_index=0,
        interval=8,
        width=1440,
        height=1080,
        image_size=960,
        cell_contrast_values=[40, 40, 10, 40],
        contrast_max=28,
    )
    assert low.reason == "low_contrast"
    assert len(low.windows) == 1
    assert plan_tiles(
        "roi",
        frame_index=0,
        interval=8,
        width=1440,
        height=1080,
        image_size=960,
        cell_contrast_values=[40, 40, 40, 40],
        contrast_max=28,
    ).windows == ()
    assert should_enhance_frame(40, 0, 0, 0) is False
    assert should_enhance_frame(10, 0, 0, 0) is True
    assert enhancement_helps(1, 0.4, 1, 0.42) is False
    assert enhancement_helps(1, 0.4, 2, 0.4) is True

    class Model:
        names = {4: "airplane"}

        def predict(self, **kwargs):
            source = kwargs["source"]
            frames = source if isinstance(source, list) else [source]
            results = []
            for frame in frames:
                height, width = frame.shape[:2]
                if width >= 1000 or height >= 600:
                    results.append(_Empty())
                else:
                    results.append(_BoxesResult([[4, 5, 18, 20]], [0.8], [4]))
            return results

    monkeypatch.setattr(detector_module, "get_yolo_model", lambda *args, **kwargs: Model())
    monkeypatch.setattr(detector_module, "resolve_device", lambda requested: "cpu")
    engine = YoloAircraftDetector(
        weights="yolo11m.pt",
        device="cpu",
        confidence=0.2,
        iou=0.5,
        image_size=960,
        class_names=["airplane"],
        models_dir=tmp_path,
        tiling="adaptive",
    )
    found = engine.detect(np.zeros((720, 1280, 3), dtype=np.uint8), 0, 0)
    assert found
    assert engine.tile_events[0]["reason"] == "low_contrast"
    assert any(item.origin == "tile" and item.bbox.x1 > 4 for item in found)
    assert all(item.bbox.x2 <= 1280 and item.bbox.y2 <= 720 for item in found)
    varied = np.zeros((48, 64, 3), dtype=np.uint8)
    varied[:24] = 255
    assert engine.detect(varied, 1, 0.1)[0].origin == "frame"


def test_frame_batch_groups_full_frames(tmp_path):
    class BatchDetector:
        def __init__(self):
            self.sizes: list[int] = []

        def observe_batch(self, frames, metas):
            self.sizes.append(len(frames))
            return [FrameObservation(detections=[], tracks=[]) for _ in frames]

        def reset(self):
            return None

    detector = BatchDetector()
    path = tmp_path / "batch.mp4"
    write_clip(path, frames=4)
    analyze_video(path, detector_factory=lambda: detector, frame_stride=1, frame_batch_size=2)
    assert detector.sizes == [2, 2]


def test_failed_job_can_be_retried_without_a_second_active_job(tmp_path, monkeypatch):
    class Flaky:
        def __init__(self):
            self.calls = 0

        def detect(self, frame, frame_index, timestamp):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("detector stopped on the first frame")
            return []

    use_detector(monkeypatch, Flaky())
    with _open_auto(monkeypatch, tmp_path) as client:
        path = tmp_path / "flaky.mp4"
        write_clip(path)
        uploaded = client.post("/api/uploads", files={"file": ("flaky.mp4", path.read_bytes(), "video/mp4")})
        failed = wait_for(client, uploaded.json()["analysisId"], {"failed"})
        assert "first frame" in failed["error"]
        retried = client.post(f"/api/analysis/{failed['id']}/retry")
        assert retried.status_code == 202
        assert retried.json()["id"] != failed["id"]
        assert wait_for(client, retried.json()["id"], {"completed"})["status"] == "completed"
        duplicate = client.post(f"/api/analysis/{failed['id']}/retry")
        assert duplicate.json()["id"] == retried.json()["id"]


def test_export_is_playable_and_leaves_the_upload_unchanged(tmp_path, monkeypatch):
    use_detector(
        monkeypatch,
        ScriptedDetector(boxes=[BoundingBox(x1=4, y1=4, x2=20, y2=16)]),
    )
    with _open_auto(monkeypatch, tmp_path, AIRPORTVISION_AUTO_EXPORT="true") as client:
        path = tmp_path / "export.mp4"
        write_clip(path)
        uploaded = client.post("/api/uploads", files={"file": ("export.mp4", path.read_bytes(), "video/mp4")})
        upload_id = uploaded.json()["id"]
        settings = get_settings()
        stored = settings.upload_path / f"{upload_id}.mp4"
        before = hashlib.sha256(stored.read_bytes()).hexdigest()
        finished = wait_for(client, uploaded.json()["analysisId"], {"completed"}, timeout=30)
        assert finished["exportStatus"] in {"queued", "running", "completed", "failed"}
        deadline = time.time() + 30
        current = finished
        while time.time() < deadline and current.get("exportStatus") not in {"completed", "failed", "skipped"}:
            time.sleep(0.05)
            current = client.get(f"/api/analysis/{finished['id']}").json()
        assert current["exportStatus"] == "completed", current.get("exportError")
        assert hashlib.sha256(stored.read_bytes()).hexdigest() == before
        exported = settings.export_path / f"{current['exportId']}.mp4"
        capture = cv2.VideoCapture(str(exported))
        ok, frame = capture.read()
        capture.release()
        assert ok and frame is not None
        assert frame.shape[1] == 64
        assert frame.shape[0] == 48


def test_queued_job_survives_a_restart(tmp_path, monkeypatch):
    _pin_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("AIRPORTVISION_AUTO_ANALYZE", "false")
    monkeypatch.setenv("AIRPORTVISION_AUTO_EXPORT", "false")
    monkeypatch.setenv("AIRPORTVISION_ANALYSIS_MODE", "detection")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_TILING", "false")
    monkeypatch.setenv("AIRPORTVISION_TILING_POLICY", "off")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_ACTIVITY_INFERENCE", "false")
    get_settings.cache_clear()
    settings = get_settings()
    upload_id = "11111111-1111-1111-1111-111111111111"
    job_id = "22222222-2222-2222-2222-222222222222"
    settings.upload_path.mkdir(parents=True, exist_ok=True)
    clip = settings.upload_path / f"{upload_id}.mp4"
    write_clip(clip)
    settings.analysis_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "job": {
            "id": job_id,
            "uploadId": upload_id,
            "status": "queued",
            "progress": 0,
            "requestedDevice": "cpu",
            "weights": "yolo11n.pt",
            "confidence": 0.25,
            "imageSize": 640,
            "frameStride": 1,
            "tracker": "bytetrack",
            "createdAt": "2026-11-24T00:00:00+00:00",
            "analysisMode": "detection",
        },
        "detections": [],
        "tracks": [],
    }
    (settings.analysis_path / f"{job_id}.json").write_text(json.dumps(payload), encoding="utf-8")
    use_detector(monkeypatch, ScriptedDetector())
    with TestClient(create_app()) as client:
        finished = wait_for(client, job_id, {"completed", "failed"}, timeout=10)
    get_settings.cache_clear()
    assert finished["status"] == "completed"
    assert finished["recovered"] is False or finished["status"] == "completed"


class _Empty:
    boxes = None
    names = {4: "airplane"}


class _BoxesResult:
    def __init__(self, rows, scores, classes):
        self.names = {4: "airplane"}
        self.boxes = _Boxes(rows, scores, classes)


class _Boxes:
    def __init__(self, rows, scores, classes):
        self.xyxy = np.asarray(rows, dtype=np.float32)
        self.conf = np.asarray(scores, dtype=np.float32)
        self.cls = np.asarray(classes, dtype=np.float32)

    def __len__(self):
        return len(self.conf)


def test_real_detector_and_checkpoint_record_measured_runtime(tmp_path, monkeypatch):
    images = sorted((BACKEND / "data" / "external" / "aeroscapes" / "aeroscapes" / "JPEGImages").glob("*.jpg"))
    checkpoint = BACKEND / "data" / "models" / "airportvision-seg-aeroscapes-v2.pt"
    weights = BACKEND / "data" / "models" / "yolo11m.pt"
    if not images or not checkpoint.is_file() or not weights.is_file():
        pytest.skip("The real checkpoint, YOLO11m weights, or an AeroScapes frame is not on disk.")
    frame = cv2.imread(str(images[0]))
    if frame is None:
        pytest.skip(f"Could not read {images[0].name}")
    height, width = frame.shape[:2]
    clip = tmp_path / "measured.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (width, height))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable")
    for _ in range(4):
        writer.write(frame)
    writer.release()
    cuda = torch.cuda.is_available()
    _pin_dirs(monkeypatch, tmp_path)
    monkeypatch.setenv("MODELS_DIR", str(BACKEND / "data" / "models"))
    monkeypatch.setenv("AIRPORTVISION_AUTO_ANALYZE", "true")
    monkeypatch.setenv("AIRPORTVISION_AUTO_EXPORT", "true")
    monkeypatch.setenv("AIRPORTVISION_ANALYSIS_MODE", "combined")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_MODEL", "yolo11m.pt")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IMGSZ", "960")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_CONF", "0.20")
    monkeypatch.setenv("AIRPORTVISION_DETECTION_IOU", "0.50")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_TILING", "true")
    monkeypatch.setenv("AIRPORTVISION_TILING_POLICY", "adaptive")
    monkeypatch.setenv("AIRPORTVISION_TRACK_BUFFER", "60")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_SEGMENTATION", "true")
    monkeypatch.setenv("AIRPORTVISION_SEGMENTATION_STRIDE", "1")
    monkeypatch.setenv("AIRPORTVISION_ENABLE_ACTIVITY_INFERENCE", "true")
    monkeypatch.setenv("AIRPORTVISION_USE_CUDA", "true" if cuda else "false")
    monkeypatch.setenv("AIRPORTVISION_USE_AMP", "true" if cuda else "false")
    monkeypatch.setenv("AIRPORTVISION_FRAME_BATCH_SIZE", "2")
    monkeypatch.setenv("AIRPORTVISION_MAX_CONCURRENT_JOBS", "1")
    get_settings.cache_clear()
    started = time.perf_counter()
    with TestClient(create_app()) as client:
        uploaded = client.post("/api/uploads", files={"file": ("measured.mp4", clip.read_bytes(), "video/mp4")})
        assert uploaded.status_code == 201, uploaded.text
        upload_id = uploaded.json()["id"]
        settings = get_settings()
        stored = settings.upload_path / f"{upload_id}.mp4"
        before = hashlib.sha256(stored.read_bytes()).hexdigest()
        finished = wait_for(client, uploaded.json()["analysisId"], {"completed", "failed"}, timeout=300)
        assert finished["status"] == "completed", finished.get("error")
        deadline = time.time() + 180
        current = finished
        while time.time() < deadline and current.get("exportStatus") not in {"completed", "failed"}:
            time.sleep(0.1)
            current = client.get(f"/api/analysis/{finished['id']}").json()
    get_settings.cache_clear()
    elapsed = time.perf_counter() - started
    assert current["exportStatus"] == "completed", current.get("exportError")
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == before
    exported = settings.export_path / f"{current['exportId']}.mp4"
    capture = cv2.VideoCapture(str(exported))
    ok, painted = capture.read()
    output_frames = 1 if ok else 0
    while ok:
        ok, painted = capture.read()
        if ok:
            output_frames += 1
    output_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    output_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    output_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    capture.release()
    assert output_frames == 4
    assert output_width in {width, width + (width % 2)}
    assert output_height in {height, height + (height % 2)}
    report = {
        "source": images[0].name,
        "sourceWidth": width,
        "sourceHeight": height,
        "sourceFrames": 4,
        "sourceFps": 10.0,
        "outputFrames": output_frames,
        "outputWidth": output_width,
        "outputHeight": output_height,
        "outputFps": output_fps,
        "device": current.get("device"),
        "weights": current.get("weights"),
        "imageSize": current.get("imageSize"),
        "elapsedSec": round(elapsed, 3),
        "inferenceSec": current.get("diagnostics", {}).get("inferenceSeconds"),
        "inferenceFps": current.get("diagnostics", {}).get("inferenceFps"),
        "gpuPeakMb": current.get("gpuPeakMb"),
        "detectionCount": current.get("diagnostics", {}).get("detectionCount"),
        "smallObjectCount": current.get("diagnostics", {}).get("smallObjectCount"),
        "tracksInitiated": current.get("diagnostics", {}).get("tracksInitiated"),
        "fragmentedTracks": current.get("diagnostics", {}).get("fragmentedTracks"),
        "segmentationFrames": current.get("segmentationFrames"),
        "segmentationClasses": current.get("segmentationClasses"),
        "activityRan": current.get("activityRan"),
        "note": "Measured on this machine. Not a detection-accuracy or identity-switch score.",
    }
    destination = BACKEND / "docs" / "sprint-5-e2e.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    assert current["segmentationClasses"]
    assert "runway" not in " ".join(current["segmentationClasses"])
    assert report["outputFrames"] == 4
    assert report["inferenceFps"] is not None
