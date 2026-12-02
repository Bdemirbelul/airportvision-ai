import hashlib
import subprocess
import time

import numpy as np
import pytest

from app.config import get_settings
from app.schemas.pipeline import BoundingBox, Detection
from app.services.annotated_export import ffmpeg_executable
from app.schemas.analysis import TrackObservation
from tests.test_analysis import ScriptedDetector, upload_clip, use_detector, wait_for, write_clip


def test_export_draws_each_mode_on_its_frame_and_leaves_sources_untouched(client, tmp_path, monkeypatch):
    from app.services.detector import FrameObservation

    upload_id = upload_clip(client, tmp_path, "export.mp4")
    settings = get_settings()
    upload_path = settings.upload_path / f"{upload_id}.mp4"
    annotation = settings.annotation_path / "kept.json"
    annotation.parent.mkdir(parents=True, exist_ok=True)
    annotation.write_text('{"kept": true}', encoding="utf-8")

    class Split(ScriptedDetector):
        def observe(self, frame, frame_index, timestamp):
            detections = []
            tracks = []
            if frame_index == 1:
                detections.append(
                    Detection(
                        frame_index=frame_index,
                        timestamp_sec=timestamp,
                        bbox=BoundingBox(x1=4, y1=6, x2=28, y2=24),
                        confidence=0.58,
                        class_name="airplane",
                        source="detector",
                    )
                )
            if frame_index == 2:
                tracks.append(
                    TrackObservation(
                        track_id="3",
                        frame_index=frame_index,
                        timestamp_sec=timestamp,
                        bbox=BoundingBox(x1=8, y1=8, x2=30, y2=26),
                        confidence=0.6,
                        class_name="airplane",
                        source="tracker",
                    )
                )
            return FrameObservation(detections=detections, tracks=tracks)

    use_detector(monkeypatch, Split())
    nano = _finish(client, upload_id, {"weights": "yolo11n.pt", "imageSize": 640, "confidence": 0.25, "frameStride": 1})
    medium = _finish(
        client,
        upload_id,
        {"weights": "yolo11m.pt", "imageSize": 960, "confidence": 0.25, "frameStride": 1},
    )
    assert nano["weights"] == "yolo11n.pt"
    assert medium["weights"] == "yolo11m.pt"
    analysis_paths = [settings.analysis_path / f"{item['id']}.json" for item in (nano, medium)]
    before = {
        "upload": hashlib.sha256(upload_path.read_bytes()).hexdigest(),
        "annotation": hashlib.sha256(annotation.read_bytes()).hexdigest(),
        "analyses": [hashlib.sha256(path.read_bytes()).hexdigest() for path in analysis_paths],
    }

    def forbid_yolo(settings, job):
        raise AssertionError("export must not run YOLO")

    monkeypatch.setattr("app.services.analysis_jobs.build_yolo_detector", forbid_yolo)
    detections = _export(client, medium["id"], "detections")
    tracks = _export(client, nano["id"], "tracks")
    assert detections["weights"] == "yolo11m.pt"
    assert tracks["weights"] == "yolo11n.pt"
    assert detections["width"] == 64
    assert detections["height"] == 48
    assert detections["fps"] == pytest.approx(10.0, abs=0.05)
    assert tracks["fps"] == pytest.approx(10.0, abs=0.05)
    assert detections["frameCount"] == 4
    assert detections["source"] == "stored-analysis"
    for exported, mode, colored_frame, blank_frame, colored in (
        (detections, "detections", 1, 2, _cyan),
        (tracks, "tracks", 2, 1, _gold),
    ):
        assert exported["mode"] == mode
        description = _ffprobe(settings.export_path / f"{exported['id']}.mp4")
        assert "h264" in description
        assert "yuv420p" in description
        painted = _decode_frame(settings.export_path / f"{exported['id']}.mp4", colored_frame)
        empty = _decode_frame(settings.export_path / f"{exported['id']}.mp4", blank_frame)
        assert painted.shape == (48, 64, 3)
        assert colored(painted) > 20
        assert colored(empty) < 5
    assert hashlib.sha256(upload_path.read_bytes()).hexdigest() == before["upload"]
    assert hashlib.sha256(annotation.read_bytes()).hexdigest() == before["annotation"]
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in analysis_paths] == before["analyses"]


def test_export_rejects_an_incomplete_job_and_an_unknown_mode(client, tmp_path, monkeypatch):
    upload_id = upload_clip(client, tmp_path, "reject.mp4")
    use_detector(monkeypatch, ScriptedDetector(error="weights failed"))
    started = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    failed = wait_for(client, started.json()["id"], {"failed"})
    rejected = client.post(f"/api/analysis/{failed['id']}/export", json={"mode": "tracks"})
    assert rejected.status_code == 409
    unknown = client.post(f"/api/analysis/{failed['id']}/export", json={"mode": "botsort"})
    assert unknown.status_code == 422


def _finish(client, upload_id: str, body: dict) -> dict:
    started = client.post(f"/api/uploads/{upload_id}/analysis", json=body)
    assert started.status_code == 202
    finished = wait_for(client, started.json()["id"], {"completed"}, timeout=30)
    assert finished["status"] == "completed"
    return finished


def _export(client, analysis_id: str, mode: str) -> dict:
    started = client.post(f"/api/analysis/{analysis_id}/export", json={"mode": mode})
    assert started.status_code == 202
    assert started.json()["status"] in {"queued", "running", "completed"}
    finished = _wait_export(client, started.json()["id"])
    assert finished["status"] == "completed", finished.get("error")
    downloaded = client.get(f"/api/exports/{finished['id']}/file")
    assert downloaded.status_code == 200
    assert downloaded.headers["content-type"].startswith("video/mp4")
    assert downloaded.content[4:8] == b"ftyp"
    assert finished["filename"] in (downloaded.headers.get("content-disposition") or "")
    return finished


def _wait_export(client, export_id: str, timeout: float = 30) -> dict:
    last = None
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/exports/{export_id}")
        assert response.status_code == 200
        last = response.json()
        if last["status"] in {"completed", "failed"}:
            return last
        time.sleep(0.05)
    raise AssertionError(last)


def _ffprobe(path) -> str:
    completed = subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-i", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stderr


def _decode_frame(path, index: int) -> np.ndarray:
    completed = subprocess.run(
        [
            ffmpeg_executable(),
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"select=eq(n\\,{index})",
            "-vframes",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or len(completed.stdout) != 64 * 48 * 3:
        raise AssertionError(completed.stderr.decode("utf-8", errors="replace"))
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(48, 64, 3)


def _cyan(frame: np.ndarray) -> int:
    return int(np.count_nonzero((frame[:, :, 0] > 180) & (frame[:, :, 1] > 150) & (frame[:, :, 2] < 140)))


def _gold(frame: np.ndarray) -> int:
    return int(np.count_nonzero((frame[:, :, 2] > 180) & (frame[:, :, 0] < 120) & (frame[:, :, 1] > 120)))
