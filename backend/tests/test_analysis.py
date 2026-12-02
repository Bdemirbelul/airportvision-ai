import threading
import time

import cv2
import numpy as np
import pytest

from app.schemas.pipeline import BoundingBox, Detection
from app.services.analysis_runner import analyze_video


def write_clip(path, frames: int = 4) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("OpenCV MP4 writer is unavailable")
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    data = path.read_bytes()
    if len(data) < 12 or data[4:8] != b"ftyp":
        pytest.skip("OpenCV did not write an ftyp MP4")


def wait_for(client, job_id: str, statuses: set[str], timeout: float = 5):
    last = None
    deadline = time.time() + timeout
    while time.time() < deadline:
        response = client.get(f"/api/analysis/{job_id}")
        assert response.status_code == 200
        last = response.json()
        if last["status"] in statuses:
            return last
        time.sleep(0.02)
    raise AssertionError(last)


def upload_clip(client, tmp_path, name: str = "ramp.mp4") -> str:
    path = tmp_path / name
    write_clip(path)
    response = client.post("/api/uploads", files={"file": (name, path.read_bytes(), "video/mp4")})
    assert response.status_code == 201
    body = response.json()
    assert body["analyzed"] is False
    assert "does not analyze" in body["message"]
    return body["id"]


class ScriptedDetector:
    def __init__(self, boxes=None, error: str | None = None, gate=None, bad_source: bool = False):
        self.boxes = [] if boxes is None else boxes
        self.error = error
        self.gate = gate
        self.bad_source = bad_source
        self.device = "cpu"
        self.weights = "yolo11n.pt"
        self.calls = 0

    def detect(self, frame, frame_index: int, timestamp_sec: float):
        self.calls += 1
        if self.gate is not None:
            self.gate(frame_index)
        if self.error:
            raise RuntimeError(self.error)
        if self.bad_source:
            return [
                Detection(
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    bbox=BoundingBox(x1=1, y1=1, x2=5, y2=5),
                    confidence=0.4,
                    class_name="airplane",
                    source="simulation",
                )
            ]
        return [
            Detection(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                bbox=box,
                confidence=0.81,
                class_name="airplane",
                class_id=4,
                source="detector",
            )
            for box in self.boxes
        ]


def use_detector(monkeypatch, detector: ScriptedDetector) -> None:
    monkeypatch.setattr(
        "app.services.analysis_jobs.build_yolo_detector",
        lambda settings, job: detector,
    )


def test_unreadable_video_fails_before_the_model_is_built(tmp_path):
    called = False

    def factory():
        nonlocal called
        called = True
        raise AssertionError("model should not be built")

    path = tmp_path / "broken.mp4"
    path.write_bytes(b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32)
    with pytest.raises(RuntimeError, match="No detections were created"):
        analyze_video(path, detector_factory=factory, frame_stride=1)
    assert called is False


def test_runner_samples_frames_and_keeps_detector_boxes(tmp_path):
    path = tmp_path / "clip.mp4"
    write_clip(path, frames=4)
    detector = ScriptedDetector(boxes=[BoundingBox(x1=4, y1=6, x2=20, y2=18)])
    found = analyze_video(path, detector_factory=lambda: detector, frame_stride=2).detections
    assert detector.calls == 2
    assert [item.frame_index for item in found] == [0, 2]
    assert found[0].bbox.x1 == 4
    assert found[0].timestamp_sec == 0
    assert found[1].timestamp_sec == pytest.approx(0.2)
    assert {item.source for item in found} == {"detector"}


def test_analysis_job_completes_with_real_coordinates_and_empty_follow_up(client, tmp_path, monkeypatch):
    upload_id = upload_clip(client, tmp_path)
    detector = ScriptedDetector(boxes=[BoundingBox(x1=4, y1=5, x2=22, y2=19)])
    use_detector(monkeypatch, detector)
    started = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1, "confidence": 0.4})
    assert started.status_code == 202
    job = started.json()
    assert job["source"] == "detector"
    assert job["status"] in {"queued", "running", "completed"}
    finished = wait_for(client, job["id"], {"completed"})
    assert finished["progress"] == 1
    assert finished["processedFrames"] == 4
    assert finished["framesRead"] == 4
    assert finished["device"] == "cpu"
    assert finished["error"] is None

    detections = client.get(f"/api/analysis/{job['id']}/detections")
    assert detections.status_code == 200
    body = detections.json()
    assert body["source"] == "detector"
    assert len(body["detections"]) == 4
    assert body["detections"][0]["bbox"] == {"x1": 4, "y1": 5, "x2": 22, "y2": 19}
    assert {item["source"] for item in body["detections"]} == {"detector"}
    assert "track" not in detections.text

    stats = client.get(f"/api/analysis/{job['id']}/statistics").json()
    assert stats["source"] == "detector"
    assert stats["detectionCount"] == 4
    assert stats["framesWithAircraft"] == 4
    assert stats["classCounts"] == {"airplane": 4}
    assert stats["maxConfidence"] == 0.81

    empty = ScriptedDetector()
    use_detector(monkeypatch, empty)
    again = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    assert again.status_code == 202
    assert again.json()["id"] != job["id"]
    second = wait_for(client, again.json()["id"], {"completed"})
    assert second["status"] == "completed"
    stats = client.get(f"/api/analysis/{second['id']}/statistics").json()
    assert stats["detectionCount"] == 0
    assert stats["classCounts"] == {}
    assert stats["maxConfidence"] is None


def test_invalid_upload_analysis_fails_without_inventing_detections(client, monkeypatch):
    uploaded = client.post("/api/uploads", files={"file": ("bad.mp4", b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64, "video/mp4")})
    assert uploaded.status_code == 201
    called = False

    def factory(settings, job):
        nonlocal called
        called = True
        raise AssertionError("invalid video should fail before the detector is built")

    monkeypatch.setattr("app.services.analysis_jobs.build_yolo_detector", factory)
    started = client.post(f"/api/uploads/{uploaded.json()['id']}/analysis", json={})
    assert started.status_code == 202
    failed = wait_for(client, started.json()["id"], {"failed"})
    assert "No detections were created" in failed["error"]
    assert called is False
    listed = client.get(f"/api/analysis/{started.json()['id']}/detections").json()
    assert listed["detections"] == []
    assert listed["source"] == "detector"


def test_inference_failure_is_recorded_and_the_capture_is_released(client, tmp_path, monkeypatch):
    upload_id = upload_clip(client, tmp_path, "locked.mp4")
    use_detector(monkeypatch, ScriptedDetector(error="weights failed"))
    started = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    failed = wait_for(client, started.json()["id"], {"failed"})
    assert failed["error"] == "weights failed"
    assert client.get(f"/api/analysis/{failed['id']}/detections").json()["detections"] == []

    use_detector(monkeypatch, ScriptedDetector())
    retry = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    assert retry.json()["id"] != failed["id"]
    assert wait_for(client, retry.json()["id"], {"completed"})["status"] == "completed"


def test_simulation_source_from_a_detector_fails_the_job(client, tmp_path, monkeypatch):
    upload_id = upload_clip(client, tmp_path, "source.mp4")
    use_detector(monkeypatch, ScriptedDetector(bad_source=True))
    started = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    failed = wait_for(client, started.json()["id"], {"failed"})
    assert "source=detector" in failed["error"]


def test_job_states_queue_then_run_then_complete_and_a_second_job_waits(client, tmp_path, monkeypatch):
    first_id = upload_clip(client, tmp_path, "first.mp4")
    second_path = tmp_path / "second.mp4"
    write_clip(second_path)
    second_upload = client.post(
        "/api/uploads",
        files={"file": ("second.mp4", second_path.read_bytes(), "video/mp4")},
    )
    second_id = second_upload.json()["id"]
    entered = threading.Event()
    release = threading.Event()

    def gate(frame_index: int) -> None:
        if frame_index == 0 and not entered.is_set():
            entered.set()
            assert release.wait(3)

    use_detector(monkeypatch, ScriptedDetector(gate=gate))
    first = client.post(f"/api/uploads/{first_id}/analysis", json={"frameStride": 1})
    assert first.status_code == 202
    assert first.json()["status"] == "queued" or entered.wait(2)
    assert entered.wait(2)
    running = client.get(f"/api/analysis/{first.json()['id']}").json()
    assert running["status"] == "running"
    duplicate = client.post(f"/api/uploads/{first_id}/analysis", json={"frameStride": 1})
    assert duplicate.json()["id"] == first.json()["id"]
    second = client.post(f"/api/uploads/{second_id}/analysis", json={"frameStride": 1})
    assert second.json()["id"] != first.json()["id"]
    queued = client.get(f"/api/analysis/{second.json()['id']}").json()
    assert queued["status"] == "queued"
    release.set()
    assert wait_for(client, first.json()["id"], {"completed"})["status"] == "completed"
    assert wait_for(client, second.json()["id"], {"completed"})["status"] == "completed"


def test_cancel_stops_a_running_job(client, tmp_path, monkeypatch):
    upload_id = upload_clip(client, tmp_path, "cancel.mp4")
    entered = threading.Event()
    release = threading.Event()

    def gate(frame_index: int) -> None:
        if frame_index == 0:
            entered.set()
            assert release.wait(3)

    use_detector(monkeypatch, ScriptedDetector(gate=gate))
    started = client.post(f"/api/uploads/{upload_id}/analysis", json={"frameStride": 1})
    assert entered.wait(2)
    cancelled = client.post(f"/api/analysis/{started.json()['id']}/cancel")
    assert cancelled.status_code == 200
    release.set()
    finished = wait_for(client, started.json()["id"], {"cancelled"})
    assert finished["status"] == "cancelled"
    assert "cancelled" in finished["error"].lower()


def test_tracker_results_stay_separate_from_detections_and_sample_output(client, tmp_path, monkeypatch):
    from app.schemas.analysis import TrackObservation
    from app.services.detector import FrameObservation

    upload_id = upload_clip(client, tmp_path, "tracked.mp4")
    seen: list[int] = []

    class TrackingDetector:
        device = "cpu"
        weights = "yolo11n.pt"

        def observe(self, frame, frame_index, timestamp):
            seen.append(frame_index)
            detection = Detection(
                frame_index=frame_index,
                timestamp_sec=timestamp,
                bbox=BoundingBox(x1=4, y1=5, x2=20, y2=16),
                confidence=0.7,
                class_name="airplane",
                source="detector",
            )
            track = TrackObservation(
                track_id="1" if frame_index < 2 else "2",
                frame_index=frame_index,
                timestamp_sec=timestamp,
                bbox=BoundingBox(x1=6, y1=7, x2=22, y2=18),
                confidence=0.7,
                class_name="airplane",
                source="tracker",
                status="tracked" if frame_index else "new",
            )
            return FrameObservation(detections=[detection], tracks=[track])

        def reset(self):
            seen.append(-1)

    use_detector(monkeypatch, TrackingDetector())
    started = client.post(
        f"/api/uploads/{upload_id}/analysis",
        json={"frameStride": 1, "outputStride": 2},
    )
    finished = wait_for(client, started.json()["id"], {"completed"})
    assert finished["tracker"] == "bytetrack"
    assert finished["processedFrames"] == 4
    assert seen[:4] == [0, 1, 2, 3]
    assert seen[-1] == -1

    detections = client.get(f"/api/analysis/{finished['id']}/detections").json()
    tracks = client.get(f"/api/analysis/{finished['id']}/tracks").json()
    assert [item["frameIndex"] for item in detections["detections"]] == [0, 2]
    assert {item["source"] for item in detections["detections"]} == {"detector"}
    assert [item["frameIndex"] for item in tracks["tracks"]] == [0, 2]
    assert [item["trackId"] for item in tracks["tracks"]] == ["1", "2"]
    assert tracks["source"] == "tracker"
    assert tracks["tracks"][0]["bbox"] == {"x1": 6.0, "y1": 7.0, "x2": 22.0, "y2": 18.0}

    history = client.get(f"/api/analysis/{finished['id']}/tracks/history").json()
    assert history["trackCount"] == 2
    assert {item["trackId"] for item in history["tracks"]} == {"1", "2"}
    stats = client.get(f"/api/analysis/{finished['id']}/tracks/statistics").json()
    assert stats["source"] == "tracker"
    assert stats["observationCount"] == 2
    assert stats["trackCount"] == 2
    assert stats["longestTrackObservations"] == 1


def test_tracker_source_must_stay_tracker(tmp_path):
    path = tmp_path / "clip.mp4"
    write_clip(path, frames=2)

    class Bad:
        def observe(self, frame, frame_index, timestamp):
            from types import SimpleNamespace

            return SimpleNamespace(
                detections=[],
                tracks=[SimpleNamespace(source="simulation")],
            )

    with pytest.raises(RuntimeError, match="source=tracker"):
        analyze_video(path, detector_factory=lambda: Bad(), frame_stride=1)


def test_missing_and_bad_analysis_ids(client):
    missing = client.get("/api/analysis/00000000-0000-0000-0000-000000000000")
    assert missing.status_code == 404
    assert client.get("/api/analysis/not-a-uuid").status_code == 400
    assert client.post("/api/uploads/not-a-uuid/analysis", json={}).status_code == 400


def test_detector_choice_is_limited_and_yolo11n_stays_the_default(client, tmp_path, monkeypatch):
    from app.config import get_settings

    upload_id = upload_clip(client, tmp_path, "choice.mp4")
    use_detector(monkeypatch, ScriptedDetector())
    rejected = "00000000-0000-0000-0000-000000000000"
    assert client.post(f"/api/uploads/{rejected}/analysis", json={"weights": "yolo11x.pt"}).status_code == 422
    assert client.post(f"/api/uploads/{rejected}/analysis", json={"imageSize": 512}).status_code == 422
    assert client.post(f"/api/uploads/{rejected}/analysis", json={"confidence": 0.1}).status_code == 422
    assert client.post(f"/api/uploads/{rejected}/analysis", json={"confidence": 0.6}).status_code == 422
    assert client.post(f"/api/uploads/{rejected}/analysis", json={"tracker": "botsort"}).status_code == 422

    defaulted = client.post(f"/api/uploads/{upload_id}/analysis", json={})
    assert defaulted.status_code == 202
    assert defaulted.json()["weights"] == "yolo11n.pt"
    assert defaulted.json()["imageSize"] == 640
    assert defaulted.json()["confidence"] == 0.25
    assert defaulted.json()["tracker"] == "bytetrack"
    assert get_settings().yolo_weights == "yolo11n.pt"
    assert get_settings().yolo_image_size == 640
    wait_for(client, defaulted.json()["id"], {"completed"}, timeout=30)

    seen: dict[str, object] = {}

    def factory(settings, job):
        seen["weights"] = job.weights
        seen["image_size"] = job.image_size
        seen["confidence"] = job.confidence
        seen["iou"] = job.iou
        return ScriptedDetector()

    monkeypatch.setattr("app.services.analysis_jobs.build_yolo_detector", factory)
    selected = client.post(
        f"/api/uploads/{upload_id}/analysis",
        json={"weights": "yolo11m.pt", "imageSize": 960, "confidence": 0.25, "tracker": "bytetrack"},
    )
    assert selected.status_code == 202
    body = selected.json()
    assert body["id"] != defaulted.json()["id"]
    assert body["weights"] == "yolo11m.pt"
    assert body["imageSize"] == 960
    assert body["confidence"] == 0.25
    assert body["iou"] == 0.45
    finished = wait_for(client, body["id"], {"completed"})
    assert finished["weights"] == "yolo11m.pt"
    assert finished["imageSize"] == 960
    assert seen == {"weights": "yolo11m.pt", "image_size": 960, "confidence": 0.25, "iou": 0.45}
    assert get_settings().yolo_weights == "yolo11n.pt"


def test_continuity_reports_gaps_and_wide_boxes_without_an_accuracy_claim(client, tmp_path, monkeypatch):
    from app.services.detector import FrameObservation

    upload_id = upload_clip(client, tmp_path, "wide.mp4")

    class Selective:
        device = "cpu"
        weights = "yolo11m.pt"

        def observe(self, frame, frame_index, timestamp):
            if frame_index not in {0, 3}:
                return FrameObservation(detections=[], tracks=[])
            wide = Detection(
                frame_index=frame_index,
                timestamp_sec=timestamp,
                bbox=BoundingBox(x1=0, y1=1, x2=60, y2=30),
                confidence=0.4,
                class_name="airplane",
                source="detector",
            )
            boxes = [wide]
            if frame_index == 3:
                boxes.append(
                    Detection(
                        frame_index=frame_index,
                        timestamp_sec=timestamp,
                        bbox=BoundingBox(x1=4, y1=4, x2=20, y2=16),
                        confidence=0.55,
                        class_name="airplane",
                        source="detector",
                    )
                )
            return FrameObservation(detections=boxes, tracks=[])

        def reset(self):
            return None

    use_detector(monkeypatch, Selective())
    started = client.post(
        f"/api/uploads/{upload_id}/analysis",
        json={"weights": "yolo11m.pt", "imageSize": 960, "confidence": 0.25, "frameStride": 1},
    )
    finished = wait_for(client, started.json()["id"], {"completed"})
    report = client.get(f"/api/analysis/{finished['id']}/continuity")
    assert report.status_code == 200
    body = report.json()
    assert body["source"] == "detection-continuity"
    assert body["accuracyEstablished"] is False
    assert body["weights"] == "yolo11m.pt"
    assert body["imageSize"] == 960
    assert body["framesWithAircraft"] == 2
    assert body["internalGapFrames"] == 2
    assert body["fullWidthDetections"] == 2
    assert body["overlappingOrNestedFrames"] == 1
    assert "precision" not in body
    assert "recall" not in body
    assert "mAP" not in body
    assert "not a validated accuracy score" in body["note"]
