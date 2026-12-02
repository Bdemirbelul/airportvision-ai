import json
from uuid import uuid4

import numpy as np

from app.schemas.analysis import AnalysisJob, StoredAnalysis, TrackObservation
from app.schemas.pipeline import BoundingBox
from app.services.camera_diagnostics import diagnose_frames, diagnose_tracks
from app.services.evaluation_engine import Span, dataset_fingerprint, metrics_for, threshold_snapshot
from tests.conftest import mp4_bytes


def test_metrics_abstain_zero_support_and_timing():
    truths = [Span("clip", "6", 0.0, 2.0, "parked", "label", independent=True, real_video=True)]
    predictions = [Span("clip", "6", 0.1, 2.0, "unknown", "unknown")]
    metrics, errors = metrics_for(predictions, truths)
    assert metrics.per_class["parked"].recall == 0
    assert metrics.per_class["parked"].precision is None
    assert metrics.per_class["parked"].f1 is None
    assert metrics.confusion["parked"]["parked"] == 0
    assert metrics.confusion["parked"]["unknown"] == 1
    assert metrics.abstention_rate == 1
    assert metrics.per_class["landing"].support == 0
    assert metrics.per_class["landing"].precision is None
    assert metrics.per_class["landing"].f1 is None
    assert metrics.macro_f1 is None
    assert errors[0].kind == "abstention"

    hit = [Span("clip", "6", 1.0, 3.0, "taxiing", "confirmed")]
    labels = [Span("clip", "6", 0.5, 2.5, "taxiing", "label")]
    scored, _errors = metrics_for(hit, labels)
    assert scored.per_class["taxiing"].precision == 1
    assert scored.per_class["taxiing"].recall == 1
    assert scored.per_class["taxiing"].f1 == 1
    assert scored.median_start_error_sec == 0.5
    assert scored.macro_f1 == 1

    extra = [Span("clip", "9", 5.0, 6.0, "taxiing", "confirmed")]
    with_fp, fp_errors = metrics_for(hit + extra, labels)
    assert with_fp.false_positive_event_rate == 0.5
    assert with_fp.per_class["taxiing"].precision == 0.5
    assert any(item.kind == "false-positive" for item in fp_errors)


def test_fingerprint_is_stable_and_camera_correlation_is_not_compensation():
    payload = {"protocol": "activity-eval-1", "labels": [{"id": "a", "activity": "unknown"}]}
    assert dataset_fingerprint(payload) == dataset_fingerprint(json.loads(json.dumps(payload)))
    changed = {"protocol": "activity-eval-1", "labels": [{"id": "a", "activity": "parked"}]}
    assert dataset_fingerprint(payload) != dataset_fingerprint(changed)
    assert "window_sec" in threshold_snapshot()

    left = [_track("1", index, index * 0.2, 10 + index * 8) for index in range(6)]
    right = [_track("2", index, index * 0.2, 200 + index * 8) for index in range(6)]
    diagnostic = diagnose_tracks(left + right, frame_width=640, frame_height=480)
    assert diagnostic.cross_track_consistency is not None
    assert diagnostic.cross_track_consistency > 0.9
    assert diagnostic.possible_pan is False
    assert diagnostic.compensation_applied is False
    assert diagnostic.estimate == "uncertain"

    base = np.full((54, 96, 3), 20, dtype=np.uint8)
    base[10:30, 10:40] = 220
    shifted = np.roll(base, 8, axis=1)
    translation, pan, _tilt, _zoom = diagnose_frames([base, shifted, np.roll(base, 16, axis=1)])
    assert translation == "high"
    assert pan is True
    still, still_pan, _tilt, _zoom = diagnose_frames([base, base, base])
    assert still == "low"
    assert still_pan is False


def test_annotations_stay_separate_and_evaluation_does_not_open_homography(client, tmp_path):
    upload_id = _upload(client)
    tracks = [_track("6", index, index * 0.25, 100) for index in range(11)]
    job_id = _store_job(tmp_path, upload_id, tracks)
    created = client.post("/api/datasets", json={"id": "field-notes", "name": "Field notes", "split": "test"})
    assert created.status_code == 201
    assert client.post("/api/datasets", json={"id": "../secrets", "name": "Bad", "split": "test"}).status_code == 400
    video = client.post(
        "/api/datasets/field-notes/videos",
        json={
            "videoId": "clip-a",
            "uploadId": upload_id,
            "analysisId": job_id,
            "provenance": "Local upload kept for the workflow. No public source URL.",
            "license": "unspecified",
            "sessionId": "session-a",
            "cameraCharacter": "unknown",
        },
    )
    assert video.status_code == 200
    other = client.post("/api/datasets", json={"id": "held-out", "name": "Held out", "split": "development"})
    assert other.status_code == 201
    leaked = client.post(
        "/api/datasets/held-out/videos",
        json={
            "videoId": "clip-b",
            "uploadId": upload_id,
            "provenance": "Same recording session",
            "license": "unspecified",
            "sessionId": "session-a",
        },
    )
    assert leaked.status_code == 409

    rejected = client.post(
        "/api/datasets/field-notes/annotations",
        json={
            "videoId": "clip-a",
            "annotatorId": "reviewer",
            "startTimestampSec": 0,
            "endTimestampSec": 2,
            "activity": "parked",
            "license": "unspecified",
            "source": "activity-classifier",
        },
    )
    assert rejected.status_code == 422
    label = client.post(
        "/api/datasets/field-notes/annotations",
        json={
            "videoId": "clip-a",
            "annotatorId": "reviewer",
            "startTimestampSec": 0,
            "endTimestampSec": 2.5,
            "activity": "unknown",
            "trackId": "6",
            "notes": "Activity is not clear from this clip.",
            "license": "unspecified",
        },
    )
    assert label.status_code == 201
    assert label.json()["source"] == "human"
    assert label.json()["independentLabel"] is True
    annotations = client.get("/api/datasets/field-notes/annotations").json()
    assert annotations["includesPredictions"] is False
    assert annotations["classDistribution"]["unknown"] == 1
    assert "evidenceScore" not in json.dumps(annotations)

    activities = client.get(f"/api/analysis/{job_id}/activities")
    assert activities.status_code == 200
    activity_path = tmp_path / "activities" / f"{job_id}.json"
    before = activity_path.read_bytes()
    edited = client.patch(
        f"/api/datasets/field-notes/annotations/{label.json()['id']}",
        json={"notes": "Still unknown after a second look."},
    )
    assert edited.status_code == 200
    assert edited.json()["annotationVersion"] == 2
    assert activity_path.read_bytes() == before

    report = client.post(
        "/api/datasets/field-notes/evaluations",
        json={"analysisId": job_id, "videoId": "clip-a", "includeCameraDiagnostics": True},
    )
    assert report.status_code == 201
    body = report.json()["report"]
    assert body["accuracyEstablished"] is False
    assert body["statisticallyMeaningful"] is False
    assert body["protocolVersion"] == "activity-eval-1"
    assert body["classifierVersion"] == "scene-intelligence-1.1"
    assert body["labelCount"] == 1
    assert body["combined"]["perClass"]["landing"]["support"] == 0
    assert body["combined"]["perClass"]["landing"]["f1"] is None
    assert body["camera"]["compensationApplied"] is False
    assert activity_path.read_bytes() == before
    text = client.get(f"/api/evaluations/{body['id']}/report.txt")
    assert text.status_code == 200
    assert "Accuracy established: false" in text.text
    assert body["fingerprint"] == client.get(f"/api/evaluations/{body['id']}/report.json").json()["fingerprint"]

    empty = client.post("/api/datasets", json={"id": "empty-set", "name": "Empty", "split": "test"})
    assert empty.status_code == 201
    client.post(
        "/api/datasets/empty-set/videos",
        json={
            "videoId": "clip-empty",
            "uploadId": upload_id,
            "analysisId": job_id,
            "provenance": "Same file, no labels entered.",
            "license": "unspecified",
            "sessionId": "session-empty",
        },
    )
    unlabeled = client.post(
        "/api/datasets/empty-set/evaluations",
        json={"analysisId": job_id, "videoId": "clip-empty"},
    )
    assert unlabeled.status_code == 201
    assert unlabeled.json()["report"]["labelCount"] == 0
    assert unlabeled.json()["report"]["accuracyEstablished"] is False
    assert "not established" in unlabeled.json()["report"]["limitation"]

    projections = client.get(f"/api/analysis/{job_id}/projections").json()
    assert {item["projectionStatus"] for item in projections["observations"]} == {"unavailable"}
    assert client.get(f"/api/uploads/{upload_id}/homography").json()["overrides"] == []
    assert client.get("/api/simulation/state", params={"t": 1}).json()["source"] == "simulation"
    catalog = client.get("/api/analyses").json()
    assert job_id in {item["id"] for item in catalog["jobs"]}


def _track(track_id: str, frame: int, timestamp: float, x: float) -> TrackObservation:
    return TrackObservation(
        track_id=track_id,
        frame_index=frame,
        timestamp_sec=timestamp,
        bbox=BoundingBox(x1=x, y1=200, x2=x + 40, y2=260),
        confidence=0.9,
        class_name="airplane",
        source="tracker",
        status="tracked",
    )


def _upload(client) -> str:
    response = client.post("/api/uploads", files={"file": ("clip.mp4", mp4_bytes(), "video/mp4")})
    assert response.status_code == 201
    return response.json()["id"]


def _store_job(tmp_path, upload_id: str, tracks: list[TrackObservation]) -> str:
    job = AnalysisJob(
        id=str(uuid4()),
        upload_id=upload_id,
        status="completed",
        progress=1,
        requested_device="cpu",
        weights="yolo11n.pt",
        confidence=0.25,
        image_size=640,
        frame_stride=1,
        output_stride=1,
        created_at="2026-01-01T00:00:00+00:00",
        frame_width=640,
        frame_height=480,
        fps=4,
        frames_read=11,
        processed_frames=11,
        total_frames=11,
    )
    path = tmp_path / "analyses" / f"{job.id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(StoredAnalysis(job=job, detections=[], tracks=tracks).model_dump_json(by_alias=True), encoding="utf-8")
    return job.id
