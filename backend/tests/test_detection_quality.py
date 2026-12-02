import cv2
from fastapi.testclient import TestClient

from app.config import get_settings
from app.schemas.detection_quality import QualityBox, QualityFrame, QualityManifest
from app.services.detection_quality import (
    AIRPORT_RECALL_FRAMES,
    HELD_OUT_FRAME,
    choose_from_validation,
    performance_baseline,
    recommended_tiling,
    score_manifest,
    select_pipeline_interval,
    select_pipeline_tiling,
    summarize_track_gaps,
)


def _clip(path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    blank = __import__("numpy").zeros((48, 64, 3), dtype="uint8")
    for _ in range(4):
        writer.write(blank)
    writer.release()


def test_unreviewed_manifest_does_not_score(client: TestClient, tmp_path):
    clip = tmp_path / "clip.mp4"
    _clip(clip)
    uploaded = client.post("/api/uploads", files={"file": ("clip.mp4", clip.read_bytes(), "video/mp4")})
    assert uploaded.status_code == 201
    created = client.post("/api/detection-quality", json={"uploadId": uploaded.json()["id"]})
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["status"] == "unreviewed"
    assert body["frames"]
    assert all(frame["boxes"] == [] and frame["reviewed"] is False for frame in body["frames"])
    scored = client.post(f"/api/detection-quality/{body['id']}/score", json={"frames": {}})
    assert scored.status_code == 200
    assert scored.json()["status"] == "unverified"
    assert scored.json()["precision"] is None


def test_reviewed_boxes_score_without_using_detector_output():
    manifest = QualityManifest(
        id="bench",
        upload_id="upload",
        video_sha256="abc",
        width=100,
        height=80,
        frame_count=2,
        status="reviewed",
        frames=[
            QualityFrame(
                frame_index=0,
                timestamp_sec=0,
                reason="distant-aircraft",
                note="operator",
                reviewed=True,
                boxes=[QualityBox(x1=0, y1=0, x2=20, y2=10), QualityBox(x1=40, y1=40, x2=50, y2=48)],
            )
        ],
        note="reviewed",
    )
    scored = score_manifest(
        manifest,
        {0: [QualityBox(x1=1, y1=1, x2=19, y2=9), QualityBox(x1=70, y1=70, x2=90, y2=79)]},
    )
    assert scored.status == "scored"
    assert scored.precision == 0.5
    assert scored.recall == 0.5
    assert scored.missed == 1
    assert scored.false_positives == 1
    assert scored.small_aircraft_recall == 0.5


def test_recall_catalog_holds_out_the_end_and_does_not_invent_boxes():
    assert 20 <= len(AIRPORT_RECALL_FRAMES) <= 30
    held = [item for item in AIRPORT_RECALL_FRAMES if item[0] >= HELD_OUT_FRAME]
    validation = [item for item in AIRPORT_RECALL_FRAMES if item[0] < HELD_OUT_FRAME]
    assert len(held) == 6
    assert len(validation) == 18
    assert all(reason != "fog" for _index, reason, _note in AIRPORT_RECALL_FRAMES)


def test_unverified_selection_keeps_the_configured_interval(client: TestClient):
    settings = get_settings()
    path = settings.evaluation_path / "recall-strategy-selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"accuracyStatus": "unverified", "tunedOn": "validation", "selectedInterval": 4}',
        encoding="utf-8",
    )
    assert select_pipeline_interval(settings) == settings.airportvision_tiling_interval
    choice = recommended_tiling(settings)
    assert choice["interval"] == settings.airportvision_tiling_interval
    assert choice["policy"] == settings.effective_tiling
    assert choice["tileBatch"] is False
    assert choice["accuracyStatus"] == "unverified"
    path.unlink()


def test_verified_validation_can_select_scheduled_interval(client: TestClient):
    settings = get_settings()
    path = settings.evaluation_path / "recall-strategy-selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '{"accuracyStatus": "verified", "tunedOn": "validation", "selectedTiling": "scheduled", "selectedInterval": 4}',
        encoding="utf-8",
    )
    assert select_pipeline_tiling(settings) == ("scheduled", 4)
    path.unlink()


def test_validation_choice_ignores_held_out_recall():
    chosen = choose_from_validation(
        [
            {"tiling": "off", "recall": 0.4, "smallAircraftRecall": 0.4, "gapFrames": 0, "seconds": 2.5, "testRecall": 0.99},
            {"tiling": "scheduled", "recall": 0.8, "smallAircraftRecall": 0.7, "gapFrames": 22, "seconds": 4.0, "testRecall": 0.1},
        ]
    )
    assert chosen["tiling"] == "scheduled"
    tied = choose_from_validation(
        [
            {"tiling": "scheduled", "recall": 0.8, "smallAircraftRecall": 0.7, "gapFrames": 22, "seconds": 4.0},
            {"tiling": "off", "recall": 0.8, "smallAircraftRecall": 0.7, "gapFrames": 0, "seconds": 2.5},
        ]
    )
    assert tied["tiling"] == "off"


def test_baseline_has_no_accuracy_claim():
    report = performance_baseline()
    assert report["selectedTiling"] == "off"
    assert report["accuracyStatus"] == "unverified"
    assert report["validationMetrics"] is None
    assert report["heldOutMetrics"] is None


def test_recall_dataset_rejects_a_clip_that_is_not_the_airport_video(client: TestClient, tmp_path):
    clip = tmp_path / "clip.mp4"
    _clip(clip)
    uploaded = client.post("/api/uploads", files={"file": ("clip.mp4", clip.read_bytes(), "video/mp4")})
    created = client.post("/api/detection-quality/recall-dataset", json={"uploadId": uploaded.json()["id"]})
    assert created.status_code == 422


def test_track_gaps_are_not_reported_as_identity_switches():
    report = summarize_track_gaps({"1": [0, 1, 3], "2": [5]})
    assert report["trackCount"] == 2
    assert report["gapFramesInsideSpans"] == 1
    assert "not identity switches" in str(report["note"])
