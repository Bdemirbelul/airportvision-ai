import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import get_settings
from app.schemas.detection_dataset import DetectionDatasetError, SuggestionBox, SuggestionResult
from app.schemas.evaluation import AnnotationInput, DatasetCreate, DatasetVideoInput
from app.services.datasets import add_annotation, add_video, create_dataset
from app.services.detection_dataset import ExtractRequest, extract_frames
from app.services.detection_studio import _from_pixels, sample_image_path


def test_routes_save_reload_and_reject_invalid_boxes(client):
    settings = get_settings()
    dataset_id, sample_id = _frame(settings)
    annotation = settings.annotation_path / "field-notes.json"
    before = annotation.read_text(encoding="utf-8")

    unlabeled = client.post(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/approve",
        json={"expectedRevision": 0},
    )
    assert unlabeled.status_code == 422

    missing = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={"boxes": []},
    )
    assert missing.status_code == 422
    assert "Verified empty" in missing.json()["detail"] or "verified empty" in missing.json()["detail"]

    invalid = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={"boxes": [{"classId": 0, "cx": 1.4, "cy": 0.5, "width": 0.2, "height": 0.2}]},
    )
    assert invalid.status_code == 422
    assert "outside 0..1" in invalid.json()["detail"]
    assert not (settings.detection_dataset_path / dataset_id / "labels" / f"{sample_id}.txt").exists()

    saved = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={"expectedRevision": 0, "boxes": [{"cx": 0.5, "cy": 0.4, "width": 0.2, "height": 0.15}]},
    )
    assert saved.status_code == 200
    body = saved.json()
    assert body["studioStatus"] == "labeled"
    assert body["boxCount"] == 1
    assert body["boxes"][0]["classId"] == 0
    assert body["boxes"][0]["source"] == "human"
    assert body["labelRevision"] == 1
    assert body["evaluationApproved"] is False
    approved = client.post(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/approve",
        json={"expectedRevision": 1},
    )
    assert approved.status_code == 200
    assert approved.json()["evaluationApproved"] is True
    resaved = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={"expectedRevision": 2, "boxes": [{"cx": 0.5, "cy": 0.4, "width": 0.2, "height": 0.15}]},
    )
    assert resaved.status_code == 200
    assert resaved.json()["evaluationApproved"] is False
    label = (settings.detection_dataset_path / dataset_id / "labels" / f"{sample_id}.txt").read_text(encoding="utf-8")
    assert label.startswith("0 ")
    assert "\n" in label

    loaded = client.get(f"/api/detection-datasets/{dataset_id}/samples/{sample_id}")
    assert loaded.status_code == 200
    assert loaded.json()["boxes"][0]["cx"] == pytest.approx(0.5)
    image = client.get(f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/image")
    assert image.status_code == 200
    assert image.headers["content-type"].startswith("image/jpeg")
    assert image.content[:2] == b"\xff\xd8"
    assert annotation.read_text(encoding="utf-8") == before

    conflict = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={"expectedRevision": 0, "boxes": [{"cx": 0.4, "cy": 0.4, "width": 0.2, "height": 0.2}]},
    )
    assert conflict.status_code == 409
    assert "Reload the frame" in conflict.json()["detail"]


def test_verified_empty_review_progress_and_traversal(client):
    settings = get_settings()
    dataset_id, sample_id = _frame(settings)
    listed = client.get("/api/detection-datasets")
    assert listed.status_code == 200
    assert listed.json()["datasets"][0]["progress"]["total"] == 4
    assert listed.json()["datasets"][0]["progress"]["unlabeled"] == 4

    empty = client.post(f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/verified-empty", json={"expectedRevision": 0})
    assert empty.status_code == 200
    assert empty.json()["studioStatus"] == "verified-empty"
    assert empty.json()["boxes"] == []
    text = (settings.detection_dataset_path / dataset_id / "labels" / f"{sample_id}.txt").read_text(encoding="utf-8")
    assert text == ""

    review = client.post(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/needs-review",
        json={"expectedRevision": empty.json()["labelRevision"]},
    )
    assert review.status_code == 200
    assert review.json()["studioStatus"] == "needs-review"
    progress = client.get(f"/api/detection-datasets/{dataset_id}/progress")
    assert progress.status_code == 200
    body = progress.json()
    assert body["total"] == 4
    assert body["needsReview"] == 1
    assert body["unlabeled"] == 3
    assert body["verifiedNegative"] == 0
    assert body["labeled"] == 0

    validated = client.post(f"/api/detection-datasets/{dataset_id}/validate")
    assert validated.status_code == 200
    assert validated.json()["ok"] is True
    assert validated.json()["negative"] == 1

    outside = client.get(f"/api/detection-datasets/{dataset_id}/samples/a..b/image")
    assert outside.status_code == 400
    assert "Path separators" in outside.json()["detail"]
    with pytest.raises(DetectionDatasetError) as caught:
        sample_image_path(settings, dataset_id, "../secret")
    assert caught.value.status_code == 400
    absent = client.get(f"/api/detection-datasets/{dataset_id}/samples/missing-frame/image")
    assert absent.status_code == 404
    unknown = client.get("/api/detection-datasets/missing-set")
    assert unknown.status_code == 404


def test_suggestions_stay_unsaved(client, monkeypatch):
    settings = get_settings()
    dataset_id, sample_id = _frame(settings)

    def fake(_settings, _dataset_id, current_id):
        return SuggestionResult(
            sample_id=current_id,
            weights="yolo11n.pt",
            boxes=[SuggestionBox(cx=0.5, cy=0.5, width=0.2, height=0.2, confidence=0.42)],
        )

    monkeypatch.setattr("app.routers.detection.suggest_aircraft_boxes", fake)
    response = client.post(f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/suggestions")
    assert response.status_code == 200
    payload = response.json()
    assert payload["saved"] is False
    assert payload["boxes"][0]["source"] == "detector"
    assert "not ground truth" in payload["note"]
    assert not (settings.detection_dataset_path / dataset_id / "labels" / f"{sample_id}.txt").exists()
    assert _from_pixels(0, 0, 100, 50, 200, 100).cx == pytest.approx(0.25)
    assert _from_pixels(-20, 0, 10, 10, 100, 100) is None


def _frame(settings) -> tuple[str, str]:
    create_dataset(settings, DatasetCreate(id="field-notes", name="Field notes", split="unassigned"))
    upload_id = "00000000-0000-4000-8000-000000000021"
    _write_video(settings.upload_path / f"{upload_id}.mp4")
    add_video(
        settings,
        "field-notes",
        DatasetVideoInput(
            video_id="cam-a",
            upload_id=upload_id,
            provenance="Synthetic test clip stored for the detection pipeline.",
            license="Test license",
            session_id="session-a",
        ),
    )
    add_annotation(
        settings,
        "field-notes",
        AnnotationInput(
            video_id="cam-a",
            annotator_id="annotator-01",
            start_timestamp_sec=0,
            end_timestamp_sec=0.2,
            activity="landing",
            license="Test license",
        ),
    )
    upload_two = "00000000-0000-4000-8000-000000000022"
    _write_video(settings.upload_path / f"{upload_two}.mp4", tone=3)
    add_video(
        settings,
        "field-notes",
        DatasetVideoInput(
            video_id="cam-b",
            upload_id=upload_two,
            provenance="Second synthetic clip stored for the detection pipeline.",
            license="Test license",
            session_id="session-b",
        ),
    )
    extract_frames(settings, ExtractRequest(dataset_id="aircraft-test", dataset_name="Test", video_dataset_id="field-notes", video_id="cam-a", frame_stride=1))
    extract_frames(settings, ExtractRequest(dataset_id="aircraft-test", video_dataset_id="field-notes", video_id="cam-b", frame_stride=1))
    manifest = json.loads((settings.detection_dataset_path / "aircraft-test" / "manifest.json").read_text(encoding="utf-8"))
    return "aircraft-test", manifest["samples"][0]["sampleId"]


def test_prelabel_is_not_ground_truth_until_saved(client):
    settings = get_settings()
    dataset_id, sample_id = _frame(settings)
    refused = client.post(f"/api/detection-datasets/{dataset_id}/prelabel")
    assert refused.status_code == 422

    from app.services.detection_dataset import _load_pair
    from app.services.detection_studio import _write_prelabel

    _record, manifest, directory = _load_pair(settings, dataset_id)
    sample = next(item for item in manifest.samples if item.sample_id == sample_id)
    _write_prelabel(directory, manifest, sample, "0 0.500000 0.400000 0.200000 0.100000\n", 1)
    loaded = client.get(f"/api/detection-datasets/{dataset_id}/samples/{sample_id}")
    assert loaded.status_code == 200
    body = loaded.json()
    assert body["labelOrigin"] == "detector-prelabel"
    assert body["evaluationApproved"] is False
    assert body["studioStatus"] == "needs-review"
    blocked = client.post(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/approve",
        json={"expectedRevision": body["labelRevision"]},
    )
    assert blocked.status_code == 422
    saved = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={"expectedRevision": body["labelRevision"], "boxes": [{"cx": 0.5, "cy": 0.4, "width": 0.2, "height": 0.1}]},
    )
    assert saved.status_code == 200
    assert saved.json()["labelOrigin"] == "human"
    assert saved.json()["evaluationApproved"] is False


def _write_video(path: Path, tone: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create a test video")
    try:
        for index in range(2):
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            image[:, :] = ((index * 20 + tone * 15) % 256, 30, 80)
            writer.write(image)
    finally:
        writer.release()
