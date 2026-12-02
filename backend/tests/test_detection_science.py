"""Scientific detection metrics, leakage, and unverified-label rejection."""

from pathlib import Path

import pytest

from app.config import get_settings
from app.research.detection.baseline import BASELINE_ID, baseline_report, sha256_file
from app.research.detection.boxes import duplicate_indexes
from app.research.detection.metrics import (
    DetBox,
    DetectionMetricError,
    ImageDetections,
    intersection_over_union,
    score_detections,
)
from app.research.detection.ontology import ambiguous_mappings, direct_detection_targets
from app.research.detection.splits import find_split_leaks
from app.services.detection_science import score_approved_predictions


def _image(image_id: str, truths: list[DetBox], predictions: list[DetBox]) -> ImageDetections:
    return ImageDetections(image_id, 100, 100, tuple(truths), tuple(predictions))


def test_iou_is_one_for_identical_boxes_and_zero_for_disjoint_boxes():
    box = DetBox("aircraft", 0, 0, 10, 10)
    assert intersection_over_union(box, box) == 1
    assert intersection_over_union(box, DetBox("aircraft", 20, 20, 30, 30)) == 0


def test_confidence_order_matches_one_prediction_and_counts_the_duplicate():
    truth = DetBox("aircraft", 0, 0, 10, 10)
    low = DetBox("aircraft", 0, 0, 10, 10, confidence=0.2)
    high = DetBox("aircraft", 0, 0, 10, 10, confidence=0.9)
    score = score_detections([_image("a", [truth], [low, high])])
    assert score.true_positives == 1
    assert score.false_positives == 1
    assert score.false_negatives == 0
    assert score.precision == pytest.approx(0.5)
    assert score.recall == pytest.approx(1)
    assert score.f1 == pytest.approx(2 / 3)
    assert score.ap50 == pytest.approx(1)


def test_perfect_detection_has_ap_one_and_a_miss_has_ap_zero():
    truth = DetBox("aircraft", 0, 0, 40, 40)
    hit = score_detections([_image("a", [truth], [DetBox("aircraft", 0, 0, 40, 40, 0.8)])])
    miss = score_detections([_image("a", [truth], [])])
    assert hit.ap50 == pytest.approx(1)
    assert hit.ap75 == pytest.approx(1)
    assert hit.map50_95 == pytest.approx(1)
    assert miss.recall == pytest.approx(0)
    assert miss.ap50 == pytest.approx(0)


def test_empty_images_do_not_invent_precision():
    score = score_detections([_image("empty", [], [])])
    assert score.precision is None
    assert score.recall is None
    assert score.ap50 is None
    assert "not defined" in score.note


def test_absent_class_has_no_average_precision():
    truth = DetBox("aircraft", 0, 0, 20, 20)
    score = score_detections(
        [_image("a", [truth], [DetBox("aircraft", 0, 0, 20, 20, 0.7)])],
        ["aircraft", "person"],
    )
    person = next(row for row in score.per_class if row.class_name == "person")
    assert person.ap50 is None
    assert "person" in score.absent_classes
    assert score.ap50 == pytest.approx(1)


def test_invalid_and_repeated_images_are_rejected():
    with pytest.raises(DetectionMetricError):
        score_detections([_image("a", [DetBox("aircraft", 5, 5, 4, 6)], [])])
    with pytest.raises(DetectionMetricError):
        score_detections([_image("a", [], []), _image("a", [], [])])


def test_difficult_box_is_not_a_false_negative():
    difficult = DetBox("aircraft", 0, 0, 10, 10, difficult=True)
    score = score_detections([_image("a", [difficult], [])])
    assert score.false_negatives == 0
    assert score.ap50 is None


def test_duplicate_removal_keeps_the_first_box():
    boxes = [(0.5, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2), (0.1, 0.1, 0.05, 0.05)]
    assert duplicate_indexes(boxes, 100, 100) == [1]


def test_split_leakage_detects_a_shared_camera_and_ignores_unassigned_frames():
    leaks = find_split_leaks(
        [
            {"split": "train", "sha256": "a" * 64, "camera_group": "cam-1", "video_id": "v1"},
            {"split": "test", "sha256": "b" * 64, "camera_group": "cam-1", "video_id": "v2"},
            {"split": "unassigned", "sha256": "a" * 64, "camera_group": "cam-1", "video_id": "v1"},
        ]
    )
    assert any(leak.kind == "camera" and leak.key == "cam-1" for leak in leaks)
    assert not any(leak.kind == "sha256" for leak in leaks)


def test_ontology_does_not_map_road_to_runway_or_treat_background_as_a_box():
    road = next(row for row in ambiguous_mappings() if row["raw"] == "road")
    assert road["target"] is None
    assert "background" not in direct_detection_targets()


def test_unverified_predictions_are_not_scored_by_the_helper():
    report = score_approved_predictions([])
    assert report["metrics"] is None
    assert report["status"] == "blocked"


def test_coco_export_rejects_an_unapproved_frame(client):
    from app.services.detection_dataset import ExtractRequest, extract_frames

    settings = get_settings()
    upload_id = "00000000-0000-4000-8000-000000000081"
    _write_video(settings.upload_path / f"{upload_id}.mp4")
    dataset_id = "science-coco"
    extract_frames(
        settings,
        ExtractRequest(
            dataset_id=dataset_id,
            dataset_name="Science",
            upload_id=upload_id,
            provenance="Synthetic clip for the COCO export test.",
            license="Test license",
            session_id="science-session",
            frame_stride=1,
        ),
    )
    refused = client.post(f"/api/detection-datasets/{dataset_id}/export-coco")
    assert refused.status_code == 422
    assert "unverified" in refused.json()["detail"].lower()
    listed = client.get(f"/api/detection-datasets/{dataset_id}")
    sample_id = listed.json()["samples"][0]["sampleId"]
    saved = client.put(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/labels",
        json={
            "expectedRevision": 0,
            "boxes": [{"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2, "occlusion": "partial", "difficult": True}],
        },
    )
    assert saved.status_code == 200
    assert saved.json()["boxes"][0]["occlusion"] == "partial"
    assert saved.json()["evaluationApproved"] is False
    still_refused = client.post(f"/api/detection-datasets/{dataset_id}/export-coco")
    assert still_refused.status_code == 422
    approved = client.post(
        f"/api/detection-datasets/{dataset_id}/samples/{sample_id}/approve",
        json={"expectedRevision": saved.json()["labelRevision"]},
    )
    assert approved.status_code == 200
    exported = client.post(f"/api/detection-datasets/{dataset_id}/export-coco")
    assert exported.status_code == 200
    assert exported.json()["images"] == 1
    body = (settings.detection_dataset_path / dataset_id / "exports" / "coco-approved.json").read_text(encoding="utf-8")
    assert '"occlusion": "partial"' in body
    assert "detector-prelabel" not in body


def test_research_routes_do_not_publish_accuracy_or_switch_runtime(client):
    evaluation = client.get("/api/research/detection-evaluation")
    assert evaluation.status_code == 200
    body = evaluation.json()
    assert body["metrics"] is None
    assert body["airportVisionNet"] == "not-trained"
    baseline = client.get("/api/research/baseline")
    assert baseline.status_code == 200
    assert baseline.json()["customTrained"] is False
    assert baseline.json()["baselineId"] == BASELINE_ID
    assert baseline.json()["configuration"]["imageSize"] == 960
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["runtime"]["detectionModel"]


def test_frozen_checkpoint_hash_matches_when_the_weight_file_is_present():
    settings = get_settings()
    weight = settings.models_path / "yolo11m.pt"
    frozen = Path(__file__).resolve().parents[2] / "docs" / "research" / "baselines" / "yolo11m-960.json"
    if not weight.is_file() or not frozen.is_file():
        pytest.skip("local YOLO11m checkpoint or frozen record is not available")
    import json

    record = json.loads(frozen.read_text(encoding="utf-8"))
    assert record["sha256"] == sha256_file(weight)
    assert record["customTrained"] is False
    report = baseline_report(get_settings())
    assert report["identityMatchesFrozenRecord"] is True


def _write_video(path: Path) -> None:
    import cv2
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create a test video")
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    frame[:, :] = (20, 40, 60)
    try:
        for _ in range(2):
            writer.write(frame)
    finally:
        writer.release()
