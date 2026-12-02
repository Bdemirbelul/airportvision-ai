"""Unified dataset conversion, splits, supervision, and the loader."""

from pathlib import Path

import numpy as np
import pytest
import torch

from app.research.unified.builder import ExportBlocked, build_frame, detection_exports
from app.research.unified.loader import UnifiedDataError, UnifiedDataset, flip_pair
from app.research.unified.ontology import SOURCE_DECISIONS, SourceDecision, class_by_name
from app.research.unified.samples import UnifiedSample, manifest_errors
from app.research.unified.splits import (
    assign_groups,
    average_hash_bits,
    benchmark_contamination,
    leakage,
    near_duplicate_groups,
)
from app.services.runtime_report import build_runtime
from app.config import Settings


RECT = [(10, 10), (40, 10), (40, 40), (10, 40)]


def _shape(label: str, points: list[tuple[int, int]] | None = None) -> dict:
    return {"label": label, "shape_type": "polygon", "points": points or RECT}


def _approved_plane() -> SourceDecision:
    return SourceDecision(
        "avss",
        "plane",
        ("plane",),
        "aircraft",
        "needs-operator",
        True,
        False,
        "established",
        "approved",
        "Test approval.",
    )


def _approved_apron() -> SourceDecision:
    return SourceDecision(
        "avss",
        "apron",
        ("apron",),
        "apron",
        "needs-operator",
        False,
        True,
        "not-established",
        "approved",
        "Test surface approval.",
    )


def test_unapproved_polygons_stay_ignored_and_are_not_boxes():
    frame = build_frame(100, 100, [_shape("plane")])
    assert frame["boxes"] is None
    assert frame["detectionSupervision"] == "absent"
    assert frame["segmentationSupervision"] == "absent"
    assert frame["negativeDetection"] is False
    assert any(item["reason"] == "unapproved" for item in frame["issues"])
    assert frame["maskCounts"]["painted"] == 0
    assert frame["maskCounts"]["ignore"] == 100 * 100


def test_semantic_approval_paints_a_mask_and_does_not_invent_an_instance_box():
    frame = build_frame(100, 100, [_shape("apron")], [_approved_apron()])
    assert frame["boxes"] is None
    assert frame["segmentationSupervision"] == "available"
    assert frame["detectionSupervision"] == "absent"
    assert frame["maskCounts"]["painted"] > 0


def test_approved_instance_polygon_becomes_one_normalized_box():
    frame = build_frame(100, 100, [_shape("plane")], [_approved_plane()])
    assert frame["detectionSupervision"] == "available"
    box = frame["boxes"][0]
    assert box["className"] == "aircraft"
    assert box["cx"] == pytest.approx(0.25)
    assert box["width"] == pytest.approx(0.3)
    exported = detection_exports(frame, "frame-1")
    assert exported["yolo"] == ["0 0.250000 0.250000 0.300000 0.300000"]
    coco_box = exported["coco"]["annotations"][0]["bbox"]
    assert coco_box[0] == pytest.approx(10)
    assert coco_box[2] == pytest.approx(30)


def test_unapproved_frame_is_not_exported_as_yolo_or_coco():
    frame = build_frame(100, 100, [_shape("plane")])
    with pytest.raises(ExportBlocked):
        detection_exports(frame, "frame-1")


def test_invalid_polygon_and_unknown_label_are_reported():
    frame = build_frame(100, 100, [_shape("plane", [(1, 1), (2, 2)]), _shape("not-a-class")])
    reasons = {item["reason"] for item in frame["issues"]}
    assert "fewer-than-3-points" in reasons or "unapproved" in reasons
    assert "unknown-label" in reasons
    assert frame["boxes"] is None


def test_background_is_not_a_detection_class():
    background = class_by_name("background")
    assert background is not None
    assert background.detection is False
    forced = SourceDecision(
        "avss",
        "background",
        ("background",),
        "background",
        "needs-operator",
        True,
        True,
        "established",
        "approved",
        "This attempt must still fail.",
    )
    frame = build_frame(100, 100, [_shape("background")], [forced])
    assert frame["boxes"] is None
    assert any(item["reason"] == "background-is-not-a-box" for item in frame["issues"])


def test_shipped_mappings_do_not_merge_car_names():
    raw = {item.raw: item for item in SOURCE_DECISIONS if item.ambiguity != "formatting"}
    assert raw["car"].proposed_canonical == "car"
    assert raw["other car"].proposed_canonical is None
    assert raw["boarding bridge car"].proposed_canonical is None
    assert raw["plane"].human_approval == "pending"
    assert all(item.detection_eligible is False for item in SOURCE_DECISIONS if item.source == "avss")


def test_grouped_split_is_reproducible_and_refuses_too_few_groups():
    samples = [
        {"sample_id": "a", "sequence_id": "001"},
        {"sample_id": "b", "sequence_id": "002"},
        {"sample_id": "c", "sequence_id": "003"},
        {"sample_id": "d", "sequence_id": "001"},
    ]
    first = assign_groups(samples, seed=4101)
    second = assign_groups(samples, seed=4101)
    assert first.assignments == second.assignments
    assert len(set(first.assignments.values())) >= 1
    assert first.assignments["sequence_id:001"] == second.assignments["sequence_id:001"]
    short = assign_groups(samples[:2], seed=4101)
    assert short.status == "insufficient-groups"
    assert short.assignments == {}


def test_exact_and_near_duplicate_leakage_and_benchmark_reservation():
    samples = [
        {"sample_id": "train-image", "sha256": "a" * 64, "sequence_id": "cam", "split": "train"},
        {"sample_id": "test-image", "sha256": "a" * 64, "sequence_id": "cam", "split": "test"},
    ]
    assert leakage(samples)
    left = [0] * 32 + [255] * 32
    right = [255] * 32 + [0] * 32
    hashes = {"recall": average_hash_bits(left), "copy": average_hash_bits(left), "other": average_hash_bits(right)}
    groups = near_duplicate_groups(hashes, max_distance=0)
    assert groups["recall"] == groups["copy"]
    assert groups["recall"] != groups["other"]
    contaminated = benchmark_contamination(
        [{"sample_id": "copy", "sha256": "b" * 64, "split": "train"}],
        {"c" * 64},
        groups,
        {"recall"},
    )
    assert contaminated
    clean = benchmark_contamination(
        [{"sample_id": "other", "sha256": "d" * 64, "split": "train"}],
        {"c" * 64},
        groups,
        {"recall"},
    )
    assert clean == []


def test_absent_detection_is_not_a_negative_and_manifest_rejects_a_background_box():
    sample = UnifiedSample(
        "aero",
        "image.jpg",
        32,
        32,
        "ab" * 32,
        None,
        "mask.png",
        "absent",
        "available",
        [],
        ["vegetation"],
        source="aeroscapes",
    )
    weights = sample.task_weights()
    assert weights["mDet"] == 0
    assert weights["mSeg"] == 1
    assert weights["imageMaskIsSufficient"] is False
    bad = UnifiedSample(
        "bad",
        "image.jpg",
        32,
        32,
        "cd" * 32,
        [{"className": "background", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}],
        None,
        "available",
        "absent",
        ["background"],
    )
    assert any("Background" in item for item in manifest_errors([bad]))


def test_flip_keeps_the_box_on_the_same_pixels(tmp_path: Path):
    image = np.zeros((20, 40, 3), dtype=np.uint8)
    image[:, :10] = 255
    mask = np.zeros((20, 40), dtype=np.uint8)
    mask[:, :10] = 7
    flipped_image, flipped_mask, boxes = flip_pair(image, mask, [(0.125, 0.5, 0.25, 1)])
    assert flipped_image[:, -10:].min() == 255
    assert flipped_mask[:, -10:].min() == 7
    assert boxes[0][0] == pytest.approx(0.875)
    import cv2

    image_path = tmp_path / "frame.jpg"
    mask_path = tmp_path / "frame.png"
    assert cv2.imwrite(str(image_path), image)
    assert cv2.imwrite(str(mask_path), mask)
    dataset = UnifiedDataset(
        [
            {
                "sample_id": "frame",
                "image": "frame.jpg",
                "mask": "frame.png",
                "width": 40,
                "height": 20,
                "detection_supervision": "available",
                "segmentation_supervision": "available",
                "detection_boxes": [{"cx": 0.125, "cy": 0.5, "width": 0.25, "height": 1}],
            }
        ],
        tmp_path,
        flip=True,
    )
    item = dataset[0]
    assert item["image"].shape == (3, 20, 40)
    assert item["mask"].shape == (20, 40)
    assert float(item["boxes"][0, 0]) == pytest.approx(0.875)
    assert int(item["m_det"]) == 1
    assert int(item["m_seg"]) == 1


def test_loader_rejects_boxes_without_detection_supervision(tmp_path: Path):
    import cv2

    image = np.zeros((8, 8, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "frame.jpg"), image)
    dataset = UnifiedDataset(
        [
            {
                "sample_id": "frame",
                "image": "frame.jpg",
                "width": 8,
                "height": 8,
                "detection_supervision": "absent",
                "segmentation_supervision": "absent",
                "detection_boxes": [{"cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}],
            }
        ],
        tmp_path,
    )
    with pytest.raises(UnifiedDataError):
        dataset[0]


def test_cuda_loader_batch_has_the_expected_shape(tmp_path: Path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    import cv2

    image = np.zeros((16, 16, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "frame.jpg"), image)
    dataset = UnifiedDataset(
        [
            {
                "sample_id": "frame",
                "image": "frame.jpg",
                "width": 16,
                "height": 16,
                "detection_supervision": "absent",
                "segmentation_supervision": "absent",
            }
        ],
        tmp_path,
    )
    torch.cuda.reset_peak_memory_stats()
    batch = dataset[0]["image"].unsqueeze(0).to("cuda")
    torch.cuda.synchronize()
    assert batch.shape == (1, 3, 16, 16)
    assert batch.is_cuda
    assert torch.cuda.max_memory_allocated() > 0


def test_production_runtime_stays_on_yolo11m(monkeypatch):
    for name in (
        "AIRPORTVISION_DETECTION_MODEL",
        "AIRPORTVISION_DETECTION_IMGSZ",
        "AIRPORTVISION_DETECTION_CONF",
        "AIRPORTVISION_SEGMENTATION_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)
    from app.config import get_settings

    get_settings.cache_clear()
    runtime = build_runtime(Settings())
    assert runtime.detection_model == "yolo11m.pt"
    assert runtime.image_size == 960
    get_settings.cache_clear()
