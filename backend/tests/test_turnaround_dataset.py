"""Publisher turnaround boxes stay detection-only and do not leak across videos."""

from pathlib import Path

import pytest

from app.research.unified.ontology import class_by_name, semantic_decision
from app.research.unified.turnaround import normalize_coco_box, sequence_id


def test_connected_classes_are_not_merged_into_generic_names():
    tug = semantic_decision("Connected Pushback Tug")
    bridge = semantic_decision("Connected Bridge")
    truck = semantic_decision("Connected Catering Truck")
    cargo = semantic_decision("Cargo Loading Equipment")
    aircraft = semantic_decision("Aircraft")
    assert tug is not None and tug.proposed_canonical == "connected-pushback-tug"
    assert bridge is not None and bridge.proposed_canonical == "connected-boarding-bridge"
    assert truck is not None and truck.proposed_canonical == "connected-catering-truck"
    assert cargo is not None and cargo.proposed_canonical == "cargo-loading-equipment"
    assert aircraft is not None and aircraft.proposed_canonical == "aircraft"
    assert class_by_name("connected-pushback-tug").class_id != class_by_name("tug").class_id
    assert class_by_name("connected-boarding-bridge").segmentation is False
    assert class_by_name("background").detection is False


def test_video_frames_share_one_sequence_and_screenshots_stay_together():
    first = "X2Download-app-Singapore-Airlines-A330-300-Turn-around-Timelapse-720p-mp4_000154040_jpg.rf.abc.jpg"
    second = "X2Download-app-Singapore-Airlines-A330-300-Turn-around-Timelapse-720p-mp4_000206760_jpg.rf.def.jpg"
    assert sequence_id(first) == sequence_id(second)
    assert sequence_id("Screenshot-618-_png.rf.aaa.jpg") == sequence_id("Screenshot-2-_png_jpg.rf.bbb.jpg")
    assert sequence_id(first) != sequence_id("Screenshot-618-_png.rf.aaa.jpg")


def test_coco_box_outside_the_image_is_rejected_and_a_valid_box_is_normalized():
    assert normalize_coco_box([100, 100, 0, 10], 200, 200) == "The box has no positive area."
    assert normalize_coco_box([250, 10, 20, 20], 200, 200) == "The box lies outside the image."
    cx, cy, width, height = normalize_coco_box([10, 20, 40, 60], 200, 100)
    assert cx == pytest.approx(0.15)
    assert cy == pytest.approx(0.5)
    assert width == pytest.approx(0.2)
    assert height == pytest.approx(0.6)


def test_real_package_is_detection_only_and_grouped():
    summary_path = Path(__file__).resolve().parents[1] / "data" / "external" / "unified" / "airportvision-unified-0.2.0" / "summary.json"
    manifest_path = summary_path.with_name("manifest.json")
    if not manifest_path.is_file():
        pytest.skip("The turnaround package has not been built on this machine.")
    import json

    from app.research.unified import ONTOLOGY_VERSION
    from app.research.unified.loader import UnifiedDataset
    from app.research.unified.samples import manifest_errors
    from app.research.unified.samples import UnifiedSample
    from app.research.unified.splits import leakage

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert summary["license"] == "MIT"
    assert summary["semanticMasks"] == 0
    assert summary["instanceMasks"] == 0
    assert summary["publishedSplitUsed"] is False
    assert summary["leakage"] == []
    assert summary["benchmarkReservation"]["exactMatches"] == 0
    assert summary["counts"]["detection"] > 0
    assert summary["counts"]["segmentation"] == 0
    assert summary["counts"]["train"] > 0
    samples = manifest["samples"]
    assert leakage(samples) == []
    by_sequence: dict[str, set[str]] = {}
    for sample in samples:
        if sample["split"] in {"train", "val", "test"}:
            by_sequence.setdefault(sample["sequence_id"], set()).add(sample["split"])
    assert all(len(splits) == 1 for splits in by_sequence.values())
    united = [
        UnifiedSample(
            sample_id=sample["sample_id"],
            image=sample["image"],
            width=sample["width"],
            height=sample["height"],
            sha256=sample["sha256"],
            detection_boxes=sample["detection_boxes"],
            mask=sample["mask"],
            detection_supervision=sample["detection_supervision"],
            segmentation_supervision=sample["segmentation_supervision"],
            known_detection_classes=sample["known_detection_classes"],
            source=sample["source"],
            sequence_id=sample["sequence_id"],
            verification=sample["verification"],
            split=sample["split"],
            ontology_version=ONTOLOGY_VERSION,
        )
        for sample in samples
        if sample["detection_supervision"] == "available"
    ]
    assert manifest_errors(united) == []
    root = Path(__file__).resolve().parents[1] / "data" / "external" / "sources" / "aircraft-turnaround" / "aircraft-turnaround-dataset"
    train = next(sample for sample in samples if sample["split"] == "train" and sample["detection_supervision"] == "available")
    loaded = UnifiedDataset([train], root)[0]
    assert loaded["m_det"].item() == 1
    assert loaded["m_seg"].item() == 0
    assert loaded["image"].shape[0] == 3
    assert loaded["boxes"].shape[1] == 4
    assert loaded["mask"].unique().tolist() == [255]
