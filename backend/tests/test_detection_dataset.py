import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.cli.detection_dataset import main
from app.config import Settings, get_settings
from app.schemas.detection_dataset import DetectionDatasetError
from app.schemas.evaluation import AnnotationInput, DatasetCreate, DatasetVideoInput
from app.services.datasets import add_annotation, add_video, create_dataset
from app.services.detection_dataset import (
    ExtractRequest,
    export_dataset,
    extract_frames,
    inspect_text,
    split_dataset,
    validate_dataset,
)
from app.services.detection_labels import parse_yolo_label
from app.services.detection_split import assign_splits, group_quotas


def test_group_quotas_follow_seventy_fifteen_fifteen():
    assert group_quotas(1) == {"train": 1, "val": 0, "test": 0}
    assert group_quotas(3) == {"train": 2, "val": 1, "test": 0}
    assert group_quotas(4) == {"train": 3, "val": 1, "test": 0}
    assert group_quotas(5) == {"train": 3, "val": 1, "test": 1}
    assert group_quotas(20) == {"train": 14, "val": 3, "test": 3}


def test_assign_splits_is_seeded_and_keeps_group_counts():
    groups = [(f"g{index:02d}", 1) for index in range(20)]
    first = assign_splits(groups, 1)
    assert first == assign_splits(groups, 1)
    assert first != assign_splits(groups, 2)
    counts = {name: 0 for name in ("train", "val", "test")}
    for split in first.values():
        counts[split] += 1
    assert counts == {"train": 14, "val": 3, "test": 3}


def test_yolo_boxes_accept_aircraft_and_reject_invalid_coordinates():
    boxes, errors = parse_yolo_label("0 0.50 0.40 0.20 0.15\n\n0 0.5 0.5 1 1\n", "labels/frame.txt")
    assert errors == []
    assert len(boxes) == 2
    assert boxes[0].class_id == 0

    _boxes, empty_errors = parse_yolo_label("\n  \n", "labels/empty.txt")
    assert empty_errors == []
    assert _boxes == []

    _boxes, class_errors = parse_yolo_label("2 0.5 0.5 0.2 0.2", "labels/frame.txt")
    assert class_errors[0] == "labels/frame.txt line 1: class must be 0 (aircraft). Found 2."

    _boxes, outside_errors = parse_yolo_label("0 0.05 0.50 0.20 0.20", "labels/frame.txt")
    assert "extends outside the image" in outside_errors[0]
    assert "Shrink the box" in outside_errors[0]

    _boxes, field_errors = parse_yolo_label("0 0.5 0.5 0.2", "labels/frame.txt")
    assert "expected 5 fields" in field_errors[0]

    _boxes, number_errors = parse_yolo_label("0 center 0.5 0.2 0.2", "labels/frame.txt")
    assert "cx must be a number" in number_errors[0]


def test_frame_extraction_samples_by_stride_and_keeps_provenance(tmp_path):
    settings = _settings(tmp_path)
    _register_video(settings, "field-notes", "cam-a", _upload(1), "session-a", frames=6)
    result = extract_frames(settings, _request("aircraft-v1", "field-notes", "cam-a", frame_stride=2))

    assert result.frames_extracted == 3
    assert result.frame_stride == 2
    assert result.labels_written == 0
    assert result.camera_group == "session-a"
    label_dir = settings.detection_dataset_path / "aircraft-v1" / "labels"
    assert list(label_dir.glob("*.txt")) == []

    manifest = _manifest(settings, "aircraft-v1")
    assert manifest["copiedFromActivityAnnotations"] is False
    assert manifest["copiedFromDetector"] is False
    assert manifest["labelBoundary"].startswith("Bounding boxes that count as ground truth come only from operator-saved")
    assert [sample["frameIndex"] for sample in manifest["samples"]] == [0, 2, 4]
    assert [sample["timestampSec"] for sample in manifest["samples"]] == [0.0, 0.2, 0.4]
    sample = manifest["samples"][0]
    assert sample["sourceId"] == "cam-a"
    assert sample["uploadId"] == _upload(1)
    assert sample["sessionId"] == "session-a"
    assert sample["cameraGroup"] == "session-a"
    assert sample["sourceDatasetId"] == "field-notes"
    assert sample["provenance"] == "Synthetic test clip stored for the detection pipeline."
    assert sample["license"] == "Test license"
    assert sample["split"] == "unassigned"
    assert sample["labelStatus"] == "unlabeled"
    assert sample["image"] == f"images/{sample['sampleId']}.jpg"
    assert len(sample["sha256"]) == 64
    assert str(tmp_path) not in json.dumps(manifest)
    image = settings.detection_dataset_path / "aircraft-v1" / sample["image"]
    assert image.is_file()

    with pytest.raises(DetectionDatasetError, match="already in detection dataset"):
        extract_frames(settings, _request("aircraft-v1", "field-notes", "cam-a", frame_stride=2))
    assert len(_manifest(settings, "aircraft-v1")["samples"]) == 3


def test_interval_sampling_uses_the_video_frame_rate(tmp_path):
    settings = _settings(tmp_path)
    _register_video(settings, "field-notes", "cam-a", _upload(1), "session-a", frames=10, fps=10)
    result = extract_frames(
        settings,
        ExtractRequest(dataset_id="aircraft-v1", video_dataset_id="field-notes", video_id="cam-a", interval_sec=0.5),
    )
    manifest = _manifest(settings, "aircraft-v1")
    assert result.frame_stride == 5
    assert [sample["frameIndex"] for sample in manifest["samples"]] == [0, 5]
    assert manifest["samples"][1]["timestampSec"] == pytest.approx(0.5)


def test_activity_intervals_are_not_copied_as_boxes(tmp_path):
    settings = _settings(tmp_path)
    _register_video(settings, "field-notes", "cam-a", _upload(1), "session-a", frames=2)
    add_annotation(
        settings,
        "field-notes",
        AnnotationInput(
            video_id="cam-a",
            annotator_id="annotator-01",
            start_timestamp_sec=0.0,
            end_timestamp_sec=1.0,
            activity="landing",
            license="Test license",
        ),
    )
    extract_frames(settings, _request("aircraft-v1", "field-notes", "cam-a", frame_stride=1))
    text = inspect_text(settings, "aircraft-v1")
    assert "Activity interval labels stored for field-notes: 1." in text
    assert "not bounding boxes" in text
    assert "Boxes: 0." in text
    activity = inspect_text(settings, "field-notes")
    assert "This is not a detection dataset." in activity
    assert "Activity interval labels stored for field-notes: 1." in activity


def test_validation_reports_boxes_negatives_orphans_and_duplicates(tmp_path):
    settings = _settings(tmp_path)
    _register_video(settings, "field-notes", "cam-a", _upload(1), "session-a", frames=2)
    extract_frames(settings, _request("aircraft-v1", "field-notes", "cam-a", frame_stride=1))
    samples = _manifest(settings, "aircraft-v1")["samples"]
    first, second = samples[0]["sampleId"], samples[1]["sampleId"]
    _write_label(settings, "aircraft-v1", first, "0 0.50 0.40 0.20 0.15\n")
    _write_label(settings, "aircraft-v1", second, "")
    report = validate_dataset(settings, "aircraft-v1")
    assert report.ok is True
    assert report.positive == 1
    assert report.negative == 1
    assert report.unlabeled == 0
    assert report.box_count == 1
    assert report.errors == []

    _write_label(settings, "aircraft-v1", first, "2 0.50 0.40 0.20 0.15\n0 0.05 0.50 0.20 0.20\n")
    (settings.detection_dataset_path / "aircraft-v1" / "labels" / "orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    image_dir = settings.detection_dataset_path / "aircraft-v1" / "images"
    (image_dir / f"{second}.jpg").write_bytes((image_dir / f"{first}.jpg").read_bytes())
    invalid = validate_dataset(settings, "aircraft-v1", require_labels=True)
    assert invalid.ok is False
    joined = "\n".join(invalid.errors)
    assert f"labels/{first}.txt line 1: class must be 0 (aircraft). Found 2." in joined
    assert "extends outside the image" in joined
    assert "labels/orphan.txt has no matching image" in joined
    assert "Duplicate image content" in joined
    assert first in joined and second in joined


def test_grouped_split_does_not_divide_a_source_video(tmp_path):
    settings = _settings(tmp_path)
    create_dataset(settings, DatasetCreate(id="field-notes", name="Field notes", split="unassigned"))
    for index in range(5):
        _add_video(settings, "field-notes", f"cam-{index}", _upload(index + 1), f"session-{index}", frames=2, tone=index + 1)
        extract_frames(settings, _request("aircraft-v1", "field-notes", f"cam-{index}", frame_stride=1))
    first = split_dataset(settings, "aircraft-v1", 11)
    second = split_dataset(settings, "aircraft-v1", 11)
    other = split_dataset(settings, "aircraft-v1", 12)

    assert first.sample_counts == {"train": 6, "val": 2, "test": 2}
    assert first.group_assignments == second.group_assignments
    assert first.group_assignments != other.group_assignments
    manifest = _manifest(settings, "aircraft-v1")
    splits_for_source: dict[str, set[str]] = {}
    splits_for_group: dict[str, set[str]] = {}
    for sample in manifest["samples"]:
        splits_for_source.setdefault(sample["sourceId"], set()).add(sample["split"])
        splits_for_group.setdefault(sample["cameraGroup"], set()).add(sample["split"])
        assert sample["split"] == other.group_assignments[sample["cameraGroup"]]
    assert all(len(splits) == 1 for splits in splits_for_source.values())
    assert all(len(splits) == 1 for splits in splits_for_group.values())
    assert manifest["seed"] == 12


def test_export_writes_ultralytics_tree_and_manifest(tmp_path):
    settings = _settings(tmp_path)
    create_dataset(settings, DatasetCreate(id="field-notes", name="Field notes", split="unassigned"))
    for index in range(5):
        _add_video(settings, "field-notes", f"cam-{index}", _upload(index + 1), f"session-{index}", frames=1, tone=index + 1)
        extract_frames(settings, _request("aircraft-v1", "field-notes", f"cam-{index}", frame_stride=1))
    samples = _manifest(settings, "aircraft-v1")["samples"]
    _write_label(settings, "aircraft-v1", samples[0]["sampleId"], "")
    for sample in samples[1:]:
        _write_label(settings, "aircraft-v1", sample["sampleId"], "0 0.50 0.50 0.25 0.25\n")
    with pytest.raises(DetectionDatasetError, match="still unassigned"):
        export_dataset(settings, "aircraft-v1", "v1")
    split_dataset(settings, "aircraft-v1", 11)
    exported = export_dataset(settings, "aircraft-v1", "v1")

    root = settings.detection_dataset_path / "aircraft-v1" / "exports" / "v1"
    yaml_text = (root / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml_text
    assert "val: images/val" in yaml_text
    assert "test: images/test" in yaml_text
    assert "0: aircraft" in yaml_text
    assert not any(line.startswith("path:") or line.startswith("download:") for line in yaml_text.splitlines())
    assert exported.sample_counts == {"train": 3, "val": 1, "test": 1}
    assert exported.relative_directory == "aircraft-v1/exports/v1"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["exportVersion"] == "v1"
    assert manifest["copiedFromDetector"] is False
    assert str(tmp_path) not in json.dumps(manifest)
    groups_by_split: dict[str, set[str]] = {}
    for sample in manifest["samples"]:
        split = sample["split"]
        groups_by_split.setdefault(split, set()).add(sample["cameraGroup"])
        image = root / sample["image"]
        label = root / sample["label"]
        assert image.is_file()
        assert label.is_file()
        assert sample["uploadId"]
        assert sample["provenance"]
        assert sample["license"]
        assert sample["frameIndex"] == 0
    assert set(groups_by_split) == {"train", "val", "test"}
    flat_groups = [group for groups in groups_by_split.values() for group in groups]
    assert len(flat_groups) == len(set(flat_groups))
    empty = next(sample for sample in manifest["samples"] if sample["labelStatus"] == "negative")
    assert (root / empty["label"]).read_text(encoding="utf-8") == ""
    boxed = next(sample for sample in manifest["samples"] if sample["labelStatus"] == "positive")
    assert (root / boxed["label"]).read_text(encoding="utf-8") == "0 0.50 0.50 0.25 0.25\n"


def test_cli_validate_returns_the_box_error(tmp_path, monkeypatch, capsys):
    _point_settings(monkeypatch, tmp_path)
    try:
        settings = _settings(tmp_path)
        _register_video(settings, "field-notes", "cam-a", _upload(1), "session-a", frames=1)
        extract_frames(settings, _request("aircraft-v1", "field-notes", "cam-a", frame_stride=1))
        sample_id = _manifest(settings, "aircraft-v1")["samples"][0]["sampleId"]
        _write_label(settings, "aircraft-v1", sample_id, "0 1.4 0.5 0.2 0.2\n")

        code = main(["validate", "--id", "aircraft-v1"])
        captured = capsys.readouterr()
        assert code == 1
        assert "is outside 0..1" in captured.err
        assert "Use normalized coordinates" in captured.err
    finally:
        get_settings.cache_clear()


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        upload_dir=str(tmp_path / "uploads"),
        analysis_dir=str(tmp_path / "analyses"),
        datasets_dir=str(tmp_path / "datasets"),
        annotations_dir=str(tmp_path / "annotations"),
        evaluations_dir=str(tmp_path / "evaluations"),
        imports_dir=str(tmp_path / "imports"),
        detection_datasets_dir=str(tmp_path / "detection-datasets"),
        models_dir=str(tmp_path / "models"),
    )


def _point_settings(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setenv("DATASETS_DIR", str(tmp_path / "datasets"))
    monkeypatch.setenv("ANNOTATIONS_DIR", str(tmp_path / "annotations"))
    monkeypatch.setenv("EVALUATIONS_DIR", str(tmp_path / "evaluations"))
    monkeypatch.setenv("IMPORTS_DIR", str(tmp_path / "imports"))
    monkeypatch.setenv("DETECTION_DATASETS_DIR", str(tmp_path / "detection-datasets"))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    get_settings.cache_clear()


def _request(dataset_id: str, video_dataset_id: str, video_id: str, *, frame_stride: int) -> ExtractRequest:
    return ExtractRequest(
        dataset_id=dataset_id,
        dataset_name="Airport aircraft",
        video_dataset_id=video_dataset_id,
        video_id=video_id,
        frame_stride=frame_stride,
    )


def _register_video(settings: Settings, dataset_id: str, video_id: str, upload_id: str, session_id: str, frames: int, fps: float = 10) -> None:
    create_dataset(settings, DatasetCreate(id=dataset_id, name="Field notes", split="unassigned"))
    _add_video(settings, dataset_id, video_id, upload_id, session_id, frames=frames, fps=fps)


def _add_video(
    settings: Settings,
    dataset_id: str,
    video_id: str,
    upload_id: str,
    session_id: str,
    frames: int,
    fps: float = 10,
    tone: int = 0,
) -> None:
    _write_video(settings.upload_path / f"{upload_id}.mp4", frames, fps, tone)
    add_video(
        settings,
        dataset_id,
        DatasetVideoInput(
            video_id=video_id,
            upload_id=upload_id,
            provenance="Synthetic test clip stored for the detection pipeline.",
            license="Test license",
            session_id=session_id,
            duration_sec=frames / fps,
        ),
    )


def _write_video(path: Path, frames: int, fps: float, tone: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 24))
    if not writer.isOpened():
        raise RuntimeError("OpenCV could not create a test video")
    try:
        for index in range(frames):
            image = np.zeros((24, 32, 3), dtype=np.uint8)
            image[:, :] = ((index * 15 + tone * 20) % 256, 40 + tone, 90)
            image[0, 0] = (index, tone, 0)
            writer.write(image)
    finally:
        writer.release()


def _write_label(settings: Settings, dataset_id: str, sample_id: str, text: str) -> None:
    path = settings.detection_dataset_path / dataset_id / "labels" / f"{sample_id}.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _manifest(settings: Settings, dataset_id: str) -> dict:
    path = settings.detection_dataset_path / dataset_id / "manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _upload(number: int) -> str:
    return f"00000000-0000-4000-8000-{number:012d}"
