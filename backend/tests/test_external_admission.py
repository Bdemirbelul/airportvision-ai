"""Admission gates. Synthetic files only. No optimizer and no split rewrite."""

import json
from pathlib import Path

import pytest
from PIL import Image

from app.research.airportvisionnet.v1.admission import decide_raw_label, inspect_yolo_tree
from app.research.airportvisionnet.v1.class_review import import_reviewed, quarantine_queue, train_image_path, write_successor


def test_near_names_are_not_verified_equivalents():
    belt = decide_raw_label("Belt loader")
    container = decide_raw_label("baggage container")
    vest = decide_raw_label("Person Wearing Reflective Vests")
    assert belt["status"] != "VERIFIED_EQUIVALENT"
    assert container["status"] == "INCOMPATIBLE"
    assert vest["candidate"] is None


def test_invalid_yolo_line_is_rejected_and_not_rewritten(tmp_path: Path):
    image = tmp_path / "images" / "train" / "frame.jpg"
    label = tmp_path / "labels" / "train" / "frame.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    Image.new("RGB", (32, 32), (20, 20, 20)).save(image)
    original = "0 0.5 0.5 0 0.2\n1 1.4 0.5 0.2 0.2\n"
    label.write_text(original, encoding="utf-8")
    report = inspect_yolo_tree(tmp_path, annotation_generation="automatic-pseudo-label")
    assert report["decoded"] == 1
    assert report["invalid_boxes"] == 2
    assert report["accepted_boxes"] == 0
    assert report["repairs_applied"] == 0
    assert label.read_text(encoding="utf-8") == original


def test_locked_hash_overlap_is_recorded(tmp_path: Path):
    image = tmp_path / "images" / "train" / "frame.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), (8, 8, 8)).save(image)
    import hashlib

    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    report = inspect_yolo_tree(tmp_path, annotation_generation="human-publisher", locked_sha256={digest})
    assert report["locked_split_sha256_overlaps"] == 1
    assert report["accepted_boxes"] == 0


def test_review_queue_skips_validation(tmp_path: Path):
    image = tmp_path / "train.jpg"
    Image.new("RGB", (8, 8), (1, 2, 3)).save(image)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        '{"samples": ['
        '{"split": "val", "sha256": "valhash", "image": "%s", "quarantined_boxes": [{"className": "person"}]},'
        '{"split": "train", "sha256": "trainhash", "image": "%s", "sequence_id": "ground:03", "source": "airport-ground-operations", "width": 8, "height": 8, "quarantined_boxes": [{"className": "ground support equipment"}]}'
        "]}" % (image.as_posix(), image.as_posix()),
        encoding="utf-8",
    )
    queue = quarantine_queue(manifest, limit=10)
    assert queue["total"] == 1
    assert queue["items"][0]["acceptedClass"] is None
    with pytest.raises(PermissionError):
        train_image_path(manifest, "valhash")


def test_reviewed_import_writes_a_successor_and_leaves_locked_splits(tmp_path: Path):
    source = tmp_path / "airport-unified-v1.0.0" / "manifest.json"
    source.parent.mkdir()
    manifest = {
        "samples": [
            {"split": "val", "sha256": "valhash", "detection_boxes": [{"className": "aircraft", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}]},
            {"split": "train", "sha256": "trainhash", "width": 100, "height": 80, "detection_boxes": [], "quarantined_boxes": [{"className": "person"}], "known_detection_classes": []},
        ]
    }
    source.write_text(json.dumps(manifest), encoding="utf-8")
    review = {
        "id": "trainhash",
        "annotatorId": "reviewer-a",
        "status": "verified",
        "boxes": [{"className": "jet-bridge", "origin": "human", "verified": True, "cx": 0.4, "cy": 0.4, "width": 0.2, "height": 0.2}],
    }
    with pytest.raises(ValueError):
        import_reviewed(manifest, {**review, "practice": True, "id": "practice"})
    with pytest.raises(PermissionError):
        import_reviewed(manifest, {**review, "id": "valhash"})
    with pytest.raises(ValueError):
        import_reviewed(manifest, {**review, "boxes": [{**review["boxes"][0], "className": "person"}]})
    destination = tmp_path / "airport-unified-v2.0.0" / "manifest.json"
    written = write_successor(source, destination, review)
    assert written["written"] is True
    assert written["accepted_boxes"] == 1
    saved = json.loads(destination.read_text(encoding="utf-8"))
    original = json.loads(source.read_text(encoding="utf-8"))
    assert [row for row in saved["samples"] if row["split"] == "val"] == [row for row in original["samples"] if row["split"] == "val"]
    train = next(row for row in saved["samples"] if row["sha256"] == "trainhash")
    assert train["detection_boxes"][0]["className"] == "jet-bridge"
    assert train["quarantined_boxes"][0]["className"] == "person"
    with pytest.raises(ValueError):
        write_successor(source, source, review)
