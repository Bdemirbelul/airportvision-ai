"""Coordinate transforms, ignore gradients, and dataset accounting identities."""

import json
from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.geometry import (
    apply_letterbox,
    decode_ltrb_point,
    encode_ltrb,
    inverse_stretch_boxes,
    invert_letterbox,
    letterbox_params,
    stretch_boxes,
)
from app.research.airportvisionnet.loss import airportvision_loss, giou_loss
from app.research.airportvisionnet.metrics import average_precision, summarize_detections
from app.research.unified.accounting import account, stem_of


def test_stretch_letterbox_and_stride_round_trip():
    box = torch.tensor([[10.0, 20.0, 40.0, 80.0]])
    stretched = stretch_boxes(box, 100, 200, 50)
    assert torch.allclose(inverse_stretch_boxes(stretched, 100, 200, 50), box)
    frame = letterbox_params(100, 200, 64)
    moved = apply_letterbox(box, frame)
    assert torch.allclose(apply_letterbox(torch.zeros(0, 4), frame), torch.zeros(0, 4))
    inverted = invert_letterbox(moved, frame)
    assert torch.allclose(inverted, box)
    encoded = encode_ltrb(box[0], 25.0, 50.0, 8)
    assert torch.allclose(decode_ltrb_point(encoded, 25.0, 50.0, 8), box[0])


def test_identical_boxes_have_zero_giou_loss_and_disjoint_boxes_do_not():
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert float(giou_loss(box, box)) == 0.0
    assert float(giou_loss(box, torch.tensor([[20.0, 20.0, 30.0, 30.0]]))) > 1.0


def test_ignored_and_unsupervised_logits_receive_no_gradient():
    objectness = torch.zeros(1, 1, 4, 4, requires_grad=True)
    logits = torch.zeros(1, 2, 4, 4, requires_grad=True)
    outputs = {
        "detection": [{"box": torch.ones(1, 4, 4, 4), "objectness": objectness, "logits": logits}],
        "strides": (8,),
        "segmentation": torch.zeros(1, 1, 2, 2),
        "segmentation_stride": 4,
    }
    sample = {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[8.0, 8.0, 20.0, 20.0]]),
        "labels": torch.tensor([0]),
        "ignore_boxes": torch.tensor([[24.0, 24.0, 40.0, 40.0]]),
        "supervised": torch.tensor([True, False]),
        "mask": torch.full((32, 32), 255, dtype=torch.uint8),
    }
    airportvision_loss(outputs, [sample]).total.backward()
    assert objectness.grad is not None
    assert float(objectness.grad[0, 0, 3, 3]) == 0.0
    assert float(logits.grad[0, 1].abs().sum()) == 0.0
    assert float(logits.grad[0, 0].abs().sum()) > 0.0


def test_absent_detection_does_not_train_detection_logits():
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    outputs = {
        "detection": [{"box": torch.ones(1, 4, 2, 2, requires_grad=True), "objectness": torch.zeros(1, 1, 2, 2), "logits": logits}],
        "strides": (8,),
        "segmentation": torch.zeros(1, 1, 1, 1, requires_grad=True),
        "segmentation_stride": 4,
    }
    sample = {
        "detection": False,
        "segmentation": False,
        "boxes": torch.zeros((0, 4)),
        "labels": torch.zeros((0,), dtype=torch.long),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.tensor([True]),
        "mask": torch.full((16, 16), 255, dtype=torch.uint8),
    }
    airportvision_loss(outputs, [sample]).total.backward()
    assert logits.grad is None or float(logits.grad.abs().sum()) == 0.0


def test_ignored_pixels_do_not_enter_dice_and_weights_are_capped():
    from app.research.airportvisionnet.segment import class_weights_from_counts, masked_dice

    logits = torch.zeros(1, 2, 4, 4, requires_grad=True)
    ignored = torch.full((1, 4, 4), 255)
    masked_dice(logits, ignored).backward()
    assert logits.grad is not None
    assert float(logits.grad.abs().sum()) == 0.0
    weights = class_weights_from_counts(torch.tensor([1000.0, 1.0]))
    assert float(weights.max()) <= 10.0
    assert float(weights[1]) > float(weights[0])


def test_resume_refuses_a_silent_overwrite(tmp_path: Path, monkeypatch):
    from app.research.airportvisionnet.train import TrainConfig, execute

    monkeypatch.setattr("app.research.airportvisionnet.train.run_directory", lambda run_id: tmp_path / run_id)
    image = torch.rand(3, 64, 64)
    target = {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]),
        "labels": torch.tensor([0]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.zeros(18, dtype=torch.bool),
        "mask": torch.full((64, 64), 255, dtype=torch.uint8),
    }
    target["supervised"][0] = True
    prepared = {"train": [(image, target)], "val": [(image, target)]}
    first = execute(TrainConfig(run_id="unit", epochs=1, batch_size=1, image_size=64, patience=5), prepared)
    assert len(first["history"]) == 1
    with pytest.raises(FileExistsError):
        execute(TrainConfig(run_id="unit", epochs=1, batch_size=1, image_size=64, patience=5), prepared)
    resumed = execute(TrainConfig(run_id="unit", epochs=2, batch_size=1, image_size=64, patience=5, resume=True), prepared)
    assert [row["epoch"] for row in resumed["history"]] == [1, 2]
    assert resumed["frozenTestUsed"] is False


def test_average_precision_is_one_for_a_perfect_match():
    assert average_precision([True], [0.9], 1) == 1.0
    assert average_precision([], [], 0) is None


def test_detection_metrics_stay_inside_one_image():
    box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    predictions = [
        {"boxes": box.view(1, 4), "scores": torch.tensor([0.9]), "labels": torch.tensor([0])},
        {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)},
    ]
    truths = [
        {"boxes": torch.zeros((0, 4)), "labels": torch.zeros(0, dtype=torch.long), "ignore": torch.zeros((0, 4))},
        {"boxes": box.view(1, 4), "labels": torch.tensor([0]), "ignore": torch.zeros((0, 4))},
    ]
    crossed = summarize_detections(predictions, truths, ["aircraft"])
    assert crossed["perClass"]["aircraft"]["ap50"] == 0.0
    assert crossed["recallAt50"] == 0.0
    same = summarize_detections(
        [{"boxes": box.view(1, 4), "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}],
        [{"boxes": box.view(1, 4), "labels": torch.tensor([0]), "ignore": torch.zeros((0, 4))}],
        ["aircraft"],
    )
    assert same["perClass"]["aircraft"]["ap50"] == 1.0
    assert same["precisionAt50"] == 1.0
    assert same["recallAt50"] == 1.0
    large = torch.tensor([0.0, 0.0, 100.0, 100.0])
    small = torch.tensor([200.0, 200.0, 210.0, 210.0])
    sized = summarize_detections(
        [{"boxes": torch.stack((large, small)), "scores": torch.tensor([0.99, 0.5]), "labels": torch.tensor([0, 0])}],
        [{"boxes": torch.stack((large, small)), "labels": torch.tensor([0, 0]), "ignore": torch.zeros((0, 4))}],
        ["aircraft"],
    )
    assert sized["smallAp50"] == 1.0


def test_accounting_separates_sources_and_does_not_invent_originals():
    samples = [
        _sample("airport-ground-operations", "ground:03", "train", "03_sample_a_jpg.rf.b.jpg", "aa", True),
        _sample("airport-ground-operations", "ground:03", "train", "03_sample_a_jpg.rf.a.jpg", "bb", True),
        _sample("airport-ground-operations", "ground:02", "test", "02_sample_c_jpg.rf.a.jpg", "cc", True),
        _sample("diploma-2", "diploma:video:clip", "val", "clip_jpg.rf.a.jpg", "dd", False),
        _sample("diploma-2", "diploma:video:clip", "val", "clip_jpg.rf.b.jpg", "ee", False),
        _sample("diploma-2", "diploma:video:clip", "val", "clip_jpg.rf.c.jpg", "ff", True),
    ]
    report = account(samples)
    assert report["files"] == 6
    assert report["groundFiles"] == 3
    assert report["groundPairedStems"] == 1
    assert report["heldOutCopiesBySource"]["airport-ground-operations"] == 1
    assert report["heldOutCopiesBySource"]["diploma-2"] == 2
    assert report["originalsIdentified"] == 0
    assert report["stemsCrossingSplits"] == []
    assert stem_of("03_sample_a_jpg.rf.b.jpg") == "03_sample_a_jpg"
    summary = json.loads((Path(__file__).resolve().parents[2] / "docs" / "research" / "airport-unified-v1.1.0-summary.json").read_text(encoding="utf-8"))
    filename_held = summary["evaluationPairMatesHeldOutOfMetrics"]
    assert sum(filename_held.values()) == 3962
    copies = summary["sourceStems"]
    ground_mates = copies["airport-ground-operations:2"]
    diploma_mates = (
        copies["diploma-2:2"]
        + copies["diploma-2:3"] * 2
        + copies["diploma-2:4"] * 3
        + copies["diploma-2:5"] * 4
        + copies["diploma-2:6"] * 5
    )
    assert ground_mates + diploma_mates == 3962
    assert summary["groundSequenceFiles"]["ground:02"] == 448


def _sample(source: str, sequence: str, split: str, name: str, digest: str, detection: bool) -> dict:
    return {
        "source": source,
        "sequence_id": sequence,
        "split": split,
        "image": name,
        "sha256": digest,
        "detection_supervision": "available" if detection else "absent",
    }
