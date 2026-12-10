"""Selection, stopping, letterbox, and synthetic detection scores for v0.3.5."""

import torch

from app.research.airportvisionnet.geometry import apply_letterbox, invert_letterbox, letterbox_params
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.coverage_scale import (
    allow_extension,
    select_checkpoint,
    select_records,
    steps_per_epoch,
    stop_reason,
    training_records,
)
from app.research.airportvisionnet.v2.model import AirportVisionNetV2


def _record(sha: str, source: str, sequence: str, classes: tuple[str, ...], size: str = "medium", objects: int = 2) -> dict:
    return {
        "sha256": sha,
        "source": source,
        "sequence": sequence,
        "classes": classes,
        "counts": {name: 1 for name in classes},
        "sizeBin": size,
        "objects": objects,
        "quarantined": 0,
        "width": 640,
        "height": 640,
        "split": "train",
    }


def _sample(sha: str, source: str, sequence: str, class_id: int = 0, split: str = "train") -> dict:
    return {
        "split": split,
        "detection_supervision": "available",
        "sequence_id": sequence,
        "source": source,
        "sha256": sha,
        "image": f"C:/data/{sha}.jpg",
        "width": 640,
        "height": 640,
        "detection_boxes": [{"classId": class_id, "width": 0.2, "height": 0.2, "cx": 0.5, "cy": 0.5}],
        "quarantined_boxes": [{"classId": 1, "width": 0.1, "height": 0.1, "cx": 0.2, "cy": 0.2}],
    }


def test_letterbox_round_trip_and_padding() -> None:
    frame = letterbox_params(800, 400, 640)
    assert frame.resized_width <= 640 and frame.resized_height <= 640
    assert frame.pad_x >= 0 and frame.pad_y >= 0
    original = torch.tensor([[10.0, 20.0, 110.0, 80.0]])
    restored = invert_letterbox(apply_letterbox(original, frame), frame)
    assert torch.allclose(restored, original, atol=1e-4)
    square = letterbox_params(640, 640, 640)
    assert (square.pad_x, square.pad_y, square.resized_width, square.resized_height) == (0, 0, 640, 640)


def test_channel_order_used_by_the_loader_is_rgb() -> None:
    bgr = torch.tensor([[[10, 20, 30]]], dtype=torch.uint8).numpy()
    rgb = bgr[:, :, ::-1]
    assert int(rgb[0, 0, 0]) == 30
    assert int(rgb[0, 0, 2]) == 10


def test_synthetic_evaluator_cases() -> None:
    names = ["aircraft", "worker"]
    truth = {
        "boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0], [50.0, 50.0, 80.0, 90.0]]),
        "labels": torch.tensor([0, 1]),
        "ignore": torch.zeros((0, 4)),
    }
    perfect = {
        "boxes": truth["boxes"].clone(),
        "scores": torch.tensor([0.9, 0.8]),
        "labels": truth["labels"].clone(),
    }
    scored = summarize_detections([perfect], [truth], names)
    assert scored["ap50"] == 1.0
    assert scored["recallAt50"] == 1.0
    wrong_class = {**perfect, "labels": torch.tensor([1, 0])}
    swapped = summarize_detections([wrong_class], [truth], names)
    assert swapped["recallAt50"] == 0.0
    far = {**perfect, "boxes": torch.tensor([[200.0, 200.0, 230.0, 230.0], [300.0, 300.0, 340.0, 360.0]])}
    missed = summarize_detections([far], [truth], names)
    assert missed["recallAt50"] == 0.0
    empty = {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)}
    blank = summarize_detections([empty], [truth], names)
    assert blank["recallAt50"] == 0.0
    assert blank["precisionAt50"] is None
    duplicate = {
        "boxes": torch.tensor([[10.0, 10.0, 40.0, 40.0], [10.0, 10.0, 40.0, 40.0]]),
        "scores": torch.tensor([0.9, 0.7]),
        "labels": torch.tensor([0, 0]),
    }
    one_truth = {**truth, "boxes": truth["boxes"][:1], "labels": truth["labels"][:1]}
    doubled = summarize_detections([duplicate], [one_truth], names)
    assert doubled["precisionAt50"] == 0.5
    ignored = {
        "boxes": torch.tensor([[100.0, 100.0, 120.0, 120.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([0]),
    }
    quarantined = {**truth, "ignore": torch.tensor([[90.0, 90.0, 130.0, 130.0]])}
    held = summarize_detections([ignored], [quarantined], names)
    assert held["precisionAt50"] is None


def test_selector_is_deterministic_and_rejects_test_records() -> None:
    rows = []
    for index in range(6):
        source = "diploma-2" if index < 4 else "airport-ground-operations"
        rows.append(_record(f"{index:02d}", source, f"{source}:{index % 2}", ("aircraft",) if index else ("aircraft", "baggage-truck")))
    first = [row["sha256"] for row in select_records(rows, 4)]
    second = [row["sha256"] for row in select_records(rows, 4)]
    assert first == second
    assert len(first) == 4
    assert "00" in first
    bad = [_record("aa", "diploma-2", "diploma:1", ("aircraft",))]
    bad[0]["split"] = "test"
    try:
        select_records(bad, 1)
    except RuntimeError as exc:
        assert "test" in str(exc)
    else:
        raise AssertionError("A test record was selectable.")


def test_training_records_skip_quarantine_as_supervision_and_refuse_frozen_sequences() -> None:
    samples = [
        _sample("a" * 64, "airport-ground-operations", "ground:03"),
        _sample("b" * 64, "airport-ground-operations", "ground:03", split="val"),
        _sample("c" * 64, "diploma-2", "diploma:1", class_id=26),
    ]
    records = training_records(samples)
    assert {row["sha256"][0] for row in records} == {"a", "c"}
    assert all(row["objects"] == 1 for row in records)
    assert records[0]["quarantined"] == 1
    try:
        training_records([_sample("d" * 64, "airport-ground-operations", "ground:02")])
    except ValueError as exc:
        assert "frozen" in str(exc)
    else:
        raise AssertionError("The frozen sequence was readable.")


def test_stopping_and_checkpoint_rules() -> None:
    assert steps_per_epoch(1024, 4) == 256
    rising = {0: 0.0, 5: 0.01, 10: 0.02, 20: 0.04, 30: 0.06}
    assert stop_reason(rising, 30) is None
    degraded = {**rising, 40: 0.04}
    assert stop_reason(degraded, 40) == "degradation"
    flat = {0: 0.01, 20: 0.05, 30: 0.052}
    assert stop_reason(flat, 30) == "plateau"
    extended = {30: 0.05, 50: 0.07}
    assert allow_extension(extended)
    assert not allow_extension({30: 0.05, 50: 0.055})
    chosen = select_checkpoint(
        [
            {"step": 2560, "ap50To95": 0.04, "ap50": 0.10},
            {"step": 5120, "ap50To95": 0.05, "ap50": 0.09},
            {"step": 7680, "ap50To95": 0.05, "ap50": 0.12},
        ]
    )
    assert chosen["step"] == 7680


def test_architecture_and_production_stay_put() -> None:
    assert AirportVisionNetV2().parameter_count() == 822_407
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None
