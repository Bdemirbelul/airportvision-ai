"""Synthetic correctness checks for AirportVisionNet v1. No dataset and no optimizer."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.config import SUPPORTED_RESOLUTIONS, ModelConfig
from app.research.airportvisionnet.v1.contracts import NotInThisPackage, unavailable
from app.research.airportvisionnet.v1.decode import authoritative_score, decode_detections
from app.research.airportvisionnet.v1.geometry import expected_bins, level_boxes
from app.research.airportvisionnet.v1.losses import detection_loss, distribution_focal
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, load_detector, parameter_count, save_detector
from app.research.airportvisionnet.v1.neck import normalized_weighted_sum
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, invert_letterbox, letterbox_params
from app.research.airportvisionnet.v1.registry import build, toy_config
from app.research.airportvisionnet.v1.safety import AUTHORIZATION_ENV, AUTHORIZATION_VALUE, TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.train import main


def _supervised(classes: int = 1) -> torch.Tensor:
    return torch.ones(classes, dtype=torch.bool)


def _forward_loss(model: AirportVisionNetV1, box: torch.Tensor) -> dict[str, torch.Tensor | int]:
    levels, _report = assign_image(box, torch.zeros(box.shape[0], dtype=torch.long), torch.zeros((0, 4)), _supervised(model.config.num_classes), (64, 64), model.config)
    outputs = model(torch.rand(1, 3, 64, 64))
    return detection_loss(outputs, [levels], model.config)


def test_configuration_rejects_invalid_contracts() -> None:
    assert SUPPORTED_RESOLUTIONS == (640, 960, 1280)
    try:
        toy_config(kernel_size=4)
    except ValueError:
        pass
    else:
        raise AssertionError("An even kernel was accepted.")
    try:
        toy_config(distance_prior_bin=99)
    except ValueError:
        pass
    else:
        raise AssertionError("A prior outside the bins was accepted.")
    try:
        build("medium")
    except ValueError:
        pass
    else:
        raise AssertionError("An unknown profile was built.")


def test_backbone_neck_and_heads_have_the_four_strides() -> None:
    model = AirportVisionNetV1(toy_config())
    outputs = model(torch.zeros(1, 3, 64, 64))
    shapes = [tuple(level.shape[-2:]) for level in outputs["cls_logits"]]
    assert shapes == [(16, 16), (8, 8), (4, 4), (2, 2)]
    bins = model.config.reg_max + 1
    assert outputs["distance_logits"][0].shape[1] == 4 * bins
    assert outputs["offset_logits"][0].shape[1] == 2
    assert outputs["cls_logits"][0].shape[1] == 1
    assert model.neck.context_p4 is not None and model.neck.context_p5 is not None
    assert not any(isinstance(layer, nn.MultiheadAttention) for layer in model.modules())
    assert not any(isinstance(layer, (nn.BatchNorm2d, nn.SyncBatchNorm)) for layer in model.modules())


def test_fusion_weights_are_nonnegative_and_normalized() -> None:
    first = torch.ones(1, 1, 2, 2)
    second = torch.full((1, 1, 2, 2), 3.0)
    mixed = normalized_weighted_sum([first, second], torch.zeros(2), 1e-4)
    assert torch.allclose(mixed, torch.full_like(first, 2.0), atol=1e-3)
    weights = torch.nn.functional.softplus(torch.tensor([-30.0, 0.0]))
    assert float(weights.min()) > 0


def test_distribution_round_trip_and_rejects_clamping() -> None:
    bins = 5
    logits = torch.full((1, 4 * bins, 1, 1), -20.0)
    for side in range(4):
        logits[0, side * bins + 3] = 20.0
    boxes, offset, distance = level_boxes(logits, torch.zeros(1, 2, 1, 1), 4, 4)
    assert torch.allclose(distance, torch.full_like(distance, 3.0), atol=1e-4)
    assert torch.allclose(offset, torch.zeros_like(offset), atol=1e-5)
    assert torch.allclose(boxes[0, :, 0, 0], torch.tensor([2 - 12, 2 - 12, 2 + 12, 2 + 12.0]), atol=1e-3)
    mixture = torch.full((1, 4, bins), -40.0)
    mixture[:, :, 2] = torch.log(torch.tensor(0.25))
    mixture[:, :, 3] = torch.log(torch.tensor(0.75))
    assert torch.allclose(expected_bins(mixture, 4), torch.full((1, 4), 2.75), atol=1e-4)
    try:
        distribution_focal(torch.zeros(1, bins), torch.tensor([6.0]))
    except ValueError:
        pass
    else:
        raise AssertionError("An out-of-range distance was clamped or accepted.")


def test_subcell_box_gets_a_half_cell_reference() -> None:
    config = toy_config()
    box = torch.tensor([[10.2, 10.2, 12.0, 13.0]])
    levels, report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), config)
    assert report.placed == 1
    assert report.unmatched == 0
    assert report.fallback_cells >= 1
    assert sum(int(level.positive.sum()) for level in levels) >= 1
    offset = torch.cat([level.offset[:, level.positive].reshape(2, -1) for level in levels if int(level.positive.sum())], dim=1)
    assert float(offset.abs().max()) <= 0.5 + 1e-4
    assert float(offset.abs().sum()) > 0


def test_task_aligned_match_prefers_overlap_over_pure_proximity() -> None:
    config = toy_config(assign_topk=1, num_classes=1)
    box = torch.tensor([[20.0, 20.0, 44.0, 44.0]])
    levels, _geometric = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), config)
    stride = 4
    level = levels[0]
    rows, cols = level.positive.nonzero(as_tuple=True)
    assert rows.numel() >= 1
    far = (int(rows[0]), int(cols[0]))
    boxes = torch.zeros(4, 16, 16)
    scores = torch.full((1, 16, 16), 0.2)
    boxes[:, far[0], far[1]] = box[0]
    scores[0, far[0], far[1]] = 0.9
    predictions = {
        "boxes": [boxes if index == 0 else torch.zeros(4, 64 // stride_i, 64 // stride_i) for index, stride_i in enumerate((4, 8, 16, 32))],
        "scores": [scores if index == 0 else torch.zeros(1, 64 // stride_i, 64 // stride_i) for index, stride_i in enumerate((4, 8, 16, 32))],
    }
    del stride
    matched, report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), config, predictions)
    assert report.placed == 1
    assert bool(matched[0].positive[far])


def test_background_partial_labels_padding_and_empty_images() -> None:
    config = toy_config(num_classes=2)
    supervised = torch.tensor([True, False])
    hidden = torch.tensor([[8.0, 8.0, 24.0, 24.0]])
    levels, report = assign_image(hidden, torch.tensor([1]), torch.zeros((0, 4)), supervised, (64, 64), config)
    assert report.placed == 0
    assert bool(levels[0].ignore[2, 2])
    assert not bool(levels[0].positive.any())
    covered = torch.tensor([[0.0, 0.0, 64.0, 64.0]])
    empty_boxes = torch.zeros((0, 4))
    ignored, _report = assign_image(empty_boxes, torch.zeros(0, dtype=torch.long), covered, _supervised(), (64, 64), toy_config())
    assert all(bool(level.ignore.all()) for level in ignored)
    model = AirportVisionNetV1(toy_config())
    loss = detection_loss(model(torch.zeros(1, 3, 64, 64)), [ignored], model.config)
    assert int(loss["positives"]) == 0 and int(loss["negatives"]) == 0
    assert torch.isfinite(loss["total"])
    bare, _bare_report = assign_image(empty_boxes, torch.zeros(0, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), model.config)
    bare_loss = detection_loss(model(torch.zeros(1, 3, 64, 64)), [bare], model.config)
    assert int(bare_loss["positives"]) == 0 and int(bare_loss["negatives"]) > 0
    assert torch.isfinite(bare_loss["total"])
    frame = letterbox_params(1280, 720, 640)
    pads = frame.pad_y > 0
    assert pads
    restored = invert_letterbox(apply_letterbox(torch.tensor([[10.0, 20.0, 40.0, 50.0]]), frame), frame)
    assert torch.allclose(restored, torch.tensor([[10.0, 20.0, 40.0, 50.0]]), atol=1e-4)


def test_outside_and_unrepresentable_objects_are_reported() -> None:
    outside, outside_report = assign_image(
        torch.tensor([[-30.0, 10.0, -10.0, 20.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        _supervised(),
        (64, 64),
        toy_config(),
    )
    assert outside_report.outside_canvas == 1 and outside_report.unmatched == 1
    assert not any(bool(level.positive.any()) for level in outside)
    huge, huge_report = assign_image(
        torch.tensor([[0.0, 0.0, 120.0, 120.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        _supervised(),
        (128, 128),
        toy_config(reg_max=1, distance_prior_bin=1),
    )
    assert huge_report.unrepresentable == 1 and huge_report.placed == 0
    assert not any(bool(level.positive.any()) for level in huge)
    assert huge_report.reasons


def test_colliding_objects_are_counted() -> None:
    config = toy_config(assign_topk=1, center_radius=0.25)
    boxes = torch.tensor([[8.0, 8.0, 14.0, 14.0], [9.0, 9.0, 15.0, 15.0]])
    _levels, report = assign_image(boxes, torch.zeros(2, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), config)
    assert report.collisions >= 1
    assert report.placed >= 1


def test_synthetic_loss_is_finite_and_reaches_the_heads() -> None:
    model = AirportVisionNetV1(toy_config())
    model.train()
    loss = _forward_loss(model, torch.tensor([[12.0, 16.0, 40.0, 36.0]]))
    assert int(loss["positives"]) > 0
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert model.heads.cls.weight.grad is not None and torch.isfinite(model.heads.cls.weight.grad).all()
    assert model.heads.dist.weight.grad is not None and float(model.heads.dist.weight.grad.abs().sum()) > 0
    assert float(model.backbone.stem[0].conv.weight.grad.abs().sum()) > 0
    checked = AirportVisionNetV1(toy_config(checkpoint_stages=True))
    checked.train()
    checked_loss = _forward_loss(checked, torch.tensor([[12.0, 16.0, 40.0, 36.0]]))
    checked_loss["total"].backward()
    assert torch.isfinite(checked.heads.cls.bias.grad).all()


def test_checkpoint_round_trip_and_score_contract() -> None:
    model = AirportVisionNetV1(toy_config())
    model.eval()
    path = Path(__file__).with_name("_v1_toy.pt")
    save_detector(model, str(path))
    try:
        restored = load_detector(str(path))
        restored.eval()
        image = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            original = model(image)
            copied = restored(image)
        assert torch.allclose(original["cls_logits"][0], copied["cls_logits"][0])
        decoded = decode_detections(original, image_size=(64, 64), reg_max=model.config.reg_max, confidence_threshold=None)
        operational = decode_detections(original, image_size=(64, 64), reg_max=model.config.reg_max, confidence_threshold=0.05)
        assert decoded[0]["scores"].numel() > 0
        assert float(decoded[0]["scores"].max()) < 0.05
        assert operational[0]["boxes"].shape[0] == 0
        available = torch.cat([authoritative_score(level[0]).reshape(-1) for level in original["cls_logits"]])
        for score in decoded[0]["scores"]:
            assert bool(torch.isclose(available, score, atol=1e-5).any())
    finally:
        path.unlink(missing_ok=True)


def test_scores_match_the_classification_probability() -> None:
    logits = torch.tensor([0.0, 2.0])
    assert torch.allclose(authoritative_score(logits), logits.sigmoid())


def test_training_lock_rejects_an_unauthorized_entry() -> None:
    previous = os.environ.pop(AUTHORIZATION_ENV, None)
    try:
        try:
            require_training_authorization(False)
        except TrainingNotAuthorized:
            pass
        else:
            raise AssertionError("Training ran without authorization.")
        try:
            main([])
        except TrainingNotAuthorized:
            pass
        else:
            raise AssertionError("The training entry started without a flag.")
        assert main(["--authorize-training"]) == 0
        os.environ[AUTHORIZATION_ENV] = AUTHORIZATION_VALUE
        require_training_authorization(False)
    finally:
        if previous is None:
            os.environ.pop(AUTHORIZATION_ENV, None)
        else:
            os.environ[AUTHORIZATION_ENV] = previous


def test_future_modules_do_not_fabricate_outputs() -> None:
    try:
        unavailable("optical flow")
    except NotInThisPackage:
        pass
    else:
        raise AssertionError("A future module returned a value.")


def test_production_detector_is_unchanged() -> None:
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert isinstance(production.segmentation_head, nn.Conv2d)


def test_profiles_instantiate_and_scale() -> None:
    counts = {}
    for name in ("base", "large", "xl"):
        model = build(name)
        counts[name] = parameter_count(model)
        model.eval()
        with torch.no_grad():
            outputs = model(torch.zeros(1, 3, 64, 64))
        assert outputs["cls_logits"][0].shape[-2:] == (16, 16)
        assert outputs["cls_logits"][0].shape[1] == 18
    assert counts == {"base": 14_358_116, "large": 23_449_904, "xl": 40_880_624}
    assert isinstance(build("base").config, ModelConfig)
