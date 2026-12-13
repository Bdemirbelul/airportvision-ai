"""Detection-head dynamics for v1.1. No optimizer step and no airport images.

These tests lock the measurements from the Phase 3 audit. They do not raise
the confidence threshold, replace quality focal loss, or add a quality head.
"""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from app.research.airportvisionnet.v1.assignment import LevelTarget, _ordinary_candidates, assign_image
from app.research.airportvisionnet.v1.candidate_audit import audit_candidates, classify_detection
from app.research.airportvisionnet.v1.checkpoints import SCHEMA, load_research_weights
from app.research.airportvisionnet.v1.decode import evaluation_decode_config
from app.research.airportvisionnet.v1.execution import _detection_targets
from app.research.airportvisionnet.v1.geometry import box_iou, level_boxes
from app.research.airportvisionnet.v1.losses import detection_loss, distribution_focal, quality_focal
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.registry import build, toy_config, v11_config, v11_level_bias_parameters
from app.research.airportvisionnet.v1.scale import regression_limits


def _supervised(classes: int) -> torch.Tensor:
    return torch.ones(classes, dtype=torch.bool)


def _square(canvas: float, side: float) -> torch.Tensor:
    center = canvas / 2.0
    half = side / 2.0
    return torch.tensor([[center - half, center - half, center + half, center + half]])


def _peak(logits: torch.Tensor, row: int, col: int, reg_max: int, bin_index: int) -> None:
    bins = reg_max + 1
    for side in range(4):
        start = side * bins
        logits[0, start : start + bins, row, col] = 0
        logits[0, start + bin_index, row, col] = 8.0


def _distance_logits(height: int, width: int, reg_max: int, bin_index: int) -> torch.Tensor:
    bins = reg_max + 1
    logits = torch.zeros(1, 4 * bins, height, width)
    for side in range(4):
        logits[0, side * bins + bin_index] = 8.0
    return logits


def _level_target(
    stride: int,
    height: int,
    width: int,
    row: int,
    col: int,
    label: int,
    box: torch.Tensor,
    distance: torch.Tensor,
    classes: int,
) -> LevelTarget:
    positive = torch.zeros(height, width, dtype=torch.bool)
    positive[row, col] = True
    labels = torch.zeros(height, width, dtype=torch.long)
    labels[row, col] = label
    stored_box = torch.zeros(4, height, width)
    stored_box[:, row, col] = box
    stored_distance = torch.zeros(4, height, width)
    stored_distance[:, row, col] = distance
    return LevelTarget(
        stride=stride,
        positive=positive,
        ignore=torch.zeros(height, width, dtype=torch.bool),
        label=labels,
        box=stored_box,
        distance=stored_distance,
        offset=torch.zeros(2, height, width),
        supervised=_supervised(classes),
    )


def _outputs(cls: torch.Tensor, distance: torch.Tensor, offset: torch.Tensor, stride: int) -> dict:
    return {
        "strides": [torch.tensor(stride)],
        "cls_logits": [cls],
        "distance_logits": [distance],
        "offset_logits": [offset],
        "distance_unit_scale": torch.tensor([1.0]),
    }


def test_quality_target_increases_the_positive_classification_gradient() -> None:
    """At the 0.01 prior, a low IoU target barely moves the logit. A target of 1 does."""
    prior = math.log(0.01 / 0.99)
    magnitudes = []
    for target in (0.05, 0.2, 0.5, 1.0):
        logit = torch.tensor(prior, requires_grad=True)
        quality_focal(logit, torch.tensor(target), 2.0).backward()
        assert logit.grad is not None
        assert float(logit.grad) < 0.0
        magnitudes.append(abs(float(logit.grad)))
    assert magnitudes[0] < magnitudes[1] < magnitudes[2] < magnitudes[3]
    assert magnitudes[0] < magnitudes[3] / 100.0


def test_detached_iou_does_not_route_classification_gradients_into_the_box_head() -> None:
    reg_max = 4
    distance = _distance_logits(2, 2, reg_max, 1).requires_grad_(True)
    offset = torch.zeros(1, 2, 2, 2, requires_grad=True)
    cls = torch.full((1, 1, 2, 2), math.log(0.01 / 0.99), requires_grad=True)
    decoded, _offset, expected = level_boxes(distance, offset, 8, reg_max, 1.0)
    truth = decoded[0, :, 0, 0].detach()
    target = _level_target(8, 2, 2, 0, 0, 0, truth, expected[0, :, 0, 0].detach(), 1)
    config = replace(toy_config(num_classes=1, reg_max=reg_max), loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0)
    loss = detection_loss(_outputs(cls, distance, offset, 8), [[target]], config)
    loss["total"].backward()
    assert cls.grad is not None and float(cls.grad.abs().sum()) > 0.0
    assert distance.grad is not None and float(distance.grad.abs().max()) == 0.0
    assert offset.grad is not None and float(offset.grad.abs().max()) == 0.0


def test_low_quality_target_shrinks_classification_but_localization_still_flows() -> None:
    reg_max = 4
    stride = 8
    distance = _distance_logits(2, 2, reg_max, 2)
    offset = torch.zeros(1, 2, 2, 2)
    decoded, _offset, expected = level_boxes(distance, offset, stride, reg_max, 1.0)
    matched_box = decoded[0, :, 0, 0].detach()
    matched_distance = expected[0, :, 0, 0].detach()
    center = (matched_box[0] + matched_box[2]) * 0.5
    tiny = torch.stack((center - 0.5, center - 0.5, center + 0.5, center + 0.5))
    span = float(stride)
    tiny_distance = torch.stack(
        (
            (center - tiny[0]) / span,
            (center - tiny[1]) / span,
            (tiny[2] - center) / span,
            (tiny[3] - center) / span,
        )
    )
    prior = math.log(0.01 / 0.99)
    config = toy_config(num_classes=1, reg_max=reg_max)
    grads = []
    ious = []
    distance_flow = []
    for box, side in ((matched_box, matched_distance), (tiny, tiny_distance)):
        cls = torch.full((1, 1, 2, 2), prior, requires_grad=True)
        dist = distance.detach().clone().requires_grad_(True)
        off = offset.detach().clone().requires_grad_(True)
        target = _level_target(stride, 2, 2, 0, 0, 0, box, side, 1)
        predicted = level_boxes(dist, off, stride, reg_max, 1.0)[0][0, :, 0, 0]
        ious.append(float(box_iou(predicted.detach().view(1, 4), box.view(1, 4))[0, 0]))
        detection_loss(_outputs(cls, dist, off, stride), [[target]], config)["total"].backward()
        assert cls.grad is not None and dist.grad is not None
        grads.append(abs(float(cls.grad[0, 0, 0, 0])))
        distance_flow.append(float(dist.grad.abs().sum()))
    assert ious[0] > 0.9
    assert ious[1] < 0.2
    assert grads[0] > grads[1] * 10.0
    assert distance_flow[1] > 0.0
    assert math.isfinite(distance_flow[0]) and math.isfinite(distance_flow[1])


def test_positive_and_negative_terms_are_normalized_separately() -> None:
    """Doubling background cells changes each negative gradient and leaves the positive gradient."""
    reg_max = 4
    prior = math.log(0.01 / 0.99)
    config = replace(toy_config(num_classes=2, reg_max=reg_max), loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0)
    observed = []
    for width in (2, 4):
        distance = _distance_logits(2, width, reg_max, 1).requires_grad_(True)
        offset = torch.zeros(1, 2, 2, width)
        cls = torch.full((1, 2, 2, width), prior, requires_grad=True)
        decoded, _offset, expected = level_boxes(distance, offset, 8, reg_max, 1.0)
        target = _level_target(8, 2, width, 0, 0, 0, decoded[0, :, 0, 0].detach(), expected[0, :, 0, 0].detach(), 2)
        loss = detection_loss(_outputs(cls, distance, offset, 8), [[target]], config)
        loss["total"].backward()
        assert cls.grad is not None
        observed.append((float(cls.grad[0, 0, 0, 0]), float(cls.grad[0, 0, 0, 1]), int(loss["positives"]), int(loss["negatives"])))
    small_positive, small_negative, small_positives, small_negatives = observed[0]
    large_positive, large_negative, large_positives, large_negatives = observed[1]
    assert small_positives == large_positives == 1
    assert (small_negatives, large_negatives) == (7, 15)
    assert abs(small_positive - large_positive) < 1.0e-5
    assert abs(small_negative / large_negative - (large_negatives / small_negatives)) < 1.0e-3
    assert abs(small_positive) > abs(small_negative)


def test_hard_negative_per_class_keeps_a_budget_when_a_class_has_no_positive() -> None:
    reg_max = 4
    distance = _distance_logits(4, 4, reg_max, 1)
    offset = torch.zeros(1, 2, 4, 4)
    cls = torch.full((1, 1, 4, 4), -8.0, requires_grad=True)
    cls.data[0, 0, 0, :3] = 2.0
    config = replace(
        toy_config(num_classes=1, reg_max=reg_max, background_strategy="hard_negative_per_class", hard_negative_ratio=3),
        loss_iou=0.0,
        loss_dfl=0.0,
        loss_aux=0.0,
    )
    empty = LevelTarget(
        stride=8,
        positive=torch.zeros(4, 4, dtype=torch.bool),
        ignore=torch.zeros(4, 4, dtype=torch.bool),
        label=torch.zeros(4, 4, dtype=torch.long),
        box=torch.zeros(4, 4, 4),
        distance=torch.zeros(4, 4, 4),
        offset=torch.zeros(2, 4, 4),
        supervised=_supervised(1),
    )
    loss = detection_loss(_outputs(cls, distance, offset, 8), [[empty]], config)
    assert int(loss["positives"]) == 0
    assert int(loss["negatives"]) == 3
    loss["total"].backward()
    assert cls.grad is not None
    assert float(cls.grad[0, 0, 0, :3].abs().sum()) > 0.0
    assert float(cls.grad[0, 0, 1:, :].abs().sum()) == 0.0


def test_classification_and_box_towers_do_not_share_gradients() -> None:
    model = AirportVisionNetV1(toy_config(distance_frame="reference", level_distance_bias=True, num_classes=2))
    outputs = model(torch.zeros(1, 3, 64, 64))
    outputs["cls_logits"][0].sum().backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model.heads.cls_tower.parameters())
    assert all(parameter.grad is None for parameter in model.heads.box_tower.parameters())
    model.zero_grad(set_to_none=True)
    outputs = model(torch.zeros(1, 3, 64, 64))
    outputs["distance_logits"][0].sum().backward()
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0.0 for parameter in model.heads.box_tower.parameters())
    assert all(parameter.grad is None for parameter in model.heads.cls_tower.parameters())


def test_training_assignment_does_not_use_predicted_quality() -> None:
    """A high-IoU prediction can move task-aligned assignment. The trainer does not pass predictions."""
    config = toy_config(assign_topk=1, num_classes=1)
    model = AirportVisionNetV1(config)
    box = torch.tensor([[20.0, 20.0, 44.0, 44.0]])
    labels = torch.zeros(1, dtype=torch.long)
    supervised = _supervised(1)
    geometric, _geometric_report = assign_image(box, labels, torch.zeros((0, 4)), supervised, (64, 64), config)
    geometric_cell = None
    for level in geometric:
        chosen = level.positive.nonzero(as_tuple=False)
        if chosen.numel():
            geometric_cell = (int(level.stride), int(chosen[0, 0]), int(chosen[0, 1]))
            break
    assert geometric_cell is not None
    row, col, valid, _sides, _distance = _ordinary_candidates(
        box, 4, 16, 16, config.reg_max, config.center_radius, config.center_fraction, config.candidate_budget, 1.0
    )
    planted = None
    for slot in range(int(valid.shape[1])):
        if not bool(valid[0, slot]):
            continue
        cell = (int(row[0, slot]), int(col[0, slot]))
        if (4, cell[0], cell[1]) != geometric_cell:
            planted = cell
            break
    assert planted is not None
    boxes = torch.zeros(4, 16, 16)
    scores = torch.full((1, 16, 16), 0.05)
    boxes[:, planted[0], planted[1]] = box[0]
    scores[0, planted[0], planted[1]] = 0.95
    predictions = {
        "boxes": [boxes if index == 0 else torch.zeros(4, 64 // stride, 64 // stride) for index, stride in enumerate((4, 8, 16, 32))],
        "scores": [scores if index == 0 else torch.zeros(1, 64 // stride, 64 // stride) for index, stride in enumerate((4, 8, 16, 32))],
    }
    matched, _matched_report = assign_image(box, labels, torch.zeros((0, 4)), supervised, (64, 64), config, predictions)
    assert bool(matched[0].positive[planted])
    assert not bool(geometric[0].positive[planted])
    batch = {
        "images": torch.zeros(1, 3, 64, 64),
        "boxes": [box],
        "labels": [labels],
        "ignore_boxes": [torch.zeros((0, 4))],
        "availability": [TaskAvailability(True, False, False)],
        "class_supervision": supervised.view(1, 1),
    }
    trained = _detection_targets(model, batch)
    for trained_level, geometric_level in zip(trained[0], geometric, strict=True):
        assert torch.equal(trained_level.positive, geometric_level.positive)


def test_nominal_level_represents_centered_boxes_at_three_canvases() -> None:
    config = v11_config("base")
    supervised = _supervised(config.num_classes)
    boundaries = ((4.0, 0), (64.0, 0), (80.0, 1), (128.0, 1), (200.0, 2), (400.0, 3))
    for canvas in (640, 800, 960):
        scale = canvas / 640.0
        limits = regression_limits(config.reg_max, canvas, frame="reference", reference=640)
        for reference_side, expected in boundaries:
            side = reference_side * scale
            _levels, report = assign_image(
                _square(canvas, side),
                torch.tensor([0]),
                torch.zeros((0, 4)),
                supervised,
                (canvas, canvas),
                config,
            )
            assert report.placed == 1, (canvas, reference_side, report.reasons)
            assert report.preferred_levels == [expected]
            assert report.positives_per_level[expected] >= 1
            assert sum(report.positives_per_level) <= config.assign_topk
            if report.positives_per_level[expected] == config.assign_topk:
                others = sum(report.positives_per_level) - report.positives_per_level[expected]
                assert others == 0
            cap = limits[expected]["max_half_side_canvas"]
            assert side / 2.0 <= cap + 1.0e-3


def test_unrepresentable_nominal_level_falls_through_and_saturation_is_unmatched() -> None:
    config = toy_config(reg_max=1, num_classes=1, distance_prior_bin=0)
    supervised = _supervised(1)
    representable_elsewhere = torch.tensor([[0.0, 0.0, 48.0, 48.0]])
    _levels, placed = assign_image(representable_elsewhere, torch.tensor([0]), torch.zeros((0, 4)), supervised, (64, 64), config)
    assert placed.preferred_levels == [0]
    assert placed.placed == 1
    assert placed.positives_per_level[0] == 0
    assert placed.positives_per_level[3] >= 1
    too_wide = torch.tensor([[-8.0, 16.0, 72.0, 48.0]])
    _levels, missed = assign_image(too_wide, torch.tensor([0]), torch.zeros((0, 4)), supervised, (64, 64), config)
    assert missed.placed == 0
    assert missed.unrepresentable == 1
    assert sum(missed.positives_per_level) == 0


def test_distribution_targets_outside_the_bins_are_not_clamped() -> None:
    logits = torch.zeros(2, 5)
    try:
        distribution_focal(logits, torch.tensor([0.5, 5.0]))
    except ValueError:
        return
    raise AssertionError("A target above reg_max was accepted.")


def test_small_boxes_remain_assigned_on_the_reference_canvas() -> None:
    config = v11_config("base")
    supervised = _supervised(config.num_classes)
    generator = torch.Generator().manual_seed(4101)
    unplaced = 0
    for _trial in range(40):
        side = float(torch.rand((), generator=generator) * 9.0 + 3.0)
        center = float(torch.rand((), generator=generator) * (640.0 - 2.0 * side) + side)
        box = torch.tensor([[center - side / 2.0, center - side / 2.0, center + side / 2.0, center + side / 2.0]])
        _levels, report = assign_image(box, torch.tensor([8]), torch.zeros((0, 4)), supervised, (640, 640), config)
        unplaced += int(report.placed == 0)
        assert report.preferred_levels == [0]
    assert unplaced == 0


def test_candidate_budget_can_drop_a_localized_box_without_a_confidence_floor() -> None:
    """Top-k is a count. The ranked protocol does not delete the box by raising a threshold."""
    protocol = evaluation_decode_config()
    assert protocol.confidence_threshold is None
    assert protocol.candidates_per_class == 300
    reg_max = 4
    height = width = 20
    row = col = 10
    distance = _distance_logits(height, width, reg_max, 0)
    _peak(distance, row, col, reg_max, 2)
    offset = torch.zeros(1, 2, height, width)
    decoded, _offset, _expected = level_boxes(distance, offset, 4, reg_max, 1.0)
    truth = decoded[0, :, row, col].detach().cpu()
    crowded = torch.full((1, 1, height, width), 4.0)
    crowded[0, 0, row, col] = 0.0
    hidden = audit_candidates(
        _outputs(crowded, distance, offset, 4),
        truth.view(1, 4),
        torch.zeros(1, dtype=torch.long),
        reg_max=reg_max,
        config=protocol,
    )
    assert hidden["reasons"] == ["removed_by_topk"]
    assert classify_detection(1.0, 0.0, 0.0, 0.0) == "removed_by_topk"
    visible_scores = torch.full((1, 1, height, width), -4.0)
    visible_scores[0, 0, row, col] = 8.0
    visible = audit_candidates(
        _outputs(visible_scores, distance, offset, 4),
        truth.view(1, 4),
        torch.zeros(1, dtype=torch.long),
        reg_max=reg_max,
        config=protocol,
    )
    assert visible["reasons"] == ["ranked_at_or_above_0.50"]


def test_v11_checkpoint_refuses_a_stride_frame_and_roundtrips_its_own_weights() -> None:
    stride_model = AirportVisionNetV1(toy_config())
    reference_model = AirportVisionNetV1(toy_config(distance_frame="reference", reference_canvas=640, level_distance_bias=True))
    stride_payload = {"schema": SCHEMA, "config": stride_model.config.to_dict(), "state_dict": stride_model.state_dict()}
    try:
        load_research_weights(reference_model, stride_payload)
    except ValueError:
        pass
    else:
        raise AssertionError("A stride-unit checkpoint was loaded into a reference-frame model.")
    payload = {"schema": SCHEMA, "config": reference_model.config.to_dict(), "state_dict": reference_model.state_dict()}
    report = load_research_weights(reference_model, payload)
    assert report["distance_frame"] == "reference"
    assert float(reference_model.heads.level_distance_bias.detach().abs().sum()) == 0.0
    assert reference_model.config.background_strategy == "quality_focal"
    assert build("base").config.distance_frame == "stride"
    assert build("base").config.background_strategy == "quality_focal"
    assert v11_config("base").background_strategy == "quality_focal"


def test_v11_forward_and_backward_stay_finite() -> None:
    model = AirportVisionNetV1(toy_config(distance_frame="reference", reference_canvas=640, level_distance_bias=True, num_classes=4))
    box = torch.tensor([[22.0, 22.0, 42.0, 42.0]])
    levels, report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), _supervised(4), (64, 64), model.config)
    assert report.placed == 1
    loss = detection_loss(model(torch.zeros(1, 3, 64, 64)), [levels], model.config)
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    named = (
        ("cls", model.heads.cls),
        ("dist", model.heads.dist),
        ("cls_tower", model.heads.cls_tower),
        ("box_tower", model.heads.box_tower),
    )
    for _name, module in named:
        grads = [parameter.grad for parameter in module.parameters() if parameter.grad is not None]
        assert grads
        assert all(torch.isfinite(grad).all() for grad in grads)
        assert any(float(grad.abs().sum()) > 0.0 for grad in grads)
    bias_grad = model.heads.level_distance_bias.grad
    assert bias_grad is not None and torch.isfinite(bias_grad).all()
    assert float(bias_grad.abs().sum()) > 0.0


def test_v10_counts_stay_and_v11_adds_only_the_level_bias() -> None:
    expected = {"base": 14_358_116, "large": 23_449_904, "xl": 40_880_624}
    bias = v11_level_bias_parameters(32)
    assert bias == 528
    for profile, count in expected.items():
        historical = build(profile)
        revised = AirportVisionNetV1(v11_config(profile))
        assert parameter_count(historical) == count
        assert historical.heads.level_distance_bias is None
        assert parameter_count(revised) == count + bias
        assert revised.config.distance_frame == "reference"
        assert tuple(revised.heads.level_distance_bias.shape) == (4, 4 * 33)
        assert float(revised.heads.level_distance_bias.detach().abs().sum()) == 0.0
