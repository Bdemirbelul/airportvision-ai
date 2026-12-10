"""Coordinate transforms, ignore gradients, and dataset accounting identities."""

import json
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from app.research.airportvisionnet.geometry import (
    apply_letterbox,
    decode_center_point,
    decode_ltrb_point,
    encode_center,
    encode_ltrb,
    inverse_stretch_boxes,
    invert_letterbox,
    letterbox_params,
    stretch_boxes,
)
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.loss import airportvision_loss, giou_loss
from app.research.airportvisionnet.decode import _level_boxes, decode_detections
from app.research.airportvisionnet.failure_audit import proposed_development_fold, round_robin_by_source
from app.research.airportvisionnet.metrics import average_precision, summarize_detections
from app.research.airportvisionnet.targets import assign_level, center_match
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
    outside = encode_ltrb(box[0], 0.0, 50.0, 8)
    assert float(outside[0]) < 0.0
    assert torch.allclose(decode_ltrb_point(outside, 0.0, 50.0, 8), box[0])


def test_interior_assignment_reconstructs_the_ground_truth_box():
    ground_truth = torch.tensor([[10.0, 10.0, 40.0, 36.0]])
    assigned = assign_level(8, 8, 8, ground_truth, torch.tensor([8]), torch.zeros((0, 4)), torch.ones(18, dtype=torch.bool), torch.device("cpu"))
    center = 12.0
    row, column = 1, 1
    assert int(assigned.class_index[row, column]) == 8
    distances = assigned.box[row, column]
    restored = decode_ltrb_point(distances, center, center, 8)
    assert torch.allclose(restored, ground_truth[0])
    assert float(distances.min()) > 0.0


def test_center_encoding_represents_a_box_narrower_than_the_stride():
    box = torch.tensor([5.0, 8.0, 7.5, 21.0])
    encoded = encode_center(box, 4.0, 12.0, 8)
    assert float(encoded[0].abs()) <= 0.5
    assert float(encoded[1].abs()) <= 0.5
    assert torch.allclose(decode_center_point(encoded, 4.0, 12.0, 8), box)
    assigned = assign_level(
        8,
        8,
        8,
        box.view(1, 4),
        torch.tensor([8]),
        torch.zeros((0, 4)),
        torch.ones(18, dtype=torch.bool),
        torch.device("cpu"),
        "center",
    )
    assert assigned.unassigned == 0
    assert assigned.positives == 1
    cell = (assigned.class_index == 8).nonzero()[0]
    center_y = (float(cell[0]) + 0.5) * 8
    center_x = (float(cell[1]) + 0.5) * 8
    restored = decode_center_point(assigned.box[int(cell[0]), int(cell[1])], center_x, center_y, 8)
    assert torch.allclose(restored, box, atol=1e-4)
    strict = assign_level(
        8,
        8,
        8,
        box.view(1, 4),
        torch.tensor([8]),
        torch.zeros((0, 4)),
        torch.ones(18, dtype=torch.bool),
        torch.device("cpu"),
        "ltrb",
    )
    assert strict.positives == 0
    assert strict.unassigned == 1


def test_global_match_separates_two_boxes_that_share_a_nearest_cell():
    boxes = torch.tensor(
        [
            [8.2, 6.2, 16.2, 18.2],
            [9.5, 7.5, 15.5, 17.5],
        ]
    )
    shapes = ((8, 8, 8), (16, 4, 4), (32, 2, 2))
    greedy = assign_level(8, 8, 8, boxes, torch.tensor([0, 1]), torch.zeros((0, 4)), torch.ones(1, dtype=torch.bool), torch.device("cpu"), "center")
    assert greedy.positives == 1
    assert greedy.unassigned == 1
    first = center_match(boxes, shapes)
    second = center_match(boxes, shapes)
    assert first == second
    assert first.unmatched == ()
    used = [(stride, row, column) for stride, claims in first.claims.items() for _box, row, column in claims]
    assert len(used) == 2
    assert len(set(used)) == 2
    strides = {stride for stride, _row, _column in used}
    assert len(strides) == 2


def test_global_match_reports_a_box_when_only_one_slot_exists():
    boxes = torch.tensor(
        [
            [8.2, 6.2, 16.2, 18.2],
            [9.5, 7.5, 15.5, 17.5],
        ]
    )
    match = center_match(boxes, ((8, 8, 8),))
    assert len(match.unmatched) == 1
    assert sum(len(claims) for claims in match.claims.values()) == 1


def test_global_match_assigns_boxes_on_the_image_boundary():
    corner = torch.tensor([[0.0, 0.0, 3.0, 5.0], [30.0, 30.0, 32.0, 32.0]])
    match = center_match(corner, ((8, 4, 4), (16, 2, 2), (32, 1, 1)))
    assert match.unmatched == ()
    slots = [(stride, row, column) for stride, claims in match.claims.items() for _box, row, column in claims]
    assert len(slots) == len(set(slots)) == 2


def test_global_match_separates_a_small_box_from_a_large_box():
    boxes = torch.tensor([[4.0, 4.0, 8.0, 10.0], [40.0, 40.0, 120.0, 100.0]])
    match = center_match(boxes, ((8, 40, 40), (16, 20, 20), (32, 10, 10)))
    assert match.unmatched == ()
    strides = {stride for stride, claims in match.claims.items() for _box, _row, _column in claims}
    assert strides == {8, 32}
    for stride, claims in match.claims.items():
        assigned = assign_level(
            {8: 40, 16: 20, 32: 10}[stride],
            {8: 40, 16: 20, 32: 10}[stride],
            stride,
            boxes,
            torch.tensor([6, 0]),
            torch.zeros((0, 4)),
            torch.tensor([True, False]),
            torch.device("cpu"),
            "center",
            claims=claims,
        )
        positive = assigned.class_index >= 0
        assert int(positive.sum()) == len(claims)
        if claims:
            assert float(assigned.box[..., 0][positive].abs().max()) <= 0.5 + 1.0e-4
            assert float(assigned.box[..., 1][positive].abs().max()) <= 0.5 + 1.0e-4


def test_partial_annotation_still_assigns_every_box_and_keeps_ignore_cells_out():
    boxes = torch.tensor([[4.0, 4.0, 12.0, 14.0], [80.0, 80.0, 140.0, 150.0]])
    supervised = torch.zeros(18, dtype=torch.bool)
    supervised[0] = True
    match = center_match(boxes, ((8, 40, 40), (16, 20, 20), (32, 10, 10)))
    assert match.unmatched == ()
    assigned = assign_level(
        40,
        40,
        8,
        boxes,
        torch.tensor([6, 0]),
        torch.tensor([[200.0, 200.0, 240.0, 240.0]]),
        supervised,
        torch.device("cpu"),
        "center",
        claims=match.claims[8],
    )
    assert float(assigned.objectness_weights[26, 26]) == 0.0
    assert bool(assigned.class_weights[26, 26].any()) is False
    assert bool(assigned.class_weights[0, 0, 6]) is False
    positive = assigned.class_index >= 0
    if bool(positive.any()):
        assert bool(assigned.class_weights[positive].all())
        assert float(assigned.objectness[positive].min()) == 1.0


def test_global_assignment_loss_supervises_both_colliding_boxes():
    boxes = torch.tensor([[1.0, 1.0, 7.0, 9.0], [2.0, 2.0, 8.0, 10.0]])
    fine = torch.zeros(1, 4, 2, 2, requires_grad=True)
    coarse = torch.zeros(1, 4, 1, 1, requires_grad=True)
    outputs = {
        "detection": [
            {"box": fine, "objectness": torch.zeros(1, 1, 2, 2), "logits": torch.zeros(1, 2, 2, 2)},
            {"box": coarse, "objectness": torch.zeros(1, 1, 1, 1), "logits": torch.zeros(1, 2, 1, 1)},
        ],
        "strides": (8, 16),
        "box_encoding": "center",
        "segmentation": torch.zeros(1, 1, 1, 1),
        "segmentation_stride": 4,
    }
    sample = {
        "detection": True,
        "segmentation": False,
        "boxes": boxes,
        "labels": torch.tensor([0, 1]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.tensor([True, True]),
        "mask": torch.full((8, 8), 255, dtype=torch.uint8),
    }
    loss = airportvision_loss(outputs, [sample], center_assignment="global")
    loss.total.backward()
    assert fine.grad is not None and coarse.grad is not None
    assert float(fine.grad.abs().sum()) > 0.0
    assert float(coarse.grad.abs().sum()) > 0.0


def test_four_boxes_that_share_three_cells_leave_one_explicitly_unmatched():
    centers = ((275.2, 83.1), (276.4, 84.2), (275.8, 83.7), (276.1, 84.6))
    sizes = ((20.0, 16.0), (18.0, 14.0), (30.0, 16.0), (16.0, 12.0))
    boxes = torch.tensor(
        [[cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2] for (cx, cy), (width, height) in zip(centers, sizes)]
    )
    match = center_match(boxes, ((8, 40, 40), (16, 20, 20), (32, 10, 10)))
    assert len(match.unmatched) == 1
    slots = [(stride, row, column) for stride, claims in match.claims.items() for _box, row, column in claims]
    assert len(slots) == len(set(slots)) == 3


def test_global_match_leaves_an_unrepresentable_sliver_unassigned():
    sliver = torch.tensor([[10.0, 10.0, 10.01, 20.0]])
    match = center_match(sliver, ((8, 8, 8), (16, 4, 4), (32, 2, 2)))
    assert match.unmatched == (0,)
    assert sum(len(claims) for claims in match.claims.values()) == 0


def test_claimed_cell_keeps_ignore_regions_out_of_the_negative_loss():
    boxes = torch.tensor([[8.0, 8.0, 20.0, 24.0]])
    assigned = assign_level(
        8,
        8,
        8,
        boxes,
        torch.tensor([0]),
        torch.tensor([[40.0, 40.0, 60.0, 60.0]]),
        torch.tensor([True]),
        torch.device("cpu"),
        "center",
        claims=((0, 1, 1),),
    )
    assert int(assigned.class_index[1, 1]) == 0
    assert float(assigned.objectness_weights[1, 1]) == 1.0
    assert float(assigned.objectness_weights[6, 6]) == 0.0
    assert bool(assigned.class_weights[6, 6].any()) is False
    restored = assigned.box[1, 1]
    assert float(restored[2]) > 0.0


def test_center_assignment_keeps_a_small_box_on_its_nearest_stride():
    box = torch.tensor([[5.0, 8.0, 7.5, 21.0]])
    labels = torch.tensor([8])
    supervised = torch.ones(18, dtype=torch.bool)
    empty = torch.zeros((0, 4))
    fine = assign_level(40, 40, 8, box, labels, empty, supervised, torch.device("cpu"), "center")
    coarse = assign_level(10, 10, 32, box, labels, empty, supervised, torch.device("cpu"), "center")
    assert fine.positives == 1
    assert fine.unassigned == 0
    assert coarse.positives == 0
    assert coarse.unassigned == 1
    representable = assign_level(
        10, 10, 32, box, labels, empty, supervised, torch.device("cpu"), "center", level_select=False
    )
    assert representable.positives == 1
    assert representable.unassigned == 0


def test_center_loss_supervises_the_offset_when_the_prediction_contains_the_target():
    channels = torch.tensor([[[[0.0]], [[0.0]], [[1.0]], [[1.0]]]], requires_grad=True)
    outputs = {
        "detection": [{"box": channels, "objectness": torch.zeros(1, 1, 1, 1), "logits": torch.zeros(1, 1, 1, 1)}],
        "strides": (8,),
        "box_encoding": "center",
        "segmentation": torch.zeros(1, 1, 1, 1),
        "segmentation_stride": 4,
    }
    sample = {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[5.0, 2.0, 7.0, 10.0]]),
        "labels": torch.tensor([0]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.tensor([True]),
        "mask": torch.full((8, 8), 255, dtype=torch.uint8),
    }
    loss = airportvision_loss(outputs, [sample])
    loss.total.backward()
    assert channels.grad is not None
    assert float(channels.grad[0, 0].abs()) > 0.0
    assert float(channels.grad[0, 2].abs()) > 0.0


def test_wider_offset_assigns_the_saturated_cluster_without_an_impossible_target():
    specs = (
        (273.35, 83.333, 33.35, 17.335),
        (277.848, 82.003, 14.615, 13.335),
        (272.975, 82.997, 32.6, 16.665),
        (278.93, 82.003, 16.78, 13.335),
    )
    boxes = torch.tensor(
        [[cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2] for cx, cy, width, height in specs]
    )
    shapes = ((8, 40, 40), (16, 20, 20), (32, 10, 10))
    blocked = center_match(boxes, shapes, max_offset=0.5)
    opened = center_match(boxes, shapes, max_offset=0.75)
    assert len(blocked.unmatched) == 1
    assert opened.unmatched == ()
    blocked_slots = {(stride, row, column) for stride, claims in blocked.claims.items() for _box, row, column in claims}
    opened_slots = {(stride, row, column) for stride, claims in opened.claims.items() for _box, row, column in claims}
    assert blocked_slots < opened_slots
    slots = [(stride, row, column) for stride, claims in opened.claims.items() for _box, row, column in claims]
    assert len(slots) == len(set(slots)) == 4
    for stride, claims in opened.claims.items():
        assigned = assign_level(
            {8: 40, 16: 20, 32: 10}[stride],
            {8: 40, 16: 20, 32: 10}[stride],
            stride,
            boxes,
            torch.tensor([1, 0, 0, 0]),
            torch.zeros((0, 4)),
            torch.tensor([True]),
            torch.device("cpu"),
            "center",
            claims=claims,
        )
        positive = assigned.class_index >= 0
        if claims:
            assert float(assigned.box[..., 0][positive].abs().max()) <= 0.75
            assert float(assigned.box[..., 1][positive].abs().max()) <= 0.75
    largest = 0.0
    for stride, claims in opened.claims.items():
        assigned = assign_level(
            {8: 40, 16: 20, 32: 10}[stride],
            {8: 40, 16: 20, 32: 10}[stride],
            stride,
            boxes,
            torch.tensor([1, 0, 0, 0]),
            torch.zeros((0, 4)),
            torch.tensor([True]),
            torch.device("cpu"),
            "center",
            claims=claims,
        )
        positive = assigned.class_index >= 0
        if bool(positive.any()):
            largest = max(largest, float(assigned.box[..., :2][positive].abs().max()))
    assert 0.5 < largest <= 0.75


def test_second_slot_covers_the_leftover_without_moving_the_first_match():
    specs = (
        (273.35, 83.333, 33.35, 17.335),
        (277.848, 82.003, 14.615, 13.335),
        (272.975, 82.997, 32.6, 16.665),
        (278.93, 82.003, 16.78, 13.335),
    )
    boxes = torch.tensor(
        [[cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2] for cx, cy, width, height in specs]
    )
    shapes = ((8, 40, 40), (16, 20, 20), (32, 10, 10))
    single = center_match(boxes, shapes)
    double = center_match(boxes, shapes, slots=2)
    assert len(single.unmatched) == 1
    assert double.claims == single.claims
    assert double.unmatched == ()
    extras = [claim for rows in double.extra_claims[0].values() for claim in rows]
    assert len(extras) == 1
    stride = next(stride for stride, rows in double.extra_claims[0].items() if rows)
    _box, row, column = extras[0]
    assigned = assign_level(
        {8: 40, 16: 20, 32: 10}[stride],
        {8: 40, 16: 20, 32: 10}[stride],
        stride,
        boxes,
        torch.tensor([1, 0, 0, 0]),
        torch.zeros((0, 4)),
        torch.tensor([True]),
        torch.device("cpu"),
        "center",
        claims=double.extra_claims[0][stride],
    )
    assert float(assigned.box[row, column, :2].abs().max()) <= 0.5
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", prediction_slots=2))
    outputs = model(torch.zeros(1, 3, 64, 64))
    assert outputs["detection"][0]["box"].shape == (1, 2, 4, 8, 8)
    outputs = model(torch.zeros(1, 3, 320, 320))
    assert outputs["detection"][0]["box"].shape[-2:] == (40, 40)
    assert float(outputs["detection"][0]["box"][:, :, :2].detach().abs().max()) <= 0.5
    decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)
    assert decoded[0].shape[1] == 6
    sample = {
        "detection": True,
        "boxes": boxes,
        "labels": torch.tensor([1, 0, 0, 0]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.ones(18, dtype=torch.bool),
    }
    outputs = model(torch.zeros(1, 3, 320, 320))
    quiet = airportvision_loss(
        outputs,
        [sample],
        objectness_tail=0.0,
        center_assignment="global",
        extra_slot_negatives=False,
    )
    full = airportvision_loss(
        outputs,
        [sample],
        objectness_tail=0.0,
        center_assignment="global",
        extra_slot_negatives=True,
    )
    assert quiet.main is not None and full.main is not None
    assert quiet.positives == 4
    assert full.positives == 4
    assert float(quiet.objectness.detach()) < float(full.objectness.detach())
    assert float(quiet.classification.detach()) <= float(full.classification.detach())
    quiet.total.backward()


def test_center_head_can_emit_an_offset_past_half_a_cell():
    import math

    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", center_offset_limit=0.75))
    for head in model.detection_heads:
        head.box.weight.data.zero_()
        head.box.bias.data.zero_()
        head.box.bias.data[0] = math.atanh(0.62 / 0.75)
    outputs = model(torch.zeros(1, 3, 64, 64))
    assert outputs["center_offset_limit"] == 0.75
    emitted = outputs["detection"][0]["box"][0, 0].detach()
    assert abs(float(emitted.mean()) - 0.62) < 1e-4
    decoded = _level_boxes(outputs["detection"][0]["box"].detach(), 8, "center")
    center = float(decoded[0, 0, 0, 0] + decoded[0, 2, 0, 0]) * 0.5
    assert abs(center - (4.0 + 0.62 * 8)) < 1e-3


def test_center_head_offsets_stay_inside_half_a_cell():
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center"))
    outputs = model(torch.zeros(1, 3, 64, 64))
    assert outputs["box_encoding"] == "center"
    for level in outputs["detection"]:
        distances = level["box"].detach()
        assert float(distances[:, 0].abs().max()) <= 0.5
        assert float(distances[:, 1].abs().max()) <= 0.5
        assert float(distances[:, 2:].min()) > 0.0


def test_ignore_prior_holds_quarantine_without_making_it_background():
    def graded(prior: float) -> torch.Tensor:
        objectness = torch.full((1, 1, 4, 4), 2.0, requires_grad=True)
        outputs = {
            "detection": [{"box": torch.ones(1, 4, 4, 4), "objectness": objectness, "logits": torch.zeros(1, 1, 4, 4)}],
            "strides": (8,),
            "box_encoding": "ltrb",
            "segmentation": torch.zeros(1, 1, 2, 2),
            "segmentation_stride": 4,
        }
        sample = {
            "detection": True,
            "segmentation": False,
            "boxes": torch.tensor([[8.0, 8.0, 20.0, 20.0]]),
            "labels": torch.tensor([0]),
            "ignore_boxes": torch.tensor([[24.0, 24.0, 40.0, 40.0]]),
            "supervised": torch.tensor([True]),
            "mask": torch.full((32, 32), 255, dtype=torch.uint8),
        }
        loss = airportvision_loss(outputs, [sample], ignore_objectness_prior=prior)
        loss.total.backward()
        assert objectness.grad is not None
        return objectness.grad.detach().clone()

    plain = graded(0.0)
    held = graded(1.0)
    assert float(plain[0, 0, 3, 3]) == 0.0
    assert float(held[0, 0, 3, 3]) > 0.0
    assert torch.allclose(held[0, 0, 0, 0], plain[0, 0, 0, 0])


def test_ignore_prior_stops_at_the_objectness_head():
    hidden = torch.randn(1, 4, 8, 8, requires_grad=True)
    conv = nn.Conv2d(4, 1, 1)
    nn.init.constant_(conv.weight, 0.1)
    nn.init.constant_(conv.bias, 2.0)
    outputs = {
        "detection": [
            {
                "box": torch.ones(1, 4, 8, 8),
                "objectness": conv(hidden),
                "objectness_head": conv(hidden.detach()),
                "logits": torch.zeros(1, 1, 8, 8),
            }
        ],
        "strides": (8,),
        "box_encoding": "ltrb",
        "segmentation": torch.zeros(1, 1, 4, 4),
        "segmentation_stride": 4,
    }
    sample = {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[4.0, 4.0, 12.0, 12.0]]),
        "labels": torch.tensor([0]),
        "ignore_boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0]]),
        "supervised": torch.tensor([True]),
        "mask": torch.full((64, 64), 255, dtype=torch.uint8),
    }
    loss = airportvision_loss(outputs, [sample], ignore_objectness_prior=1.0)
    loss.total.backward()
    assert hidden.grad is not None
    assert float(hidden.grad[0, :, 5, 5].abs().sum()) == 0.0
    assert float(hidden.grad[0, :, 6, 6].abs().sum()) == 0.0
    assert float(hidden.grad[0, :, 0, 0].abs().sum()) > 0.0
    assert conv.weight.grad is not None
    assert float(conv.weight.grad.abs().sum()) > 0.0


def test_probability_ignore_prior_lives_inside_the_clipped_loss():
    def graded(logit: float) -> tuple[float, float]:
        objectness = torch.full((1, 1, 4, 4), logit, requires_grad=True)
        outputs = {
            "detection": [{"box": torch.ones(1, 4, 4, 4), "objectness": objectness, "logits": torch.zeros(1, 1, 4, 4)}],
            "strides": (8,),
            "box_encoding": "ltrb",
            "segmentation": torch.zeros(1, 1, 2, 2),
            "segmentation_stride": 4,
        }
        sample = {
            "detection": True,
            "segmentation": False,
            "boxes": torch.tensor([[8.0, 8.0, 20.0, 20.0]]),
            "labels": torch.tensor([0]),
            "ignore_boxes": torch.tensor([[24.0, 24.0, 40.0, 40.0]]),
            "supervised": torch.tensor([True]),
            "mask": torch.full((32, 32), 255, dtype=torch.uint8),
        }
        loss = airportvision_loss(outputs, [sample], ignore_objectness_prior=1.0, ignore_prior_form="probability")
        assert loss.main is not None and loss.auxiliary is not None
        assert float(loss.auxiliary.detach()) == 0.0
        loss.main.backward()
        assert objectness.grad is not None
        return float(objectness.grad[0, 0, 3, 3]), float(loss.main.detach())

    below_gate, _low_loss = graded(-4.0)
    above_gate, _high_loss = graded(2.0)
    assert below_gate == 0.0
    assert above_gate > 0.0


def test_objectness_tail_ignores_low_scores_and_quarantined_cells():
    def graded(tail: float) -> torch.Tensor:
        objectness = torch.zeros(1, 1, 4, 4, requires_grad=True)
        objectness = objectness.detach()
        objectness[0, 0, 0, 0] = 0.0
        objectness[0, 0, 0, 1] = -4.0
        objectness[0, 0, 3, 3] = 2.0
        objectness.requires_grad_(True)
        outputs = {
            "detection": [{"box": torch.ones(1, 4, 4, 4), "objectness": objectness, "logits": torch.zeros(1, 1, 4, 4)}],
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
            "supervised": torch.tensor([True]),
            "mask": torch.full((32, 32), 255, dtype=torch.uint8),
        }
        airportvision_loss(outputs, [sample], objectness_tail=tail).total.backward()
        assert objectness.grad is not None
        return objectness.grad.detach().clone()

    plain = graded(0.0)
    penalized = graded(1.0)
    assert float(penalized[0, 0, 0, 0]) > float(plain[0, 0, 0, 0])
    assert float(penalized[0, 0, 0, 1]) == float(plain[0, 0, 0, 1])
    assert float(penalized[0, 0, 3, 3]) == float(plain[0, 0, 3, 3])
    assert float(plain[0, 0, 3, 3]) == 0.0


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
    assert float(logits.grad[0, 1, 0, 0]) == 0.0
    assert float(logits.grad[0, 1, 3, 3]) == 0.0
    assert float(logits.grad[0, 1, 1, 1]) > 0.0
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


def test_decode_hides_a_class_that_misses_the_probability_gate():
    hidden = {
        "detection": [
            {
                "box": torch.full((1, 4, 2, 2), 0.2),
                "objectness": torch.full((1, 1, 2, 2), 8.0),
                "logits": torch.full((1, 2, 2, 2), -4.0),
            }
        ],
        "strides": (8,),
    }
    assert decode_detections(hidden, score_threshold=0.05, max_candidates=10)[0].shape[0] == 0
    visible = {
        "detection": [
            {
                "box": torch.full((1, 4, 2, 2), 0.2),
                "objectness": torch.full((1, 1, 2, 2), 8.0),
                "logits": torch.zeros((1, 2, 2, 2)),
            }
        ],
        "strides": (8,),
    }
    assert decode_detections(visible, score_threshold=0.05, max_candidates=10)[0].shape[0] == 4


def test_argmax_suppresses_a_class_that_clears_the_probability_gate():
    logits = torch.full((1, 2, 1, 1), -2.0)
    logits[0, 0, 0, 0] = 2.0
    outputs = {
        "detection": [
            {
                "box": torch.full((1, 4, 1, 1), 0.5),
                "objectness": torch.full((1, 1, 1, 1), 8.0),
                "logits": logits,
            }
        ],
        "strides": (8,),
    }
    decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=10)[0]
    assert decoded.shape[0] == 1
    assert int(decoded[0, 5]) == 0


def test_a_small_box_receives_a_positive_cell():
    assigned = assign_level(
        20,
        20,
        8,
        torch.tensor([[10.0, 10.0, 22.0, 22.0]]),
        torch.tensor([8]),
        torch.zeros((0, 4)),
        torch.ones(18, dtype=torch.bool),
        torch.device("cpu"),
    )
    assert assigned.positives >= 1
    assert int((assigned.class_index == 8).sum()) >= 1


def test_proposed_fold_keeps_sequences_and_the_frozen_split_apart():
    samples = []
    for index, (source, sequence, split) in enumerate(
        (
            ("airport-ground-operations", "ground:03", "train"),
            ("airport-ground-operations", "ground:04", "train"),
            ("airport-ground-operations", "ground:02", "test"),
            ("diploma-2", "diploma:video:Airberlin-A320-Turnaround-at-Zurich-Airport_mp4", "val"),
            ("aircraft-turnaround", "turnaround:screenshots", "val"),
            ("aircraft-turnaround", "turnaround:video:example", "train"),
        )
    ):
        samples.append(
            {
                "source": source,
                "sequence_id": sequence,
                "split": split,
                "image": f"{source}-{sequence}-{index}.jpg",
            }
        )
    train, validation = proposed_development_fold(samples)
    assert [sample["sequence_id"] for sample in train] == ["ground:03", "turnaround:video:example"]
    assert len(validation) == 3
    assert all(sample["split"] != "test" for sample in train + validation)


def test_round_robin_visits_each_source_before_repeating_one():
    samples = [{"source": "ground", "image": str(index)} for index in range(4)]
    samples += [{"source": "diploma", "image": "d"}, {"source": "turnaround", "image": "t"}]
    order = [sample["source"] for sample in round_robin_by_source(samples, seed=2)]
    assert order[:3] == ["diploma", "ground", "turnaround"]
    assert order.count("ground") == 4
    assert len(samples) == 6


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


def test_valid_match_survives_a_quarantine_center_and_unmatched_quarantine_does_not_score():
    ground_truth = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    matched = torch.tensor([0.0, 0.0, 10.0, 10.0])
    other = torch.tensor([0.0, 0.0, 9.0, 8.0])
    stray = torch.tensor([100.0, 100.0, 110.0, 110.0])
    ignore = torch.tensor([[4.0, 4.0, 6.0, 6.0], [100.0, 100.0, 110.0, 110.0]])
    predictions = [
        {
            "boxes": torch.stack((matched, other, stray)),
            "scores": torch.tensor([0.9, 0.4, 0.95]),
            "labels": torch.tensor([0, 0, 0]),
        }
    ]
    truths = [{"boxes": ground_truth, "labels": torch.tensor([0]), "ignore": ignore}]
    corrected = summarize_detections(predictions, truths, ["aircraft"])
    legacy = summarize_detections(predictions, truths, ["aircraft"], ignore_policy="suppress-before-match")
    assert corrected["groundTruth"] == 1
    assert corrected["precisionAt50"] == pytest.approx(0.5)
    assert corrected["recallAt50"] == pytest.approx(1.0)
    assert corrected["perClass"]["aircraft"]["ap50"] == pytest.approx(1.0)
    assert corrected["meanMatchedIou"] == pytest.approx(1.0)
    assert legacy["recallAt50"] == pytest.approx(1.0)
    assert legacy["precisionAt50"] == pytest.approx(1.0)
    assert legacy["perClass"]["aircraft"]["ap50"] == pytest.approx(1.0)
    assert legacy["meanMatchedIou"] == pytest.approx(0.72)
    only_stray = summarize_detections(
        [{"boxes": stray.view(1, 4), "scores": torch.tensor([0.95]), "labels": torch.tensor([0])}],
        [{"boxes": ground_truth, "labels": torch.tensor([0]), "ignore": stray.view(1, 4)}],
        ["aircraft"],
    )
    assert only_stray["groundTruth"] == 1
    assert only_stray["recallAt50"] == pytest.approx(0.0)
    assert only_stray["precisionAt50"] is None
    assert only_stray["perClass"]["aircraft"]["ap50"] == pytest.approx(0.0)


def test_partial_quarantine_overlap_keeps_the_verified_box_in_recall():
    ground_truth = torch.tensor([[0.0, 0.0, 20.0, 20.0]])
    prediction = torch.tensor([[1.0, 1.0, 18.0, 18.0]])
    ignore = torch.tensor([[8.0, 8.0, 12.0, 12.0]])
    scored = summarize_detections(
        [{"boxes": prediction.view(1, 4), "scores": torch.tensor([0.8]), "labels": torch.tensor([0])}],
        [{"boxes": ground_truth, "labels": torch.tensor([0]), "ignore": ignore}],
        ["aircraft"],
    )
    assert scored["groundTruth"] == 1
    assert scored["recallAt50"] == pytest.approx(1.0)
    assert scored["precisionAt50"] == pytest.approx(1.0)
    assert scored["perClass"]["aircraft"]["ap50"] == pytest.approx(1.0)


def test_average_precision_matches_the_101_point_interpolation():
    # Score order is TP 0.9, FP 0.8, TP 0.1 over two ground-truth boxes.
    # Precision is 1 at recall 0.5 and 2/3 at recall 1.
    # Fifty-one recall levels from 0.00 through 0.50 take precision 1.
    # Fifty levels from 0.51 through 1.00 take precision 2/3.
    expected = (51 + 50 * (2.0 / 3.0)) / 101
    assert average_precision([True, False, True], [0.9, 0.8, 0.1], 2) == pytest.approx(expected)
    from torchvision.ops import box_iou as torchvision_iou

    left = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 9.0, 8.0]])
    right = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    from app.research.airportvisionnet.metrics import box_iou

    assert torch.allclose(box_iou(left, right), torchvision_iou(left, right))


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


def test_detection_terms_reconstruct_the_stock_loss_and_route_gradients():
    from app.research.airportvisionnet.gradient_diagnostics import (
        assemble_main,
        detection_terms,
        group_of,
        measure_components,
    )
    from app.research.airportvisionnet.gradient_diagnostics import Recipe

    torch.manual_seed(0)
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).train()
    outputs = model(torch.rand(1, 3, 64, 64))
    supervised = torch.zeros(model.config.detection_classes, dtype=torch.bool)
    supervised[8] = True
    sample = {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[14.0, 14.0, 26.0, 26.0], [36.0, 12.0, 48.0, 30.0]]),
        "labels": torch.tensor([8, 8]),
        "ignore_boxes": torch.tensor([[40.0, 40.0, 56.0, 56.0]]),
        "supervised": supervised,
        "mask": torch.full((64, 64), 255, dtype=torch.uint8),
    }
    stock = airportvision_loss(
        outputs,
        [sample],
        ignore_objectness_prior=10.0,
        ignore_prior_form="logit",
        center_assignment="greedy",
    )
    terms = detection_terms(outputs, [sample], ignore_objectness_prior=10.0, center_assignment="greedy")
    assert stock.main is not None and stock.auxiliary is not None
    assert torch.allclose(assemble_main(terms, "positives", 1.0), stock.main, rtol=1e-5, atol=1e-5)
    assert torch.allclose(terms.prior, stock.auxiliary, rtol=1e-5, atol=1e-5)
    assert terms.positives > 0 and terms.negatives > terms.positives and terms.quarantined > 0
    measured = measure_components(model, terms, stock.main, Recipe())
    assert measured["reconstructionMaxAbs"] < 1e-5
    assert measured["finite"] is True
    backbone = model.stride8.down.conv.weight
    objectness = model.detection_heads[0].objectness.weight
    box = model.detection_heads[0].box.weight
    prior_backbone = torch.autograd.grad(terms.prior, backbone, retain_graph=True, allow_unused=True)[0]
    prior_objectness = torch.autograd.grad(terms.prior, objectness, retain_graph=True, allow_unused=True)[0]
    negative_box = torch.autograd.grad(terms.objectness_negative, box, retain_graph=True, allow_unused=True)[0]
    center_box = torch.autograd.grad(terms.center, box, retain_graph=True, allow_unused=True)[0]
    assert prior_backbone is None or float(prior_backbone.abs().sum()) == 0.0
    assert prior_objectness is not None and float(prior_objectness.abs().sum()) > 0.0
    assert negative_box is None or float(negative_box.abs().sum()) == 0.0
    assert center_box is not None and float(center_box.abs().sum()) > 0.0
    assert group_of("stride8.down.conv.weight") == "backbone"
    assert group_of("pyramid.lateral.0.weight") == "fusion"
    assert group_of("detection_heads.0.stem.conv.weight") == "detection_stem"
    assert group_of("detection_heads.1.box.bias") == "localization"
    assert group_of("detection_heads.2.objectness.bias") == "objectness"
    assert group_of("detection_heads.0.logits.weight") == "classification"
    assert group_of("segmentation_head.weight") == "segmentation"


def test_size_bias_follows_the_assigned_stride_and_stays_off_the_exp_clamp():
    from app.research.airportvisionnet.gradient_diagnostics import size_bias_from_targets

    wide = {
        "boxes": torch.tensor([[0.0, 0.0, 16.0, 16.0], [0.0, 0.0, 2.0, 8.0]]),
        "labels": torch.tensor([0, 8]),
    }
    biases = {stride: (log_width, log_height) for stride, log_width, log_height in size_bias_from_targets([wide], "greedy")}
    assert 16 in biases and biases[16] == pytest.approx((0.0, 0.0))
    assert biases[8][0] == pytest.approx(math.log(2.0 / 8.0))
    assert biases[8][1] == pytest.approx(math.log(8.0 / 8.0))
    assert 32 not in biases
    for _stride, log_width, log_height in size_bias_from_targets([wide], "greedy"):
        assert -3.5 <= log_width <= 3.5
        assert -3.5 <= log_height <= 3.5


def test_pos_neg_reduction_divides_each_population_by_its_own_count():
    from app.research.airportvisionnet.gradient_diagnostics import DetectionTerms, assemble_main, cosine

    zero = torch.zeros(())
    terms = DetectionTerms(
        classification_positive=zero,
        classification_negative=torch.tensor(8.0),
        objectness_positive=torch.tensor(4.0),
        objectness_negative=torch.tensor(100.0),
        center=torch.tensor(2.0),
        size=torch.tensor(1.0),
        giou=zero,
        prior=torch.tensor(0.5),
        positives=4,
        negatives=200,
        quarantined=10,
    )
    assert float(assemble_main(terms, "positives", 1.0)) == pytest.approx((8.0 + 4.0 + 100.0 + 2.0 + 1.0) / 4.0)
    assert float(assemble_main(terms, "pos-neg", 1.0)) == pytest.approx(4.0 / 4.0 + 8.0 / 200.0 + 100.0 / 200.0 + 3.0 / 4.0)
    assert float(assemble_main(terms, "positives", 4.0)) == pytest.approx((8.0 + 4.0 + 100.0 + 4.0 * 3.0) / 4.0)
    same = torch.tensor([3.0, 0.0, 4.0])
    assert cosine(same, same) == pytest.approx(1.0)
    assert cosine(same, -same) == pytest.approx(-1.0)
    assert cosine(same, torch.zeros(3)) is None
    scaled = same * 0.025
    assert cosine(same, scaled) == pytest.approx(1.0)


def _sample(source: str, sequence: str, split: str, name: str, digest: str, detection: bool) -> dict:
    return {
        "source": source,
        "sequence_id": sequence,
        "split": split,
        "image": name,
        "sha256": digest,
        "detection_supervision": "available" if detection else "absent",
    }
