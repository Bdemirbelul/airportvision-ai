"""Correctness checks for the v0.5.0 dense detector.

These tests do not load a checkpoint and do not score a dataset split.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.geometry import apply_letterbox, invert_letterbox, letterbox_params
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.dense import (
    HEATMAP_BIAS,
    DenseAirportVision,
    DenseConfig,
    decode_dense,
    dense_loss,
    encode_targets,
    oracle_outputs,
)
from app.research.airportvisionnet.v2.family import build
from app.research.airportvisionnet.v2.medium_train import MEDIUM_PARAMETERS
from app.research.airportvisionnet.v2.flip import flip_xyxy
from app.research.airportvisionnet.v2.model import AirportVisionNetV2


def _supervised(classes: int = 2) -> torch.Tensor:
    return torch.ones(classes, dtype=torch.bool)


def _encode(boxes: torch.Tensor, labels: torch.Tensor, **kwargs):
    classes = int(kwargs.pop("classes", 2))
    ignore = kwargs.pop("ignore_boxes", torch.zeros((0, 4)))
    supervised = kwargs.pop("supervised", _supervised(classes))
    return encode_targets(
        boxes,
        labels,
        ignore,
        supervised,
        classes=classes,
        height=128,
        width=128,
        **kwargs,
    )


def test_nano_medium_and_production_stay_unchanged():
    assert AirportVisionNetV2().parameter_count() == 822_407
    assert build("medium").parameter_count() == MEDIUM_PARAMETERS
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert hasattr(production, "segmentation_head")


def test_one_object_owns_one_cell_and_the_oracle_round_trips():
    boxes = torch.tensor([[20.0, 30.0, 70.0, 90.0]])
    encoded = _encode(boxes, torch.tensor([0]))
    assert int(encoded.positive.sum()) == 1
    assert encoded.placed == 1
    assert float(encoded.heatmap.max()) == 1.0
    outputs = oracle_outputs(encoded)
    decoded = decode_dense(outputs, (128, 128))
    assert decoded[0].shape[0] == 1
    overlap = float(box_iou(decoded[0][:, :4], boxes)[0, 0])
    assert overlap > 0.99
    center = decoded[0][0, :4]
    predicted = torch.stack(((center[0] + center[2]) * 0.5, (center[1] + center[3]) * 0.5))
    truth = torch.tensor([45.0, 60.0])
    assert float((predicted - truth).norm()) < 0.1


def test_flat_heatmap_emits_no_boxes_and_a_peak_emits_one():
    blank = {
        "heatmap": torch.full((1, 1, 16, 16), HEATMAP_BIAS),
        "offset": torch.zeros((1, 2, 16, 16)),
        "size": torch.zeros((1, 2, 16, 16)),
    }
    assert decode_dense(blank, (64, 64))[0].shape[0] == 0
    peaked = {
        "heatmap": torch.full((1, 1, 16, 16), HEATMAP_BIAS),
        "offset": torch.zeros((1, 2, 16, 16)),
        "size": torch.full((1, 2, 16, 16), torch.tensor(8.0).log()),
    }
    peaked["heatmap"][0, 0, 8, 8] = 4.0
    peaked["offset"][0, 0, 8, 8] = 0.25
    peaked["offset"][0, 1, 8, 8] = 0.5
    decoded = decode_dense(peaked, (64, 64))
    assert decoded[0].shape[0] == 1
    assert int(decoded[0][0, 5]) == 0
    assert float(decoded[0][0, 4]) > 0.5


def test_unknown_class_and_ignore_cells_have_no_loss_gradient():
    boxes = torch.tensor([[10.0, 10.0, 40.0, 40.0]])
    supervised = torch.tensor([True, False])
    encoded = _encode(boxes, torch.tensor([0]), supervised=supervised, ignore_boxes=torch.tensor([[80.0, 80.0, 120.0, 120.0]]))
    assert encoded.class_weight.tolist() == [True, False]
    assert bool(encoded.ignore[20, 20])
    inside = _encode(torch.tensor([[88.0, 88.0, 108.0, 108.0]]), torch.tensor([0]), ignore_boxes=torch.tensor([[80.0, 80.0, 120.0, 120.0]]))
    assert inside.placed == 1
    model = DenseAirportVision(DenseConfig(classes=2, stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16))
    image = torch.rand(1, 3, 128, 128)
    outputs = model(image)
    loss = dense_loss(outputs, [encoded])
    loss["total"].backward()
    heatmap_grad = model.heatmap.out.weight.grad
    assert heatmap_grad is not None
    assert float(heatmap_grad[1].abs().sum()) == 0.0
    assert float(heatmap_grad[0].abs().sum()) > 0.0


def test_same_class_collision_keeps_the_smaller_box():
    boxes = torch.tensor([[16.0, 16.0, 36.0, 36.0], [24.5, 24.5, 28.5, 28.5]])
    encoded = _encode(boxes, torch.tensor([0, 0]))
    assert encoded.collisions == 1
    assert encoded.placed == 1
    outputs = oracle_outputs(encoded)
    decoded = decode_dense(outputs, (128, 128))
    small = boxes[1:2]
    assert float(box_iou(decoded[0][:, :4], small).max()) > 0.9


def test_two_classes_in_one_cell_both_decode():
    boxes = torch.tensor([[8.0, 8.0, 28.0, 28.0], [10.0, 10.0, 26.0, 26.0]])
    encoded = _encode(boxes, torch.tensor([0, 1]))
    assert encoded.collisions == 0
    assert encoded.placed == 2
    decoded = decode_dense(oracle_outputs(encoded), (128, 128))
    assert decoded[0].shape[0] == 2
    summary = summarize_detections(
        [{"boxes": decoded[0][:, :4], "scores": decoded[0][:, 4], "labels": decoded[0][:, 5].long()}],
        [{"boxes": boxes, "labels": torch.tensor([0, 1]), "ignore": torch.zeros((0, 4))}],
        ["a", "b"],
    )
    assert summary["ap50"] == 1.0


def test_letterbox_inverse_and_flip_agree_with_the_canvas_edge():
    frame = letterbox_params(800, 400, 128)
    original = torch.tensor([[100.0, 40.0, 300.0, 180.0]])
    forward = apply_letterbox(original, frame)
    restored = invert_letterbox(forward, frame)
    assert torch.allclose(restored, original, atol=1e-4)
    flipped = flip_xyxy(forward, 128)
    assert float(flipped[0, 0]) == 128 - float(forward[0, 2])
    assert float(flipped[0, 2]) == 128 - float(forward[0, 0])


def test_train_and_eval_match_without_batch_norm():
    model = DenseAirportVision(DenseConfig(classes=1, stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16))
    image = torch.rand(1, 3, 64, 64)
    model.train()
    train = model(image)["heatmap"]
    model.eval()
    evaluated = model(image)["heatmap"]
    assert torch.allclose(train, evaluated)


def test_synthetic_box_loss_learns_a_decoded_overlap():
    torch.manual_seed(4101)
    model = DenseAirportVision(DenseConfig(classes=1, stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16))
    image = torch.rand(1, 3, 64, 64)
    boxes = torch.tensor([[12.0, 16.0, 40.0, 48.0]])
    target = encode_targets(
        boxes,
        torch.tensor([0]),
        torch.zeros((0, 4)),
        torch.ones(1, dtype=torch.bool),
        classes=1,
        height=64,
        width=64,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)
    model.train()
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = dense_loss(model(image), [target])
        loss["total"].backward()
        optimizer.step()
    model.eval()
    decoded = decode_dense(model(image), (64, 64))
    assert decoded[0].shape[0] >= 1
    assert float(box_iou(decoded[0][:, :4].detach(), boxes).max()) > 0.5
