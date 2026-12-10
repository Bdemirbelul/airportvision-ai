"""Pipeline checks for the v0.5.0 spatial detector."""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.family import build
from app.research.airportvisionnet.v2.grounded import (
    SCORE_THRESHOLD,
    GroundedConfig,
    SpatialDetector,
    assign_image,
    decode_grounded,
    detection_score,
    grounded_loss,
    oracle_outputs,
    parameter_count,
)
from app.research.airportvisionnet.v2.medium_train import MEDIUM_PARAMETERS


def _weight(classes: int = 1) -> torch.Tensor:
    return torch.ones(classes, dtype=torch.bool)


def _one_box() -> tuple[torch.Tensor, torch.Tensor]:
    boxes = torch.tensor([[80.0, 100.0, 160.0, 150.0]])
    labels = torch.tensor([0])
    return boxes, labels


def test_medium_and_production_counts_stay_put() -> None:
    assert parameter_count(build("medium")) == MEDIUM_PARAMETERS == 5_301_735
    production = AirportVisionNet()
    heads = [module for module in production.modules() if module.__class__.__name__ == "DetectionHead"]
    assert len(heads) == 3
    assert hasattr(production, "segmentation_head")


def test_spatial_detector_has_no_batchnorm_and_keeps_train_eval_features() -> None:
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    assert not any(isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) for module in model.modules())
    image = torch.rand(1, 3, 128, 128)
    model.train()
    training = model(image)["logits"][-1].detach()
    model.eval()
    held = model(image)["logits"][-1].detach()
    assert torch.allclose(training, held, atol=1e-5)


def test_assigned_cells_round_trip_to_the_same_box() -> None:
    boxes, labels = _one_box()
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (640, 640))
    assert stats["unmatched"] == 0
    assert stats["placed"] > 0
    assert stats["placed"] < 25
    outputs = oracle_outputs([(levels, stats)], classes=1)
    decoded = decode_grounded(outputs, image_size=(640, 640))[0]
    assert decoded["boxes"].shape[0] == 1
    assert float(box_iou(decoded["boxes"], boxes).max()) > 0.99
    metrics = summarize_detections([decoded], [{"boxes": boxes, "labels": labels, "ignore": torch.zeros((0, 4))}], ("aircraft",))
    assert metrics["ap50"] > 0.99


def test_large_object_is_not_assigned_to_every_stride4_cell() -> None:
    boxes = torch.tensor([[40.0, 40.0, 600.0, 600.0]])
    labels = torch.tensor([0])
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (640, 640))
    stride4 = int(levels[0]["positive"].sum().item())
    assert stride4 == 0
    assert stats["unmatched"] == 0
    assert stats["placed"] < 40


def test_smaller_box_wins_a_shared_cell_and_the_collision_is_counted() -> None:
    boxes = torch.tensor([[90.0, 90.0, 150.0, 150.0], [100.0, 100.0, 140.0, 140.0]])
    labels = torch.tensor([0, 0])
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (640, 640))
    assert stats["collisions"] > 0
    center = levels[0]["positive"].nonzero()
    assert center.shape[0] > 0
    owned = levels[0]["box"][center[:, 0], center[:, 1]]
    assert torch.allclose(owned, boxes[1].expand_as(owned))


def test_subcell_box_uses_the_nearest_cell_and_a_half_cell_anchor() -> None:
    boxes = torch.tensor([[0.2, 0.2, 0.8, 0.8]])
    labels = torch.tensor([0])
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (640, 640))
    assert stats["unmatched"] == 0
    assert stats["fallback"] == 1
    outputs = oracle_outputs([(levels, stats)], classes=1)
    decoded = decode_grounded(outputs, image_size=(640, 640))[0]
    assert float(box_iou(decoded["boxes"], boxes).max()) > 0.95
    outside = torch.tensor([[-20.0, -20.0, -10.0, -10.0]])
    _levels, missed = assign_image(outside, labels, torch.zeros((0, 4)), _weight(), (640, 640))
    assert missed["unmatched"] == 1


def test_ignore_region_does_not_remove_a_real_object_and_empty_images_are_finite() -> None:
    boxes, labels = _one_box()
    ignore = torch.tensor([[70.0, 90.0, 170.0, 160.0]])
    levels, stats = assign_image(boxes, labels, ignore, _weight(), (640, 640))
    assert stats["placed"] > 0
    assert bool((levels[0]["ignore"] & levels[0]["positive"]).any())
    empty, empty_stats = assign_image(torch.zeros((0, 4)), torch.zeros(0, dtype=torch.long), torch.zeros((0, 4)), _weight(), (128, 128))
    assert empty_stats["placed"] == 0
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    outputs = model(torch.rand(1, 3, 128, 128))
    loss = grounded_loss(outputs, [(empty, empty_stats)])
    assert torch.isfinite(loss["total"])
    loss["total"].backward()


def test_prior_decode_emits_nothing() -> None:
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    model.eval()
    decoded = decode_grounded(model(torch.zeros(1, 3, 128, 128)), image_size=(128, 128))[0]
    assert decoded["boxes"].shape[0] == 0
    assert float(decoded["candidates"]) == 0
    assert SCORE_THRESHOLD == 0.05


def test_unsupervised_class_gets_no_assignment() -> None:
    boxes = torch.tensor([[80.0, 80.0, 140.0, 140.0]])
    labels = torch.tensor([1])
    _levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), torch.tensor([True, False]), (640, 640))
    assert stats["objects"] == 0
    assert stats["placed"] == 0


def test_score_modes_and_background_quality_do_not_add_parameters() -> None:
    assert parameter_count(SpatialDetector()) == 4_709_724
    probability = torch.tensor([0.2, 0.4])
    quality = torch.tensor([0.1, 0.9])
    product = detection_score(probability, quality, "product")
    geometric = detection_score(probability, quality, "geometric")
    assert torch.equal(product.argsort(), geometric.argsort())
    assert torch.allclose(geometric, product.sqrt())
    boxes, labels = _one_box()
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (640, 640))
    image = torch.rand(1, 3, 640, 640)
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    outputs = model(image)
    plain = grounded_loss(outputs, [(levels, stats)])
    supervised = grounded_loss(outputs, [(levels, stats)], quality_target="iou", background_quality=True)
    assert torch.isfinite(plain["total"])
    assert torch.isfinite(supervised["total"])
    supervised["total"].backward()
    assert model.quality_head.weight.grad is not None
    assert float(model.quality_head.weight.grad.abs().sum()) > 0


def test_focal_negative_quality_tracks_the_hard_cell() -> None:
    torch.manual_seed(0)
    boxes = torch.tensor([[30.0, 30.0, 70.0, 60.0]])
    levels, stats = assign_image(boxes, torch.tensor([0]), torch.zeros((0, 4)), _weight(), (128, 128))
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    raw = model(torch.zeros(1, 3, 128, 128))
    leaves = []
    hard = None
    easy = None
    for level, tensor in zip(levels, raw["quality"], strict=True):
        leaf = torch.full_like(tensor, -8.0)
        background = (~level["positive"] & ~level["ignore"]).nonzero(as_tuple=False)
        if hard is None and background.shape[0] > 1:
            hard_row, hard_col = (int(background[0, 0]), int(background[0, 1]))
            easy_row, easy_col = (int(background[-1, 0]), int(background[-1, 1]))
            leaf[0, 0, hard_row, hard_col] = 0.0
            hard = (len(leaves), hard_row, hard_col)
            easy = (len(leaves), easy_row, easy_col)
        leaf.requires_grad_(True)
        leaves.append(leaf)
    assert hard is not None and easy is not None
    outputs = {key: value for key, value in raw.items()}
    outputs["quality"] = leaves
    focal = grounded_loss(outputs, [(levels, stats)], quality_target="iou", background_quality=True, negative_quality="focal")
    mean = grounded_loss(outputs, [(levels, stats)], quality_target="iou", background_quality=True, negative_quality="mean")
    plain = grounded_loss(outputs, [(levels, stats)], quality_target="iou", background_quality=True)
    assert torch.isfinite(focal["total"])
    assert torch.allclose(plain["total"], mean["total"])
    assert float(focal["qualityNegativeContribution"]) > float(mean["qualityNegativeContribution"])
    focal["total"].backward()
    hard_grad = abs(float(leaves[hard[0]].grad[0, 0, hard[1], hard[2]]))
    easy_grad = abs(float(leaves[easy[0]].grad[0, 0, easy[1], easy[2]]))
    assert hard_grad > 20.0 * easy_grad
    assert parameter_count(SpatialDetector()) == 4_709_724


def test_ignored_background_is_excluded_from_quality_loss() -> None:
    boxes = torch.tensor([[30.0, 30.0, 70.0, 60.0]])
    labels = torch.tensor([0])
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (128, 128))
    covered_levels = []
    for level in levels:
        covered = {key: value.clone() if torch.is_tensor(value) else value for key, value in level.items()}
        covered["ignore"] = torch.ones_like(covered["positive"])
        covered_levels.append(covered)
    levels = covered_levels
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    outputs = model(torch.rand(1, 3, 128, 128))
    loss = grounded_loss(outputs, [(levels, stats)], background_quality=True)
    assert int(loss["positives"]) > 0
    assert float(loss["qualityNegative"]) == 0.0


def test_synthetic_image_learns_a_box() -> None:
    torch.manual_seed(4101)
    model = SpatialDetector(GroundedConfig(stem_channels=16, stage_channels=(32, 32, 32), residual_depth=1, fused_channels=16, head_blocks=1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    image = torch.zeros(1, 3, 128, 128)
    image[:, :, 40:90, 30:80] = 1.0
    boxes = torch.tensor([[30.0, 40.0, 80.0, 90.0]])
    labels = torch.tensor([0])
    levels, stats = assign_image(boxes, labels, torch.zeros((0, 4)), _weight(), (128, 128))
    assert stats["unmatched"] == 0
    model.train()
    for _step in range(60):
        optimizer.zero_grad(set_to_none=True)
        loss = grounded_loss(model(image), [(levels, stats)])
        loss["total"].backward()
        optimizer.step()
    model.eval()
    decoded = decode_grounded(model(image), image_size=(128, 128))[0]
    assert decoded["boxes"].shape[0] >= 1
    assert float(box_iou(decoded["boxes"].detach(), boxes).max()) > 0.5
