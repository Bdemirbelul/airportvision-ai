"""v1.2 shared-core contracts. No optimizer step, no dataset, no full validation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.checkpoints import (
    load_research_weights,
    migrated_reference_state,
)
from app.research.airportvisionnet.v1.geometry import sides_from_reference
from app.research.airportvisionnet.v1.learning_core import (
    PROFILE_CAPACITY,
    build_mode,
    classify_state_dict,
    config_for,
    measured_parameter_counts,
    proposed_primary_campaign,
)
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import parameter_count
from app.research.airportvisionnet.v1.objectives import TaskAvailability, TaskWeights, multitask_loss
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, invert_letterbox, letterbox_params
from app.research.airportvisionnet.v1.registry import build, v11_config
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.scale import distance_unit, regression_limits
from app.research.airportvisionnet.v1.trainer import _log_update

REPO = Path(__file__).resolve().parents[2]
B1_CHECKPOINT = REPO / "backend" / "runs" / "airportvisionnet-v1" / "campaign-b1-base" / "update-2000.pt"
V11_BASE_CHECKPOINT = REPO / "backend" / "runs" / "airportvisionnet-v1" / "v11-base-scratch" / "update-2000.pt"
V11_LARGE_CHECKPOINT = REPO / "backend" / "runs" / "airportvisionnet-v1" / "v11-large-reference" / "update-8000.pt"


def _cover(classes: int) -> torch.Tensor:
    return torch.ones(classes, dtype=torch.bool)


def _assign(config, box: torch.Tensor, canvas: int, labels: torch.Tensor | None = None, ignore: torch.Tensor | None = None, cover: torch.Tensor | None = None):
    if labels is None:
        labels = torch.zeros(box.shape[0], dtype=torch.long)
    if ignore is None:
        ignore = torch.zeros((0, 4))
    if cover is None:
        cover = _cover(config.num_classes)
    return assign_image(box, labels, ignore, cover, (canvas, canvas), config)


def test_historical_builders_keep_their_distance_frames() -> None:
    for profile in ("base", "large", "xl"):
        historical = build(profile).config
        reference = v11_config(profile)
        assert historical.distance_frame == "stride"
        assert historical.level_distance_bias is False
        assert reference.distance_frame == "reference"
        assert reference.level_distance_bias is True
        assert historical.stage_channels == PROFILE_CAPACITY[profile]["stage_channels"]
        assert historical.stage_depths == PROFILE_CAPACITY[profile]["stage_depths"]


def test_parameter_counts_match_the_capacity_table() -> None:
    counts = measured_parameter_counts()
    for profile, expected in PROFILE_CAPACITY.items():
        assert counts[profile]["v1.0"] == expected["v1_0_parameters"]
        assert counts[profile]["v1.1"] == expected["v1_1_parameters"]
        assert counts[profile]["level_bias"] == 528


def test_profiles_share_loss_semantics_on_a_bounded_canvas() -> None:
    box = torch.tensor([[16.0, 16.0, 48.0, 48.0]])
    image = torch.rand(1, 3, 64, 64)
    scales = []
    for profile in ("base", "large", "xl"):
        model = build_mode(profile, "v1.0")
        model.train()
        levels, report = _assign(model.config, box, 64)
        assert report.placed == 1
        assert sum(int(level.positive.sum()) for level in levels) >= 1
        outputs = model(image)
        assert len(outputs["cls_logits"]) == 4
        assert tuple(outputs["strides"].tolist()) == (4, 8, 16, 32)
        loss = detection_loss(outputs, [levels], model.config)
        assert torch.isfinite(loss["total"])
        loss["total"].backward()
        bias = model.heads.cls.bias.grad
        assert bias is not None and torch.isfinite(bias).all()
        scales.append(float(bias.detach().abs().mean()))
        assert loss["positives"] > 0
        assert "positive_iou_sum" in loss
        assert "offset_abs_sum" in loss
    assert all(value > 0 for value in scales)


def test_diagnostics_survive_the_multitask_report_and_the_log(tmp_path: Path) -> None:
    model = build_mode("base", "v1.0")
    box = torch.tensor([[16.0, 16.0, 48.0, 48.0]])
    levels, report = _assign(model.config, box, 64)
    outputs = model(torch.rand(1, 3, 64, 64))
    detected = detection_loss(outputs, [levels], model.config)
    wrapped = multitask_loss(
        availability=TaskAvailability(detection=True, segmentation=False, temporal=False),
        weights=TaskWeights(),
        detection_outputs=outputs,
        detection_targets=[levels],
        detection_config=model.config,
    )
    assert wrapped["positive_iou_sum"] == detected["positive_iou_sum"]
    assert wrapped["quality_target_sum"] == detected["quality_target_sum"]
    assert wrapped["offset_abs_sum"] == detected["offset_abs_sum"]
    assert wrapped["saturated_sides"] == detected["saturated_sides"]
    assert any(str(key).startswith("positive_iou_class_") for key in wrapped)
    _log_update(
        SimpleNamespace(
            log_metrics=True,
            output_dir=str(tmp_path),
            max_updates=1,
            device="cpu",
            resolution=64,
            resolution_schedule=None,
            decay_policy="matrix",
        ),
        SimpleNamespace(updates=1, scheduler_steps=1, skipped=0, reasons=[]),
        SimpleNamespace(waits=0, best=None),
        SimpleNamespace(learning_rate=1e-5),
        [float(detected["total"].detach())],
        [
            {
                "positives": int(detected["positives"]),
                "negatives": int(detected["negatives"]),
                "positive_iou_sum": float(detected["positive_iou_sum"]),
                "quality_target_sum": float(detected["quality_target_sum"]),
                "offset_abs_sum": float(detected["offset_abs_sum"]),
                "saturated_sides": int(detected["saturated_sides"]),
                "assignment_objects": int(report.objects),
                "assignment_level_0": int(report.positives_per_level[0]),
                "exposure_class_0": 1.0,
            }
        ],
        0.0,
        0.0,
        applied=False,
        images_seen=1,
        resolution=640,
        tower_grads={"cls_tower": 0.0, "box_tower": 0.0},
        eligible_images=1,
    )
    record = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert record["mean_positive_iou"] is not None
    assert record["mean_quality_target"] == record["mean_positive_iou"]
    assert record["mean_offset_l1"] is not None
    assert record["positives_per_object"] is not None
    assert record["hard_negatives"] == int(detected["negatives"])
    assert record["assignment_positives_per_level"] == [int(report.positives_per_level[0])]
    assert record["class_exposure"] == [1.0]
    assert record["resolution"] == 640
    assert record["cls_tower_grad_l1"] == 0.0


def test_reference_frame_keeps_a_scaled_source_box_on_the_same_bins() -> None:
    assert distance_unit("stride", 640) == 1.0
    assert distance_unit("stride", 960) == 1.0
    assert distance_unit("reference", 640, 640) == 1.0
    assert distance_unit("reference", 960, 640) == pytest.approx(960 / 640)
    small = torch.tensor([[200.0, 200.0, 280.0, 280.0]])
    large = small * (960 / 640)
    stride_sides = sides_from_reference(small, torch.tensor(240.0), torch.tensor(240.0), 8, 1.0)
    grown = sides_from_reference(large, torch.tensor(360.0), torch.tensor(360.0), 8, 1.0)
    held = sides_from_reference(large, torch.tensor(360.0), torch.tensor(360.0), 8, 960 / 640)
    assert torch.allclose(grown, stride_sides * (960 / 640), atol=1e-4)
    assert torch.allclose(held, stride_sides, atol=1e-4)
    for config, box, canvas in (
        (config_for("base", "v1.0"), small, 640),
        (config_for("base", "v1.0"), large, 960),
        (config_for("base", "v1.1"), large, 960),
    ):
        _levels, report = _assign(config, box, canvas)
        assert report.placed == 1
    limits_640 = regression_limits(32, 640, frame="reference")
    limits_960 = regression_limits(32, 960, frame="reference")
    assert limits_960[0]["max_half_side_reference"] == pytest.approx(limits_640[0]["max_half_side_reference"])


def test_letterbox_round_trip_at_supported_canvases() -> None:
    source = torch.tensor([[100.0, 40.0, 180.0, 90.0]])
    for canvas in (640, 960, 1280):
        params = letterbox_params(1280, 720, canvas)
        restored = invert_letterbox(apply_letterbox(source, params), params)
        assert torch.allclose(restored, source, atol=1e-4)


def test_ignore_and_partial_labels_remove_supervision() -> None:
    config = config_for("base", "b1", num_classes=2)
    boxes = torch.tensor([[16.0, 16.0, 48.0, 48.0], [4.0, 4.0, 14.0, 14.0]])
    labels = torch.tensor([0, 1])
    partial, _ = _assign(config, boxes, 64, labels=labels, cover=torch.tensor([True, False]))
    hidden, _ = _assign(config, boxes[:1], 64, cover=torch.tensor([False, False]))
    ignore = torch.tensor([[50.0, 50.0, 63.0, 63.0]])
    _levels, _ = _assign(config, boxes[:1], 64, ignore=ignore)
    positive_cells = sum(int(level.positive.sum()) for level in partial)
    assert positive_cells >= 1
    assert sum(int(level.positive.sum()) for level in hidden) == 0
    assert any(bool(level.ignore.any()) and not bool((level.ignore & level.positive).any()) for level in _levels)


def test_hard_negative_mode_selects_fewer_background_cells_than_quality_focal() -> None:
    image = torch.rand(1, 3, 64, 64)
    box = torch.tensor([[16.0, 16.0, 48.0, 48.0]])
    focal_model = build_mode("base", "v1.0")
    mined_model = build_mode("base", "b1")
    levels, _ = _assign(focal_model.config, box, 64)
    focal = detection_loss(focal_model(image), [levels], focal_model.config)
    mined = detection_loss(mined_model(image), [levels], mined_model.config)
    assert focal_model.config.background_strategy == "quality_focal"
    assert mined_model.config.background_strategy == "hard_negative_per_class"
    assert int(mined["negatives"]) < int(focal["negatives"])
    assert int(mined["positives"]) == int(focal["positives"])


def test_same_profile_checkpoint_loads_and_cross_profile_does_not() -> None:
    source = build_mode("base", "v1.0")
    destination = build_mode("base", "v1.0")
    payload = {"config": source.config.to_dict(), "state_dict": source.state_dict()}
    report = load_research_weights(destination, payload)
    assert report["distance_frame"] == "stride"
    assert report["zero_initialized"] == []
    reference = build_mode("base", "v1.1")
    with pytest.raises(ValueError, match="distance frame"):
        load_research_weights(reference, payload)
    migrated = migrated_reference_state(source.state_dict(), reference, acknowledge_untrained_reference=True)
    assert "heads.level_distance_bias" in migrated["state_dict"]
    assert float(migrated["state_dict"]["heads.level_distance_bias"].abs().sum()) == 0.0
    classified = classify_state_dict(
        source.state_dict(),
        reference.state_dict(),
        source_profile="base",
        destination_profile="base",
        source_frame="stride",
        destination_frame="reference",
    )
    assert classified["compatible_exact"] is False
    assert classified["newly_initialized"] == ["heads.level_distance_bias"]
    assert classified["function_preserving_across_profiles"] is False
    large = build_mode("large", "v1.0")
    mismatch = classify_state_dict(
        source.state_dict(),
        large.state_dict(),
        source_profile="base",
        destination_profile="large",
        source_frame="stride",
        destination_frame="stride",
    )
    assert mismatch["shape_mismatch"]
    with pytest.raises(ValueError):
        load_research_weights(large, payload)


def test_recorded_checkpoints_restore_only_inside_their_own_contract() -> None:
    if not B1_CHECKPOINT.is_file() or not V11_BASE_CHECKPOINT.is_file() or not V11_LARGE_CHECKPOINT.is_file():
        pytest.skip("Historical checkpoint files are not in this worktree.")
    b1 = torch.load(B1_CHECKPOINT, map_location="cpu", weights_only=False)
    base = torch.load(V11_BASE_CHECKPOINT, map_location="cpu", weights_only=False)
    large = torch.load(V11_LARGE_CHECKPOINT, map_location="cpu", weights_only=False)
    b1_model = build_mode("base", "v1.0")
    loaded = load_research_weights(b1_model, b1, allow_zero_level_bias=False)
    assert loaded["distance_frame"] == "stride"
    assert parameter_count(b1_model) == 14_358_116
    v11_base = build_mode("base", "v1.1")
    load_research_weights(v11_base, base)
    assert parameter_count(v11_base) == 14_358_644
    v11_large = build_mode("large", "v1.1")
    load_research_weights(v11_large, large)
    assert parameter_count(v11_large) == 23_450_432
    with pytest.raises(ValueError):
        load_research_weights(v11_large, base)


def test_primary_plan_does_not_authorize_training() -> None:
    plan = proposed_primary_campaign()
    assert plan["executes"] is False
    assert plan["training_authorized"] is False
    assert plan["profile"] == "large"
    assert plan["parameters"] == 23_450_432
    assert plan["name"] == "v12-large-b1-learning-recovery"
    assert plan["decay_policy"] == "matrix"
    assert plan["max_updates"] == 2000
    with pytest.raises(TrainingNotAuthorized):
        require_training_authorization(False)

