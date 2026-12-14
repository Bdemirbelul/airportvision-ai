"""Large recovery contracts. No optimizer step, no dataset, and no validation loop."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.v1.assignment import PREFERRED_LEVEL_BONUS, assign_image
from app.research.airportvisionnet.v1.checkpoints import assert_state_shapes
from app.research.airportvisionnet.v1.learning_core import (
    LARGE_RECOVERY_CHECKPOINT,
    LARGE_RECOVERY_OUTPUT,
    LARGE_RECOVERY_PARAMETERS,
    LARGE_RECOVERY_SHA256,
    build_mode,
    large_recovery_argv,
    proposed_primary_campaign,
    superseded_base_campaign,
)
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import parameter_count
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.train import _parser, config_from_args

REPO = Path(__file__).resolve().parents[2]
CHECKPOINT = REPO / "backend" / LARGE_RECOVERY_CHECKPOINT


def test_large_recovery_is_the_selected_plan_and_stays_locked() -> None:
    plan = proposed_primary_campaign()
    archived = superseded_base_campaign()
    assert plan["name"] == "v12-large-b1-learning-recovery"
    assert plan["selected"] is True
    assert plan["profile"] == "large"
    assert plan["parameters"] == LARGE_RECOVERY_PARAMETERS == 23_450_432
    assert plan["executes"] is False
    assert plan["training_authorized"] is False
    assert plan["background_strategy"] == "hard_negative_per_class"
    assert plan["hard_negative_ratio"] == 3
    assert plan["class_balance"] == "inverse_sqrt"
    assert plan["class_weight_cap"] == 8.0
    assert plan["sampler_policy"] == "class_balanced"
    assert plan["repeat_cap"] == 4
    assert plan["resolution"] == 640
    assert plan["resolution_schedule"] is None
    assert plan["preferred_level_bonus"] == 1.0
    assert plan["floor_learning_rate"] == pytest.approx(plan["learning_rate"] * plan["min_lr_ratio"])
    assert plan["floor_learning_rate"] == pytest.approx(1.0e-6)
    assert plan["output_dir"] == LARGE_RECOVERY_OUTPUT
    assert archived["selected"] is False
    assert archived["profile"] == "base"
    with pytest.raises(TrainingNotAuthorized):
        require_training_authorization(False)


def test_recovery_command_parses_to_a_warm_start_and_does_not_resume() -> None:
    plan_argv = large_recovery_argv(execute=False)
    execute_argv = large_recovery_argv(execute=True)
    assert "--execute" not in plan_argv
    assert "--authorize-training" not in plan_argv
    assert "--resume" not in plan_argv
    assert "--resume" not in execute_argv
    assert "--resolution-schedule" not in execute_argv
    config = config_from_args(_parser().parse_args(plan_argv))
    assert config.profile == "large"
    assert config.distance_frame == "reference"
    assert config.resolution == 640
    assert config.resolution_schedule is None
    assert config.background_strategy == "hard_negative_per_class"
    assert config.hard_negative_ratio == 3
    assert config.class_balance == "inverse_sqrt"
    assert config.sampler_policy == "class_balanced"
    assert config.small_object_focus == 0.0
    assert config.decay_policy == "matrix"
    assert config.max_updates == 2000
    assert config.schedule_steps == 2000
    assert config.warmup_steps == 100
    assert config.learning_rate == 1.0e-5
    assert config.min_lr_ratio == 0.1
    assert config.validate_every == 1000
    assert config.checkpoint_every == 500
    assert config.recovery_every == 250
    assert config.init_checkpoint == LARGE_RECOVERY_CHECKPOINT
    assert config.resume_checkpoint is None
    assert config.output_dir != "runs/airportvisionnet-v1/v11-large-reference"
    assert parameter_count(build_mode("large", "v1.1")) == LARGE_RECOVERY_PARAMETERS


def test_historical_large_checkpoint_matches_the_reference_module() -> None:
    if not CHECKPOINT.is_file():
        pytest.skip("The v1.1 Large checkpoint is not in this worktree.")
    digest = hashlib.sha256()
    with CHECKPOINT.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    assert digest.hexdigest() == LARGE_RECOVERY_SHA256
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    state = payload["state_dict"]
    assert sum(tensor.numel() for tensor in state.values()) == LARGE_RECOVERY_PARAMETERS
    assert payload["profile"] == "large"
    assert payload["updates"] == 8000
    assert payload["config"]["distance_frame"] == "reference"
    assert payload["config"]["background_strategy"] == "quality_focal"
    assert payload["config"]["resolution"] == 640
    assert payload["config"]["class_balance"] == "none"
    model = build_mode("large", "v1.1")
    assert_state_shapes(state, model.state_dict())
    model.load_state_dict(state)
    assert parameter_count(model) == LARGE_RECOVERY_PARAMETERS


def test_preferred_level_bonus_stays_on_the_historical_values() -> None:
    assert PREFERRED_LEVEL_BONUS == {"stride": 0.01, "reference": 1.0}


def test_single_class_weight_cancels_and_a_mixed_batch_keeps_the_relative_weight() -> None:
    image = torch.rand(1, 3, 64, 64)
    one = torch.tensor([[8.0, 8.0, 28.0, 28.0]])
    both = torch.tensor([[8.0, 8.0, 28.0, 28.0], [36.0, 36.0, 56.0, 56.0]])
    labels = torch.tensor([0, 1])
    model = build_mode("base", "v1.0")
    model = _retarget(model, 2)
    cover = torch.ones(2, dtype=torch.bool)
    single_levels, _ = assign_image(one, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), cover, (64, 64), model.config)
    mixed_levels, _ = assign_image(both, labels, torch.zeros((0, 4)), cover, (64, 64), model.config)
    outputs = model(image)
    plain = _isolate(model.config)
    heavy = replace(plain, positive_class_weights=(8.0, 1.0))
    left = _class_grad(outputs, [single_levels], plain)
    right = _class_grad(outputs, [single_levels], replace(plain, positive_class_weights=(8.0, 8.0)))
    assert torch.allclose(left, right, atol=1.0e-5)
    unweighted = _class_grad(outputs, [mixed_levels], plain)
    weighted = _class_grad(outputs, [mixed_levels], heavy)
    assert float(unweighted[0]) > 0.0 and float(unweighted[1]) > 0.0
    assert float(weighted[0]) > float(unweighted[0])
    assert float(weighted[1]) < float(unweighted[1])


def test_empty_verified_background_and_unknown_classes_follow_the_mask() -> None:
    image = torch.rand(1, 3, 64, 64)
    model = _retarget(build_mode("base", "b1"), 2)
    outputs = model(image)
    empty, _ = assign_image(
        torch.zeros((0, 4)),
        torch.zeros(0, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    mined = detection_loss(outputs, [empty], model.config)
    assert int(mined["positives"]) == 0
    # The ratio is applied on every feature level. Four strides and two supervised
    # classes with no positive cell each contribute ``ratio`` hard cells.
    assert int(mined["negatives"]) == 4 * 2 * int(model.config.hard_negative_ratio)
    assert "positive_iou_sum" in mined and "quality_target_sum" in mined and "offset_abs_sum" in mined
    hidden, _ = assign_image(
        torch.tensor([[8.0, 8.0, 28.0, 28.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.zeros(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    unknown = detection_loss(outputs, [hidden], model.config)
    assert int(unknown["positives"]) == 0
    assert int(unknown["negatives"]) == 0
    partial_levels, _ = assign_image(
        torch.tensor([[8.0, 8.0, 28.0, 28.0], [36.0, 36.0, 56.0, 56.0]]),
        torch.tensor([0, 1]),
        torch.zeros((0, 4)),
        torch.tensor([True, False]),
        (64, 64),
        model.config,
    )
    partial = detection_loss(outputs, [partial_levels], model.config)
    assert int(partial["positives"]) >= 1
    assert int(partial["negatives"]) < int(mined["negatives"]) + int(partial["positives"])


def _retarget(model, classes: int):
    from app.research.airportvisionnet.v1.model import AirportVisionNetV1

    config = replace(model.config, num_classes=classes)
    return AirportVisionNetV1(config)


def _isolate(config):
    return replace(config, loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0, background_strategy="quality_focal")


def _class_grad(outputs, levels, config) -> torch.Tensor:
    cloned = {
        "strides": outputs["strides"].detach().clone(),
        "distance_unit_scale": outputs["distance_unit_scale"].detach().clone(),
        "cls_logits": [item.detach().clone().requires_grad_(True) for item in outputs["cls_logits"]],
        "distance_logits": [item.detach().clone() for item in outputs["distance_logits"]],
        "offset_logits": [item.detach().clone() for item in outputs["offset_logits"]],
    }
    loss = detection_loss(cloned, levels, config)
    loss["total"].backward()
    return torch.stack([item.grad.abs().sum(dim=(0, 2, 3)) for item in cloned["cls_logits"]]).sum(dim=0)
