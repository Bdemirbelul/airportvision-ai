"""Campaign B learning controls. No optimizer is constructed and no corpus is opened."""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.augment import transform_boxes
from app.research.airportvisionnet.v1.learning import (
    continuation_plan,
    load_campaign,
    positive_class_weights,
    prediction_census,
    primary_campaign,
    sample_repeats,
)
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.optimization import OptimizerSpec, scheduled_learning_rate
from app.research.airportvisionnet.v1.registry import base_config, toy_config
from app.research.airportvisionnet.v1.train import config_from_args
from app.research.airportvisionnet.v1.trainer import TrainConfig
from app.research.airportvisionnet.v1.sampling import AugmentPolicy, ClassBalancedSampler, resolve_augment


def test_inverse_sqrt_weights_raise_rare_classes_and_keep_a_median_class_at_one() -> None:
    weights = positive_class_weights([100, 25, 4, 0])
    assert weights[1] == 1.0
    assert weights[0] < 1.0
    assert 1.0 < weights[2] <= 8.0
    assert weights[3] == 1.0


def test_sample_repeats_keep_every_image_and_cap_the_rarest() -> None:
    corpus = [100, 25, 4]
    repeats = sample_repeats([[3, 0, 0], [0, 0, 2], [0, 0, 0]], corpus)
    assert repeats[0] == 1
    assert repeats[1] > 1
    assert repeats[1] <= 4
    assert repeats[2] == 1


def test_per_class_hard_negatives_supervise_a_class_with_no_positive_cell() -> None:
    box = torch.tensor([[12.0, 16.0, 40.0, 36.0]])
    image = torch.zeros(1, 3, 64, 64)
    supervised = torch.tensor([True, True])
    per_class = AirportVisionNetV1(toy_config(num_classes=2, background_strategy="hard_negative_per_class", hard_negative_ratio=2))
    levels, report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), supervised, (64, 64), per_class.config)
    assert report.positives_per_class[0] > 0
    assert report.positives_per_class[1] == 0
    mined = detection_loss(per_class(image), [levels], per_class.config)
    uniform = AirportVisionNetV1(toy_config(num_classes=2, background_strategy="quality_focal"))
    full = detection_loss(uniform(image), [levels], uniform.config)
    assert int(mined["negatives"]) < int(full["negatives"])
    assert int(mined["negatives"]) > 2 * int(report.positives_per_class[0])
    absent = supervised.clone()
    absent[1] = False
    hidden, _report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), absent, (64, 64), per_class.config)
    only_present = detection_loss(per_class(image), [hidden], per_class.config)
    assert int(only_present["negatives"]) < int(mined["negatives"])


def test_unit_class_weights_match_the_unweighted_positive_mean() -> None:
    image = torch.zeros(1, 3, 64, 64)
    box = torch.tensor([[12.0, 16.0, 40.0, 36.0]])
    plain = AirportVisionNetV1(toy_config())
    weighted = AirportVisionNetV1(toy_config(positive_class_weights=(4.0,)))
    levels, _report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), torch.ones(1, dtype=torch.bool), (64, 64), plain.config)
    outputs = plain(image)
    left = detection_loss(outputs, [levels], plain.config)
    right = detection_loss(outputs, [levels], weighted.config)
    assert abs(float(left["classification"]) - float(right["classification"])) < 1.0e-5


def test_small_object_zoom_keeps_the_flip_draw_and_centers_the_box() -> None:
    boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
    plain = resolve_augment(AugmentPolicy(), 3, 1, 4101)
    focused = resolve_augment(AugmentPolicy(small_object_probability=1.0, canvas_size=64), 3, 1, 4101, boxes)
    assert plain.horizontal_flip == focused.horizontal_flip
    assert focused.scale > 1.0
    assert focused.zoom_attempts == 1
    assert focused.zoom_accepted == 1
    assert focused.aircraft_guard_refusals == 0
    moved = transform_boxes(boxes, focused, 64, 64)
    assert moved.shape[0] == 1
    center_x = float((moved[0, 0] + moved[0, 2]) * 0.5)
    center_y = float((moved[0, 1] + moved[0, 3]) * 0.5)
    assert abs(center_x - 31.5) < 1.0
    assert abs(center_y - 31.5) < 1.0
    unchanged = resolve_augment(AugmentPolicy(small_object_probability=0.0), 3, 1, 4101, boxes)
    assert unchanged.scale == 1.0
    assert unchanged.horizontal_flip == plain.horizontal_flip


def test_zoom_turns_a_heavy_crop_into_ignore_and_refuses_to_erase_every_aircraft() -> None:
    from app.research.airportvisionnet.v1.augment import apply_synchronized, synthesized_ignore

    canvas = 64
    protected = torch.tensor([[0.0, 0.0, 4.0, 4.0], [50.0, 50.0, 63.0, 63.0]])
    protected_labels = torch.tensor([8, 0])
    focused = resolve_augment(
        AugmentPolicy(small_object_probability=1.0, canvas_size=canvas),
        3,
        1,
        4101,
        protected,
        protected_labels,
    )
    assert focused.scale == 1.0
    assert focused.zoom_attempts == 1
    assert focused.zoom_accepted == 0
    assert focused.aircraft_guard_refusals == 1
    partial = torch.tensor([[0.0, 0.0, 4.0, 4.0], [8.0, 8.0, 20.0, 20.0]])
    unguarded = resolve_augment(AugmentPolicy(small_object_probability=1.0, canvas_size=canvas), 3, 1, 4101, partial)
    assert unguarded.scale > 1.0
    image = torch.zeros(3, canvas, canvas)
    transformed = apply_synchronized(image, partial, unguarded)
    assert transformed["boxes"].shape[0] == 1
    remnant = transformed["truncated_boxes"]
    assert isinstance(remnant, torch.Tensor) and remnant.shape[0] == 1
    assert float((remnant[0, 2] - remnant[0, 0]) * (remnant[0, 3] - remnant[0, 1])) > 0
    border = synthesized_ignore(canvas, canvas, unguarded.scale, unguarded.translation_xy)
    assert int(border.shape[0]) >= 1


def test_feature_maps_follow_the_canvas_at_640_and_960() -> None:
    from app.research.airportvisionnet.v1.geometry import level_centers

    for canvas, expected in ((640, (160, 80, 40, 20)), (960, (240, 120, 60, 30))):
        for stride, cells in zip((4, 8, 16, 32), expected, strict=True):
            _ys, xs = level_centers(stride, canvas, canvas, torch.device("cpu"), torch.float32)
            assert int(xs.shape[-1]) == cells
    model = AirportVisionNetV1(base_config())
    output = model(torch.zeros(1, 3, 64, 64))
    assert [int(level.shape[-1]) for level in output["cls_logits"]] == [16, 8, 4, 2]


def test_warm_start_may_change_resolution_and_exact_resume_may_not() -> None:
    import pytest

    from app.research.airportvisionnet.v1.trainer import _check_resume_config

    model = AirportVisionNetV1(base_config())
    payload = {"profile": "base", "stage": "A", "config": {"resolution": 640}, "scheduler_state": {"min_lr_ratio": 0.1}}
    _check_resume_config(
        model,
        payload,
        TrainConfig(resolution=960, allow_resolution_change=True, init_checkpoint="update-2000.pt", min_lr_ratio=0.1, stage="A"),
    )
    with pytest.raises(ValueError):
        _check_resume_config(
            model,
            payload,
            TrainConfig(resolution=960, resume_checkpoint="update-2000.pt", allow_resolution_change=True, min_lr_ratio=0.1, stage="A"),
        )


def test_class_balanced_epoch_repeats_the_marked_image() -> None:
    class _Rows:
        def __init__(self) -> None:
            self.sample_repeats = [1, 3]
            self.epoch = 0
            self.cursor = 0

        def __len__(self) -> int:
            return 2

    order = list(ClassBalancedSampler(_Rows(), seed=4101))
    assert len(order) == 4
    assert order.count(1) == 3
    assert order.count(0) == 1


def test_continuation_plan_reinitializes_a_warm_start_and_does_not_build_an_optimizer() -> None:
    plan = continuation_plan(
        "warm_start",
        checkpoint="runs/airportvisionnet-v1/campaign-a-base/update-8000.pt",
        learning_rate=1.0e-5,
        warmup_steps=100,
        total_steps=2000,
        min_lr_ratio=0.1,
    )
    assert plan["state"]["optimizer_state"] == "reinitialize"
    assert plan["state"]["scheduler"] == "restart"
    assert abs(float(plan["floor_learning_rate"]) - 1.0e-6) < 1.0e-12
    assert plan["learning_rate_after_completed_steps"]["0"] < 1.0e-5
    assert "Adam" not in repr(plan)
    resumed = continuation_plan(
        "resume",
        checkpoint="runs/airportvisionnet-v1/campaign-a-base/update-10000.pt",
        learning_rate=1.0e-4,
        warmup_steps=500,
        total_steps=10000,
        min_lr_ratio=0.01,
    )
    assert resumed["state"]["optimizer_state"] == "restore"


def test_b1_minimum_learning_rate_ratio_is_explicit_and_historical_default_stays_one_percent() -> None:
    historical = OptimizerSpec(learning_rate=1.0e-4, warmup_steps=500, total_steps=10000)
    assert historical.min_lr_ratio == 0.01
    assert TrainConfig().min_lr_ratio == 0.01
    spec = OptimizerSpec(learning_rate=1.0e-5, warmup_steps=100, total_steps=2000, min_lr_ratio=0.1)
    assert abs(scheduled_learning_rate(0, spec) - 1.0e-7) < 1.0e-15
    assert abs(scheduled_learning_rate(99, spec) - 1.0e-5) < 1.0e-15
    assert abs(scheduled_learning_rate(1000, spec) - 5.871607054625497e-6) < 1.0e-15
    assert abs(scheduled_learning_rate(1999, spec) - 1.0000061514140843e-6) < 1.0e-12
    import argparse

    args = argparse.Namespace(
        profile="base",
        resolution=640,
        stage="A",
        manifest=None,
        batch_size=1,
        accumulation=8,
        epochs=16,
        max_updates=2000,
        learning_rate=1.0e-5,
        weight_decay=0.05,
        warmup_steps=100,
        min_lr_ratio=0.1,
        seed=4101,
        device="cuda",
        amp="bf16",
        workers=0,
        output_dir="runs/airportvisionnet-v1/campaign-b1-base",
        validate_every=500,
        checkpoint_every=500,
        recovery_every=250,
        early_stop_patience=4,
        early_stop_min_delta=0.0,
        resume=None,
        init_checkpoint="runs/airportvisionnet-v1/campaign-a-base/update-8000.pt",
        background_strategy="hard_negative_per_class",
        hard_negative_ratio=3,
        class_balance="inverse_sqrt",
        sampler_policy="class_balanced",
        small_object_focus=0.0,
        allow_resolution_change=False,
    )
    config = config_from_args(args)
    assert config.min_lr_ratio == 0.1
    assert config.recovery_every == 250
    assert config.init_checkpoint.endswith("update-8000.pt")
    assert config.resume_checkpoint is None


def test_score_init_refuses_to_enter_the_training_loop() -> None:
    import pytest

    from app.research.airportvisionnet.v1.train import main

    with pytest.raises(RuntimeError, match="score-init"):
        main(["--score-init", "--execute", "--authorize-training", "--init-checkpoint", "unused.pt"])


def test_prepared_campaigns_stay_unauthorized_and_name_one_primary() -> None:
    primary = primary_campaign()
    aircraft = load_campaign("b2-aircraft-emphasis")
    small = load_campaign("b3-small-object")
    assert primary["recommended"] is True
    assert primary["execute"] is False and primary["training_authorized"] is False
    assert primary["initializes_from"].endswith("update-8000.pt")
    assert primary["learning_rate"] == 1e-5
    assert primary["background_strategy"] == "hard_negative_per_class"
    assert primary["continuation"] == "warm_start"
    assert primary["optimizer_state"] == "reinitialize"
    assert aircraft["recommended"] is False and aircraft["num_classes"] == 18
    assert small["resolution"] == 960 and small["allow_resolution_change"] is True
    assert small["small_object_focus"] == 0.5
    assert base_config().background_strategy == "quality_focal"
    assert base_config().positive_class_weights is None


def test_saved_prediction_census_counts_a_true_positive_and_drops_an_ignored_false_positive() -> None:
    predictions = [
        {
            "labels": [0, 0],
            "scores": [0.9, 0.4],
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0], [40.0, 40.0, 50.0, 50.0]]),
        }
    ]
    truths = [
        {
            "labels": [0],
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0]]),
            "supervision": "available",
            "ignore": [torch.tensor([40.0, 40.0, 52.0, 52.0])],
        }
    ]
    report = prediction_census(predictions, truths)
    assert report["true_positives"] == 1
    assert report["false_positives"] == 0
    assert report["per_class_true_positives"]["aircraft"] == 1
