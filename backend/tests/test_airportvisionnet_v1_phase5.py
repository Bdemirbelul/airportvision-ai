"""Frozen v1.1 campaign contracts. Nothing here starts training."""

from __future__ import annotations

import json
from argparse import Namespace

import torch
from torch import nn

from app.research.airportvisionnet.v1.campaign_plan import (
    eligible_images_processed,
    evaluation_protocol,
    frozen_base_argv,
    frozen_config_fingerprint,
    frozen_large_argv,
    frozen_resume_argv,
    proposed_large_campaign,
)
from app.research.airportvisionnet.v1.evaluation import detection_scores
from app.research.airportvisionnet.v1.optimization import OptimizerSpec, scheduled_learning_rate
from app.research.airportvisionnet.v1.sampling import EpochShuffleSampler
from app.research.airportvisionnet.v1.schedule import schedule_histogram
from app.research.airportvisionnet.v1.train import _parser, build_run_plan, config_from_args
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, _check_resume_config, execute_training


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class _Recorder:
    def __init__(self) -> None:
        self.steps = 0
        self.param_groups = [{"lr": 0.0}]

    def step(self) -> None:
        self.steps += 1

    def zero_grad(self) -> None:
        pass


class _Fixed:
    def __init__(self, batches: int) -> None:
        self.batches = batches
        self.resolution = 640

    def set_resolution(self, resolution: int) -> None:
        self.resolution = int(resolution)

    def set_epoch(self, epoch: int) -> None:
        del epoch

    def __len__(self) -> int:
        return 8


class _Loader:
    def __init__(self, dataset: _Fixed, batches: int, finite: bool = True) -> None:
        self.dataset = dataset
        self.batches = batches
        self.finite = finite

    def __iter__(self):
        for _ in range(self.batches):
            yield {"valid_samples": 1, "finite": self.finite}


def _walk(eligible: int, skips: int, accumulation: int, max_updates: int) -> int:
    updates = 0
    images = 0
    for _epoch in range(20):
        produced = 0
        pending = 0
        skip_budget = skips
        while produced < eligible:
            if skip_budget and produced > 0 and produced % 500 == 0:
                skip_budget -= 1
                continue
            produced += 1
            pending += 1
            if pending == accumulation:
                updates += 1
                images += pending
                pending = 0
                if updates >= max_updates:
                    return images
        if pending and updates < max_updates:
            updates += 1
            images += pending
            if updates >= max_updates:
                return images
    return images


def test_eligible_image_count_includes_partial_windows() -> None:
    assert eligible_images_processed(8000) == 63937
    assert eligible_images_processed(2000) == 15986
    assert _walk(6825, 0, 8, 8000) == 63937
    assert _walk(6825, 10, 8, 8000) == 63937
    assert _walk(6825, 10, 8, 2000) == 15986
    plan = proposed_large_campaign()
    assert plan["images_seen_with_epoch_end_partials"] == 63937
    assert plan["checkpoint_every"] == 1000
    assert plan["schedule_steps"] == 8000
    assert plan["base_control"]["schedule_steps"] == 8000
    assert plan["base_control"]["updates"] == 2000
    assert plan["base_control"]["eligible_images_at_stop"] == 15986


def test_base_control_keeps_the_large_learning_rate_trajectory() -> None:
    plan = proposed_large_campaign()
    shared = OptimizerSpec(
        learning_rate=float(plan["learning_rate"]),
        warmup_steps=int(plan["warmup_steps"]),
        total_steps=8000,
        min_lr_ratio=float(plan["min_lr_ratio"]),
    )
    compressed = OptimizerSpec(
        learning_rate=float(plan["learning_rate"]),
        warmup_steps=int(plan["warmup_steps"]),
        total_steps=2000,
        min_lr_ratio=float(plan["min_lr_ratio"]),
    )
    assert scheduled_learning_rate(1999, shared) == plan["base_control"]["learning_rate_at_update_1999"]
    assert scheduled_learning_rate(1999, shared) > scheduled_learning_rate(1999, compressed)
    assert abs(scheduled_learning_rate(1999, compressed) - 1.0e-5) < 1.0e-8


def test_frozen_commands_match_the_parser_and_do_not_run() -> None:
    large = frozen_large_argv(execute=True)
    base = frozen_base_argv(execute=True)
    assert "--execute" in large and "--execute" in base
    large_config = config_from_args(_parser().parse_args(large))
    base_config = config_from_args(_parser().parse_args(base))
    assert large_config.profile == "large" and large_config.max_updates == 8000
    assert base_config.profile == "base" and base_config.max_updates == 2000
    assert large_config.schedule_steps == base_config.schedule_steps == 8000
    assert large_config.distance_frame == "reference"
    assert large_config.decay_policy == "matrix"
    assert large_config.resolution_schedule == "reference-cost"
    assert large_config.checkpoint_every == 1000
    assert large_config.nonfinite_limit == 8
    assert large_config.small_object_focus == 0.0
    assert large_config.class_balance == "none"
    plan = build_run_plan(_parser().parse_args(frozen_large_argv(execute=False)), authorized=False)
    assert plan["execute"] is False
    assert plan["rgb_parameters"] == 23_450_432
    stride = build_run_plan(
        Namespace(profile="large", stage="A", manifest=None, resolution=640, batch_size=1, accumulation=8, learning_rate=1e-4, weight_decay=0.05, max_updates=8000, validate_every=1000, output_dir="runs", amp="bf16"),
        authorized=False,
    )
    assert stride["rgb_parameters"] == 23_449_904
    resume = frozen_resume_argv("large", "runs/airportvisionnet-v1/v11-large-reference/update-1000.pt")
    assert resume[-2:] == ["--resume", "runs/airportvisionnet-v1/v11-large-reference/update-1000.pt"]
    assert len(frozen_config_fingerprint()) == 64


def test_same_seed_exposes_the_same_order_and_the_same_canvases() -> None:
    class _Rows:
        def __init__(self, epoch: int) -> None:
            self.epoch = epoch
            self.cursor = 0

        def __len__(self) -> int:
            return 32

    left = list(EpochShuffleSampler(_Rows(0), seed=4101))
    right = list(EpochShuffleSampler(_Rows(0), seed=4101))
    assert left == right
    assert list(EpochShuffleSampler(_Rows(1), seed=4101)) != left
    assert schedule_histogram(2000, 4101) == schedule_histogram(2000, 4101)


def test_resume_refuses_a_compressed_learning_rate_trajectory() -> None:
    model = _Tiny()
    model.config = type("Config", (), {"name": "base"})()
    payload = {
        "profile": "base",
        "stage": "A",
        "config": {"resolution": 640, "resolution_schedule": "reference-cost", "decay_policy": "matrix", "distance_frame": "reference"},
        "sampler_state": {"seed": 4101},
        "scheduler_state": {"min_lr_ratio": 0.1, "total_steps": 2000},
    }
    try:
        _check_resume_config(
            model,
            payload,
            TrainConfig(
                resume_checkpoint="update.pt",
                profile="base",
                max_updates=2000,
                schedule_steps=8000,
                resolution_schedule="reference-cost",
                decay_policy="matrix",
                distance_frame="reference",
                min_lr_ratio=0.1,
                seed=4101,
            ),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("A 2000-step cosine was accepted as the 8000-step trajectory.")


def test_full_accumulation_window_and_nonfinite_stop() -> None:
    dataset = _Fixed(8)
    seen: list[int] = []

    class _Recording(_Loader):
        def __iter__(self):
            for _ in range(self.batches):
                seen.append(self.dataset.resolution)
                yield {"valid_samples": 1, "finite": True}

    result = execute_training(
        TrainConfig(manifest="synthetic-manifest", accumulation=8, epochs=1, max_updates=1, workers=0, log_metrics=False),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: dataset,
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda _dataset, _config: _Recording(dataset, 8),
            loss_fn=lambda model, _batch: model.weight * 1.0,
        ),
    )
    assert result.updates == 1
    assert len(seen) == 8
    halted = execute_training(
        TrainConfig(manifest="synthetic-manifest", accumulation=1, epochs=1, max_updates=5, nonfinite_limit=2, workers=0, log_metrics=False),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: _Fixed(4),
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda dataset, _config: _Loader(dataset, 4, finite=False),
            loss_fn=lambda model, _batch: model.weight * 1.0,
        ),
    )
    assert halted.updates == 0
    assert halted.stopped_early is True


def test_protocol_keeps_ranked_ap_and_names_the_pooled_precision(tmp_path) -> None:
    del tmp_path
    protocol = evaluation_protocol()
    assert protocol["confidence_floor"] is None
    assert protocol["candidates_per_class"] == 300
    assert protocol["primary_metric"] == "ranked AP50 at 640"
    scores = detection_scores(
        [
            {"labels": ["aircraft", "cone"], "scores": [0.9, 0.2], "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 28.0, 28.0]])},
        ],
        [
            {"labels": ["aircraft", "cone"], "boxes": [torch.tensor([0.0, 0.0, 10.0, 10.0]), torch.tensor([20.0, 20.0, 28.0, 28.0])], "supervision": "available", "source": "synthetic"},
        ],
    )
    assert scores["confidence_floor"] is None
    assert "aircraft" in scores["per_class"]
    assert "aircraft" in scores["per_class_ap50_95"]
    assert "0.05" in scores["false_positives_per_image_at_score"]
    assert "0.50" in scores["false_positives_per_image_at_score"]
    header = json.dumps(scores)
    assert "precision_at_recall_50_micro" in header


def test_exposure_keeps_unsupervised_rows_out_of_the_eligible_count(tmp_path) -> None:
    from app.research.airportvisionnet.v1.trainer import exposure_counts, logged_exposure

    unsupervised, eligible = exposure_counts(18, 3, 1, 0)
    assert unsupervised == 2
    assert eligible == 16
    path = tmp_path / "metrics.jsonl"
    path.write_text(
        json.dumps({"update": 100, "applied": True, "images_seen": 810, "unsupervised_rows": 10}) + "\n",
        encoding="utf-8",
    )
    assert logged_exposure(str(path), 100) == (810, 10)
    assert logged_exposure(str(path), 0) == (0, 0)
