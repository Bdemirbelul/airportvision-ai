"""Training-pipeline contracts for v1.1. No campaign and no airport images."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.v1.campaign_plan import (
    assert_same_profile,
    initialization_policy,
    optional_sampling_strategies,
    proposed_large_campaign,
)
from app.research.airportvisionnet.v1.candidate_audit import summarize_stage_recall
from app.research.airportvisionnet.v1.checkpoints import capture_rng_state, restore_rng_state
from app.research.airportvisionnet.v1.config import SUPPORTED_RESOLUTIONS
from app.research.airportvisionnet.v1.dataset import AirportVisionDataset, write_ppm
from app.research.airportvisionnet.v1.decode import candidate_budget_sensitivity_config, evaluation_decode_config
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.optimization import OptimizerSpec, grad_multiplier, scheduled_learning_rate
from app.research.airportvisionnet.v1.registry import toy_config
from app.research.airportvisionnet.v1.sampling import AugmentPolicy
from app.research.airportvisionnet.v1.schedule import (
    TRAINING_CANVASES,
    canvas_cost,
    canvas_for_update,
    expected_work_share,
    schedule_histogram,
)
from app.research.airportvisionnet.v1.trainer import (
    TrainConfig,
    TrainFactories,
    _check_resume_config,
    _grads_finite,
    adamw_parameter_groups,
    execute_training,
)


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


class _CanvasDataset:
    def __init__(self) -> None:
        self.resolution = 640
        self.seen: list[int] = []

    def set_resolution(self, resolution: int) -> None:
        self.resolution = int(resolution)

    def set_epoch(self, epoch: int) -> None:
        del epoch

    def set_cursor(self, cursor: int) -> None:
        del cursor

    def __len__(self) -> int:
        return 8


class _CanvasLoader:
    def __init__(self, dataset: _CanvasDataset, batches: int) -> None:
        self.dataset = dataset
        self.batches = batches

    def __iter__(self):
        for _ in range(self.batches):
            self.dataset.seen.append(self.dataset.resolution)
            yield {"valid_samples": 1, "finite": True}


def test_resolution_schedule_is_deterministic_and_balances_pixel_work() -> None:
    assert SUPPORTED_RESOLUTIONS == (640, 960, 1280)
    assert 800 not in SUPPORTED_RESOLUTIONS
    assert TRAINING_CANVASES == (640, 800, 960)
    first = [canvas_for_update(index, 4101) for index in range(32)]
    torch.manual_seed(0)
    assert [canvas_for_update(index, 4101) for index in range(32)] == first
    shares = expected_work_share()
    assert abs(shares[640] - shares[800]) < 1e-9
    assert abs(shares[640] - shares[960]) < 1e-9
    assert abs(canvas_cost(640) * 225 - canvas_cost(960) * 100) < 1e-9
    counts = schedule_histogram(4690, 4101)
    assert set(counts) == set(TRAINING_CANVASES)
    total = sum(counts.values())
    for canvas, weight in zip(TRAINING_CANVASES, (225, 144, 100), strict=True):
        assert abs(counts[canvas] / total - weight / 469) < 0.02


def test_scheduled_canvases_change_only_between_optimizer_updates() -> None:
    dataset = _CanvasDataset()
    loader = _CanvasLoader(dataset, 4)
    result = execute_training(
        TrainConfig(
            manifest="synthetic-manifest",
            accumulation=2,
            epochs=1,
            max_updates=2,
            workers=0,
            resolution_schedule="reference-cost",
            seed=4101,
            log_metrics=False,
        ),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: dataset,
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda _dataset, _config: loader,
            loss_fn=lambda model, _batch: model.weight * 1.0,
        ),
    )
    assert result.updates == 2
    assert dataset.seen == [
        canvas_for_update(0, 4101),
        canvas_for_update(0, 4101),
        canvas_for_update(1, 4101),
        canvas_for_update(1, 4101),
    ]


def test_matrix_decay_excludes_biases_and_uniform_decay_is_unchanged() -> None:
    model = AirportVisionNetV1(toy_config(distance_frame="reference", reference_canvas=640, level_distance_bias=True))
    uniform = adamw_parameter_groups(model, 0.05, "uniform")
    assert len(uniform) == 1
    assert uniform[0]["weight_decay"] == 0.05
    groups = adamw_parameter_groups(model, 0.05, "matrix")
    decay_ids = {id(parameter) for parameter in groups[0]["params"]}
    plain_ids = {id(parameter) for parameter in groups[1]["params"]}
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    assert id(model.heads.level_distance_bias) in plain_ids
    assert id(model.heads.cls.bias) in plain_ids
    assert id(model.heads.dist.weight) in decay_ids


def test_accumulated_gradients_match_the_joint_mean() -> None:
    assert grad_multiplier(8, 8) == 1.0
    assert grad_multiplier(8, 2) == 4.0
    left = nn.Linear(2, 1, bias=False)
    right = nn.Linear(2, 1, bias=False)
    right.load_state_dict(left.state_dict())
    opt_left = torch.optim.AdamW(left.parameters(), lr=1.0e-2, weight_decay=0.0)
    opt_right = torch.optim.AdamW(right.parameters(), lr=1.0e-2, weight_decay=0.0)
    first = torch.tensor([[1.0, 0.0]])
    second = torch.tensor([[0.0, 1.0]])
    (left(first).sum() * 0.5).backward()
    (left(second).sum() * 0.5).backward()
    opt_left.step()
    ((right(first).sum() + right(second).sum()) * 0.5).backward()
    opt_right.step()
    assert torch.allclose(left.weight, right.weight)


def test_fresh_large_schedule_does_not_reuse_the_b1_floor() -> None:
    plan = proposed_large_campaign()
    assert plan["executes"] is False
    assert plan["profile"] == "large"
    assert plan["parameters"] == 23_450_432
    assert plan["initialization"] == "v11-large-scratch"
    assert plan["floor_learning_rate"] == 1.0e-5
    assert plan["background_strategy"] == "quality_focal"
    assert plan["small_object_focus"] == 0.0
    assert plan["class_balance"] == "none"
    assert plan["confidence_floor"] is None
    assert plan["candidates_per_class"] == 300
    assert plan["evaluation_canvases"] == (640, 960)
    assert plan["images_seen_with_epoch_end_partials"] == 63937
    spec = OptimizerSpec(
        learning_rate=float(plan["learning_rate"]),
        warmup_steps=int(plan["warmup_steps"]),
        total_steps=int(plan["max_updates"]),
        min_lr_ratio=float(plan["min_lr_ratio"]),
    )
    assert scheduled_learning_rate(0, spec) == pytest_warmup_start(spec)
    assert abs(scheduled_learning_rate(499, spec) - 1.0e-4) < 1e-12
    assert abs(scheduled_learning_rate(7999, spec) - 1.0e-5) < 1e-8
    assert all(item["enabled_in_proposal"] is False for item in optional_sampling_strategies().values())


def pytest_warmup_start(spec: OptimizerSpec) -> float:
    return float(spec.learning_rate) / float(spec.warmup_steps)


def test_initialization_policies_refuse_base_tensors_in_large() -> None:
    scratch = initialization_policy("v11-large-scratch")
    migrated = initialization_policy("v11-base-migrated-b1")
    assert scratch["weights"] == "initialize"
    assert migrated["trained_reference"] is False
    assert migrated["profile"] == "base"
    assert_same_profile("large", "large")
    try:
        assert_same_profile("base", "large")
    except ValueError:
        pass
    else:
        raise AssertionError("Base tensors were accepted as Large weights.")
    try:
        initialization_policy("v11-large-from-base")
    except ValueError:
        pass
    else:
        raise AssertionError("An unnamed Base-to-Large transfer was accepted.")


def test_resume_keeps_the_schedule_seed_and_decay_layout(tmp_path: Path) -> None:
    del tmp_path
    model = _Tiny()
    model.config = type("Config", (), {"name": "toy"})()
    payload = {
        "profile": "toy",
        "stage": "A",
        "config": {"resolution": 640, "resolution_schedule": "reference-cost", "decay_policy": "matrix"},
        "sampler_state": {"seed": 4101},
        "scheduler_state": {"min_lr_ratio": 0.1},
    }
    _check_resume_config(
        model,
        payload,
        TrainConfig(resume_checkpoint="update.pt", resolution_schedule="reference-cost", decay_policy="matrix", min_lr_ratio=0.1, seed=4101),
    )
    try:
        _check_resume_config(
            model,
            payload,
            TrainConfig(resume_checkpoint="update.pt", resolution_schedule=None, decay_policy="matrix", min_lr_ratio=0.1, seed=4101),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("A scheduled checkpoint resumed as a single canvas.")


def test_rng_roundtrip_and_nonfinite_gradients_discard_the_window() -> None:
    torch.manual_seed(11)
    before = capture_rng_state()
    torch.manual_seed(99)
    drawn = torch.rand(1)
    restore_rng_state(before)
    assert torch.allclose(torch.rand(1), drawn) is False
    restore_rng_state(before)
    again = torch.rand(1)
    restore_rng_state(before)
    assert torch.allclose(torch.rand(1), again)
    model = _Tiny()
    model.weight.grad = torch.tensor(float("nan"))
    assert _grads_finite(model) is False


def test_metrics_record_resolution_images_and_learning_rate(tmp_path: Path) -> None:
    execute_training(
        TrainConfig(
            manifest="synthetic-manifest",
            accumulation=1,
            epochs=1,
            max_updates=1,
            learning_rate=1.0e-4,
            warmup_steps=1,
            log_metrics=True,
            output_dir=str(tmp_path),
            workers=0,
        ),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: _CanvasDataset(),
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda dataset, _config: _CanvasLoader(dataset, 1),
            loss_fn=lambda model, _batch: model.weight * 1.0,
        ),
    )
    record = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["applied"] is True
    assert record["resolution"] == 640
    assert record["resolution_schedule"] is None
    assert record["images_seen"] == 1
    assert record["learning_rate"] == 1.0e-4
    assert record["effective_epochs"] == 1 / 8


def test_annotation_canvas_follows_set_resolution(tmp_path: Path) -> None:
    image = torch.zeros(3, 8, 8)
    write_ppm(tmp_path / "a.ppm", image)
    row = {
        "image": "a.ppm",
        "width": 8,
        "height": 8,
        "sha256": "hash-a",
        "source": "airport-ground-operations",
        "split": "train",
        "detection_supervision": "available",
        "detection_boxes": [{"classId": 0, "className": "aircraft", "cx": 0.5, "cy": 0.5, "width": 0.5, "height": 0.5}],
        "segmentation_supervision": "absent",
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"samples": [row]}), encoding="utf-8")
    dataset = AirportVisionDataset(
        tmp_path / "manifest.json",
        "train",
        resolution=640,
        purpose="train",
        augment_policy=AugmentPolicy(canvas_size=640),
    )
    wide_640 = float(dataset[0].boxes[0, 2] - dataset[0].boxes[0, 0])
    dataset.set_resolution(800)
    assert dataset.resolution == 800
    assert dataset.augment_policy.canvas_size == 800
    wide_800 = float(dataset[0].boxes[0, 2] - dataset[0].boxes[0, 0])
    assert abs(wide_800 / wide_640 - 800 / 640) < 1e-4
    try:
        dataset.set_resolution(1280)
    except ValueError:
        pass
    else:
        raise AssertionError("1280 was accepted as a v1.1 training canvas.")


def test_reference_frame_factory_is_opt_in() -> None:
    from app.research.airportvisionnet.v1.model import parameter_count
    from app.research.airportvisionnet.v1.train import _real_factories

    factories = _real_factories()
    stride = factories.build_model(TrainConfig(profile="base"))
    reference = factories.build_model(TrainConfig(profile="base", distance_frame="reference"))
    assert stride.config.distance_frame == "stride"
    assert stride.config.level_distance_bias is False
    assert reference.config.distance_frame == "reference"
    assert reference.config.level_distance_bias is True
    assert parameter_count(reference) == parameter_count(stride) + 528
    assert parameter_count(reference) == 14_358_644


def test_candidate_diagnostic_is_not_average_precision() -> None:
    primary = evaluation_decode_config()
    assert primary.confidence_threshold is None
    assert primary.candidates_per_class == 300
    try:
        candidate_budget_sensitivity_config(300)
    except ValueError:
        pass
    else:
        raise AssertionError("The primary cap was accepted as a sensitivity diagnostic.")
    probe = candidate_budget_sensitivity_config(1000)
    assert probe.name == "candidate-budget-sensitivity"
    assert probe.confidence_threshold is None
    assert probe.max_detections == 300
    summary = summarize_stage_recall(
        [{"stages": {"pre_topk": {"iou": [0.8, 0.2]}, "post_topk": {"iou": [0.8, 0.1]}, "post_nms": {"iou": [0.6, 0.0]}}}],
        [torch.tensor([8, 6])],
    )
    assert summary["replaces_primary_ap"] is False
    assert summary["objects"] == 2
    assert summary["pre_topk"] == 0.5
    assert summary["post_topk"] == 0.5
    assert summary["post_nms"] == 0.5
