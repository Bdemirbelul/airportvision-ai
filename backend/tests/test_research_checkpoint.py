"""Research checkpoint resume. These tests do not train AirportVisionNet."""

import random

import numpy as np
import pytest
import torch
from torch import nn

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.checkpoint import VERSION, load_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.research_checkpoint import (
    SCHEMA,
    load_research_checkpoint,
    metric_row,
    save_research_checkpoint,
)


def _training() -> dict[str, object]:
    return {"lr": 1e-4, "weightDecay": 1e-4, "betas": [0.9, 0.999], "clip": 1.0, "scheduler": None, "scaler": None}


def _config() -> dict[str, object]:
    return {"queries": 64, "classes": 18}


def _save(path, model, optimizer, step, scheduler=None, scaler=None):
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training=_training(),
        model_config=_config(),
        data_order=["a", "b"],
        sample_position=0,
        best={"metric": "ap50", "value": 0.0, "step": step},
        role="snapshot",
        scheduler=scheduler,
        scaler=scaler,
        git={"commit": "test", "dirty": False},
    )


def _mse_step(model, optimizer, batch, target):
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(batch), target)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def test_exact_restore_keeps_weights_optimizer_scheduler_and_rng(tmp_path):
    torch.manual_seed(5)
    random.seed(5)
    np.random.seed(5)
    model = nn.Linear(4, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    batch = torch.randn(8, 4)
    target = torch.randn(8, 1)
    for _ in range(3):
        _mse_step(model, optimizer, batch, target)
        scheduler.step()
    path = tmp_path / "full.pt"
    _save(path, model, optimizer, 3, scheduler=scheduler, scaler=torch.amp.GradScaler("cpu", enabled=False))
    drawn_torch = torch.rand(4)
    drawn_numpy = np.random.rand(4)
    drawn_python = random.random()
    resumed = nn.Linear(4, 1)
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1e-3, weight_decay=1e-4)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(resumed_optimizer, step_size=1, gamma=0.5)
    resumed_scaler = torch.amp.GradScaler("cpu", enabled=False)
    payload = load_research_checkpoint(
        path,
        resumed,
        resumed_optimizer,
        policy="exact",
        scheduler=resumed_scheduler,
        scaler=resumed_scaler,
    )
    assert payload["resumeClass"] == "exact"
    assert payload["schema"] == SCHEMA
    assert torch.equal(model.weight, resumed.weight)
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(optimizer.param_groups[0]["lr"])
    left = optimizer.state[next(iter(optimizer.state))]["exp_avg"]
    right = resumed_optimizer.state[next(iter(resumed_optimizer.state))]["exp_avg"]
    assert torch.allclose(left, right)
    assert resumed_scheduler.get_last_lr() == scheduler.get_last_lr()
    assert torch.equal(torch.rand(4), drawn_torch)
    assert np.allclose(np.random.rand(4), drawn_numpy)
    assert random.random() == pytest.approx(drawn_python)
    with pytest.raises(ValueError, match="0.2.1"):
        load_checkpoint(path, AirportVisionNetV2())


def test_interrupted_training_matches_an_uninterrupted_run(tmp_path):
    def run(steps, model, optimizer, batch, target):
        return [_mse_step(model, optimizer, batch, target) for _ in range(steps)]

    torch.manual_seed(9)
    batch = torch.randn(8, 4)
    target = torch.randn(8, 1)
    initial = nn.Linear(4, 1).state_dict()
    straight = nn.Linear(4, 1)
    straight.load_state_dict(initial)
    straight_optimizer = torch.optim.AdamW(straight.parameters(), lr=1e-2, weight_decay=0.0)
    straight_loss = run(6, straight, straight_optimizer, batch, target)

    paused = nn.Linear(4, 1)
    paused.load_state_dict(initial)
    paused_optimizer = torch.optim.AdamW(paused.parameters(), lr=1e-2, weight_decay=0.0)
    first = run(3, paused, paused_optimizer, batch, target)
    path = tmp_path / "pause.pt"
    _save(path, paused, paused_optimizer, 3)
    restored = nn.Linear(4, 1)
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-2, weight_decay=0.0)
    load_research_checkpoint(path, restored, restored_optimizer, policy="exact")
    second = run(3, restored, restored_optimizer, batch, target)
    assert first + second == pytest.approx(straight_loss, abs=1e-6)
    assert torch.allclose(straight.weight, restored.weight)
    assert torch.allclose(straight.bias, restored.bias)
    straight_moment = straight_optimizer.state[straight.weight]["exp_avg"]
    restored_moment = restored_optimizer.state[restored.weight]["exp_avg"]
    assert torch.allclose(straight_moment, restored_moment)
    assert restored_optimizer.param_groups[0]["lr"] == straight_optimizer.param_groups[0]["lr"]


def test_weights_only_and_wrong_schema_are_refused_as_exact_resumes(tmp_path):
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    path = tmp_path / "weights.pt"
    _save(path, model, None, 0)
    fresh = nn.Linear(2, 1)
    fresh_optimizer = torch.optim.AdamW(fresh.parameters(), lr=1e-3)
    with pytest.raises(ValueError, match="Weights-only"):
        load_research_checkpoint(path, fresh, fresh_optimizer, policy="exact")
    loaded = load_research_checkpoint(path, fresh, policy="weights-only")
    assert loaded["resumeClass"] == "weights-only"
    assert torch.equal(model.weight, fresh.weight)
    payload = torch.load(path, weights_only=False)
    payload["schema"] = "research-train-0"
    broken = tmp_path / "old.pt"
    torch.save(payload, broken)
    with pytest.raises(ValueError, match="research-train-0"):
        load_research_checkpoint(broken, nn.Linear(2, 1), policy="weights-only")


def test_metric_rows_keep_one_schema_and_the_library_defaults_stay_put():
    row = metric_row(
        step=0,
        loss=1.0,
        attention=1.0,
        ap50=0.0,
        ap50To95=0.0,
        precisionAt50=0.0,
        recallAt50=0.0,
        narrowRecall=0.0,
        wideRecall=0.0,
        coneAp50=0.0,
        meanMatchedIou=0.0,
        medianCenterPx=0.0,
        gradNorm=0.0,
        updateNorm=0.0,
        learningRate=1e-4,
    )
    assert list(row) == [
        "step",
        "loss",
        "attention",
        "ap50",
        "ap50To95",
        "precisionAt50",
        "recallAt50",
        "narrowRecall",
        "wideRecall",
        "coneAp50",
        "meanMatchedIou",
        "medianCenterPx",
        "gradNorm",
        "updateNorm",
        "learningRate",
    ]
    with pytest.raises(KeyError):
        metric_row(step=0, loss=1.0)
    detector = AirportVisionNetV2()
    images = torch.rand(1, 3, 64, 64)
    outputs = detector(images)
    target = {
        "boxes": torch.tensor([[4.0, 8.0, 6.0, 40.0]]),
        "labels": torch.tensor([8]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.zeros(detector.config.classes, dtype=torch.bool).index_fill_(0, torch.tensor([8]), True),
    }
    base = set_criterion(outputs, [target], (64, 64), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
    same = set_criterion(
        outputs,
        [target],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.01,
        relative_center_weight=0.0,
        auxiliary_log_size_weight=0.0,
    )
    assert torch.allclose(base.total, same.total)
    assert detector.parameter_count() == 822407
    assert VERSION == "0.2.1"
    repeated = detector(images)
    assert torch.allclose(outputs["boxes"], repeated["boxes"])
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head.out_channels > 0
