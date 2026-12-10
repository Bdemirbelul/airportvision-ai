"""The step-1000 continuation keeps one reset and one common endpoint."""

import torch
from torch import nn

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import (
    COMMON_ENDPOINT,
    aggregate_seeds,
    assert_continuation,
    choose_late_lr,
    continuation_config,
    new_adamw,
    qualify_seeds,
    reset_optimizer,
    set_learning_rate,
)


def _row(ap: float, precision: float, recall: float) -> dict[str, float]:
    return {"ap50": ap, "precisionAt50": precision, "recallAt50": recall}


def test_continuation_refuses_a_second_reset_and_keeps_moments():
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    optimizer = new_adamw(model)
    batch = torch.randn(8, 4)
    target = torch.randn(8, 1)
    optimizer.zero_grad()
    torch.nn.functional.mse_loss(model(batch), target).backward()
    optimizer.step()
    moment = optimizer.state[model.weight]["exp_avg"].detach().clone()
    assert_continuation(600, 1)
    assert_continuation(1000, 1)
    for completed, resets in ((500, 1), (600, 0), (600, 2), (1000, 2)):
        try:
            assert_continuation(completed, resets)
        except RuntimeError:
            continue
        raise AssertionError(f"Continuation {(completed, resets)} was accepted.")
    try:
        reset_optimizer(model, 600, 1)
    except RuntimeError as exc:
        assert "step 300" in str(exc)
    else:
        raise AssertionError("A reset after step 300 was accepted.")
    set_learning_rate(optimizer, 1e-5)
    assert float(optimizer.param_groups[0]["lr"]) == 1e-5
    assert torch.equal(optimizer.state[model.weight]["exp_avg"], moment)
    config = continuation_config()
    assert config["commonEndpoint"] == COMMON_ENDPOINT == 1000
    assert config["resetsDuringContinuation"] == 0
    assert config["parent"] == "airportvisionnet-v2-restart300-total550"


def test_common_endpoint_does_not_pass_on_a_mean_or_a_mixed_checkpoint():
    passing = _row(0.95, 0.93, 0.92)
    failing = _row(0.95, 0.86, 0.88)
    seeds = {"4101": passing, "4102": failing, "4103": passing}
    summary = aggregate_seeds(seeds)
    assert summary["gate2"] is False
    assert summary["worstSeed"] == "4102"
    assert summary["ap50"]["mean"] > 0.9
    assert qualify_seeds(seeds)["gate2"] is False
    assert qualify_seeds({str(seed): passing for seed in (4101, 4102, 4103)})["gate2"] is True
    assert choose_late_lr(40.0, stalled=False, oscillating=False) is None
    assert choose_late_lr(40.0, stalled=True, oscillating=False) == 1e-5
    assert choose_late_lr(5.0, stalled=False, oscillating=True) == 2e-5
    assert choose_late_lr(1.0, stalled=True, oscillating=True) is None
    detector = AirportVisionNetV2()
    images = torch.rand(1, 3, 64, 64)
    outputs = detector(images)
    target = {
        "boxes": torch.tensor([[4.0, 8.0, 6.0, 40.0]]),
        "labels": torch.tensor([8]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.zeros(18, dtype=torch.bool),
    }
    target["supervised"][8] = True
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
    assert len(AirportVisionNet().detection_heads) == 3
