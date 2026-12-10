"""The restart-at-300 recipe resets AdamW once and does not retune the gate."""

import torch
from torch import nn

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import (
    RESET_STEP,
    SCORE_THRESHOLD,
    TOTAL_STEPS,
    assert_resume,
    choose_budget,
    meets_gate,
    new_adamw,
    qualify_seeds,
    recipe_config,
    reseed_historical_boundary,
    reset_optimizer,
)
from app.research.airportvisionnet.v2.research_checkpoint import load_research_checkpoint, save_research_checkpoint


def _passing() -> dict[str, float]:
    return {"ap50": 0.91, "precisionAt50": 0.91, "recallAt50": 0.91}


def test_optimizer_reset_is_once_at_step_300_and_keeps_weights_and_lr():
    torch.manual_seed(0)
    model = nn.Linear(4, 1)
    optimizer = new_adamw(model)
    batch = torch.randn(8, 4)
    target = torch.randn(8, 1)
    for _ in range(3):
        optimizer.zero_grad()
        torch.nn.functional.mse_loss(model(batch), target).backward()
        optimizer.step()
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    moment = optimizer.state[model.weight]["exp_avg"].detach().clone()
    assert float(moment.abs().sum()) > 0
    replaced, applied = reset_optimizer(model, RESET_STEP, 0)
    for key, value in before.items():
        assert torch.equal(value, model.state_dict()[key])
    assert applied == 1
    assert float(replaced.param_groups[0]["lr"]) == 1e-4
    assert model.weight not in replaced.state
    try:
        reset_optimizer(model, RESET_STEP, applied)
    except RuntimeError as exc:
        assert "already applied" in str(exc)
    else:
        raise AssertionError("A second reset was accepted.")
    try:
        reset_optimizer(model, RESET_STEP - 1, 0)
    except RuntimeError as exc:
        assert "step 300" in str(exc)
    else:
        raise AssertionError("An early reset was accepted.")


def test_resume_rules_reject_a_missed_or_duplicate_reset(tmp_path):
    assert_resume(200, 0)
    assert_resume(300, 0)
    assert_resume(300, 1)
    assert_resume(550, 1)
    for completed, resets in ((200, 1), (400, 0), (300, 2), (550, 2)):
        try:
            assert_resume(completed, resets)
        except RuntimeError:
            continue
        raise AssertionError(f"Resume {(completed, resets)} was accepted.")
    torch.manual_seed(1)
    model = nn.Linear(3, 1)
    optimizer = new_adamw(model)
    path = tmp_path / "before.pt"
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=300,
        training=recipe_config(),
        model_config={"queries": 64},
        data_order=["a"],
        sample_position=0,
        best={"metric": "ap50", "value": 0.0, "step": 300},
        role="boundary",
        git={"commit": "test", "dirty": False},
        extra={"resetsApplied": 0},
    )
    restored = nn.Linear(3, 1)
    restored_optimizer = new_adamw(restored)
    payload = load_research_checkpoint(path, restored, restored_optimizer, policy="exact")
    assert payload["extra"]["resetsApplied"] == 0
    assert torch.equal(model.weight, restored.weight)
    replaced, applied = reset_optimizer(restored, 300, 0)
    assert applied == 1
    assert torch.equal(model.weight, restored.weight)
    after = tmp_path / "after.pt"
    save_research_checkpoint(
        after,
        restored,
        replaced,
        global_step=300,
        training=recipe_config(),
        model_config={"queries": 64},
        data_order=["a"],
        sample_position=0,
        best={"metric": "ap50", "value": 0.0, "step": 300},
        role="boundary",
        git={"commit": "test", "dirty": False},
        extra={"resetsApplied": 1},
    )
    again = nn.Linear(3, 1)
    again_optimizer = new_adamw(again)
    loaded = load_research_checkpoint(after, again, again_optimizer, policy="exact")
    assert_resume(int(loaded["globalStep"]), int(loaded["extra"]["resetsApplied"]))
    assert torch.equal(restored.weight, again.weight)


def test_recipe_is_seed_invariant_and_the_gate_is_not_a_mean():
    config = recipe_config()
    assert config["name"] == "airportvisionnet-v2-restart300-total550"
    assert config["resetStep"] == 300
    assert config["totalSteps"] == TOTAL_STEPS
    assert config["scoreThreshold"] == 0.05
    assert config["lr"] == 1e-4
    assert decode_queries.__kwdefaults__["score_threshold"] == SCORE_THRESHOLD
    milestones = {550: {"ap50": 0.94, "precisionAt50": 0.88, "recallAt50": 0.90}}
    assert choose_budget(milestones) == 550
    extended = dict(milestones)
    extended[600] = _passing()
    extended[650] = {"ap50": 0.99, "precisionAt50": 0.99, "recallAt50": 0.99}
    assert choose_budget(extended) == 600
    short = {550: {"ap50": 0.94, "precisionAt50": 0.88, "recallAt50": 0.80}, 650: {"ap50": 0.95, "precisionAt50": 0.89, "recallAt50": 0.86}}
    assert choose_budget(short) == 650
    failing = {"4101": _passing(), "4102": {"ap50": 0.95, "precisionAt50": 0.80, "recallAt50": 0.95}, "4103": _passing()}
    decision = qualify_seeds(failing)
    assert decision["gate2"] is False
    assert decision["perSeed"]["4102"] is False
    assert qualify_seeds({str(seed): _passing() for seed in (4101, 4102, 4103)})["gate2"] is True
    assert meets_gate(_passing())
    assert not meets_gate({"ap50": 0.94, "precisionAt50": 0.884615, "recallAt50": 0.901961})
    torch.manual_seed(4)
    left = nn.Linear(4, 1)
    reseed_historical_boundary(4)
    right = nn.Linear(4, 1)
    assert torch.equal(left.weight, right.weight)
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
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
