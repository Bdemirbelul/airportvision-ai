"""v1.3 supervision reconstruction. No optimizer step and no checkpoint write."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.v1.assignment import LevelTarget, assign_image
from app.research.airportvisionnet.v1.checkpoints import promote_to_production
from app.research.airportvisionnet.v1.config import BACKGROUND_STRATEGIES
from app.research.airportvisionnet.v1.learning_core import (
    LARGE_RECOVERY_PARAMETERS,
    build_mode,
    config_for,
    phase1_supervision_plan,
)
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.registry import build, toy_config, v11_config
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.supervision_diagnostics import (
    build_phase1_document,
    probe_supervision,
    resolution_rows,
)
from app.research.airportvisionnet.v1.train import main

BACKEND = Path(__file__).resolve().parents[1]
REPO = BACKEND.parent
B1_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "campaign-b1-base" / "update-2000.pt"
LARGE_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v11-large-reference" / "update-8000.pt"
RECOVERY_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v12-large-b1-learning-recovery" / "update-2000.pt"
B1_SHA256 = "ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a"
LARGE_SHA256 = "2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8"
RECOVERY_SHA256 = "8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81"


def _leaf(values: torch.Tensor) -> torch.Tensor:
    return values.detach().clone().requires_grad_(True)


def _outputs(cls: torch.Tensor, distance: torch.Tensor, offset: torch.Tensor, stride: int) -> dict[str, object]:
    return {
        "strides": torch.tensor([stride]),
        "cls_logits": [cls],
        "distance_logits": [distance],
        "offset_logits": [offset],
        "distance_unit_scale": torch.tensor([1.0]),
    }


def _level(
    height: int,
    width: int,
    classes: int,
    *,
    positive: tuple[int, int] | None = None,
    ignore: tuple[int, int] | None = None,
    label: int = 0,
    supervised: torch.Tensor | None = None,
    stride: int = 8,
) -> LevelTarget:
    pos = torch.zeros(height, width, dtype=torch.bool)
    ign = torch.zeros(height, width, dtype=torch.bool)
    labels = torch.zeros(height, width, dtype=torch.long)
    box = torch.zeros(4, height, width)
    if positive is not None:
        pos[positive] = True
        labels[positive] = label
        row, col = positive
        box[:, row, col] = torch.tensor(
            [float(col * stride), float(row * stride), float((col + 1) * stride), float((row + 1) * stride)]
        )
    if ignore is not None:
        ign[ignore] = True
    if supervised is None:
        supervised = torch.ones(classes, dtype=torch.bool)
    return LevelTarget(
        stride=stride,
        positive=pos,
        ignore=ign,
        label=labels,
        box=box,
        distance=torch.ones(4, height, width),
        offset=torch.zeros(2, height, width),
        supervised=supervised,
    )


def _config(**overrides: object):
    values = dict(num_classes=1, reg_max=4, loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0, hard_negative_ratio=1)
    values.update(overrides)
    return toy_config(**values)


def _blank_maps(classes: int, height: int, width: int, reg_max: int, fill: float = -8.0):
    cls = _leaf(torch.full((1, classes, height, width), fill))
    distance = _leaf(torch.zeros(1, 4 * (reg_max + 1), height, width))
    offset = _leaf(torch.zeros(1, 2, height, width))
    return cls, distance, offset


def test_positive_and_negative_channels_do_not_overlap() -> None:
    cls, distance, offset = _blank_maps(1, 4, 4, 4)
    with torch.no_grad():
        cls[0, 0, 0, 0] = 8.0
    target = _level(4, 4, 1, positive=(0, 0))
    config = _config(background_strategy="positive_relative")
    report = detection_loss(_outputs(cls, distance, offset, 8), [[target]], config, retain_classification=True)
    assert int(report["positive_negative_overlap"]) == 0
    assert int(report["positives"]) == 1
    report["classification_negative_live"].backward()
    assert float(cls.grad[0, 0, 0, 0].abs()) == 0.0
    assert float(cls.grad.abs().sum()) > 0.0


def test_hard_negative_selection_keeps_the_largest_detached_loss() -> None:
    raw = torch.full((1, 1, 4, 4), -8.0)
    raw[0, 0, 1, 2] = 8.0
    cls = _leaf(raw)
    distance = _leaf(torch.zeros(1, 20, 4, 4))
    offset = _leaf(torch.zeros(1, 2, 4, 4))
    target = _level(4, 4, 1)
    report = detection_loss(
        _outputs(cls, distance, offset, 8),
        [[target]],
        _config(background_strategy="positive_relative", hard_negative_ratio=1),
    )
    assert int(report["negatives"]) == 1
    report["total"].backward()
    assert float(cls.grad[0, 0, 1, 2].abs()) > 0.0
    assert int((cls.grad.abs() > 0).sum()) == 1


def test_each_class_mines_its_own_hard_negative() -> None:
    raw = torch.full((1, 2, 4, 4), -8.0)
    raw[0, 0, 0, 1] = 8.0
    raw[0, 1, 2, 3] = 6.0
    cls = _leaf(raw)
    distance = _leaf(torch.zeros(1, 20, 4, 4))
    offset = _leaf(torch.zeros(1, 2, 4, 4))
    target = _level(4, 4, 2)
    mined = detection_loss(
        _outputs(cls, distance, offset, 8),
        [[target]],
        _config(num_classes=2, background_strategy="class_balanced_hard_negative", hard_negative_ratio=1),
    )
    assert mined["selected_negatives_per_class"] == [1, 1]
    mined["total"].backward()
    assert float(cls.grad[0, 0, 0, 1].abs()) > 0.0
    assert float(cls.grad[0, 1, 2, 3].abs()) > 0.0
    pooled_cls = _leaf(raw)
    pooled = detection_loss(
        _outputs(pooled_cls, distance.detach(), offset.detach(), 8),
        [[target]],
        _config(num_classes=2, background_strategy="hard_negative", hard_negative_ratio=1),
    )
    assert int(pooled["negatives"]) == 1
    assert sum(pooled["selected_negatives_per_class"]) == 1


def test_empty_image_uses_one_budget_per_class_not_one_per_level() -> None:
    model = AirportVisionNetV1(toy_config(num_classes=2, background_strategy="positive_relative", hard_negative_ratio=3))
    image = torch.zeros(1, 3, 64, 64)
    empty, _report = assign_image(
        torch.zeros((0, 4)),
        torch.zeros(0, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    outputs = model(image)
    relative = detection_loss(outputs, [empty], model.config)
    historical = detection_loss(outputs, [empty], replace(model.config, background_strategy="hard_negative_per_class"))
    assert int(relative["positives"]) == 0
    assert relative["selected_negatives_per_class"] == [3, 3]
    assert int(relative["negatives"]) == 6
    assert int(historical["negatives"]) == 4 * 2 * 3
    assert torch.isfinite(relative["total"])
    relative["total"].backward()


def test_ignore_region_receives_no_classification_gradient() -> None:
    raw = torch.full((1, 1, 4, 4), -8.0)
    raw[0, 0, 1, 1] = 8.0
    raw[0, 0, 2, 2] = 4.0
    cls = _leaf(raw)
    distance = _leaf(torch.zeros(1, 20, 4, 4))
    offset = _leaf(torch.zeros(1, 2, 4, 4))
    target = _level(4, 4, 1, ignore=(1, 1))
    report = detection_loss(
        _outputs(cls, distance, offset, 8),
        [[target]],
        _config(background_strategy="positive_relative", hard_negative_ratio=1),
    )
    assert int(report["ignored_locations"]) == 1
    report["total"].backward()
    assert float(cls.grad[0, 0, 1, 1].abs()) == 0.0
    assert float(cls.grad[0, 0, 2, 2].abs()) > 0.0


def test_quality_target_is_detached_from_the_box_head() -> None:
    cls, distance, offset = _blank_maps(1, 4, 4, 4, fill=0.0)
    target = _level(4, 4, 1, positive=(1, 1))
    report = detection_loss(
        _outputs(cls, distance, offset, 8),
        [[target]],
        _config(background_strategy="quality_focal", hard_negative_ratio=1),
    )
    report["total"].backward()
    assert float(cls.grad.abs().sum()) > 0.0
    assert distance.grad is None or float(distance.grad.abs().sum()) == 0.0
    assert offset.grad is None or float(offset.grad.abs().sum()) == 0.0


def test_positive_relative_mean_does_not_shrink_when_easy_background_grows() -> None:
    def _negative_mean(height: int) -> tuple[float, float]:
        raw = torch.full((1, 1, height, height), -6.0)
        raw[0, 0, 0, 0] = 5.0
        cls = raw.clone()
        distance = torch.zeros(1, 20, height, height)
        offset = torch.zeros(1, 2, height, height)
        target = _level(height, height, 1)
        outputs = _outputs(cls, distance, offset, 8)
        relative = detection_loss(outputs, [[target]], _config(background_strategy="positive_relative", hard_negative_ratio=1))
        focal = detection_loss(outputs, [[target]], _config(background_strategy="quality_focal"))
        return float(relative["classification_negative"]), float(focal["classification_negative"])

    small_relative, small_focal = _negative_mean(4)
    large_relative, large_focal = _negative_mean(8)
    assert abs(small_relative - large_relative) < 1.0e-5
    assert large_focal < small_focal * 0.5


def test_gradients_stay_finite_with_and_without_positives() -> None:
    for strategy in ("positive_relative", "class_balanced_hard_negative", "quality_focal", "hard_negative_per_class"):
        cls, distance, offset = _blank_maps(2, 4, 4, 4)
        empty = _level(4, 4, 2)
        occupied = _level(4, 4, 2, positive=(1, 1))
        config = _config(num_classes=2, background_strategy=strategy, hard_negative_ratio=3, loss_iou=2.0, loss_dfl=0.5, loss_aux=1.0)
        for target in (empty, occupied):
            report = detection_loss(_outputs(cls, distance, offset, 8), [[target]], config)
            assert torch.isfinite(report["total"])
            report["total"].backward()
            assert torch.isfinite(cls.grad).all()
            cls.grad = None
            if distance.grad is not None:
                assert torch.isfinite(distance.grad).all()
                distance.grad = None
            if offset.grad is not None:
                offset.grad = None


def test_mined_budget_is_unchanged_at_640_800_and_960() -> None:
    rows = resolution_rows((640, 800, 960))
    assert [row["canvas"] for row in rows] == [640, 800, 960]
    budgets = [int(row["positive_relative_negatives"]) for row in rows]
    positives = [int(row["positives"]) for row in rows]
    focal = [int(row["quality_focal_negatives"]) for row in rows]
    assert positives == [1, 1, 1]
    assert budgets == [3, 3, 3]
    assert focal[2] > focal[1] > focal[0]
    assert all(row["positive_relative_finite"] and row["quality_focal_finite"] for row in rows)


def test_negative_selection_is_deterministic() -> None:
    raw = torch.linspace(-2.0, 3.0, 16).reshape(1, 1, 4, 4)
    distance = torch.zeros(1, 20, 4, 4)
    offset = torch.zeros(1, 2, 4, 4)
    target = _level(4, 4, 1)
    config = _config(background_strategy="class_balanced_hard_negative", hard_negative_ratio=3)
    left = detection_loss(_outputs(raw.clone(), distance, offset, 8), [[target]], config)
    right = detection_loss(_outputs(raw.clone(), distance, offset, 8), [[target]], config)
    assert left["selected_negatives_per_class"] == right["selected_negatives_per_class"]
    assert float(left["classification_negative"]) == float(right["classification_negative"])


def test_a_rare_class_keeps_its_own_negative_budget() -> None:
    model = AirportVisionNetV1(toy_config(num_classes=2, hard_negative_ratio=3))
    image = torch.zeros(1, 3, 64, 64)
    box = torch.tensor([[12.0, 12.0, 36.0, 36.0]])
    levels, assignment = assign_image(
        box,
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    assert assignment.positives_per_class[0] > 0
    assert assignment.positives_per_class[1] == 0
    outputs = model(image)
    relative = detection_loss(outputs, [levels], replace(model.config, background_strategy="positive_relative"))
    balanced = detection_loss(outputs, [levels], replace(model.config, background_strategy="class_balanced_hard_negative"))
    present = int(relative["positives_per_class"][0])
    assert relative["selected_negatives_per_class"][0] == 3 * present
    assert relative["selected_negatives_per_class"][1] == 3
    assert balanced["selected_negatives_per_class"][0] == 3 * present
    assert balanced["selected_negatives_per_class"][1] == 3 * present
    hidden, _hidden_report = assign_image(
        box,
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.tensor([True, False]),
        (64, 64),
        model.config,
    )
    absent = detection_loss(outputs, [hidden], replace(model.config, background_strategy="positive_relative"))
    assert absent["selected_negatives_per_class"][1] == 0
    assert int(absent["verified_background_locations"]) < int(relative["verified_background_locations"])


def test_mixed_precision_backward_stays_finite() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirportVisionNetV1(
        toy_config(num_classes=1, background_strategy="positive_relative", hard_negative_ratio=3)
    ).to(device)
    image = torch.rand(1, 3, 64, 64, device=device)
    box = torch.tensor([[8.0, 8.0, 28.0, 28.0]], device=device)
    levels, _report = assign_image(
        box,
        torch.zeros(1, dtype=torch.long, device=device),
        torch.zeros((0, 4), device=device),
        torch.ones(1, dtype=torch.bool, device=device),
        (64, 64),
        model.config,
    )
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        outputs = model(image)
    report = detection_loss(outputs, [levels], model.config)
    assert torch.isfinite(report["total"])
    report["total"].backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_historical_strategies_and_builders_keep_their_counts() -> None:
    assert build("base").config.background_strategy == "quality_focal"
    assert v11_config("large").background_strategy == "quality_focal"
    assert config_for("large", "b1").background_strategy == "hard_negative_per_class"
    assert config_for("large", "v1.0").background_strategy == "quality_focal"
    assert "positive_relative" in BACKGROUND_STRATEGIES
    cls = torch.zeros(1, 1, 4, 4)
    distance = torch.zeros(1, 20, 4, 4)
    offset = torch.zeros(1, 2, 4, 4)
    target = _level(4, 4, 1)
    outputs = _outputs(cls, distance, offset, 8)
    focal = detection_loss(outputs, [[target]], _config(background_strategy="quality_focal"))
    mined = detection_loss(outputs, [[target]], _config(background_strategy="hard_negative_per_class", hard_negative_ratio=3))
    assert int(focal["negatives"]) == 16
    assert int(mined["negatives"]) == 3
    assert focal["selected_negatives_per_class"] == [16]
    assert mined["selected_negatives_per_class"] == [3]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def test_research_checkpoints_are_unchanged_and_cannot_be_promoted() -> None:
    assert _sha256(B1_CHECKPOINT) == B1_SHA256
    assert _sha256(LARGE_CHECKPOINT) == LARGE_SHA256
    assert _sha256(RECOVERY_CHECKPOINT) == RECOVERY_SHA256
    with pytest.raises(RuntimeError, match="Production promotion"):
        promote_to_production(LARGE_CHECKPOINT)


def test_large_parameter_count_is_unchanged_by_the_supervision_modes() -> None:
    assert parameter_count(build_mode("large", "v1.1")) == LARGE_RECOVERY_PARAMETERS == 23_450_432
    assert parameter_count(build_mode("large", "v1.3")) == 23_450_432
    assert parameter_count(build_mode("large", "v1.2")) == 23_450_432
    assert parameter_count(build_mode("large", "v1.0")) == 23_449_904


def test_training_stays_locked_without_an_explicit_authorization() -> None:
    plan = phase1_supervision_plan()
    assert plan["training_authorized"] is False
    assert plan["executes"] is False
    assert plan["optimizer_updates"] == 0
    with pytest.raises(TrainingNotAuthorized):
        require_training_authorization(False)
    with pytest.raises(TrainingNotAuthorized):
        main(["--profile", "large", "--max-updates", "1"])


def test_diagnostic_probe_reports_masks_gradients_and_writes_the_document(tmp_path: Path) -> None:
    model = AirportVisionNetV1(
        toy_config(num_classes=2, background_strategy="positive_relative", hard_negative_ratio=3)
    )
    image = torch.rand(1, 3, 64, 64)
    levels, _assignment = assign_image(
        torch.tensor([[8.0, 8.0, 40.0, 40.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    probe = probe_supervision(model, image, levels)
    assert probe["optimizer_step"] is False
    assert probe["positive_negative_overlap"] == 0
    assert probe["finite_loss"] is True
    assert probe["nonfinite_parameters"] == []
    assert probe["invalid_overlap"] is False
    assert float(probe["backbone_gradient_norm"]) > 0.0
    assert float(probe["classification_head_gradient_norm"]) > 0.0
    assert len(probe["per_level_classification_gradient_norms"]) == 4
    assert len(probe["per_class_negative_gradient_norms"]) == 2
    document = build_phase1_document(REPO / "docs" / "research" / "airportvisionnet-ranking-diagnostic.json")
    assert document["optimizer_updates"] == 0
    assert document["ap50_measured_by_this_phase"] is None
    assert document["resolution_positive_relative"][0]["positive_relative_negatives"] == 3
    destination = REPO / "docs" / "research" / "airportvisionnet-v1.3-supervision-diagnostic.json"
    destination.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    copy = tmp_path / "diagnostic.json"
    copy.write_text(destination.read_text(encoding="utf-8"), encoding="utf-8")
    loaded = json.loads(copy.read_text(encoding="utf-8"))
    assert loaded["training_authorized"] is False
    excerpt = loaded["saved_ranking_excerpt"]["campaigns"]
    assert excerpt["b1_source_space_640"]["aircraft_false_positive_score_p50"] == pytest.approx(0.11176063120365143)
