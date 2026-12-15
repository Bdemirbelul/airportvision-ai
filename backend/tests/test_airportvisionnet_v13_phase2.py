"""v1.3 Phase 2 classification head. No optimizer step and no checkpoint write."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.v1.assignment import LevelTarget, assign_image
from app.research.airportvisionnet.v1.checkpoints import (
    describe_factorized_transfer,
    load_research_weights,
    promote_to_production,
)
from app.research.airportvisionnet.v1.classification_diagnostics import component_parameter_counts, synthetic_alignment
from app.research.airportvisionnet.v1.decode import composed_detection_score, decode_detections, evaluation_decode_config
from app.research.airportvisionnet.v1.learning_core import LARGE_RECOVERY_PARAMETERS, build_mode, phase2_classification_plan
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.registry import build, toy_config, v11_config
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.score_audit import audit_predictions
from app.research.airportvisionnet.v1.train import main

BACKEND = Path(__file__).resolve().parents[1]
B1_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "campaign-b1-base" / "update-2000.pt"
LARGE_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v11-large-reference" / "update-8000.pt"
RECOVERY_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v12-large-b1-learning-recovery" / "update-2000.pt"
B1_SHA256 = "ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a"
LARGE_SHA256 = "2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8"
RECOVERY_SHA256 = "8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _leaf(values: torch.Tensor) -> torch.Tensor:
    return values.detach().clone().requires_grad_(True)


def _level(height: int, width: int, classes: int, *, positive: tuple[int, int] | None = None, ignore: tuple[int, int] | None = None) -> LevelTarget:
    pos = torch.zeros(height, width, dtype=torch.bool)
    ign = torch.zeros(height, width, dtype=torch.bool)
    labels = torch.zeros(height, width, dtype=torch.long)
    box = torch.zeros(4, height, width)
    stride = 8
    if positive is not None:
        pos[positive] = True
        row, col = positive
        box[:, row, col] = torch.tensor([0.0, 0.0, 2.0, 2.0])
    if ignore is not None:
        ign[ignore] = True
    return LevelTarget(
        stride=stride,
        positive=pos,
        ignore=ign,
        label=labels,
        box=box,
        distance=torch.ones(4, height, width),
        offset=torch.zeros(2, height, width),
        supervised=torch.ones(classes, dtype=torch.bool),
    )


def _outputs(cls: torch.Tensor, quality: torch.Tensor | None = None) -> dict[str, object]:
    result = {
        "strides": torch.tensor([8]),
        "cls_logits": [cls],
        "distance_logits": [_leaf(torch.zeros(1, 20, cls.shape[-2], cls.shape[-1]))],
        "offset_logits": [_leaf(torch.zeros(1, 2, cls.shape[-2], cls.shape[-1]))],
        "distance_unit_scale": torch.tensor([1.0]),
    }
    if quality is not None:
        result["quality_logits"] = [quality]
        result["quality_exponent"] = torch.tensor([1.0])
    return result


def test_joint_head_keeps_the_historical_tensors() -> None:
    joint = build_mode("large", "v1.1")
    factorized = AirportVisionNetV1(replace(v11_config("large"), score_mode="factorized"))
    joint_names = set(joint.state_dict())
    factorized_names = set(factorized.state_dict())
    assert "heads.cls_tower.1.norm.weight" in joint_names
    assert "heads.quality.weight" not in joint_names
    assert "heads.quality.weight" in factorized_names
    assert "heads.cls_tower.1.norm.weight" not in factorized_names
    assert tuple(joint.heads.cls.weight.shape) == tuple(factorized.heads.cls.weight.shape)
    assert build("large").config.score_mode == "joint"
    report = describe_factorized_transfer(joint.state_dict(), factorized)
    assert report["loads_as_trained_factorized_detector"] is False
    assert any(name.startswith("heads.quality.") for name in report["newly_initialized"])
    assert "heads.cls_tower.1.norm.weight" in report["checkpoint_only"]
    assert "heads.cls.weight" in report["copied"]


def test_historical_large_checkpoint_loads_only_into_the_joint_head() -> None:
    payload = torch.load(LARGE_CHECKPOINT, map_location="cpu", weights_only=False)
    joint = AirportVisionNetV1(v11_config("large"))
    loaded = load_research_weights(joint, payload)
    assert loaded["distance_frame"] == "reference"
    assert parameter_count(joint) == LARGE_RECOVERY_PARAMETERS
    factorized = AirportVisionNetV1(replace(v11_config("large"), score_mode="factorized"))
    with pytest.raises(ValueError):
        load_research_weights(factorized, payload)


def test_factorized_maps_match_the_class_maps() -> None:
    model = AirportVisionNetV1(toy_config(num_classes=3, score_mode="factorized"))
    outputs = model(torch.zeros(1, 3, 64, 64))
    assert "quality_logits" in outputs
    for cls_map, quality_map in zip(outputs["cls_logits"], outputs["quality_logits"], strict=True):
        assert cls_map.shape[0] == 1
        assert cls_map.shape[1] == 3
        assert quality_map.shape == (1, 1, cls_map.shape[-2], cls_map.shape[-1])


def test_factorized_large_stays_inside_the_historical_budget() -> None:
    joint = build_mode("large", "v1.1")
    factorized = AirportVisionNetV1(replace(v11_config("large"), score_mode="factorized"))
    joint_count = parameter_count(joint)
    factorized_count = parameter_count(factorized)
    assert joint_count == 23_450_432
    assert factorized_count <= 23_450_432
    dropped = sum(parameter.numel() for name, parameter in joint.named_parameters() if "heads.cls_tower.1.norm" in name)
    added = sum(parameter.numel() for name, parameter in factorized.named_parameters() if name.startswith("heads.quality"))
    assert dropped == 2 * 192
    assert added == 192 + 1
    assert joint_count - factorized_count == dropped - added
    joint_parts = component_parameter_counts(joint)
    factorized_parts = component_parameter_counts(factorized)
    assert factorized_parts["heads.quality"] == added
    assert "heads.quality" not in joint_parts
    assert joint_parts["heads.cls"] == factorized_parts["heads.cls"]


def test_quality_gradients_stay_out_of_the_box_tower() -> None:
    model = AirportVisionNetV1(toy_config(score_mode="factorized", loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0))
    image = torch.rand(1, 3, 64, 64)
    levels, _report = assign_image(
        torch.tensor([[8.0, 8.0, 28.0, 28.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(1, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    loss = detection_loss(model(image), [levels], model.config)
    loss["total"].backward()
    assert model.heads.quality.weight.grad is not None
    assert float(model.heads.quality.weight.grad.abs().sum()) > 0.0
    assert model.heads.dist.weight.grad is None or float(model.heads.dist.weight.grad.abs().sum()) == 0.0
    assert model.heads.offset.weight.grad is None or float(model.heads.offset.weight.grad.abs().sum()) == 0.0
    assert model.heads.box_tower[0].conv.weight.grad is None or float(model.heads.box_tower[0].conv.weight.grad.abs().sum()) == 0.0


def test_semantic_and_quality_probabilities_compose_the_score() -> None:
    semantic = torch.tensor([-40.0, 0.0, 40.0])
    quality = torch.tensor([0.0])
    composed = composed_detection_score(semantic.view(1, 3, 1, 1), quality.view(1, 1, 1, 1), 1.0)
    manual = semantic.sigmoid() * quality.sigmoid().clamp(1.0e-6, 1.0)
    assert torch.isfinite(composed).all()
    assert torch.allclose(composed.view(-1), manual)
    assert float(composed.min()) > 0.0
    assert float(composed.max()) < 1.0
    identity = composed_detection_score(semantic.view(1, 3, 1, 1), quality.view(1, 1, 1, 1), 0.0)
    assert torch.allclose(identity.view(-1), semantic.sigmoid())


def test_quality_target_does_not_route_gradients_into_the_distance_head() -> None:
    cls = _leaf(torch.zeros(1, 1, 4, 4))
    quality = _leaf(torch.zeros(1, 1, 4, 4))
    outputs = _outputs(cls, quality)
    report = detection_loss(
        outputs,
        [[_level(4, 4, 1, positive=(1, 1))]],
        toy_config(reg_max=4, score_mode="factorized", loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0),
    )
    report["total"].backward()
    distance = outputs["distance_logits"][0]
    assert distance.grad is None or float(distance.grad.abs().sum()) == 0.0
    assert float(quality.grad[0, 0, 1, 1].abs()) > 0.0


def test_factorized_positive_target_is_semantic_presence() -> None:
    cls = torch.full((1, 1, 4, 4), -8.0)
    quality = torch.zeros(1, 1, 4, 4)
    target = _level(4, 4, 1, positive=(1, 1))
    joint = detection_loss(_outputs(cls), [[target]], toy_config(reg_max=4, score_mode="joint", loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0))
    factorized = detection_loss(
        _outputs(cls, quality),
        [[target]],
        toy_config(reg_max=4, score_mode="factorized", loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0),
    )
    assert float(factorized["classification"]) > float(joint["classification"])


def test_ignore_cell_is_excluded_from_semantic_and_quality_gradients() -> None:
    cls = _leaf(torch.zeros(1, 1, 4, 4))
    quality = _leaf(torch.zeros(1, 1, 4, 4))
    target = _level(4, 4, 1, positive=(1, 1), ignore=(0, 0))
    report = detection_loss(
        _outputs(cls, quality),
        [[target]],
        toy_config(reg_max=4, score_mode="factorized", background_strategy="positive_relative", hard_negative_ratio=1, loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0),
    )
    assert int(report["ignored_locations"]) == 1
    report["total"].backward()
    assert float(cls.grad[0, 0, 0, 0].abs()) == 0.0
    assert float(quality.grad[0, 0, 0, 0].abs()) == 0.0
    assert float(quality.grad[0, 0, 1, 1].abs()) > 0.0


def test_phase1_budgets_are_unchanged_on_the_factorized_head() -> None:
    cls = torch.zeros(1, 2, 4, 4)
    quality = torch.zeros(1, 1, 4, 4)
    target = _level(4, 4, 2)
    for strategy, expected in (
        ("quality_focal", 32),
        ("hard_negative_per_class", 6),
        ("positive_relative", 6),
        ("class_balanced_hard_negative", 6),
    ):
        config = toy_config(num_classes=2, reg_max=4, background_strategy=strategy, hard_negative_ratio=3, score_mode="factorized")
        joint = toy_config(num_classes=2, reg_max=4, background_strategy=strategy, hard_negative_ratio=3, score_mode="joint")
        mined = detection_loss(_outputs(cls, quality), [[target]], config)
        historical = detection_loss(_outputs(cls), [[target]], joint)
        assert int(mined["negatives"]) == expected
        assert int(mined["negatives"]) == int(historical["negatives"])
        assert mined["selected_negatives_per_class"] == historical["selected_negatives_per_class"]


def test_factorized_empty_image_and_rare_class_keep_phase1_rules() -> None:
    model = AirportVisionNetV1(toy_config(num_classes=2, score_mode="factorized", background_strategy="positive_relative", hard_negative_ratio=3))
    image = torch.rand(1, 3, 64, 64)
    empty, _report = assign_image(
        torch.zeros((0, 4)),
        torch.zeros(0, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    empty_loss = detection_loss(model(image), [empty], model.config)
    assert empty_loss["selected_negatives_per_class"] == [3, 3]
    assert torch.isfinite(empty_loss["total"])
    assert float(empty_loss["quality"]) == 0.0
    levels, assignment = assign_image(
        torch.tensor([[12.0, 12.0, 36.0, 36.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    assert assignment.positives_per_class[1] == 0
    present = detection_loss(model(image), [levels], model.config)
    assert present["selected_negatives_per_class"][1] == 3
    assert present["selected_negatives_per_class"][0] == 3 * int(present["positives_per_class"][0])
    balanced = detection_loss(model(image), [levels], replace(model.config, background_strategy="class_balanced_hard_negative"))
    assert balanced["selected_negatives_per_class"][0] == balanced["selected_negatives_per_class"][1]


def test_factorized_mixed_precision_and_extreme_values_stay_finite() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirportVisionNetV1(toy_config(score_mode="factorized", hard_negative_ratio=3)).to(device)
    image = torch.rand(1, 3, 64, 64, device=device)
    levels, _report = assign_image(
        torch.tensor([[8.0, 8.0, 28.0, 28.0]], device=device),
        torch.zeros(1, dtype=torch.long, device=device),
        torch.zeros((0, 4), device=device),
        torch.ones(1, dtype=torch.bool, device=device),
        (64, 64),
        model.config,
    )
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        outputs = model(image)
    loss = detection_loss(outputs, [levels], model.config)
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    extreme = composed_detection_score(torch.tensor([80.0, -80.0]).view(1, 2, 1, 1), torch.tensor([80.0]).view(1, 1, 1, 1), 2.0)
    assert torch.isfinite(extreme).all()


def test_factorized_score_maps_stay_finite_at_640_800_and_960() -> None:
    model = AirportVisionNetV1(toy_config(score_mode="factorized", quality_exponent=1.0))
    model.eval()
    for canvas in (640, 800, 960):
        with torch.no_grad():
            outputs = model(torch.rand(1, 3, canvas, canvas))
        for cls_map, quality_map in zip(outputs["cls_logits"], outputs["quality_logits"], strict=True):
            score = composed_detection_score(cls_map[0], quality_map[0], 1.0)
            assert score.shape[0] == 1
            assert score.shape[-2:] == cls_map.shape[-2:]
            assert torch.isfinite(score).all()


def test_decoder_composes_the_factorized_score_without_ground_truth() -> None:
    model = AirportVisionNetV1(toy_config(score_mode="factorized", quality_exponent=1.0))
    model.eval()
    image = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        first = model(image)
        second = model(image)
        decoded = decode_detections(
            first,
            image_size=(64, 64),
            reg_max=model.config.reg_max,
            config=evaluation_decode_config(),
        )
    assert torch.equal(first["cls_logits"][0], second["cls_logits"][0])
    assert torch.equal(first["quality_logits"][0], second["quality_logits"][0])
    composed = []
    semantic = []
    for cls_map, quality_map in zip(first["cls_logits"], first["quality_logits"], strict=True):
        composed.append(composed_detection_score(cls_map[0], quality_map[0], 1.0).reshape(-1))
        semantic.append(cls_map[0].float().sigmoid().reshape(-1))
    assert decoded[0]["scores"].numel() > 0
    assert torch.allclose(decoded[0]["scores"].max(), torch.cat(composed).max(), atol=1.0e-5)
    signature = inspect.signature(decode_detections)
    assert "truths" not in signature.parameters
    assert "ground_truth" not in signature.parameters


def test_saved_audit_separates_duplicates_from_background_and_marks_the_oracle() -> None:
    prediction = {
        "labels": ["0", "0", "0"],
        "scores": [0.9, 0.2, 0.8],
        "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [40.0, 40.0, 50.0, 50.0]]),
    }
    truth = {"labels": ["0"], "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "supervision": "available", "ignore": []}
    report = audit_predictions([prediction], [truth])
    assert report["oracle_is_detector_ap50"] is False
    assert report["uses_ground_truth_for_inference"] is False
    assert report["categories"]["true_positive"] == 1
    assert report["categories"]["duplicate"] == 1
    assert report["categories"]["background"] == 1
    assert report["per_class_oracle_ap50_post_nms"]["aircraft"] is not None


def test_checkpoint_bytes_and_training_and_production_stay_locked() -> None:
    assert _sha256(B1_CHECKPOINT) == B1_SHA256
    assert _sha256(LARGE_CHECKPOINT) == LARGE_SHA256
    assert _sha256(RECOVERY_CHECKPOINT) == RECOVERY_SHA256
    plan = phase2_classification_plan()
    assert plan["training_authorized"] is False
    assert plan["executes"] is False
    assert plan["winning_supervision_mode"] is None
    with pytest.raises(TrainingNotAuthorized):
        require_training_authorization(False)
    with pytest.raises(TrainingNotAuthorized):
        main(["--profile", "large", "--max-updates", "1"])
    with pytest.raises(RuntimeError, match="Production promotion"):
        promote_to_production(LARGE_CHECKPOINT)
    analysis = (BACKEND / "app" / "services" / "analysis_jobs.py").read_text(encoding="utf-8")
    assert "build_yolo_detector" in analysis
    assert "score_mode" not in analysis
    assert "factorized" not in analysis
    probe = synthetic_alignment("factorized")
    assert probe["optimizer_step"] is False
    assert probe["interference_conclusion"] == "not established from this probe"
    assert probe["mean_gradient_cosine"] is None or -1.0 <= float(probe["mean_gradient_cosine"]) <= 1.0
