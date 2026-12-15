"""Phase 3 assignment candidates. No optimizer step is taken."""

from __future__ import annotations

import hashlib
import inspect
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.assignment_dynamic import positive_budget, transition_weight
from app.research.airportvisionnet.v1.checkpoints import load_research_weights, promote_to_production
from app.research.airportvisionnet.v1.config import ASSIGNMENT_MODES
from app.research.airportvisionnet.v1.learning_core import phase3_assignment_plan
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.registry import toy_config, v11_config
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.scale import distance_unit
from app.research.airportvisionnet.v1.train import main

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
B1_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "campaign-b1-base" / "update-2000.pt"
LARGE_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v11-large-reference" / "update-8000.pt"
RECOVERY_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v12-large-b1-learning-recovery" / "update-2000.pt"
B1_SHA256 = "ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a"
LARGE_SHA256 = "2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8"
RECOVERY_SHA256 = "8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81"
MODES = ("quality_focal", "hard_negative_per_class", "positive_relative", "class_balanced_hard_negative")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _geometry(**overrides: object):
    values = {"assignment_mode": "geometry_adaptive", "num_classes": 9}
    values.update(overrides)
    return v11_config("base", **values)


def _empty(config):
    return torch.zeros((0, 4)), torch.zeros(0, dtype=torch.long), torch.ones(config.num_classes, dtype=torch.bool)


def test_legacy_assignment_is_unchanged_and_is_the_default() -> None:
    config = v11_config("base")
    assert config.assignment_mode == "legacy"
    assert "legacy" in ASSIGNMENT_MODES
    box = torch.tensor([[300.0, 280.0, 360.0, 340.0]])
    labels = torch.zeros(1, dtype=torch.long)
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    default_levels, default_report = assign_image(box, labels, ignore, supervised, (640, 640), config)
    named_levels, named_report = assign_image(
        box, labels, ignore, supervised, (640, 640), replace(config, assignment_mode="legacy")
    )
    assert default_report.strategy == named_report.strategy == "legacy"
    assert default_report.preferred_levels == [0]
    assert default_report.placed == 1
    for left, right in zip(default_levels, named_levels, strict=True):
        assert torch.equal(left.positive, right.positive)
        assert torch.equal(left.label, right.label)
        assert torch.equal(left.distance, right.distance)


def test_geometry_adaptive_places_small_objects_on_a_fine_level_and_caps_large_objects() -> None:
    config = _geometry()
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    cone = torch.tensor([[300.0, 300.0, 312.0, 312.0]])
    cone_levels, cone_report = assign_image(cone, torch.tensor([8]), ignore, supervised, (640, 640), config)
    assert cone_report.placed == 1
    assert cone_report.unrepresentable == 0
    assert cone_report.positives_per_level[0] >= 1
    assert sum(cone_report.positives_per_level[1:]) == 0
    assert 1 <= cone_report.positive_budgets[0] <= config.assign_topk
    aircraft = torch.tensor([[100.0, 140.0, 520.0, 500.0]])
    _levels, aircraft_report = assign_image(aircraft, torch.tensor([0]), ignore, supervised, (640, 640), config)
    assert aircraft_report.placed == 1
    assert aircraft_report.positive_budgets[0] == config.assign_topk
    assert sum(aircraft_report.positives_per_level) <= config.assign_topk
    assert aircraft_report.positives_per_level[0] == 0
    worker = torch.tensor([[200.0, 200.0, 240.0, 240.0]])
    _worker_levels, worker_report = assign_image(worker, torch.tensor([6]), ignore, supervised, (640, 640), config)
    assert worker_report.placed == 1
    assert cone_report.positive_budgets[0] < aircraft_report.positive_budgets[0]
    assert worker_report.positive_budgets[0] <= config.assign_topk
    assert cone_levels[0].positive.sum() + cone_levels[1].positive.sum() + cone_levels[2].positive.sum() + cone_levels[3].positive.sum() == sum(cone_report.positives_per_level)


def test_unrepresentable_border_crop_and_outside_centers_stay_explicit() -> None:
    config = _geometry()
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    huge = torch.tensor([[-900.0, 200.0, 1500.0, 440.0]])
    huge_levels, huge_report = assign_image(huge, torch.tensor([0]), ignore, supervised, (640, 640), config)
    assert huge_report.placed == 0
    assert huge_report.unrepresentable == 1
    assert sum(huge_report.positives_per_level) == 0
    assert all(float(level.distance.abs().sum()) == 0.0 for level in huge_levels)
    border_levels, border_report = assign_image(
        torch.tensor([[0.0, 0.0, 28.0, 28.0]]), torch.tensor([8]), ignore, supervised, (640, 640), config
    )
    assert border_report.placed == 1
    assert int(border_levels[0].positive.sum()) >= 1
    crop_levels, crop_report = assign_image(
        torch.tensor([[-20.0, 200.0, 70.0, 280.0]]), torch.tensor([0]), ignore, supervised, (640, 640), config
    )
    assert crop_report.placed == 1
    assert crop_report.outside_canvas == 0
    assert int(sum(level.positive.sum() for level in crop_levels)) >= 1
    _outside_levels, outside_report = assign_image(
        torch.tensor([[-80.0, 20.0, -10.0, 60.0]]), torch.tensor([0]), ignore, supervised, (640, 640), config
    )
    assert outside_report.placed == 0
    assert outside_report.outside_canvas == 1
    assert outside_report.unrepresentable == 0


def test_conflicts_keep_one_box_per_cell_and_protect_a_small_object() -> None:
    config = _geometry()
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    boxes = torch.tensor([[160.0, 160.0, 480.0, 480.0], [150.0, 170.0, 490.0, 470.0]])
    levels, report = assign_image(boxes, torch.tensor([0, 0]), ignore, supervised, (640, 640), config)
    assert report.placed == 2
    assert report.collisions > 0
    seen: set[tuple[int, int, int]] = set()
    for level_index, level in enumerate(levels):
        cells = level.positive.nonzero(as_tuple=False)
        for cell in cells:
            key = (level_index, int(cell[0]), int(cell[1]))
            assert key not in seen
            seen.add(key)
            stored = level.box[:, int(cell[0]), int(cell[1])]
            assert any(torch.allclose(stored, boxes[index]) for index in range(2))
    shared = torch.tensor([[80.0, 160.0, 520.0, 480.0], [290.0, 300.0, 302.0, 312.0]])
    shared_levels, shared_report = assign_image(shared, torch.tensor([0, 8]), ignore, supervised, (640, 640), config)
    assert shared_report.placed == 2
    cone_cells = 0
    for level in shared_levels:
        chosen = level.positive.nonzero(as_tuple=False)
        for cell in chosen:
            if int(level.label[int(cell[0]), int(cell[1])]) == 8:
                cone_cells += 1
                assert torch.allclose(level.box[:, int(cell[0]), int(cell[1])], shared[1])
    assert cone_cells >= 1
    starved = replace(config, assign_pool=1, assign_topk=1)
    same = torch.tensor([[200.0, 200.0, 280.0, 280.0], [200.0, 200.0, 280.0, 280.0]])
    _starved_levels, starved_report = assign_image(same, torch.tensor([0, 1]), ignore, supervised, (640, 640), starved)
    assert starved_report.placed == 1
    assert starved_report.coverage_lost == 1
    assert starved_report.collisions > 0


def test_dense_cones_empty_ignore_and_unsupervised_classes() -> None:
    config = _geometry()
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    cones = torch.tensor([[40.0 + 14.0 * index, 80.0, 50.0 + 14.0 * index, 92.0] for index in range(6)])
    _levels, cone_report = assign_image(cones, torch.full((6,), 8), ignore, supervised, (640, 640), config)
    assert cone_report.placed == 6
    assert cone_report.coverage_lost == 0
    empty_boxes, empty_labels, empty_supervised = _empty(config)
    empty_levels, empty_report = assign_image(empty_boxes, empty_labels, ignore, empty_supervised, (640, 640), config)
    assert empty_report.placed == 0
    assert all(int(level.positive.sum()) == 0 for level in empty_levels)
    object_box = torch.tensor([[40.0, 40.0, 80.0, 80.0]])
    region = torch.tensor([[400.0, 400.0, 440.0, 440.0]])
    ignored_levels, _ignored_report = assign_image(object_box, torch.tensor([0]), region, supervised, (640, 640), config)
    assert bool(ignored_levels[0].ignore[100, 100]) or bool(ignored_levels[1].ignore[50, 50])
    assert not bool((ignored_levels[0].positive & ignored_levels[0].ignore).any())
    hidden = torch.zeros(config.num_classes, dtype=torch.bool)
    hidden[0] = True
    hidden_levels, hidden_report = assign_image(
        torch.tensor([[40.0, 40.0, 80.0, 80.0]]), torch.tensor([1]), ignore, hidden, (640, 640), config
    )
    assert hidden_report.placed == 0
    assert any(bool(level.ignore.any()) for level in hidden_levels)
    background = ignored_levels[3]
    assert int((~background.positive & ~background.ignore).sum()) > 0


def test_dynamic_budgets_are_bounded_and_resolution_stable() -> None:
    assert positive_budget(0, 0, 8, 4) == 0
    assert positive_budget(4, 4, 8, 4) == 1
    assert positive_budget(10_000, 10_000, 8, 4) == 8
    config = _geometry()
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    preferred = None
    for canvas in (640, 800, 960):
        side = 80.0 * canvas / 640.0
        center = canvas / 2.0
        box = torch.tensor([[center - side / 2.0, center - side / 2.0, center + side / 2.0, center + side / 2.0]])
        levels, report = assign_image(box, torch.tensor([0]), ignore, supervised, (canvas, canvas), config)
        assert report.placed == 1
        assert report.unrepresentable == 0
        assert sum(report.positives_per_level) <= config.assign_topk
        preferred = report.preferred_levels if preferred is None else preferred
        assert report.preferred_levels == preferred
        unit = distance_unit("reference", canvas, 640)
        checked = False
        for level in levels:
            cells = level.positive.nonzero(as_tuple=False)
            for cell in cells:
                sides = level.distance[:, int(cell[0]), int(cell[1])]
                assert float(sides.min()) >= -1.0e-3
                assert float(sides.max()) <= config.reg_max + 1.0e-3
                span = float(level.stride) * unit
                center_x = (float(cell[1]) + 0.5) * level.stride
                center_y = (float(cell[0]) + 0.5) * level.stride
                reconstructed = torch.tensor(
                    [
                        center_x - float(sides[0]) * span,
                        center_y - float(sides[1]) * span,
                        center_x + float(sides[2]) * span,
                        center_y + float(sides[3]) * span,
                    ]
                )
                assert torch.allclose(reconstructed, box[0], atol=1.0e-3)
                checked = True
        assert checked


def test_task_alignment_detaches_predictions_and_does_not_collapse_at_zero_iou() -> None:
    config = replace(
        toy_config(num_classes=1, reg_max=8, distance_prior_bin=2),
        assignment_mode="task_aligned",
        assignment_transition="prediction",
    )
    box = torch.tensor([[32.0, 32.0, 96.0, 96.0]])
    labels = torch.zeros(1, dtype=torch.long)
    ignore = torch.zeros((0, 4))
    supervised = torch.ones(1, dtype=torch.bool)
    geometry = replace(config, assignment_mode="geometry_adaptive")
    geometric_levels, _geometric_report = assign_image(box, labels, ignore, supervised, (128, 128), geometry)
    zero_boxes = [torch.zeros(4, 128 // stride, 128 // stride) for stride in (4, 8, 16, 32)]
    zero_boxes = [item.clone() for item in zero_boxes]
    for item in zero_boxes:
        item[2:] = 1.0
    zero_scores = [torch.full((1, 128 // stride, 128 // stride), 0.4) for stride in (4, 8, 16, 32)]
    zero_levels, _zero_report = assign_image(
        box,
        labels,
        ignore,
        supervised,
        (128, 128),
        config,
        {"boxes": zero_boxes, "scores": zero_scores, "quality": [torch.zeros(1, 128 // stride, 128 // stride) for stride in (4, 8, 16, 32)]},
    )
    for left, right in zip(geometric_levels, zero_levels, strict=True):
        assert torch.equal(left.positive, right.positive)
    planted_boxes = [torch.zeros(4, 128 // stride, 128 // stride) for stride in (4, 8, 16, 32)]
    for item in planted_boxes:
        item[0] = 0.0
        item[1] = 0.0
        item[2] = 1.0
        item[3] = 1.0
    planted_boxes[1][:, 4, 4] = box[0]
    planted_scores = [torch.full((1, 128 // stride, 128 // stride), 0.05) for stride in (4, 8, 16, 32)]
    planted_scores[1][0, 4, 4] = 0.95
    planted_scores[1].requires_grad_(True)
    task_levels, _task_report = assign_image(
        box, labels, ignore, supervised, (128, 128), config, {"boxes": planted_boxes, "scores": planted_scores}
    )
    assert bool(task_levels[1].positive[4, 4])
    assert not bool(geometric_levels[1].positive[4, 4])
    assert planted_scores[1].grad is None
    assert not task_levels[1].distance.requires_grad
    dominant = replace(config, assignment_transition="geometry_dominant")
    dominant_levels, dominant_report = assign_image(
        box, labels, ignore, supervised, (128, 128), dominant, {"boxes": planted_boxes, "scores": planted_scores}
    )
    assert dominant_report.placed == 1
    assert not bool(dominant_levels[1].positive[4, 4])
    progressive = replace(config, assignment_transition="progressive", assignment_progress=0.0)
    held_levels, _held_report = assign_image(
        box, labels, ignore, supervised, (128, 128), progressive, {"boxes": planted_boxes, "scores": planted_scores}
    )
    for left, right in zip(geometric_levels, held_levels, strict=True):
        assert torch.equal(left.positive, right.positive)
    assert transition_weight(replace(config, assignment_transition="progressive", assignment_progress=0.5)) == 0.5
    again, _again_report = assign_image(
        box, labels, ignore, supervised, (128, 128), config, {"boxes": planted_boxes, "scores": planted_scores}
    )
    for left, right in zip(task_levels, again, strict=True):
        assert torch.equal(left.positive, right.positive)


def test_joint_and_factorized_configs_share_task_assignment_and_every_supervision_mode() -> None:
    box = torch.tensor([[16.0, 16.0, 48.0, 48.0]])
    labels = torch.zeros(1, dtype=torch.long)
    ignore = torch.zeros((0, 4))
    joint = replace(toy_config(num_classes=1, reg_max=8, distance_prior_bin=2), assignment_mode="geometry_adaptive", score_mode="joint")
    factorized = replace(joint, score_mode="factorized")
    joint_levels, _joint_report = assign_image(box, labels, ignore, torch.ones(1, dtype=torch.bool), (64, 64), joint)
    factorized_levels, _factorized_report = assign_image(
        box, labels, ignore, torch.ones(1, dtype=torch.bool), (64, 64), factorized
    )
    for left, right in zip(joint_levels, factorized_levels, strict=True):
        assert torch.equal(left.positive, right.positive)
    image = torch.rand(1, 3, 64, 64)
    for mode in MODES:
        model = AirportVisionNetV1(replace(factorized, background_strategy=mode, hard_negative_ratio=3))
        outputs = model(image)
        loss = detection_loss(outputs, [factorized_levels], model.config)
        assert loss["strategy"] == mode
        assert loss["score_mode"] == "factorized"
        assert torch.isfinite(loss["total"])
        loss["total"].backward()
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_budgets_transitions_and_checkpoint_loading_do_not_move_historical_state() -> None:
    fresh = v11_config("large")
    assert fresh.assignment_mode == "legacy"
    assert fresh.assignment_transition == "geometric"
    assert fresh.assignment_progress == 0.0
    model = AirportVisionNetV1(fresh)
    before = _sha256(LARGE_CHECKPOINT)
    payload = torch.load(LARGE_CHECKPOINT, map_location="cpu", weights_only=False)
    loaded = load_research_weights(model, payload)
    assert loaded["distance_frame"] == "reference"
    assert _sha256(LARGE_CHECKPOINT) == before == LARGE_SHA256
    assert model.config.assignment_mode == "legacy"
    assert "assignment_progress" not in model.state_dict()
    progressed = AirportVisionNetV1(replace(fresh, assignment_mode="task_aligned", assignment_transition="progressive", assignment_progress=0.25))
    assert progressed.config.assignment_progress == 0.25
    assert parameter_count(model) == 23_450_432
    factorized = AirportVisionNetV1(replace(v11_config("large"), score_mode="factorized"))
    assert parameter_count(factorized) == 23_450_241
    assert parameter_count(factorized) <= 23_450_432


def test_mixed_precision_training_lock_and_production_isolation() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AirportVisionNetV1(
        toy_config(assignment_mode="geometry_adaptive", score_mode="factorized", hard_negative_ratio=3, num_classes=1)
    ).to(device)
    levels, _report = assign_image(
        torch.tensor([[8.0, 8.0, 28.0, 28.0]], device=device),
        torch.zeros(1, dtype=torch.long, device=device),
        torch.zeros((0, 4), device=device),
        torch.ones(1, dtype=torch.bool, device=device),
        (64, 64),
        model.config,
    )
    image = torch.rand(1, 3, 64, 64, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        outputs = model(image)
    loss = detection_loss(outputs, [levels], model.config)
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in model.parameters())
    plan = phase3_assignment_plan()
    assert plan["training_authorized"] is False
    assert plan["executes"] is False
    assert plan["winning_assignment_mode"] is None
    assert plan["historical_parameters"] == 23_450_432
    with pytest.raises(TrainingNotAuthorized):
        require_training_authorization(False)
    with pytest.raises(TrainingNotAuthorized):
        main(["--profile", "large", "--max-updates", "1"])
    with pytest.raises(RuntimeError, match="Production promotion"):
        promote_to_production(LARGE_CHECKPOINT)
    analysis = (BACKEND / "app" / "services" / "analysis_jobs.py").read_text(encoding="utf-8")
    assert "build_yolo_detector" in analysis
    assert "assignment_mode" not in analysis
    assert "task_aligned" not in analysis
    signature = inspect.signature(assign_image)
    assert "predictions" in signature.parameters
    assert _sha256(B1_CHECKPOINT) == B1_SHA256
    assert _sha256(RECOVERY_CHECKPOINT) == RECOVERY_SHA256
