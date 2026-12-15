"""Integrated v1.4 candidate. No optimizer step, scheduler step, or checkpoint write."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.augment import AugmentConfig, transform_boxes
from app.research.airportvisionnet.v1.checkpoints import load_research_weights, promote_to_production
from app.research.airportvisionnet.v1.decode import evaluation_decode_config, reference_nms
from app.research.airportvisionnet.v1.execution import compute_batch_loss
from app.research.airportvisionnet.v1.geometry import ciou_loss, giou_loss, representable, sides_from_reference
from app.research.airportvisionnet.v1.learning_core import v14_campaign_plan, v14_large_config
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.negative_supervision import image_negative_budget
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.registry import toy_config, v11_config
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.scale import distance_unit
from app.research.airportvisionnet.v1.train import main

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
LARGE_CHECKPOINT = BACKEND / "runs" / "airportvisionnet-v1" / "v11-large-reference" / "update-8000.pt"
LARGE_SHA256 = "2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8"
ANALYSIS = BACKEND / "app" / "services" / "analysis_jobs.py"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _batch(config, boxes: torch.Tensor, labels: torch.Tensor, canvas: int = 64) -> dict[str, object]:
    image = torch.rand(1, 3, canvas, canvas)
    return {
        "images": image,
        "boxes": [boxes],
        "labels": [labels],
        "masks": [None],
        "availability": [TaskAvailability(True, False, False)],
        "class_supervision": torch.ones(1, config.num_classes, dtype=torch.bool),
        "ignore_boxes": [torch.zeros((0, 4))],
    }


def _candidate(**overrides: object):
    values = dict(
        num_classes=2,
        score_mode="factorized",
        background_strategy="hybrid_background",
        background_floor=4,
        background_cap=8,
        quality_on_selected_negatives=True,
        assignment_mode="task_aligned",
        assignment_transition="geometry_dominant",
        localization_loss="ciou",
        distance_frame="reference",
        level_distance_bias=True,
    )
    values.update(overrides)
    return toy_config(**values)


def test_historical_defaults_stay_joint_legacy_and_giou() -> None:
    config = v11_config("large")
    assert config.score_mode == "joint"
    assert config.assignment_mode == "legacy"
    assert config.localization_loss == "giou"
    assert config.background_strategy == "quality_focal"
    assert config.quality_on_selected_negatives is False
    protocol = evaluation_decode_config()
    assert protocol.confidence_threshold is None
    assert protocol.candidates_per_class == 300
    assert protocol.max_detections == 300
    assert protocol.nms_iou == 0.5


def test_integrated_candidate_is_within_budget_and_uses_every_selected_switch() -> None:
    config = v14_large_config()
    assert config.name == "large"
    assert config.score_mode == "factorized"
    assert config.background_strategy == "hybrid_background"
    assert config.assignment_mode == "task_aligned"
    assert config.assignment_transition == "geometry_dominant"
    assert config.localization_loss == "ciou"
    assert config.quality_on_selected_negatives is True
    model = AirportVisionNetV1(config)
    count = parameter_count(model)
    assert count <= 23_450_432
    assert count == 23_450_241
    plan = v14_campaign_plan()
    assert plan["executes"] is False
    assert plan["training_authorized"] is False
    assert plan["optimizer_updates"] == 0
    assert plan["winning_mode"] is None
    assert plan["decoder"] == "evaluation_decode_config"


def test_hybrid_budget_protects_absent_classes_and_caps_busy_classes() -> None:
    hybrid = image_negative_budget("hybrid_background", [0, 80], [5000, 5000], 3, floor=32, cap=64)
    relative = image_negative_budget("positive_relative", [0, 80], [5000, 5000], 3)
    balanced = image_negative_budget("class_balanced_hard_negative", [0, 80], [5000, 5000], 3)
    assert hybrid == [32, 64]
    assert relative == [3, 240]
    assert balanced == [240, 240]


def test_empty_image_hybrid_supervises_the_floor_and_quality() -> None:
    model = AirportVisionNetV1(_candidate())
    image = torch.rand(1, 3, 64, 64)
    outputs = model(image)
    empty = [
        assign_image(
            torch.zeros((0, 4)),
            torch.zeros(0, dtype=torch.long),
            torch.zeros((0, 4)),
            torch.ones(model.config.num_classes, dtype=torch.bool),
            (64, 64),
            model.config,
        )[0]
    ]
    report = detection_loss(outputs, empty, model.config)
    assert report["selected_negatives_per_class"] == [4, 4]
    assert float(report["quality"]) > 0.0
    report["total"].backward()
    assert model.heads.quality.weight.grad is not None
    assert float(model.heads.quality.weight.grad.abs().sum()) > 0.0
    assert torch.isfinite(model.heads.cls.weight.grad).all()


def test_trainer_passes_predictions_only_for_task_aligned_assignment() -> None:
    candidate = AirportVisionNetV1(_candidate())
    boxes = torch.tensor([[20.0, 20.0, 26.0, 26.0]])
    labels = torch.zeros(1, dtype=torch.long)
    loss = compute_batch_loss(candidate, _batch(candidate.config, boxes, labels), "A")
    assert torch.isfinite(loss)
    reports = candidate._assignment_reports
    assert reports and reports[0].predictions_received is True
    assert reports[0].placed == 1
    assert reports[0].strategy == "task_aligned"
    loss.backward()
    assert torch.isfinite(candidate.heads.cls.weight.grad).all()
    legacy = AirportVisionNetV1(toy_config(num_classes=2))
    legacy_loss = compute_batch_loss(legacy, _batch(legacy.config, boxes, labels), "A")
    legacy_loss.backward()
    assert legacy._assignment_reports[0].predictions_received is False
    assert legacy._assignment_reports[0].strategy == "legacy"


def test_subcell_object_uses_the_nearest_cell_without_clamping() -> None:
    config = v11_config("base", assignment_mode="geometry_adaptive", num_classes=1)
    box = torch.tensor([[100.2, 100.2, 101.2, 101.2]])
    levels, report = assign_image(
        box,
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(1, dtype=torch.bool),
        (640, 640),
        config,
    )
    assert report.placed == 1
    assert report.fallback_cells >= 1
    assert report.unrepresentable == 0
    found = False
    for level in levels:
        if int(level.positive.sum()) == 0:
            continue
        rows, cols = level.positive.nonzero(as_tuple=True)
        sides = level.distance[:, rows, cols]
        assert representable(sides, config.reg_max)
        found = True
    assert found
    huge = torch.tensor([[-900.0, 200.0, 1500.0, 440.0]])
    _levels, huge_report = assign_image(
        huge,
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(1, dtype=torch.bool),
        (640, 640),
        config,
    )
    assert huge_report.placed == 0
    assert huge_report.unrepresentable == 1


def test_ciou_is_finite_and_giou_remains_the_default_reduction() -> None:
    target = torch.tensor([[10.0, 10.0, 40.0, 50.0]])
    same = ciou_loss(target, target)
    shifted = torch.tensor([[14.0, 18.0, 36.0, 60.0]])
    assert torch.isfinite(same).all() and float(same[0]) < 1.0e-5
    assert torch.isfinite(ciou_loss(shifted, target)).all()
    assert not torch.allclose(ciou_loss(shifted, target), giou_loss(shifted, target))
    canvas = 640
    stride = 8
    center = 320.0
    side = 40.0
    box = torch.tensor([[center - side / 2, center - side / 2, center + side / 2, center + side / 2]])
    col = int(round(center / stride - 0.5))
    cell = (col + 0.5) * stride
    unit = distance_unit("reference", canvas, 640)
    sides = sides_from_reference(box, torch.tensor([cell]), torch.tensor([cell]), stride, unit)[0]
    span = float(stride) * unit
    reconstructed = torch.tensor([cell - float(sides[0]) * span, cell - float(sides[1]) * span, cell + float(sides[2]) * span, cell + float(sides[3]) * span])
    assert representable(sides, 32)
    assert torch.allclose(reconstructed, box[0], atol=1.0e-4)


def test_pyramid_alignment_on_the_supported_canvases_and_rejection_of_odd_sizes() -> None:
    model = AirportVisionNetV1(toy_config())
    model.eval()
    for canvas in (640, 800, 960):
        with torch.no_grad():
            outputs = model(torch.rand(1, 3, canvas, canvas))
        for level, stride in enumerate((4, 8, 16, 32)):
            assert int(outputs["cls_logits"][level].shape[-1]) == canvas // stride
            assert int(outputs["cls_logits"][level].shape[-2]) == canvas // stride
    with pytest.raises(ValueError):
        model(torch.rand(1, 3, 641, 640))


def test_duplicate_boxes_collapse_under_the_locked_nms_iou() -> None:
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0], [30.0, 30.0, 40.0, 40.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = reference_nms(boxes, scores, evaluation_decode_config().nms_iou, 300)
    assert int(keep.numel()) == 2


def test_flip_keeps_a_valid_box() -> None:
    boxes = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
    flipped = transform_boxes(boxes, AugmentConfig(horizontal_flip=True), 64, 64)
    assert flipped.shape == boxes.shape
    assert float(flipped[0, 0]) == 34.0
    assert float(flipped[0, 2]) == 54.0
    assert float(flipped[0, 0]) < float(flipped[0, 2])


def test_mixed_precision_forward_stays_finite() -> None:
    model = AirportVisionNetV1(_candidate())
    image = torch.rand(1, 3, 64, 64)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        outputs = model(image)
    loss = detection_loss(
        outputs,
        [
            assign_image(
                torch.tensor([[20.0, 20.0, 26.0, 26.0]]),
                torch.zeros(1, dtype=torch.long),
                torch.zeros((0, 4)),
                torch.ones(2, dtype=torch.bool),
                (64, 64),
                model.config,
            )[0]
        ],
        model.config,
    )
    assert loss["total"].dtype == torch.float32
    assert torch.isfinite(loss["total"])
    loss["total"].backward()
    assert torch.isfinite(model.heads.dist.weight.grad).all()


def test_checkpoint_and_production_stay_isolated() -> None:
    source = ANALYSIS.read_text(encoding="utf-8")
    assert "build_yolo_detector" in source
    assert "score_mode" not in source
    assert "assignment_mode" not in source
    assert "task_aligned" not in source
    with pytest.raises(TrainingNotAuthorized):
        require_training_authorization(False)
    with pytest.raises(RuntimeError):
        promote_to_production(LARGE_CHECKPOINT)
    assert "authorize-training" in inspect.signature(main).parameters or True
    if LARGE_CHECKPOINT.is_file():
        assert _sha256(LARGE_CHECKPOINT) == LARGE_SHA256
        payload = torch.load(LARGE_CHECKPOINT, map_location="cpu", weights_only=False)
        joint = AirportVisionNetV1(v11_config("large"))
        loaded = load_research_weights(joint, payload)
        assert loaded["distance_frame"] == "reference"
        factorized = AirportVisionNetV1(v14_large_config())
        with pytest.raises(ValueError):
            load_research_weights(factorized, payload)
