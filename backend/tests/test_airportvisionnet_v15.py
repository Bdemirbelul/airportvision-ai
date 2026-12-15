"""v1.5 candidate. No optimizer step and no checkpoint rewrite."""

from __future__ import annotations

from pathlib import Path

import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.checkpoints import describe_factorized_transfer, load_shape_matched_initialization, save_research_checkpoint
from app.research.airportvisionnet.v1.decode import diagnostic_area_reserved_config, evaluation_decode_config, _retain, _retain_area_reserved, reference_nms_size_aware
from app.research.airportvisionnet.v1.evaluation import official_ap_contract
from app.research.airportvisionnet.v1.execution import compute_batch_loss
from app.research.airportvisionnet.v1.learning import sequence_capped_repeats
from app.research.airportvisionnet.v1.learning_core import v15_campaign_plan, v15_large_config
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.registry import toy_config, v11_config
from app.research.airportvisionnet.v1.scale import distance_unit
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training


def test_official_ap_is_eighteen_classes_and_the_five_are_not_the_denominator() -> None:
    contract = official_ap_contract()
    assert contract["class_count"] == 18
    assert contract["aggregation"] == "unweighted mean of classes with at least one ground-truth box"
    assert contract["absent_class"] == "excluded"
    assert contract["decoder"] == "evaluation_decode_config"
    assert contract["ground_source_classes_are_not_the_denominator"] == ["aircraft", "tug", "worker", "safety-vest", "cone"]
    protocol = evaluation_decode_config()
    diagnostic = diagnostic_area_reserved_config()
    assert protocol.selection == "flat"
    assert protocol.candidates_per_class == 300
    assert diagnostic.name != protocol.name
    assert diagnostic.candidates_per_class == protocol.candidates_per_class


def test_area_reservation_keeps_a_small_box_the_flat_budget_drops() -> None:
    scores = torch.tensor([0.95, 0.90, 0.20])
    labels = torch.zeros(3, dtype=torch.long)
    boxes = torch.tensor([[0.0, 0.0, 80.0, 80.0], [100.0, 100.0, 180.0, 180.0], [10.0, 10.0, 18.0, 18.0]])
    flat = _retain(scores, labels, 1, True)
    reserved = _retain_area_reserved(scores, labels, boxes, 2)
    assert int(flat.numel()) == 1
    assert 2 in reserved.tolist()
    small = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [40.0, 40.0, 80.0, 80.0]])
    small_scores = torch.tensor([0.9, 0.8, 0.7])
    keep = reference_nms_size_aware(small, small_scores, 0.5, 0.95, 10)
    assert int(keep.numel()) == 3


def test_zero_update_resume_still_rejects_a_shape_mismatch(tmp_path: Path) -> None:
    source = AirportVisionNetV1(toy_config())
    with torch.no_grad():
        source.heads.cls.weight.zero_()
    path = tmp_path / "initialized.pt"
    save_research_checkpoint(
        path,
        source.state_dict(),
        readiness="initialized",
        profile="toy",
        stage="A",
        config=source.config.to_dict(),
        dataset_fingerprint="synthetic",
        class_mapping_version="airportvision-ontology-0.5.0",
        git_commit="test",
    )
    fresh = AirportVisionNetV1(toy_config())
    steps = {"count": 0}

    class _Recorder:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 0.0}]

        def step(self) -> None:
            steps["count"] += 1

        def zero_grad(self) -> None:
            return None

    execute_training(
        TrainConfig(stage="A", manifest="synthetic", max_updates=0, resume_checkpoint=str(path)),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: fresh,
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda _dataset, _config: [],
            loss_fn=lambda _model, _batch: torch.tensor(0.0),
        ),
    )
    assert float(fresh.heads.cls.weight.detach().abs().sum()) == 0.0
    assert steps["count"] == 0
    other = AirportVisionNetV1(toy_config(num_classes=4))
    try:
        execute_training(
            TrainConfig(stage="A", manifest="synthetic", max_updates=0, resume_checkpoint=str(path)),
            authorized=True,
            factories=TrainFactories(
                open_dataset=lambda _config: object(),
                build_model=lambda _config: other,
                build_optimizer=lambda _model, _config: _Recorder(),
                build_loader=lambda _dataset, _config: [],
                loss_fn=lambda _model, _batch: torch.tensor(0.0),
            ),
        )
    except ValueError as error:
        assert "shape" in str(error).lower() or "tensor" in str(error).lower()
    else:
        raise AssertionError("A class-head shape mismatch was loaded.")


def test_long_sequences_keep_rare_frames_and_drop_interior_duplicates() -> None:
    corpus = [10, 1]
    per_image = [[1, 0] for _ in range(10)]
    per_image[3] = [0, 1]
    repeats = sequence_capped_repeats(per_image, corpus, ["video"] * 10, length_limit=4, stride=4, rare_count=5, cap=2)
    assert repeats[3] >= 1
    assert repeats[1] == 0
    assert repeats[0] == 1
    assert sum(repeats) < 10


def test_subcell_fallback_roundtrips_without_negative_sides() -> None:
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
    unit = distance_unit(config.distance_frame, 640, config.reference_canvas)
    checked = False
    for level in levels:
        cells = level.positive.nonzero(as_tuple=False)
        for cell in cells:
            row = int(cell[0])
            col = int(cell[1])
            sides = level.distance[:, row, col]
            assert float(sides.min()) >= -1.0e-4
            offset = level.offset[:, row, col]
            cell_x = (col + 0.5) * level.stride
            cell_y = (row + 0.5) * level.stride
            ref_x = cell_x + float(offset[0]) * level.stride
            ref_y = cell_y + float(offset[1]) * level.stride
            span = float(level.stride) * unit
            reconstructed = torch.tensor(
                [
                    ref_x - float(sides[0]) * span,
                    ref_y - float(sides[1]) * span,
                    ref_x + float(sides[2]) * span,
                    ref_y + float(sides[3]) * span,
                ]
            )
            assert torch.allclose(reconstructed, box[0], atol=1.0e-3)
            checked = True
    assert checked


def test_v15_candidate_is_on_the_loss_path_and_inside_the_budget() -> None:
    config = v15_large_config()
    assert config.ranking_loss == "pairwise_capped"
    assert config.background_cap == 128
    assert config.assignment_mode == "task_aligned"
    assert parameter_count(AirportVisionNetV1(config)) == 23_450_241
    plan = v15_campaign_plan()
    assert plan["executes"] is False
    assert plan["official_decoder"] == "evaluation_decode_config"
    assert plan["diagnostic_decoder"] != plan["official_decoder"]
    model = AirportVisionNetV1(
        toy_config(
            num_classes=2,
            score_mode="factorized",
            background_strategy="hybrid_background",
            background_floor=2,
            background_cap=4,
            quality_on_selected_negatives=True,
            assignment_mode="task_aligned",
            assignment_transition="geometry_dominant",
            localization_loss="ciou",
            ranking_loss="pairwise_capped",
            distance_frame="reference",
            level_distance_bias=True,
        )
    )
    batch = {
        "images": torch.rand(1, 3, 64, 64),
        "boxes": [torch.tensor([[20.0, 20.0, 26.0, 26.0]])],
        "labels": [torch.zeros(1, dtype=torch.long)],
        "masks": [None],
        "availability": [TaskAvailability(True, False, False)],
        "class_supervision": torch.ones(1, 2, dtype=torch.bool),
        "ignore_boxes": [torch.zeros((0, 4))],
    }
    loss = compute_batch_loss(model, batch, "A")
    assert torch.isfinite(loss)
    assert model._assignment_reports[0].predictions_received is True
    loss.backward()
    assert torch.isfinite(model.heads.cls.weight.grad).all()
    joint = AirportVisionNetV1(toy_config(num_classes=1))
    factorized = AirportVisionNetV1(toy_config(num_classes=1, score_mode="factorized"))
    try:
        load_shape_matched_initialization(joint.state_dict(), factorized, acknowledge_untrained_factorized=False)
    except ValueError:
        pass
    else:
        raise AssertionError("A joint state was copied without the untrained acknowledgement.")
    copied = load_shape_matched_initialization(joint.state_dict(), factorized, acknowledge_untrained_factorized=True)
    assert copied["loads_as_trained_factorized_detector"] is False
    assert "heads.quality.weight" in copied["newly_initialized"]
    assert describe_factorized_transfer(joint.state_dict(), factorized)["loads_as_trained_factorized_detector"] is False
