"""Sixteen-image manifest, capacity, budget, and gate rules."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import load_manifest, prepare_detection
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw, reset_optimizer
from app.research.airportvisionnet.v2.research_checkpoint import load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.sixteen import (
    _ENDPOINT,
    aggregate_sixteen,
    batch_groups,
    build_sixteen,
    capacity_audit,
    exposure_budget,
    exposures_after,
    gate3_status,
    provisional_pass,
    selected_step,
    should_train_seed,
    sixteen_config,
    split_census,
)


def test_capacity_refuses_to_drop_objects() -> None:
    blocked = capacity_audit([65])
    assert blocked["everyGroundTruthAssignable"] is False
    assert blocked["maxObjects"] == 65
    allowed = capacity_audit([10, 46])
    assert allowed["everyGroundTruthAssignable"] is True
    assert allowed["backgroundQueries"] == 64 - 46
    assert allowed["decodeCapBelowQueries"] is False


def test_exposure_matches_the_four_image_budget() -> None:
    budget = exposure_budget()
    assert budget["declaredUpdates"] == 4000
    assert budget["imagesPerUpdate"] == 4
    assert exposures_after(4000) == 1000
    assert exposures_after(1000) == 250
    assert exposures_after(300) == 75
    assert budget["updateMatchedExposuresPerImage"] == 250
    assert budget["exposureMatchedExposuresPerImage"] == 1000
    with pytest.raises(ValueError):
        exposures_after(1)


def test_checkpoint_rule_stays_on_the_endpoint() -> None:
    assert selected_step({1000: {"ap50": 1.0}, 4000: {"ap50": 0.1}}) == _ENDPOINT
    assert gate3_status() == "UNDEFINED"
    assert provisional_pass({"ap50": 0.90, "precisionAt50": 0.90, "recallAt50": 0.90}) is True
    assert provisional_pass({"ap50": 0.89, "precisionAt50": 0.95, "recallAt50": 0.95}) is False
    assert should_train_seed(4101, None) is True
    assert should_train_seed(4102, {"ap50": 0.9, "precisionAt50": 0.9, "recallAt50": 0.9}) is True
    assert should_train_seed(4103, {"ap50": 0.89, "precisionAt50": 0.9, "recallAt50": 0.9}) is False


def test_optimizer_reset_happens_once() -> None:
    model = AirportVisionNetV2()
    _optimizer, resets = reset_optimizer(model, 300, 0)
    assert resets == 1
    with pytest.raises(RuntimeError):
        reset_optimizer(model, 300, 1)
    with pytest.raises(RuntimeError):
        reset_optimizer(model, 400, 0)
    config = sixteen_config()
    assert config["initialization"] == "random"
    assert config["loadsFourImageCheckpoint"] is False
    assert config["resets"] == 1
    assert config["sigma"] == 0.01
    assert config["scoreThreshold"] == 0.05


def test_aggregate_does_not_pass_on_a_mean() -> None:
    seeds = {
        "4101": {"ap50": 0.95, "precisionAt50": 0.95, "recallAt50": 0.95},
        "4102": {"ap50": 0.94, "precisionAt50": 0.94, "recallAt50": 0.94},
        "4103": {"ap50": 0.91, "precisionAt50": 0.80, "recallAt50": 0.93},
    }
    stats = aggregate_sixteen(seeds)
    assert stats["worstSeed"] == "4103"
    assert stats["provisional"] is False
    assert stats["officialGate3"] == "UNDEFINED"
    assert stats["ap50"]["mean"] > 0.90
    with pytest.raises(RuntimeError):
        aggregate_sixteen({"4101": seeds["4101"]})


def test_architecture_and_production_stay_unchanged() -> None:
    model = AirportVisionNetV2()
    assert model.parameter_count() == 822_407
    assert model.config.queries == 64
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None
    source = Path(__file__).resolve().parents[1] / "app" / "research" / "airportvisionnet" / "v2" / "sixteen.py"
    text = source.read_text(encoding="utf-8")
    assert "multiseed-convergence" not in text
    assert "load_checkpoint(" not in text


def test_exact_resume_restores_one_step(tmp_path: Path) -> None:
    torch.manual_seed(4101)
    model = AirportVisionNetV2()
    optimizer = new_adamw(model)
    images = torch.rand(1, 3, 64, 64)
    target = {
        "boxes": torch.tensor([[8.0, 8.0, 24.0, 24.0]]),
        "labels": torch.tensor([0]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.ones(model.config.classes, dtype=torch.bool),
    }
    from app.research.airportvisionnet.v2.convergence import _step

    _step(model, optimizer, images, [target])
    path = tmp_path / "resume.pt"
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=300,
        training=sixteen_config(),
        model_config={"queries": 64},
        data_order=["abc"],
        sample_position=0,
        best={"step": 4000},
        role="snapshot",
        extra={"resets": 1},
    )
    restored = AirportVisionNetV2()
    restored_optimizer = new_adamw(restored)
    payload = load_research_checkpoint(path, restored, restored_optimizer, policy="exact")
    assert payload["resumeClass"] == "exact"
    assert int(payload["globalStep"]) == 300
    assert int(payload["extra"]["resets"]) == 1
    for left, right in zip(model.parameters(), restored.parameters(), strict=True):
        assert torch.equal(left, right)
    left_state = next(iter(optimizer.state.values()))
    right_state = next(iter(restored_optimizer.state.values()))
    assert torch.equal(left_state["exp_avg"], right_state["exp_avg"])


def test_sixteen_manifest_is_train_only_and_deterministic() -> None:
    samples = load_manifest()
    census = split_census(samples)
    assert census["trainDetectionAvailableExcludingFrozen"] == 6825
    assert census["valDetectionAvailableExcludingFrozen"] == 1439
    assert census["testDetectionAvailable"] == 1444
    assert census["testReadableByDevelopmentLoader"] == 0
    first, _audit = build_sixteen(samples)
    second, _audit_again = build_sixteen(samples)
    assert [row["sha256"] for row in first] == [row["sha256"] for row in second]
    assert len(first) == 16
    assert len({row["sha256"] for row in first}) == 16
    assert [row["sha256"][:12] for row in first[:4]] == [
        "006d3771c2cd",
        "00315ca1df88",
        "01e251afe0b2",
        "00517eec2027",
    ]
    assert [row["cohort"] for row in first[:4]] == ["original-four"] * 4
    assert [row["cohort"] for row in first[4:]] == ["additional-twelve"] * 12
    assert {row["source"] for row in first} == {"airport-ground-operations", "diploma-2", "aircraft-turnaround"}
    groups = batch_groups(first)
    flat = [index for group in groups for index in group]
    assert sorted(flat) == list(range(16))
    assert len(flat) == len(set(flat)) == 16
    names = set()
    total = 0
    for row in first:
        assert row["split"] == "train"
        assert row["sequence"] != "ground:02"
        assert "person" not in row["counts"]
        assert row["objects"] <= 64
        assert row["objects"] == sum(row["counts"].values())
        names.update(row["counts"])
        total += int(row["objects"])
        image, target = prepare_detection(
            next(sample for sample in samples if sample.get("sha256") == row["sha256"] and sample.get("split") == "train"),
            640,
            torch.device("cpu"),
        )
        assert image.shape[-1] == 640 and image.shape[-2] == 640
        assert int(target["boxes"].shape[0]) == int(row["objects"])
    assert total == sum(int(row["objects"]) for row in first)
    assert "cone" in names and "aircraft" in names and "worker" in names
    assert _audit["everyGroundTruthAssignable"] is True
    assert _audit["poolEveryGroundTruthAssignable"] is True
