"""v1.1 revision rules and the three-class training path. No optimizer is created."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.v1.batching import collate_samples
from app.research.airportvisionnet.v1.core3 import CORE3_PARAMETERS, FROZEN_PARAMETERS
from app.research.airportvisionnet.v1.core3_v11 import (
    exposure,
    future_plan,
    integrity,
    repeat_for,
    retire_matching_crowd,
    revise_record,
    supervision_state,
)
from app.research.airportvisionnet.v1.model import parameter_count
from app.research.airportvisionnet.v1.train import _real_factories
from app.research.airportvisionnet.v1.trainer import TrainConfig


def _record(**overrides) -> dict:
    record = {
        "sha256": "aa" * 32,
        "image": "frame.pt",
        "width": 100,
        "height": 50,
        "split": "train",
        "sequence_id": "stand-1",
        "domain": "airport",
        "source": "airport-ground-operations",
        "class_supervision": {"aircraft": True, "person": False, "truck": False},
        "detection_boxes": [
            {"className": "aircraft", "tier": "gold", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.4, "provenance": "publisher-verified"},
        ],
    }
    record.update(overrides)
    return record


def test_unusable_aircraft_becomes_an_ignore_region_and_not_background():
    tiny = _record(
        detection_boxes=[
            {"className": "aircraft", "tier": "gold", "cx": 0.5, "cy": 0.5, "width": 0.01, "height": 0.02, "provenance": "publisher-verified"},
        ]
    )
    revised = revise_record(tiny)
    assert revised["detection_boxes"] == []
    assert revised["ignore_regions"][0]["reason"] == "source-side-below-2px"
    assert revised["retired_positive_boxes"][0]["className"] == "aircraft"
    assert revised["supervision_state"]["aircraft"] == "ignored-unresolved"
    assert revised["supervision_state"]["person"] == "unknown"
    assert revised["class_supervision"]["aircraft"] is True


def test_a_visible_aircraft_stays_a_positive_and_worker_is_rejected():
    kept = revise_record(_record())
    assert len(kept["detection_boxes"]) == 1
    assert kept["supervision_state"]["aircraft"] == "verified-positive"
    rejected = revise_record(
        _record(
            detection_boxes=[
                {"className": "worker", "tier": "gold", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.4, "provenance": "publisher-verified"},
            ]
        )
    )
    assert rejected["detection_boxes"] == []
    assert rejected["ignore_regions"] == []


def test_crowd_boxes_leave_the_positive_set():
    record = _record(
        domain="general",
        class_supervision={"aircraft": True, "person": True, "truck": True},
        detection_boxes=[
            {"className": "person", "tier": "gold", "cx": 0.2, "cy": 0.2, "width": 0.1, "height": 0.2, "provenance": "coco-2017"},
        ],
    )
    revised = retire_matching_crowd(
        record,
        [{"className": "person", "cx": 0.2, "cy": 0.2, "width": 0.1, "height": 0.2, "provenance": "coco-2017"}],
    )
    assert revised["detection_boxes"] == []
    assert revised["ignore_regions"][0]["reason"] == "coco-crowd"
    assert supervision_state(revised)["person"] == "ignored-unresolved"


def test_integrity_rejects_a_sequence_in_two_splits_and_a_locked_hash():
    clean = integrity([_record(), _record(sha256="bb" * 32, sequence_id="stand-2")], set())
    assert clean["accepted"] is True
    leaked = integrity([_record(), _record(sha256="bb" * 32, split="val")], set())
    assert leaked["accepted"] is False
    locked = integrity([_record()], {"aa" * 32})
    assert locked["locked_18_class_hashes_in_train"] == 1


def test_sampling_caps_repeats_at_two_and_the_plan_stays_locked():
    rows = [
        _record(domain="airport"),
        _record(sha256="bb" * 32, domain="general", sequence_id="coco-1", detection_boxes=[], class_supervision={"aircraft": True, "person": True, "truck": True}),
        _record(
            sha256="cc" * 32,
            domain="general",
            sequence_id="coco-2",
            class_supervision={"aircraft": True, "person": True, "truck": True},
            detection_boxes=[{"className": "truck", "tier": "gold", "cx": 0.5, "cy": 0.5, "width": 0.3, "height": 0.3, "provenance": "coco-2017"}],
        ),
    ]
    assert [repeat_for(row) for row in rows] == [2, 1, 2]
    report = exposure(rows)
    assert report["maximum_repeat"] == 2
    assert report["sampler_length"] == 5
    assert report["updates_per_epoch"] == 1
    plan = future_plan(CORE3_PARAMETERS, report["sampler_length"])
    assert plan["executes"] is False
    assert plan["training_authorized"] is False
    assert plan["optimizer_updates"] == 0
    assert plan["learning_rate"] == 1.0e-4
    assert plan["parameters"] == FROZEN_PARAMETERS - (CORE3_PARAMETERS and (FROZEN_PARAMETERS - CORE3_PARAMETERS))


def test_core3_trainer_path_ignores_unknown_person_and_truck(tmp_path: Path):
    image = tmp_path / "frame.pt"
    torch.save(torch.zeros(3, 64, 64), image)
    manifest = {
        "classes": ["aircraft", "person", "truck"],
        "samples": [
            {
                "sha256": "dd" * 32,
                "image": str(image),
                "width": 64,
                "height": 64,
                "split": "train",
                "sequence_id": "synthetic",
                "domain": "airport",
                "source": "synthetic",
                "class_supervision": {"aircraft": True, "person": False, "truck": False},
                "detection_boxes": [
                    {"className": "aircraft", "tier": "gold", "cx": 0.5, "cy": 0.5, "width": 0.5, "height": 0.5, "provenance": "publisher-verified"},
                ],
                "ignore_regions": [
                    {"className": "aircraft", "cx": 0.1, "cy": 0.1, "width": 0.05, "height": 0.05, "reason": "source-side-below-2px"},
                ],
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    config = TrainConfig(
        profile="large",
        resolution=64,
        stage="A",
        manifest=str(path),
        learning_mode="v1.5",
        variant="core3",
        batch_size=1,
        accumulation=8,
    )
    factories = _real_factories()
    model = factories.build_model(config)
    assert parameter_count(model) == CORE3_PARAMETERS
    dataset = factories.open_dataset(config)
    batch = collate_samples([dataset[0]])
    loss = factories.loss_fn(model, batch)
    loss.backward()
    gradient = model.heads.cls.weight.grad
    assert gradient is not None
    assert torch.count_nonzero(gradient[1]) == 0
    assert torch.count_nonzero(gradient[2]) == 0
    assert model._loss_parts["positives"] > 0
    assert int(dataset.sample_repeats[0]) == 2
