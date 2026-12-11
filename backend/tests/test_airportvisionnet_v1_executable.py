"""Executable-path checks. The optimizer is a recorder, and the manifest is synthetic."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.v1.checkpoints import assert_state_shapes, capture_rng_state, readiness_allowed, save_research_checkpoint, write_reference
from app.research.airportvisionnet.v1.dataset import AirportVisionDataset, build_loader, write_ppm
from app.research.airportvisionnet.v1.evaluation import detection_scores, event_scores, tracking_scores
from app.research.airportvisionnet.v1.inference import ResearchPredictor
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.registry import toy_config
from app.research.airportvisionnet.v1.runtime import ExternalDetection, OperatingMode, VideoRuntime
from app.research.airportvisionnet.v1.stages import stage_support
from app.research.airportvisionnet.v1.train import build_run_plan, main
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class _Recorder:
    def __init__(self) -> None:
        self.steps = 0
        self.param_groups = [{"lr": 0.0}]

    def step(self) -> None:
        self.steps += 1

    def zero_grad(self) -> None:
        pass


def _manifest(root: Path) -> None:
    image = torch.zeros(3, 8, 8)
    image[:, :, :4] = 1
    for name in ("a.ppm", "b.ppm", "c.ppm"):
        write_ppm(root / name, image)
    rows = [
        {
            "image": "a.ppm",
            "width": 8,
            "height": 8,
            "sha256": "hash-a",
            "source": "airport-ground-operations",
            "sequence_id": "seq-a",
            "split": "train",
            "detection_supervision": "available",
            "detection_boxes": [{"classId": 0, "className": "aircraft", "cx": 0.5, "cy": 0.5, "width": 0.5, "height": 0.5}],
            "segmentation_supervision": "absent",
        },
        {
            "image": "b.ppm",
            "width": 8,
            "height": 8,
            "sha256": "hash-b",
            "source": "airport-ground-operations",
            "sequence_id": "seq-b",
            "split": "train",
            "detection_supervision": "available",
            "detection_boxes": None,
            "segmentation_supervision": "absent",
        },
        {
            "image": "c.ppm",
            "width": 8,
            "height": 8,
            "sha256": "hash-c",
            "source": "airport-ground-operations",
            "sequence_id": "seq-c",
            "split": "train",
            "segmentation_supervision": "absent",
        },
    ]
    (root / "manifest.json").write_text(json.dumps({"samples": rows}), encoding="utf-8")


def test_synthetic_manifest_and_run_plan(tmp_path: Path) -> None:
    _manifest(tmp_path)
    dataset = AirportVisionDataset(tmp_path / "manifest.json", "train", resolution=64)
    assert len(dataset) == 3
    supervised, empty, missing = (dataset[index] for index in range(3))
    assert supervised.availability.detection and supervised.boxes.shape[0] == 1
    assert int(supervised.labels[0]) == 0
    assert empty.availability.detection and empty.boxes.shape[0] == 0
    assert missing.availability.detection is False
    loader = build_loader(dataset, batch_size=2, workers=0)
    batch = next(iter(loader))
    assert batch["images"].shape[0] == 2
    assert [flag.detection for flag in batch["availability"]] == [True, True]
    try:
        AirportVisionDataset(tmp_path / "manifest.json", "test", purpose="train")
    except ValueError:
        pass
    else:
        raise AssertionError("The test split was opened for training.")
    records = [type("Row", (), {"detection": "available", "segmentation": "missing", "temporal": "missing"})()]
    assert stage_support(records, "A")["available"] is True
    assert stage_support(records, "B")["available"] is False
    assert stage_support(records, "E")["available"] is False
    plan = build_run_plan(
        Namespace(profile="base", stage="A", manifest=None, resolution=640, batch_size=2, accumulation=2, learning_rate=1e-4, weight_decay=0.05, max_updates=10, validate_every=0, output_dir="runs", amp="off"),
        authorized=True,
    )
    assert plan["execute"] is False
    assert plan["effective_batch_size"] == 4
    assert plan["rgb_parameters"] == 14358116
    assert plan["memory_estimate"]["measured"] is False
    assert plan["authorization"] is True
    assert main(["--plan"]) == 0


def test_mock_training_loop_does_not_use_adamw() -> None:
    optimizer = _Recorder()
    batches = [
        {"valid_samples": 0, "finite": True},
        {"valid_samples": 1, "finite": False},
        {"valid_samples": 1, "finite": True},
        {"valid_samples": 1, "finite": True},
    ]

    def loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        if not batch.get("finite", True):
            return torch.tensor(float("inf"))
        return model.weight * 1.0

    result = execute_training(
        TrainConfig(stage="A", manifest="synthetic-manifest", accumulation=2, epochs=1, max_updates=5, workers=0),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: optimizer,
            build_loader=lambda _dataset, _config: batches,
            loss_fn=loss_fn,
        ),
    )
    assert optimizer.steps == 1
    assert result.updates == 1
    assert result.skipped == 2
    assert result.scheduler_steps == 1
    held = execute_training(
        TrainConfig(stage="A", manifest="synthetic-manifest", accumulation=2, epochs=1, max_updates=5),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda _dataset, _config: [{"valid_samples": 1, "finite": True}],
            loss_fn=loss_fn,
        ),
    )
    assert held.updates == 0 and held.scheduler_steps == 0


def test_checkpoint_lifecycle_and_inference(tmp_path: Path) -> None:
    detector = AirportVisionNetV1(toy_config())
    path = tmp_path / "initialized.pt"
    save_research_checkpoint(
        path,
        detector.state_dict(),
        readiness="initialized",
        profile="toy",
        stage="A",
        config=detector.config.to_dict(),
        dataset_fingerprint="synthetic",
        class_mapping_version="airportvision-ontology-0.5.0",
        git_commit="test",
        rng_state=capture_rng_state(),
    )
    assert readiness_allowed("trained-unvalidated", {}) is False
    assert readiness_allowed("initialized", {}) is True
    report = assert_state_shapes(detector.state_dict(), detector.state_dict())
    assert report["missing"] == []
    broken = {"weight": torch.zeros(3)}
    try:
        assert_state_shapes(broken, {"weight": torch.zeros(4)})
    except ValueError:
        pass
    else:
        raise AssertionError("A shape mismatch was accepted.")
    write_reference(tmp_path, "last", path, "initialized")
    assert json.loads((tmp_path / "last.json").read_text(encoding="utf-8"))["trained"] is False
    predictor = ResearchPredictor.from_checkpoint(path, detector)
    withheld = predictor.predict(torch.rand(1, 3, 64, 64))
    assert withheld["detections"] is None and withheld["executed_forward"] is False and predictor.forward_calls == 0
    diagnostic = ResearchPredictor(detector, "initialized").predict_diagnostic(torch.rand(1, 3, 64, 64))
    assert diagnostic["provenance"] == "synthetic-diagnostic"
    assert diagnostic["validated"] is False
    assert diagnostic["executed_forward"] is True


def test_tracking_geometry_runtime_and_events() -> None:
    left = torch.tensor([0.0, 0.0, 4.0, 4.0])
    right = torch.tensor([10.0, 0.0, 14.0, 4.0])
    first_h = [{"id": "left", "label": "aircraft", "box": left}, {"id": "right", "label": "tug", "box": right}]
    second_h = [{"id": "right", "label": "tug", "box": right}, {"id": "left", "label": "aircraft", "box": left}]
    first_t = [{"id": "g-left", "label": "aircraft", "box": left}, {"id": "g-right", "label": "tug", "box": right}]
    second_t = [{"id": "g-right", "label": "tug", "box": right}, {"id": "g-left", "label": "aircraft", "box": left}]
    assert tracking_scores([first_h, second_h], [first_t, second_t])["id_switches"] == 0
    far = [{"id": "other", "label": "aircraft", "box": torch.tensor([30.0, 30.0, 34.0, 34.0])}]
    assert tracking_scores([far], [[{"id": "g-left", "label": "aircraft", "box": left}]])["missed"] == 1
    repeated = event_scores(
        [{"type": "zone_entry", "timestamp": 1.0, "object_id": 1}, {"type": "zone_entry", "timestamp": 9.0, "object_id": 1}],
        [{"type": "zone_entry", "timestamp": 1.1, "object_id": 1}, {"type": "zone_entry", "timestamp": 9.2, "object_id": 1}],
    )
    assert repeated["matched"] == 2
    box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    empty = detection_scores([{"labels": [], "scores": [], "boxes": []}], [{"labels": ["aircraft"], "boxes": [box], "source": "synthetic"}])
    assert empty["ap50"] == 0.0
    ignored = detection_scores(
        [{"labels": ["aircraft"], "scores": [0.9], "boxes": [box]}],
        [{"labels": [], "boxes": [], "ignore": [box], "source": "synthetic", "supervision": "available"}],
    )
    assert ignored["false_positives_per_image"] == 0.0
    missing = detection_scores(
        [{"labels": ["aircraft"], "scores": [0.9], "boxes": [box]}],
        [{"supervision": "missing", "labels": [], "boxes": []}],
    )
    assert missing["ap50"] is None
    runtime = VideoRuntime()
    occupied = runtime.step(
        None,
        0.0,
        mode=OperatingMode.FULL,
        external=[ExternalDetection(1, "tug", 0.4, (2, 2, 8, 8))],
    )
    tug_index = next(index for index, (_canonical, name) in enumerate(DETECTION_CLASSES) if name == "tug")
    assert runtime.streams["default"].tracker.tracks[0].label == tug_index
    assert occupied.tracks[0]["className"] == "tug"
    runtime.step(None, 1.0, mode=OperatingMode.FULL, stream_id="default", external=[])
    assert runtime.streams["default"].tracker.tracks[0].label == tug_index

    class _Memory:
        def __init__(self) -> None:
            self.cleared: list[str | None] = []

        def reset(self, stream_id: str | None = None) -> None:
            self.cleared.append(stream_id)

    class _Bundle:
        temporal = _Memory()

    isolated = VideoRuntime(model=_Bundle(), max_streams=1)
    isolated.step(torch.zeros(3, 8, 8), 0.0, mode=OperatingMode.CLASSICAL, stream_id="alpha", camera_mode="stationary")
    isolated.step(torch.zeros(3, 8, 8), 1.0, mode=OperatingMode.CLASSICAL, stream_id="beta", camera_mode="stationary")
    assert _Bundle.temporal.cleared == ["alpha"]
    assert "alpha" not in isolated.streams and "beta" in isolated.streams
