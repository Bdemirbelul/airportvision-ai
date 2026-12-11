"""Preflight, fingerprint, resume, and scaler contracts. No optimizer and no airport image."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.v1.checkpoints import capture_rng_state, restore_rng_state, save_research_checkpoint
from app.research.airportvisionnet.v1.dataset import AirportVisionDataset, build_loader, write_ppm
from app.research.airportvisionnet.v1.fingerprint import content_fingerprint
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.preflight import run_preflight
from app.research.airportvisionnet.v1.sampling import AugmentPolicy
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training
from app.research.airportvisionnet.v1.validation import run_loader_validation, run_validation, select_best


class _Weight(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class _Recorder:
    def __init__(self) -> None:
        self.steps = 0
        self.param_groups = [{"lr": 0.1}]

    def step(self) -> None:
        self.steps += 1

    def zero_grad(self) -> None:
        return None


class _Scale:
    def __init__(self, *, skip: bool) -> None:
        self.skip = skip
        self.value = 65536.0
        self.unscaled = False

    def scale(self, loss: torch.Tensor) -> torch.Tensor:
        return loss

    def unscale_(self, _optimizer: object) -> None:
        self.unscaled = True

    def get_scale(self) -> float:
        return self.value

    def step(self, optimizer: object):
        if not self.skip:
            optimizer.step()
        return None

    def update(self) -> None:
        if self.skip:
            self.value *= 0.5

    def state_dict(self) -> dict[str, float]:
        return {"scale": self.value}

    def load_state_dict(self, state: dict[str, float]) -> None:
        self.value = float(state["scale"])


def _factories(optimizer: object, batches: list[dict], scaler: object | None = None, validate=None) -> TrainFactories:
    def loss_fn(model: nn.Module, batch: dict) -> torch.Tensor:
        if not batch.get("finite", True):
            return torch.tensor(float("inf"))
        return model.weight * 1.0

    return TrainFactories(
        open_dataset=lambda _config: object(),
        build_model=lambda _config: _Weight(),
        build_optimizer=lambda _model, _config: optimizer,
        build_loader=lambda _dataset, _config: batches,
        loss_fn=loss_fn,
        validate_fn=validate,
        scaler=scaler,
    )


def _manifest(root: Path, rows: list[dict]) -> Path:
    image = torch.zeros(3, 8, 8)
    write_ppm(root / "a.ppm", image)
    path = root / "manifest.json"
    path.write_text(json.dumps({"samples": rows}), encoding="utf-8")
    return path


def _row(**extra: object) -> dict:
    base = {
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
    }
    base.update(extra)
    return base


def test_fingerprint_changes_when_the_manifest_changes() -> None:
    first = {"samples": [_row()]}
    second = {"samples": [_row(detection_boxes=[{"classId": 5, "className": "tug", "cx": 0.5, "cy": 0.5, "width": 0.2, "height": 0.2}])]}
    assert content_fingerprint(first) == content_fingerprint({"samples": [_row()]})
    assert content_fingerprint(first) != content_fingerprint(second)


def test_scaler_none_is_not_treated_as_overflow() -> None:
    kept = _Scale(skip=False)
    recorder = _Recorder()
    ran = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=1),
        authorized=True,
        factories=_factories(recorder, [{"valid_samples": 1, "finite": True}], kept),
    )
    assert kept.unscaled and recorder.steps == 1 and ran.updates == 1 and ran.scheduler_steps == 1
    skipped_optimizer = _Recorder()
    overflow = _Scale(skip=True)
    skipped = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=1),
        authorized=True,
        factories=_factories(skipped_optimizer, [{"valid_samples": 1, "finite": True}], overflow),
    )
    assert skipped_optimizer.steps == 0 and skipped.updates == 0 and skipped.scheduler_steps == 0
    assert overflow.value == 32768.0


def test_stage_supervision_ignores_other_tasks() -> None:
    recorder = _Recorder()
    result = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=2),
        authorized=True,
        factories=_factories(
            recorder,
            [
                {"availability": [TaskAvailability(False, True, False)], "finite": True},
                {"availability": [TaskAvailability(True, False, False)], "finite": True},
            ],
        ),
    )
    assert recorder.steps == 1 and result.updates == 1 and result.skipped == 1


def test_rng_and_resume_round_trip(tmp_path: Path) -> None:
    torch.manual_seed(3)
    random.seed(3)
    before = capture_rng_state()
    expected_python = random.random()
    expected_torch = float(torch.rand(1))
    random.seed(9)
    torch.manual_seed(9)
    restored = restore_rng_state(before)
    assert "python" in restored and "torch" in restored
    assert random.random() == expected_python
    assert float(torch.rand(1)) == expected_torch
    module = _Weight()
    with torch.no_grad():
        module.weight.fill_(0.25)
    path = tmp_path / "initialized.pt"
    save_research_checkpoint(
        path,
        module.state_dict(),
        readiness="initialized",
        profile="resume-toy",
        stage="A",
        config={"name": "resume-toy"},
        dataset_fingerprint="synthetic",
        class_mapping_version="airportvision-ontology-0.5.0",
        git_commit="test",
        updates=4,
        epoch=2,
        epochs_completed=1,
        rng_state=before,
        optimizer_state={"state": {}},
        scheduler_state={"steps": 4, "policy": "warmup-cosine"},
        amp_state={"scale": 1024.0},
        boundary="epoch-end",
        sampler_state={"seed": 4101, "epoch": 1, "cursor": None},
    )
    stamp = path.stat().st_mtime_ns
    fresh = _Weight()
    fresh.config = type("Config", (), {"name": "resume-toy"})()
    scaler = _Scale(skip=False)
    loaded = _Recorder()
    loaded.load_state_dict = lambda state: setattr(loaded, "loaded", state)  # type: ignore[method-assign]

    class _Opt(_Recorder):
        def load_state_dict(self, state: dict) -> None:
            self.loaded = state

    optimizer = _Opt()
    execute_training(
        TrainConfig(stage="A", manifest="synthetic", max_updates=4, epochs=2, resume_checkpoint=str(path), profile="base"),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: fresh,
            build_optimizer=lambda _model, _config: optimizer,
            build_loader=lambda _dataset, _config: [],
            loss_fn=lambda _model, _batch: fresh.weight,
            scaler=scaler,
        ),
    )
    assert float(fresh.weight.detach()) == 0.25
    assert optimizer.loaded == {"state": {}}
    assert scaler.value == 1024.0
    assert path.stat().st_mtime_ns == stamp
    assert optimizer.steps == 0


def test_preflight_rejects_empty_missing_and_mapping(tmp_path: Path) -> None:
    image = torch.zeros(3, 8, 8)
    write_ppm(tmp_path / "a.ppm", image)
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"samples": [_row(split="val")]}), encoding="utf-8")
    report = run_preflight(empty, "A", output_dir=str(tmp_path / "out"))
    assert report["accepted"] is False and report["training_authorized"] is False
    assert report["dataset"]["samples"] == 0
    missing = tmp_path / "missing.json"
    missing.write_text(json.dumps({"samples": [_row(image="gone.jpg")]}), encoding="utf-8")
    refused = run_preflight(missing, "A", output_dir=str(tmp_path / "out"))
    assert refused["accepted"] is False and refused["dataset"]["missing_files"] == 1
    mapped = tmp_path / "mapped.json"
    mapped.write_text(json.dumps({"ontology_version": "other", "samples": [_row()]}), encoding="utf-8")
    mismatch = run_preflight(mapped, "A", output_dir=str(tmp_path / "out"))
    assert mismatch["accepted"] is False and "Class mapping" in str(mismatch["reason"])


def test_validation_restores_mode_and_selects_the_best_score(tmp_path: Path) -> None:
    module = _Weight()
    module.train()
    box = torch.tensor([0.0, 0.0, 4.0, 4.0])
    report = run_validation(
        module,
        [
            {
                "predictions": [{"labels": ["aircraft"], "scores": [0.9], "boxes": [box]}],
                "truths": [{"labels": ["aircraft"], "boxes": [box], "source": "synthetic", "supervision": "available"}],
            }
        ],
        stage="A",
    )
    assert module.training is True
    assert report["metric"] == "ap50" and report["value"] == 1.0
    assert select_best(None, 0.2) is True
    assert select_best(0.4, 0.2) is False
    assert select_best(0.4, None) is False
    seen: dict[str, bool] = {}

    def predict(module, batch):
        seen["eval"] = module.training is False
        seen["inference"] = not torch.is_grad_enabled()
        return batch

    module.train()
    loaded = run_loader_validation(
        module,
        [
            {
                "predictions": [{"labels": ["aircraft"], "scores": [0.9], "boxes": [box]}],
                "truths": [{"labels": ["aircraft"], "boxes": [box], "source": "synthetic", "supervision": "available"}],
            }
        ],
        stage="A",
        predict=predict,
        report_path=tmp_path / "val.json",
    )
    assert seen == {"eval": True, "inference": True}
    assert module.training is True
    assert loaded["value"] == 1.0
    assert json.loads((tmp_path / "val.json").read_text(encoding="utf-8"))["metric"] == "ap50"


def test_epoch_shuffle_and_sequence_order(tmp_path: Path) -> None:
    write_ppm(tmp_path / "a.ppm", torch.zeros(3, 8, 8))
    rows = [
        _row(sha256="b", sequence_id="seq", frame_index=1, timestamp=2.0, sample_id="b"),
        _row(sha256="a", sequence_id="seq", frame_index=0, timestamp=1.0, sample_id="a"),
    ]
    path = _manifest(tmp_path, rows)
    ordered = AirportVisionDataset(path, "train", resolution=32, preserve_sequences=True)
    sequence_loader = build_loader(ordered, batch_size=2, sampler="sequence", seed=1)
    batch = next(iter(sequence_loader))
    assert batch["hashes"] == ["a", "b"]
    flipped = AirportVisionDataset(path, "train", resolution=32, augment_policy=AugmentPolicy(1.0), seed=1)
    sample = flipped[0]
    assert sample.coordinate_system == "canvas-augmented"
    plain = AirportVisionDataset(path, "train", resolution=32)
    assert plain[0].coordinate_system == "canvas"
