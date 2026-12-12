"""Campaign-gate checks. The optimizer is a recorder. No airport image is scored."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.research.airportvisionnet.v1.campaign import campaign_bounds
from app.research.airportvisionnet.v1.checkpoints import save_research_checkpoint
from app.research.airportvisionnet.v1.dataset import AirportVisionDataset, write_ppm
from app.research.airportvisionnet.v1.evaluation import detection_scores, detection_scores_reference
from app.research.airportvisionnet.v1.optimization import EarlyStop, grad_multiplier
from app.research.airportvisionnet.v1.sampling import AugmentPolicy, EpochShuffleSampler, resolve_augment
from app.research.airportvisionnet.v1.trainer import TrainConfig, TrainFactories, execute_training


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))


class _Recorder:
    def __init__(self) -> None:
        self.steps = 0
        self.param_groups = [{"lr": 0.0}]
        self.state = {}

    def step(self) -> None:
        self.steps += 1

    def zero_grad(self) -> None:
        if self.param_groups and hasattr(self, "target"):
            return None
        return None

    def state_dict(self) -> dict:
        return {"steps": self.steps}

    def load_state_dict(self, state: dict) -> None:
        self.state = state


class _Rows(Dataset):
    def __init__(self, count: int = 6) -> None:
        self.epoch = 0
        self.cursor = 0
        self.count = count

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_cursor(self, cursor: int) -> None:
        self.cursor = int(cursor)

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> int:
        return int(index)


def _collate(batch: list[int]) -> dict:
    return {"valid_samples": 1, "finite": True, "indices": list(batch)}


def _loader(dataset: _Rows, config: TrainConfig) -> DataLoader:
    return DataLoader(dataset, batch_size=1, sampler=EpochShuffleSampler(dataset, config.seed), collate_fn=_collate)


def test_unsupervised_skip_keeps_the_open_window() -> None:
    weight = nn.Parameter(torch.tensor(1.0))

    class _Module(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = weight

    seen: list[float] = []

    class _Opt:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 0.1}]

        def step(self) -> None:
            seen.append(float(weight.grad))

        def zero_grad(self) -> None:
            if weight.grad is not None:
                weight.grad = None

    result = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=2, max_updates=2, epochs=1),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: _Module(),
            build_optimizer=lambda _model, _config: _Opt(),
            build_loader=lambda _dataset, _config: [
                {"valid_samples": 1, "finite": True},
                {"valid_samples": 0, "finite": True},
                {"valid_samples": 1, "finite": True},
            ],
            loss_fn=lambda model, _batch: model.weight * 1.0,
        ),
    )
    assert result.updates == 1 and result.skipped == 1
    assert abs(seen[0] - 1.0) < 1.0e-5
    assert grad_multiplier(8, 1) == 8.0
    assert grad_multiplier(8, 8) == 1.0


def test_partial_window_is_rescaled_to_the_samples_it_contains() -> None:
    weight = nn.Parameter(torch.tensor(1.0))

    class _Module(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = weight

    seen: list[float] = []

    class _Opt:
        def __init__(self) -> None:
            self.param_groups = [{"lr": 0.1}]

        def step(self) -> None:
            seen.append(float(weight.grad))

        def zero_grad(self) -> None:
            if weight.grad is not None:
                weight.grad = None

    result = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=4, max_updates=2, epochs=1),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: _Module(),
            build_optimizer=lambda _model, _config: _Opt(),
            build_loader=lambda _dataset, _config: [{"valid_samples": 1, "finite": True}, {"valid_samples": 1, "finite": True}],
            loss_fn=lambda model, _batch: model.weight * 1.0,
        ),
    )
    assert result.updates == 1
    assert abs(seen[0] - 1.0) < 1.0e-5


def test_early_stop_persists_and_resume_matches_the_uninterrupted_order(tmp_path: Path) -> None:
    stopper = EarlyStop(patience=2, min_delta=0.01)
    assert stopper.observe(0.40, 1) is False
    assert stopper.observe(0.50, 2) is False
    assert stopper.observe(0.50, 3) is False
    assert stopper.observe(0.50, 4) is True
    restored = EarlyStop()
    restored.load_state_dict(stopper.state_dict())
    assert restored.stopped is True and restored.best_update == 2
    scores = iter([0.2, 0.3, 0.3, 0.3])

    def validate(_model, _payload):
        return next(scores)

    stopped = execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=8, epochs=1, validate_every=1, early_stop_patience=2, early_stop_min_delta=0.01),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: object(),
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=lambda _dataset, _config: [{"valid_samples": 1, "finite": True} for _ in range(8)],
            loss_fn=lambda model, _batch: model.weight,
            validate_fn=validate,
        ),
    )
    assert stopped.stopped_early is True and stopped.updates == 4

    uninterrupted: list[int] = []

    def watch(_model, batch):
        uninterrupted.extend(batch["indices"])
        return _model.weight

    rows = _Rows(6)
    execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=4, epochs=1, seed=4101),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: rows,
            build_model=lambda _config: _Tiny(),
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=_loader,
            loss_fn=watch,
        ),
    )
    first: list[int] = []
    path = tmp_path / "cursor.pt"

    def capture(model, batch):
        first.extend(batch["indices"])
        return model.weight

    def save(payload: dict) -> None:
        if int(payload["updates"]) != 2:
            return
        save_research_checkpoint(
            path,
            payload["model"].state_dict(),
            readiness="initialized",
            profile="readiness-toy",
            stage="A",
            config={"name": "readiness-toy"},
            dataset_fingerprint="synthetic",
            class_mapping_version="airportvision-ontology-0.5.0",
            git_commit="test",
            updates=int(payload["updates"]),
            epochs_completed=int(payload["epochs_completed"]),
            boundary=str(payload["boundary"]),
            sampler_state={"cursor": int(payload["cursor"]), "seed": 4101, "epoch": 0},
            early_stop=payload["early_stop"],
        )

    model = _Tiny()
    model.config = type("Config", (), {"name": "readiness-toy"})()
    execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=2, epochs=1, seed=4101, checkpoint_every=1),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: _Rows(6),
            build_model=lambda _config: model,
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=_loader,
            loss_fn=capture,
            checkpoint_fn=save,
        ),
    )
    resumed_rows: list[int] = []
    fresh = _Tiny()
    fresh.config = type("Config", (), {"name": "readiness-toy"})()
    execute_training(
        TrainConfig(stage="A", manifest="synthetic", accumulation=1, max_updates=4, epochs=1, seed=4101, resume_checkpoint=str(path)),
        authorized=True,
        factories=TrainFactories(
            open_dataset=lambda _config: _Rows(6),
            build_model=lambda _config: fresh,
            build_optimizer=lambda _model, _config: _Recorder(),
            build_loader=_loader,
            loss_fn=lambda _model, batch: resumed_rows.extend(batch["indices"]) or _model.weight,
        ),
    )
    assert first + resumed_rows == uninterrupted
    assert first != resumed_rows
    policy = AugmentPolicy(0.5)
    assert resolve_augment(policy, 4, 2, 4101).horizontal_flip == resolve_augment(policy, 4, 2, 4101).horizontal_flip


def test_synthetic_metrics_and_deterministic_validation(tmp_path: Path) -> None:
    small = torch.tensor([0.0, 0.0, 10.0, 10.0])
    medium = torch.tensor([0.0, 0.0, 40.0, 40.0])
    large = torch.tensor([0.0, 0.0, 100.0, 100.0])
    scores = detection_scores(
        [
            {"labels": ["aircraft"], "scores": [0.9], "boxes": [small]},
            {"labels": ["aircraft"], "scores": [0.8], "boxes": [medium]},
            {"labels": ["aircraft"], "scores": [0.7], "boxes": [large]},
        ],
        [
            {"labels": ["aircraft"], "boxes": [small], "source": "airport-ground-operations", "supervision": "available"},
            {"labels": ["aircraft"], "boxes": [medium], "source": "diploma-2", "supervision": "available"},
            {"labels": [], "boxes": [], "ignore": [large], "source": "aircraft-turnaround", "supervision": "available"},
        ],
    )
    assert scores["ap50"] == 1.0
    assert scores["ap50_95"] == 1.0
    assert scores["false_positives_per_image"] == 0.0
    assert scores["sizes"]["small"] == 1.0
    assert scores["sizes"]["medium"] == 1.0
    assert scores["per_source"]["airport-ground-operations"] == 1.0
    assert scores["per_source"]["diploma-2"] == 1.0
    points = scores["precision_recall"][0]["points"]
    assert points[0]["precision"] == 1.0 and points[-1]["recall"] == 1.0
    assert scores["confidence_floor"] is None
    stacked = detection_scores(
        [{"labels": ["aircraft"], "scores": [0.9], "boxes": small.view(1, 4)}],
        [{"labels": ["aircraft"], "boxes": small.view(1, 4), "source": "airport-ground-operations", "supervision": "available"}],
    )
    assert stacked["ap50"] == 1.0
    write_ppm(tmp_path / "a.ppm", torch.zeros(3, 8, 8))
    manifest = {
        "samples": [
            {
                "image": "a.ppm",
                "width": 8,
                "height": 8,
                "sha256": "a",
                "source": "airport-ground-operations",
                "sequence_id": "seq",
                "split": "train",
                "detection_supervision": "available",
                "detection_boxes": [{"classId": 0, "className": "aircraft", "cx": 0.5, "cy": 0.5, "width": 0.25, "height": 0.25}],
                "segmentation_supervision": "absent",
            }
        ]
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    dataset = AirportVisionDataset(path, "train", resolution=32, purpose="evaluate", augment_policy=AugmentPolicy(1.0))
    first = dataset[0]
    second = dataset[0]
    assert torch.equal(first.image, second.image)
    assert torch.equal(first.boxes, second.boxes)
    assert first.coordinate_system == "canvas"
    bounds = campaign_bounds(6825)
    assert bounds["updates_per_epoch"] == 854
    assert bounds["updates_if_all_epochs_finish"] == 13664
    assert bounds["terminating_limit"] == "max_updates"
    assert bounds["completed_epochs_before_stop"] == 11
    assert bounds["updates_into_the_last_epoch"] == 606
    assert bounds["validation_checks_at_the_update_cap"] == 10


def _close(left: dict, right: dict) -> None:
    for key in ("ap50", "ap50_95", "false_positives_per_image", "precision_at_recall_50"):
        if left[key] is None or right[key] is None:
            assert left[key] is None and right[key] is None
        else:
            assert abs(float(left[key]) - float(right[key])) < 1e-9
    assert left["per_class"] == right["per_class"]
    assert left["per_source"] == right["per_source"]
    assert left["sizes"] == right["sizes"]
    assert left["precision_recall"] == right["precision_recall"]
    assert left["candidates_retained"] == right["candidates_retained"]


def test_vectorized_detection_scores_match_the_reference() -> None:
    """The fast scorer keeps greedy matching, ignore handling, ties, and empty images."""
    torch.manual_seed(4101)
    predictions = []
    truths = []
    predictions.append(
        {
            "labels": ["aircraft", "aircraft"],
            "scores": [0.4, 0.4],
            "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]]),
        }
    )
    truths.append(
        {
            "labels": ["aircraft"],
            "boxes": [torch.tensor([0.0, 0.0, 10.0, 10.0])],
            "source": "diploma-2",
            "supervision": "available",
        }
    )
    ignore = torch.tensor([50.0, 50.0, 80.0, 80.0])
    predictions.append(
        {
            "labels": ["tug", "tug"],
            "scores": [0.9, 0.2],
            "boxes": [torch.tensor([50.0, 50.0, 70.0, 70.0]), torch.tensor([0.0, 0.0, 8.0, 8.0])],
        }
    )
    truths.append(
        {
            "labels": ["tug"],
            "boxes": [torch.tensor([0.0, 0.0, 8.0, 8.0])],
            "ignore": [ignore],
            "source": "airport-ground-operations",
            "supervision": "available",
        }
    )
    predictions.append({"labels": [], "scores": [], "boxes": torch.zeros((0, 4))})
    truths.append({"labels": [], "boxes": [], "source": "aircraft-turnaround", "supervision": "available"})
    predictions.append({"labels": ["aircraft"], "scores": [0.99], "boxes": torch.tensor([[0.0, 0.0, 4.0, 4.0]])})
    truths.append({"labels": [], "boxes": [], "source": "diploma-2", "supervision": "missing"})
    predictions.append({"labels": [], "scores": [], "boxes": torch.zeros((0, 4))})
    truths.append(
        {
            "labels": ["aircraft"],
            "boxes": [torch.tensor([0.0, 0.0, 40.0, 40.0])],
            "source": "diploma-2",
            "supervision": "available",
        }
    )
    for _image in range(6):
        pred_boxes = torch.rand(24, 4) * 80
        pred_boxes[:, 2:] = pred_boxes[:, :2] + torch.rand(24, 2) * 20 + 1
        gt_boxes = torch.rand(3, 4) * 60
        gt_boxes[:, 2:] = gt_boxes[:, :2] + 12
        predictions.append(
            {
                "labels": [str(int(item)) for item in torch.randint(0, 3, (24,))],
                "scores": torch.rand(24).tolist(),
                "boxes": pred_boxes,
            }
        )
        truths.append(
            {
                "labels": [str(int(item)) for item in torch.randint(0, 3, (3,))],
                "boxes": gt_boxes,
                "ignore": [torch.tensor([70.0, 70.0, 90.0, 90.0])],
                "source": "diploma-2",
                "supervision": "available",
            }
        )
    reference = detection_scores_reference(predictions, truths)
    fast = detection_scores(predictions, truths)
    _close(fast, reference)
