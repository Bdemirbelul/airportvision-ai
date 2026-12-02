"""Segmentation training entry points.

The AVSS export stays blocked until its header allows training. Smoke runs use a
synthetic dataset created in a temporary directory and are not AVSS scores.
"""

from __future__ import annotations

import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from app.research.segmentation import IGNORE_INDEX
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.io import write_image


@dataclass
class TrainConfig:
    experiment: str
    seed: int = 4101
    epochs: int = 40
    patience: int = 8
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    optimizer_name: str = "adam"
    image_size: int = 0
    amp: bool = True
    ignore_index: int = IGNORE_INDEX
    num_classes: int = 20
    pretrained: bool = False
    dataset: str | None = None
    dice: bool = True
    class_weighted: bool = False
    balanced_sampling: bool = False
    boundary_loss: bool = False
    score_test: bool = True
    class_statistics: str | None = None

    @classmethod
    def from_json(cls, path: Path) -> "TrainConfig":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            experiment=str(payload["experiment"]),
            seed=int(payload.get("seed", 4101)),
            epochs=int(payload.get("epochs", 40)),
            patience=int(payload.get("patience", 8)),
            batch_size=int(payload.get("batchSize", 4)),
            learning_rate=float(payload.get("learningRate", 1e-4)),
            weight_decay=float(payload.get("weightDecay", 0.01)),
            optimizer_name=str(payload.get("optimizer", "adam")),
            image_size=int(payload.get("imageSize", 0)),
            amp=bool(payload.get("amp", True)),
            ignore_index=int(payload.get("ignoreIndex", IGNORE_INDEX)),
            num_classes=int(payload.get("numClasses", 20)),
            pretrained=bool(payload.get("pretrained", False)),
            dataset=payload.get("dataset"),
            dice=bool(payload.get("dice", True)),
            class_weighted=bool(payload.get("classWeighted", False)),
            balanced_sampling=bool(payload.get("balancedSampling", False)),
            boundary_loss=bool(payload.get("boundaryLoss", False)),
            score_test=bool(payload.get("scoreTest", True)),
            class_statistics=payload.get("classStatistics"),
        )


def gpu_status() -> dict[str, object]:
    available = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if available else None
    return {"cudaAvailable": available, "deviceCount": torch.cuda.device_count() if available else 0, "deviceName": name}


def gpu_preflight(
    *,
    batch_size: int = 4,
    height: int = 1080,
    width: int = 1920,
    num_classes: int = 20,
) -> dict[str, object]:
    """One synthetic AirportVision-Seg step. This does not read AVSS or report accuracy."""

    info = gpu_status()
    report: dict[str, object] = {
        **info,
        "status": "NO_CUDA" if not info["cudaAvailable"] else "PENDING",
        "trainingStarted": False,
        "avssTraining": False,
        "benchmarkClaimed": False,
        "measuredAccuracy": None,
        "probe": {
            "experiment": "avseg",
            "batchSize": batch_size,
            "height": height,
            "width": width,
            "numClasses": num_classes,
            "amp": True,
        },
    }
    if not info["cudaAvailable"]:
        return report
    free, total = torch.cuda.mem_get_info()
    report["totalBytes"] = int(total)
    report["freeBytes"] = int(free)
    model = AirportVisionSeg(num_classes).to("cuda")
    images = torch.zeros(batch_size, 3, height, width, device="cuda")
    labels = torch.full((batch_size, height, width), IGNORE_INDEX, dtype=torch.long, device="cuda")
    labels[:, 8:24, 8:24] = 1
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(enabled=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=True):
            loss = segmentation_loss(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        report["status"] = "PASS"
        report["fit"] = True
        report["peakAllocatedBytes"] = int(torch.cuda.max_memory_allocated())
    except torch.cuda.OutOfMemoryError:
        report["status"] = "OOM"
        report["fit"] = False
        report["peakAllocatedBytes"] = int(torch.cuda.max_memory_allocated())
    finally:
        del optimizer, scaler, images, labels, model
        torch.cuda.empty_cache()
    return report


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class AirportVisionSeg(nn.Module):
    """A small encoder-decoder. It is not a pretrained segmentation network."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU())
        self.enc3 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU())
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.up0 = nn.ConvTranspose2d(16, 16, 2, stride=2)
        self.head = nn.Conv2d(16, num_classes, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        first = self.enc1(images)
        second = self.enc2(first)
        third = self.enc3(second)
        decoded = self.up2(third)
        decoded = self.up1(self._align(decoded, second) + second)
        decoded = self.up0(self._align(decoded, first) + first)
        logits = self.head(decoded)
        return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)

    @staticmethod
    def _align(decoded: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if decoded.shape[-2:] == skip.shape[-2:]:
            return decoded
        return F.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)


def build_model(experiment: str, num_classes: int, *, pretrained: bool) -> nn.Module:
    if experiment == "avseg-v2":
        if pretrained:
            raise SegmentationDataError("AirportVision-Seg v2 has no pretrained checkpoint. pretrained must be false.")
        from app.research.segmentation.avseg_v2 import AirportVisionSegV2

        return AirportVisionSegV2(num_classes)
    if experiment in {"avseg", "avseg-boundary"}:
        if pretrained:
            raise SegmentationDataError("AirportVision-Seg has no pretrained checkpoint. pretrained must be false.")
        return AirportVisionSeg(num_classes)
    if experiment != "baseline":
        raise SegmentationDataError(f"Unknown experiment {experiment}.")
    from torchvision.models.segmentation import fcn_resnet50

    backbone = None
    if pretrained:
        from torchvision.models import ResNet50_Weights

        backbone = ResNet50_Weights.DEFAULT
    return fcn_resnet50(weights=None, weights_backbone=backbone, num_classes=num_classes, aux_loss=False)


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    ignore_index: int = IGNORE_INDEX,
    boundary: bool = False,
    class_weights: torch.Tensor | None = None,
    dice: bool = True,
) -> torch.Tensor:
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    per_pixel = F.cross_entropy(
        logits,
        target,
        weight=class_weights,
        ignore_index=ignore_index,
        reduction="none",
    )
    if boundary:
        weight = 1.0 + 3.0 * _boundary(target, ignore_index).float()
        ce_loss = (per_pixel * weight)[valid].mean()
    else:
        ce_loss = per_pixel[valid].mean()
    if not dice:
        return ce_loss
    return ce_loss + _soft_dice(logits, target, ignore_index)


def scores(logits: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = IGNORE_INDEX) -> dict[str, float | None]:
    prediction = torch.argmax(logits, dim=1)
    valid = target != ignore_index
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    if bool(valid.any()):
        true = target[valid].reshape(-1)
        pred = prediction[valid].reshape(-1)
        keep = (true >= 0) & (true < num_classes) & (pred >= 0) & (pred < num_classes)
        pairs = true[keep] * num_classes + pred[keep]
        counts = torch.bincount(pairs, minlength=num_classes * num_classes)
        matrix = counts.reshape(num_classes, num_classes)
    intersection = matrix.diag().float()
    row = matrix.sum(dim=1).float()
    column = matrix.sum(dim=0).float()
    union = row + column - intersection
    present = union > 0
    if not bool(present.any()):
        return {"miou": None, "dice": None}
    iou = intersection[present] / union[present]
    dice = (2 * intersection[present]) / (row[present] + column[present]).clamp_min(1)
    return {"miou": float(iou.mean()), "dice": float(dice.mean())}


def train_experiment(
    config: TrainConfig,
    output: Path,
    *,
    smoke: bool = False,
    resume: Path | None = None,
    suspend_after: int | None = None,
) -> dict[str, object]:
    """Train one experiment. A blocked AVSS dataset is refused. Smoke data is synthetic."""

    if config.experiment not in {"baseline", "avseg", "avseg-boundary", "avseg-v2"}:
        raise SegmentationDataError(f"Unknown experiment {config.experiment}.")
    if resume is not None and smoke:
        raise SegmentationDataError("Smoke training cannot resume a dataset checkpoint.")
    set_seed(config.seed)
    device_info = gpu_status()
    device = torch.device("cuda" if device_info["cudaAvailable"] else "cpu")
    if smoke:
        work = _synthetic_dataset(output / "synthetic")
        dataset_dir = work
        epochs = min(config.epochs, 2)
        patience = min(config.patience, 1)
        num_classes = 3
        pretrained = False
        source = "synthetic-smoke"
    else:
        if not config.dataset:
            raise SegmentationDataError("A dataset directory is required. Smoke mode is the only path without one.")
        dataset_dir = Path(config.dataset)
        _require_training_allowed(dataset_dir)
        if config.image_size > 0:
            from app.research.segmentation.supervised import train_batched

            return train_batched(
                config,
                dataset_dir,
                output,
                device,
                device_info,
                resume=resume,
                suspend_after=suspend_after,
            )
        if resume is not None or suspend_after is not None:
            raise SegmentationDataError("Resume requires batched training with imageSize greater than 0.")
        epochs = config.epochs
        patience = config.patience
        num_classes = config.num_classes
        pretrained = config.pretrained
        source = "dataset"
    model = build_model(config.experiment, num_classes, pretrained=pretrained).to(device)
    images, labels = _load_tensors(dataset_dir, device, synthetic=source == "synthetic-smoke")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    amp_enabled = bool(config.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(enabled=amp_enabled)
    output.mkdir(parents=True, exist_ok=True)
    best_miou = None
    best_dice = None
    stale = 0
    stopped_early = False
    ran = 0
    boundary = config.experiment == "avseg-boundary" or config.boundary_loss
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            loss = segmentation_loss(
                _forward(model, images),
                labels,
                ignore_index=config.ignore_index,
                boundary=boundary,
                dice=config.dice,
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        model.eval()
        with torch.no_grad():
            metric = scores(_forward(model, images), labels, num_classes, config.ignore_index)
        ran = epoch + 1
        value = metric["miou"] if metric["miou"] is not None else -1.0
        improved = best_miou is None or value > best_miou
        if improved:
            best_miou = value
            best_dice = metric["dice"]
            stale = 0
            _save(output / "best.pt", model, config, epoch, metric)
        else:
            stale += 1
        _save(output / "last.pt", model, config, epoch, metric)
        if stale >= patience:
            stopped_early = True
            break
    return {
        "experiment": config.experiment,
        "source": source,
        "device": str(device),
        "cudaAvailable": device_info["cudaAvailable"],
        "ampEnabled": amp_enabled,
        "seed": config.seed,
        "epochsRan": ran,
        "stoppedEarly": stopped_early,
        "bestValMiou": best_miou,
        "bestValDice": best_dice,
        "ignoreIndex": config.ignore_index,
        "benchmarkClaimed": False,
        "measuredAccuracy": None,
        "statement": "Smoke metrics are not AVSS segmentation performance." if smoke else "Training finished. This value is not a published benchmark unless the evaluation protocol says so.",
    }


def _forward(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    output = model(images)
    if isinstance(output, dict):
        return output["out"]
    return output


def _boundary(target: torch.Tensor, ignore_index: int) -> torch.Tensor:
    edge = torch.zeros_like(target, dtype=torch.bool)
    shifts = ((0, 1), (1, 0), (0, -1), (-1, 0))
    for dy, dx in shifts:
        neighbor = torch.full_like(target, ignore_index)
        source_y = slice(max(0, -dy), target.shape[-2] - max(0, dy))
        source_x = slice(max(0, -dx), target.shape[-1] - max(0, dx))
        dest_y = slice(max(0, dy), target.shape[-2] - max(0, -dy))
        dest_x = slice(max(0, dx), target.shape[-1] - max(0, -dx))
        neighbor[..., dest_y, dest_x] = target[..., source_y, source_x]
        both = (target != ignore_index) & (neighbor != ignore_index)
        edge |= both & (target != neighbor)
    return edge


def _soft_dice(logits: torch.Tensor, target: torch.Tensor, ignore_index: int) -> torch.Tensor:
    valid = target != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    probabilities = torch.softmax(logits, dim=1)
    safe = target.clone()
    safe[~valid] = 0
    one_hot = F.one_hot(safe, num_classes=logits.shape[1]).permute(0, 3, 1, 2).float()
    valid_f = valid.unsqueeze(1).float()
    intersection = (probabilities * one_hot * valid_f).sum(dim=(0, 2, 3))
    denominator = ((probabilities + one_hot) * valid_f).sum(dim=(0, 2, 3))
    present = denominator > 0
    if not bool(present.any()):
        return logits.sum() * 0.0
    dice = (2 * intersection[present] + 1) / (denominator[present] + 1)
    return 1 - dice.mean()


SCHEDULE_NAME = "constant"
_RESUME_FIELDS = (
    "experiment",
    "dataset",
    "seed",
    "epochs",
    "patience",
    "requestedBatchSize",
    "imageSize",
    "optimizer",
    "learningRate",
    "weightDecay",
    "schedule",
    "amp",
    "ignoreIndex",
    "numClasses",
    "pretrained",
    "dice",
    "classWeighted",
    "balancedSampling",
    "boundaryLoss",
    "scoreTest",
    "classStatistics",
)


def build_scheduler(optimizer: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
    """Constant learning rate. The epoch counter is saved so resume does not start it over."""

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda _epoch: 1.0)


def checkpoint_config(config: TrainConfig, *, batch_size: int, amp_enabled: bool, dataset: str) -> dict[str, object]:
    return {
        "experiment": config.experiment,
        "dataset": dataset,
        "seed": config.seed,
        "epochs": config.epochs,
        "patience": config.patience,
        "batchSize": batch_size,
        "requestedBatchSize": config.batch_size,
        "imageSize": config.image_size,
        "optimizer": config.optimizer_name,
        "learningRate": config.learning_rate,
        "weightDecay": config.weight_decay,
        "schedule": SCHEDULE_NAME,
        "amp": amp_enabled,
        "ignoreIndex": config.ignore_index,
        "numClasses": config.num_classes,
        "pretrained": config.pretrained,
        "dice": config.dice,
        "classWeighted": config.class_weighted,
        "balancedSampling": config.balanced_sampling,
        "boundaryLoss": bool(config.boundary_loss or config.experiment == "avseg-boundary"),
        "scoreTest": config.score_test,
        "classStatistics": config.class_statistics,
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    metric: dict,
    *,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    config: dict[str, object],
    progress: dict[str, object],
    rng: dict[str, object],
) -> None:
    _atomic_torch_save(
        path,
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "completedEpoch": epoch + 1,
            "nextEpoch": epoch + 1,
            "metric": metric,
            "seed": config["seed"],
            "experiment": config["experiment"],
            "benchmarkClaimed": False,
            "measuredAccuracy": None,
            "resumable": True,
            "config": config,
            "progress": progress,
            "rng": rng,
        },
    )


def load_resumable_checkpoint(path: Path) -> dict:
    if not path.is_file():
        raise SegmentationDataError(f"Resume checkpoint was not found: {path}.")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise SegmentationDataError(f"Resume checkpoint could not be read: {path}. {exc}") from exc
    if not isinstance(payload, dict):
        raise SegmentationDataError(f"Resume checkpoint {path} is not a training checkpoint.")
    required = ("model", "optimizer", "scheduler", "scaler", "epoch", "nextEpoch", "config", "progress", "rng")
    missing = [key for key in required if payload.get(key) is None]
    if missing or payload.get("resumable") is not True:
        stored = ", ".join(sorted(str(key) for key in payload))
        detail = ", ".join(missing) if missing else "resumable marker"
        raise SegmentationDataError(
            f"Checkpoint {path} cannot resume training. It does not contain a restorable optimizer, "
            f"learning-rate schedule, and gradient scaler ({detail}). Stored fields: {stored}."
        )
    if payload["config"].get("schedule") != SCHEDULE_NAME:
        raise SegmentationDataError(
            f"Checkpoint {path} uses schedule {payload['config'].get('schedule')!r}, not the constant schedule."
        )
    return payload


def validate_resume_config(saved: dict, recorded: dict[str, object], path: Path) -> None:
    previous = saved["config"]
    mismatches = []
    for key in _RESUME_FIELDS:
        if not _config_equal(previous.get(key), recorded.get(key)):
            mismatches.append(f"{key}: checkpoint={previous.get(key)!r} current={recorded.get(key)!r}")
    if mismatches:
        raise SegmentationDataError(
            f"Checkpoint {path} does not match this training configuration, so it was not resumed. " + "; ".join(mismatches) + "."
        )


def apply_training_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    payload: dict,
    device: torch.device,
) -> None:
    model.load_state_dict(payload["model"])
    optimizer_state = payload["optimizer"]
    for entry in optimizer_state["state"].values():
        for key, value in list(entry.items()):
            if torch.is_tensor(value):
                entry[key] = value.to(device)
    optimizer.load_state_dict(optimizer_state)
    scheduler.load_state_dict(payload["scheduler"])
    scaler.load_state_dict(payload["scaler"])


def capture_rng(loader_generator: torch.Generator | None, *, device: torch.device) -> dict[str, object]:
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "loader": None if loader_generator is None else loader_generator.get_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict, *, device: torch.device) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    if isinstance(numpy_state[1], list):
        numpy_state = (numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    np.random.set_state(numpy_state)
    torch_state = state["torch"]
    torch.set_rng_state(torch_state.cpu() if torch.is_tensor(torch_state) else torch_state)
    cuda_state = state.get("cuda")
    if device.type == "cuda":
        if not cuda_state or len(cuda_state) != torch.cuda.device_count():
            raise SegmentationDataError("The checkpoint CUDA random state does not match this machine, so training cannot resume here.")
        torch.cuda.set_rng_state_all(cuda_state)
    elif cuda_state:
        raise SegmentationDataError("This checkpoint includes CUDA random state and cannot resume on CPU.")


def _config_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)
    return left == right


def _atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _save(path: Path, model: nn.Module, config: TrainConfig, epoch: int, metric: dict) -> None:
    _atomic_torch_save(
        path,
        {
            "model": model.state_dict(),
            "epoch": epoch,
            "completedEpoch": epoch + 1,
            "nextEpoch": epoch + 1,
            "metric": metric,
            "seed": config.seed,
            "experiment": config.experiment,
            "benchmarkClaimed": False,
            "measuredAccuracy": None,
            "resumable": False,
        },
    )


def _require_training_allowed(dataset_dir: Path) -> None:
    header_path = dataset_dir / "dataset.json"
    if not header_path.is_file():
        raise SegmentationDataError("dataset.json is missing.")
    header = json.loads(header_path.read_text(encoding="utf-8"))
    if header.get("source") == "synthetic-smoke":
        raise SegmentationDataError("The synthetic smoke dataset cannot be used as the real training run.")
    if header.get("trainingUse") != "allowed" or header.get("trainingBlocked") is not False:
        raise SegmentationDataError(
            "AVSS training is refused while trainingUse is unresolved or trainingBlocked is set. "
            f"trainingUse={header.get('trainingUse')} trainingBlocked={header.get('trainingBlocked')}."
        )
    if header.get("mappingVerified") is not True or header.get("groupsConfirmed") is not True:
        raise SegmentationDataError("Training requires a verified mapping and a confirmed group split.")


def _synthetic_dataset(destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    mask_dir = destination / "masks"
    mask_dir.mkdir(exist_ok=True)
    image_dir = destination / "images"
    image_dir.mkdir(exist_ok=True)
    lines = []
    for index in range(4):
        image = np.zeros((24, 24, 3), dtype=np.uint8)
        image[:, :] = (20 + index, 40, 60)
        image[4:16, 4:16] = (180, 40, 40)
        mask = np.full((24, 24), IGNORE_INDEX, dtype=np.uint8)
        mask[4:16, 4:16] = 1
        mask[0:3, :] = 0
        write_image(image_dir / f"frame-{index}.png", image)
        write_image(mask_dir / f"frame-{index}.png", mask)
        lines.append(
            json.dumps(
                {
                    "sampleId": f"frame-{index}",
                    "status": "written",
                    "split": "train" if index < 3 else "val",
                    "mask": f"masks/frame-{index}.png",
                    "imageName": f"frame-{index}.png",
                    "sequenceId": "synthetic",
                    "width": 24,
                    "height": 24,
                },
                separators=(",", ":"),
            )
        )
    (destination / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    header = {
        "datasetId": "synthetic-smoke",
        "source": "synthetic-smoke",
        "trainingUse": "allowed",
        "trainingBlocked": False,
        "mappingVerified": False,
        "groupsConfirmed": False,
        "measuredAccuracy": None,
        "sourceRoots": [str(image_dir)],
        "ignoreIndex": IGNORE_INDEX,
        "statement": "Synthetic smoke data. This is not an AVSS result.",
    }
    (destination / "dataset.json").write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
    return destination


def _load_tensors(dataset_dir: Path, device: torch.device, *, synthetic: bool) -> tuple[torch.Tensor, torch.Tensor]:
    from app.research.segmentation.torchdata import SemanticSegmentationDataset

    data = SemanticSegmentationDataset(dataset_dir, inspection_only=synthetic)
    images = []
    labels = []
    for index in range(len(data)):
        image, label = data[index]
        images.append(image)
        labels.append(label)
    return torch.stack(images).to(device), torch.stack(labels).to(device)
