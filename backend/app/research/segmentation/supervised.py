"""Batched supervised training for AirportVision-Seg.

Smoke tests stay in experiment.py. This path reads a real dataset split,
selects the checkpoint on validation mIoU, and scores the test split once.
"""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from app.research.segmentation.avseg_v2 import ARCHITECTURE, parameter_count
from app.research.segmentation.class_balance import write_training_statistics
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.experiment import (
    TrainConfig,
    _forward,
    apply_training_state,
    build_model,
    build_scheduler,
    capture_rng,
    checkpoint_config,
    load_resumable_checkpoint,
    restore_rng,
    save_checkpoint,
    segmentation_loss,
    validate_resume_config,
)
from app.research.segmentation.torchdata import SemanticSegmentationDataset

PALETTE = np.array(
    [
        (0, 0, 0),
        (220, 20, 60),
        (0, 0, 142),
        (0, 0, 230),
        (119, 11, 32),
        (0, 80, 100),
        (0, 0, 70),
        (250, 170, 30),
        (102, 102, 156),
        (107, 142, 35),
        (128, 64, 128),
        (70, 130, 180),
    ],
    dtype=np.uint8,
)


def train_batched(
    config: TrainConfig,
    dataset_dir: Path,
    output: Path,
    device: torch.device,
    device_info: dict,
    *,
    resume: Path | None = None,
    suspend_after: int | None = None,
) -> dict[str, object]:
    header = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    if int(header.get("numClasses") or config.num_classes) != config.num_classes:
        raise SegmentationDataError("The dataset class count does not match the training config.")
    output.mkdir(parents=True, exist_ok=True)
    saved = None
    if resume is not None:
        saved = load_resumable_checkpoint(resume)
        if saved["rng"].get("loader") is None:
            raise SegmentationDataError(
                f"Checkpoint {resume} is missing the data-loader random state, so resumed sampling would restart."
            )
        batch_size = int(saved["config"]["batchSize"])
    else:
        batch_size = _fit_batch_size(config, device)
    amp_enabled = bool(config.amp and device.type == "cuda")
    recorded = checkpoint_config(
        config,
        batch_size=batch_size,
        amp_enabled=amp_enabled,
        dataset=str(dataset_dir.resolve()),
    )
    if saved is not None:
        validate_resume_config(saved, recorded, resume)
        if int(saved["nextEpoch"]) > config.epochs:
            raise SegmentationDataError(
                f"Checkpoint {resume} completed epoch {saved['completedEpoch']} of {saved['config']['epochs']}, "
                "which is past this run's target."
            )
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    class_weights, image_weights = _load_balance(config, dataset_dir, output, device)
    model = build_model(config.experiment, config.num_classes, pretrained=False if saved is not None else config.pretrained).to(device)
    if config.optimizer_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    elif config.optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        raise SegmentationDataError(f"Unknown optimizer {config.optimizer_name}.")
    scheduler = build_scheduler(optimizer)
    scaler = torch.amp.GradScaler(enabled=amp_enabled)
    best_miou = None
    stale = 0
    stopped_early = False
    history = []
    best_epoch = None
    start_epoch = 0
    if saved is not None:
        apply_training_state(model, optimizer, scheduler, scaler, saved, device)
        restore_rng(saved["rng"], device=device)
        progress = saved["progress"]
        history = list(progress["history"])
        best_miou = None if progress["bestMiou"] is None else float(progress["bestMiou"])
        best_epoch = None if progress["bestEpoch"] is None else int(progress["bestEpoch"])
        stale = int(progress["stale"])
        start_epoch = int(saved["nextEpoch"])
        print(
            f"Resuming at epoch {start_epoch + 1}/{config.epochs} from {resume} "
            "with the saved optimizer and constant learning-rate schedule.",
            flush=True,
        )
    train_generator = torch.Generator()
    if saved is not None:
        train_generator.set_state(saved["rng"]["loader"])
    else:
        train_generator.manual_seed(config.seed)
    train_loader = _loader(
        dataset_dir,
        "train",
        config.image_size,
        batch_size,
        shuffle=True,
        seed=config.seed,
        sampler_weights=image_weights,
        generator=train_generator,
    )
    val_loader = _loader(dataset_dir, "val", config.image_size, batch_size, shuffle=False, seed=config.seed)
    training_config = _training_config_payload(config, header, dataset_dir, batch_size, amp_enabled, device, model)
    ran_this_call = 0
    training_finished = start_epoch >= config.epochs or (saved is not None and stale >= config.patience)
    if training_finished and (output / "evaluation.json").is_file():
        raise SegmentationDataError(
            f"Checkpoint {resume} already finished training and {output / 'evaluation.json'} exists. The test split was not read again."
        )
    if not training_finished:
        for epoch in range(start_epoch, config.epochs):
            started = time.perf_counter()
            train_loss = _run_epoch(
                model, train_loader, device, config, optimizer, scaler, amp_enabled, class_weights, train=True
            )
            validation = _run_epoch(
                model, val_loader, device, config, optimizer, scaler, amp_enabled, class_weights, train=False
            )
            row = {
                "epoch": epoch,
                "trainLoss": train_loss,
                "valLoss": validation["loss"],
                "valMiou": validation["miou"],
                "valDice": validation["dice"],
                "valPixelAccuracy": validation["pixelAccuracy"],
                "valClassIou": validation["classIou"],
            }
            history.append(row)
            value = validation["miou"] if validation["miou"] is not None else -1.0
            improved = best_miou is None or value > best_miou
            metric = {"miou": validation["miou"], "dice": validation["dice"], "pixelAccuracy": validation["pixelAccuracy"]}
            if improved:
                best_miou = value
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
            scheduler.step()
            stopped_early = stale >= config.patience
            progress = _progress_state(history, best_miou, best_epoch, stale, stopped_early)
            rng_state = capture_rng(train_generator, device=device)
            save_checkpoint(
                output / "last.pt",
                model,
                epoch,
                metric,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=recorded,
                progress=progress,
                rng=rng_state,
            )
            if improved:
                save_checkpoint(
                    output / "best.pt",
                    model,
                    epoch,
                    metric,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    config=recorded,
                    progress=progress,
                    rng=rng_state,
                )
            print(
                f"epoch {epoch + 1}/{config.epochs} trainLoss={train_loss:.4f} valLoss={validation['loss']:.4f} "
                f"valMiou={validation['miou']} batch={batch_size} seconds={time.perf_counter() - started:.0f}",
                flush=True,
            )
            _write_json(output / "training-history.json", {"epochs": history, "bestEpoch": best_epoch, "stoppedEarly": stopped_early})
            ran_this_call += 1
            if suspend_after is not None and ran_this_call >= suspend_after:
                _write_json(output / "training-config.json", training_config)
                return _training_report(
                    config,
                    header,
                    device,
                    device_info,
                    amp_enabled,
                    batch_size,
                    history,
                    best_epoch,
                    stopped_early,
                    model,
                    evaluation=None,
                    resume=resume,
                    suspended=True,
                )
            if stopped_early:
                break
    elif stale >= config.patience:
        stopped_early = True
    _write_json(output / "training-history.json", {"epochs": history, "bestEpoch": best_epoch, "stoppedEarly": stopped_early})
    _write_json(output / "training-config.json", training_config)
    _plot_losses(history, output / "loss-curves.png")
    held_out = "test" if config.score_test else "val"
    evaluation = evaluate_checkpoint(
        output / "best.pt",
        dataset_dir,
        config,
        device,
        split=held_out,
        output=output,
        class_weights=class_weights,
    )
    return _training_report(
        config,
        header,
        device,
        device_info,
        amp_enabled,
        batch_size,
        history,
        best_epoch,
        stopped_early,
        model,
        evaluation=evaluation,
        resume=resume,
        suspended=False,
    )


def _training_config_payload(
    config: TrainConfig,
    header: dict,
    dataset_dir: Path,
    batch_size: int,
    amp_enabled: bool,
    device: torch.device,
    model: torch.nn.Module,
) -> dict[str, object]:
    return {
        "experiment": config.experiment,
        "dataset": str(dataset_dir),
        "datasetId": header.get("datasetId"),
        "source": header.get("source"),
        "seed": config.seed,
        "epochs": config.epochs,
        "patience": config.patience,
        "batchSize": batch_size,
        "imageSize": config.image_size,
        "optimizer": config.optimizer_name,
        "learningRate": config.learning_rate,
        "weightDecay": config.weight_decay,
        "schedule": "constant",
        "amp": amp_enabled,
        "ignoreIndex": config.ignore_index,
        "numClasses": config.num_classes,
        "classNames": header.get("classNames"),
        "device": str(device),
        "license": header.get("license"),
        "parameterCount": parameter_count(model),
        "dice": config.dice,
        "classWeighted": config.class_weighted,
        "balancedSampling": config.balanced_sampling,
        "boundaryLoss": config.boundary_loss or config.experiment == "avseg-boundary",
        "scoreTest": config.score_test,
        "architecture": ARCHITECTURE if config.experiment == "avseg-v2" else None,
    }


def _progress_state(history: list[dict], best_miou: float | None, best_epoch: int | None, stale: int, stopped_early: bool) -> dict[str, object]:
    return {
        "history": history,
        "bestMiou": None if best_miou is None else float(best_miou),
        "bestEpoch": best_epoch,
        "stale": int(stale),
        "stoppedEarly": bool(stopped_early),
    }


def _training_report(
    config: TrainConfig,
    header: dict,
    device: torch.device,
    device_info: dict,
    amp_enabled: bool,
    batch_size: int,
    history: list[dict],
    best_epoch: int | None,
    stopped_early: bool,
    model: torch.nn.Module,
    *,
    evaluation: dict | None,
    resume: Path | None,
    suspended: bool,
) -> dict[str, object]:
    scored = evaluation is not None and config.score_test
    if suspended:
        statement = "Training stopped with a resumable checkpoint. The held-out split was not scored."
    elif config.score_test:
        statement = "Validation mIoU selected the checkpoint. Test metrics were computed once on the held-out split."
    else:
        statement = "Validation mIoU selected the checkpoint. The test split was not scored."
    return {
        "experiment": config.experiment,
        "source": header.get("source"),
        "datasetId": header.get("datasetId"),
        "device": str(device),
        "cudaAvailable": device_info["cudaAvailable"],
        "ampEnabled": amp_enabled,
        "batchSize": batch_size,
        "imageSize": config.image_size,
        "seed": config.seed,
        "epochsRan": len(history),
        "bestEpoch": best_epoch,
        "stoppedEarly": stopped_early,
        "bestValMiou": None if best_epoch is None else history[best_epoch]["valMiou"],
        "bestValDice": None if best_epoch is None else history[best_epoch]["valDice"],
        "testMiou": evaluation["miou"] if scored and evaluation is not None else None,
        "testDice": evaluation["dice"] if scored and evaluation is not None else None,
        "testPixelAccuracy": evaluation["pixelAccuracy"] if scored and evaluation is not None else None,
        "validationMiou": None if best_epoch is None else history[best_epoch]["valMiou"],
        "parameterCount": parameter_count(model),
        "ignoreIndex": config.ignore_index,
        "benchmarkClaimed": False,
        "measuredAccuracy": evaluation["miou"] if scored and evaluation is not None else None,
        "suspended": suspended,
        "resumedFrom": None if resume is None else str(resume),
        "statement": statement,
    }


def _loss_kwargs(config: TrainConfig, class_weights: torch.Tensor | None) -> dict[str, object]:
    return {
        "ignore_index": config.ignore_index,
        "boundary": config.boundary_loss or config.experiment == "avseg-boundary",
        "class_weights": class_weights if config.class_weighted else None,
        "dice": config.dice,
    }


def _load_balance(
    config: TrainConfig,
    dataset_dir: Path,
    output: Path,
    device: torch.device,
) -> tuple[torch.Tensor | None, list[float] | None]:
    if not config.class_weighted and not config.balanced_sampling:
        return None, None
    stats_path = Path(config.class_statistics) if config.class_statistics else output / "class-statistics.json"
    if not stats_path.is_file():
        write_training_statistics(
            dataset_dir,
            stats_path,
            image_size=config.image_size,
            num_classes=config.num_classes,
            ignore_index=config.ignore_index,
        )
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if stats.get("validationUsed") or stats.get("testUsed"):
        raise SegmentationDataError("Class statistics must be computed from the training split only.")
    if len(stats.get("classWeights") or []) != config.num_classes:
        raise SegmentationDataError("The class-weight vector does not match the class count.")
    weights = torch.tensor(stats["classWeights"], dtype=torch.float32, device=device)
    image_weights = None
    if config.balanced_sampling:
        image_weights = [float(value) for value in stats["imageWeights"]]
    recorded = output / "class-statistics.json"
    if recorded.resolve() != stats_path.resolve():
        recorded.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return weights, image_weights


def evaluate_checkpoint(
    checkpoint: Path,
    dataset_dir: Path,
    config: TrainConfig,
    device: torch.device,
    *,
    split: str,
    output: Path | None,
    class_weights: torch.Tensor | None = None,
) -> dict[str, object]:
    header = json.loads((dataset_dir / "dataset.json").read_text(encoding="utf-8"))
    names = [str(name) for name in header.get("classNames") or []]
    if len(names) != config.num_classes:
        names = [f"class-{index}" for index in range(config.num_classes)]
    model = build_model(config.experiment, config.num_classes, pretrained=False).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    model.eval()
    loader = _loader(dataset_dir, split, config.image_size, config.batch_size, shuffle=False, seed=config.seed)
    totals = _empty_counts(config.num_classes)
    loss_sum = 0.0
    seen = 0
    saved = 0
    prediction_dir = None if output is None else output / "predictions"
    if prediction_dir is not None:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    priority = {name: index for index, name in enumerate(names)}
    wanted = ["drone", "car", "person", "boat", "road", "construction", "vegetation"]
    chosen: list[tuple[int, str]] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=bool(config.amp and device.type == "cuda")):
                logits = _forward(model, images)
                loss = segmentation_loss(logits, labels, **_loss_kwargs(config, class_weights))
            loss_sum += float(loss.detach()) * images.shape[0]
            seen += images.shape[0]
            prediction = torch.argmax(logits, dim=1)
            _accumulate(totals, prediction, labels, config.num_classes, config.ignore_index)
            if prediction_dir is not None and saved < 8:
                saved += _save_examples(images, labels, prediction, names, prediction_dir, saved, wanted, priority, chosen)
    metrics = _metrics_from_counts(totals, names)
    metrics["split"] = split
    metrics["loss"] = None if seen == 0 else loss_sum / seen
    metrics["frames"] = seen
    metrics["checkpoint"] = str(checkpoint)
    metrics["selectionSplit"] = "val"
    metrics["benchmarkClaimed"] = False
    if output is not None:
        _write_json(output / "evaluation.json", metrics)
        _write_json(output / "class-iou.json", {"classes": metrics["classes"]})
        _plot_confusion(np.array(metrics["confusionMatrix"]), names, output / "confusion-matrix.png")
        if prediction_dir is not None:
            _write_gallery(prediction_dir, names)
    return metrics


def resize_pair(image: torch.Tensor, labels: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    if size <= 0:
        return image, labels
    scaled = F.interpolate(image.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False).squeeze(0)
    scaled_labels = F.interpolate(labels.unsqueeze(0).unsqueeze(0).float(), size=(size, size), mode="nearest").squeeze(0).squeeze(0)
    return scaled, scaled_labels.round().to(dtype=torch.long)


def _loader(
    dataset_dir: Path,
    split: str,
    image_size: int,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
    sampler_weights: list[float] | None = None,
    generator: torch.Generator | None = None,
) -> DataLoader:
    def _transform(image: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return resize_pair(image, labels, image_size)

    data = SemanticSegmentationDataset(dataset_dir, split=split, transform=_transform)
    if generator is None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    def _seed_worker(worker_id: int) -> None:
        return None

    sampler = None
    if sampler_weights is not None:
        if len(sampler_weights) != len(data):
            raise SegmentationDataError("The image sampling weights do not match the training split.")
        sampler = WeightedRandomSampler(sampler_weights, num_samples=len(data), replacement=True, generator=generator)
        shuffle = False
    return DataLoader(
        data,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=0,
        generator=generator if shuffle else None,
        worker_init_fn=_seed_worker,
    )


def _fit_batch_size(config: TrainConfig, device: torch.device) -> int:
    if device.type != "cuda":
        return config.batch_size
    batch_size = config.batch_size
    while batch_size >= 1:
        try:
            model = build_model(config.experiment, config.num_classes, pretrained=False).to(device)
            images = torch.zeros(batch_size, 3, config.image_size, config.image_size, device=device)
            labels = torch.zeros(batch_size, config.image_size, config.image_size, dtype=torch.long, device=device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
            scaler = torch.amp.GradScaler(enabled=config.amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=config.amp):
                loss = segmentation_loss(_forward(model, images), labels, **_loss_kwargs(config, None))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            del optimizer, scaler, images, labels, model, loss
            torch.cuda.empty_cache()
            return batch_size
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            batch_size //= 2
    raise SegmentationDataError("CUDA is out of memory even at batch size 1.")


def _run_epoch(
    model,
    loader,
    device,
    config: TrainConfig,
    optimizer,
    scaler,
    amp_enabled: bool,
    class_weights: torch.Tensor | None,
    *,
    train: bool,
) -> float | dict[str, float | None]:
    model.train(train)
    totals = _empty_counts(config.num_classes)
    loss_sum = 0.0
    seen = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = _forward(model, images)
                loss = segmentation_loss(logits, labels, **_loss_kwargs(config, class_weights))
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            loss_sum += float(loss.detach()) * images.shape[0]
            seen += images.shape[0]
            if not train:
                _accumulate(totals, torch.argmax(logits, dim=1), labels, config.num_classes, config.ignore_index)
    mean_loss = 0.0 if seen == 0 else loss_sum / seen
    if train:
        return mean_loss
    metrics = _metrics_from_counts(totals, [str(index) for index in range(config.num_classes)])
    return {
        "loss": mean_loss,
        "miou": metrics["miou"],
        "dice": metrics["dice"],
        "pixelAccuracy": metrics["pixelAccuracy"],
        "classIou": [row["iou"] for row in metrics["classes"]],
    }


def _empty_counts(num_classes: int) -> dict[str, torch.Tensor]:
    return {
        "matrix": torch.zeros((num_classes, num_classes), dtype=torch.int64),
        "correct": torch.zeros((), dtype=torch.int64),
        "valid": torch.zeros((), dtype=torch.int64),
    }


def _accumulate(totals: dict[str, torch.Tensor], prediction: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int) -> None:
    valid = target != ignore_index
    totals["valid"] += valid.sum().to(dtype=torch.int64).cpu()
    totals["correct"] += ((prediction == target) & valid).sum().to(dtype=torch.int64).cpu()
    if not bool(valid.any()):
        return
    true = target[valid].reshape(-1).to(dtype=torch.int64)
    pred = prediction[valid].reshape(-1).to(dtype=torch.int64)
    keep = (true >= 0) & (true < num_classes) & (pred >= 0) & (pred < num_classes)
    pairs = true[keep] * num_classes + pred[keep]
    counts = torch.bincount(pairs.cpu(), minlength=num_classes * num_classes)
    totals["matrix"] += counts.reshape(num_classes, num_classes)


def _metrics_from_counts(totals: dict[str, torch.Tensor], names: list[str]) -> dict[str, object]:
    matrix = totals["matrix"].to(dtype=torch.float64)
    intersection = matrix.diag()
    row = matrix.sum(dim=1)
    column = matrix.sum(dim=0)
    union = row + column - intersection
    classes = []
    present_iou = []
    present_dice = []
    for index, name in enumerate(names):
        support = int(row[index].item())
        if support == 0 and int(column[index].item()) == 0:
            classes.append({"id": index, "name": name, "iou": None, "dice": None, "support": 0, "inMean": False, "reason": "No ground-truth or predicted pixels in this split."})
            continue
        iou = None if union[index] == 0 else float(intersection[index] / union[index])
        denom = row[index] + column[index]
        dice = None if denom == 0 else float((2 * intersection[index]) / denom)
        in_mean = support > 0
        if in_mean and iou is not None and dice is not None:
            present_iou.append(iou)
            present_dice.append(dice)
        classes.append(
            {
                "id": index,
                "name": name,
                "iou": iou,
                "dice": dice,
                "support": support,
                "inMean": in_mean,
                "reason": None if in_mean else "This split has no ground-truth pixels for the class, so it is excluded from the mean.",
            }
        )
    valid = int(totals["valid"].item())
    return {
        "miou": None if not present_iou else float(sum(present_iou) / len(present_iou)),
        "dice": None if not present_dice else float(sum(present_dice) / len(present_dice)),
        "pixelAccuracy": None if valid == 0 else float(totals["correct"].item() / valid),
        "classes": classes,
        "confusionMatrix": matrix.to(dtype=torch.int64).tolist(),
        "validPixels": valid,
    }


def _save_examples(images, labels, prediction, names, destination: Path, already: int, wanted: list[str], priority: dict[str, int], chosen: list) -> int:
    saved = 0
    for index in range(images.shape[0]):
        if already + saved >= 8:
            break
        label = labels[index].detach().cpu().numpy()
        present = {names[int(value)] for value in np.unique(label) if 0 <= int(value) < len(names)}
        rank = min((wanted.index(name) for name in present if name in wanted), default=len(wanted))
        if rank == len(wanted) and already + saved >= 4:
            continue
        stem = f"example-{already + saved:02d}"
        image = _to_uint8(images[index].detach().cpu())
        pred = prediction[index].detach().cpu().numpy()
        _write_png(destination / f"{stem}-image.png", image)
        _write_png(destination / f"{stem}-ground-truth.png", _colorize(label))
        _write_png(destination / f"{stem}-prediction.png", _colorize(pred))
        overlay = _overlay(image, pred)
        _write_png(destination / f"{stem}-overlay.png", overlay)
        side = np.concatenate([image, _colorize(label), _colorize(pred), overlay], axis=1)
        _write_png(destination / f"{stem}-comparison.png", side)
        chosen.append((rank, stem))
        saved += 1
    return saved


def _colorize(labels: np.ndarray) -> np.ndarray:
    safe = np.clip(labels, 0, len(PALETTE) - 1)
    canvas = PALETTE[safe]
    canvas[labels == 255] = (0, 0, 0)
    return canvas


def _overlay(image: np.ndarray, labels: np.ndarray) -> np.ndarray:
    color = _colorize(labels)
    merged = (0.55 * image.astype(np.float32) + 0.45 * color.astype(np.float32)).round().astype(np.uint8)
    return merged


def _to_uint8(image: torch.Tensor) -> np.ndarray:
    array = image.permute(1, 2, 0).numpy()
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def _write_png(path: Path, image: np.ndarray) -> None:
    from app.research.segmentation.io import write_image

    if image.ndim == 3 and image.shape[2] == 3:
        write_image(path, image[:, :, ::-1])
    else:
        write_image(path, image)


def _plot_losses(history: list[dict], path: Path) -> None:
    if not history:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] + 1 for row in history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, [row["trainLoss"] for row in history], label="train loss")
    plt.plot(epochs, [row["valLoss"] for row in history], label="validation loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path)
    plt.close()


def _plot_confusion(matrix: np.ndarray, names: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 7))
    plt.imshow(matrix, interpolation="nearest")
    plt.xticks(range(len(names)), names, rotation=90)
    plt.yticks(range(len(names)), names)
    plt.xlabel("predicted")
    plt.ylabel("ground truth")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _write_gallery(prediction_dir: Path, names: list[str]) -> None:
    stems = sorted({path.name.split("-image")[0] for path in prediction_dir.glob("*-image.png")})
    rows = []
    for stem in stems:
        rows.append(
            "<section><h2>"
            + stem
            + "</h2><img src=\""
            + stem
            + "-comparison.png\" alt=\"comparison\"></section>"
        )
    legend = ", ".join(f"{index} {name}" for index, name in enumerate(names))
    html = (
        "<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>AeroScapes predictions</title>"
        "<style>body{font-family:sans-serif;margin:24px}img{max-width:100%}</style></head><body>"
        "<h1>AirportVision-Seg on held-out AeroScapes images</h1>"
        "<p>Each comparison is original, ground truth, prediction, overlay. Classes: "
        + legend
        + ".</p>"
        + "".join(rows)
        + "</body></html>"
    )
    (prediction_dir / "index.html").write_text(html, encoding="utf-8")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
