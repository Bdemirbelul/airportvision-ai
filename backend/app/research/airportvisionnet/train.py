"""Reproducible AirportVisionNet training.

The loader rejects the test split and ground:02. Person boxes stay in the ignore
list. A run directory that already exists is not overwritten unless resume is set.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from app.research.airportvisionnet import MODEL_VERSION
from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig, load_detection_state
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES
from app.research.unified import ONTOLOGY_VERSION, UNIFIED_RELEASE

_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class TrainConfig:
    run_id: str
    task: str = "detection"
    image_size: int = 640
    epochs: int = 10
    batch_size: int = 4
    accumulation: int = 1
    lr: float = 1e-3
    seed: int = 4101
    amp: bool = False
    clip: float = 1.0
    patience: int = 3
    box_l1: float = 0.0
    resume: bool = False
    limit: int | None = None


def run_directory(run_id: str) -> Path:
    return _ROOT / "data" / "external" / "runs" / "airportvisionnet" / run_id


def execute(config: TrainConfig, prepared: dict[str, list] | None = None) -> dict[str, object]:
    if config.task not in {"detection", "segmentation", "joint"}:
        raise ValueError("The task must be detection, segmentation, or joint.")
    if config.task != "detection":
        raise ValueError("Segmentation and joint training stay gated until background and person coverage are approved.")
    destination = run_directory(config.run_id)
    latest = destination / "latest.pt"
    if destination.exists() and not config.resume:
        raise FileExistsError(f"{destination} already exists. Resume explicitly or choose another run id.")
    if config.resume and not latest.is_file():
        raise FileNotFoundError(f"{latest} is not available to resume.")
    destination.mkdir(parents=True, exist_ok=True)
    _seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundles = prepared if prepared is not None else _real_bundles(config, device)
    model = AirportVisionNet(AirportVisionNetConfig()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(config.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda")
    start_epoch = 0
    history: list[dict[str, object]] = []
    best_loss = float("inf")
    if config.resume:
        payload = torch.load(latest, map_location=device, weights_only=False)
        load_detection_state(model, payload)
        optimizer.load_state_dict(payload["optimizer"])
        scheduler.load_state_dict(payload["scheduler"])
        if payload.get("scaler"):
            scaler.load_state_dict(payload["scaler"])
        _restore_rng(payload["rng"])
        start_epoch = int(payload["epoch"])
        history = list(payload["history"])
        best_loss = float(payload["bestLoss"])
    stalled = 0
    for epoch in range(start_epoch + 1, config.epochs + 1):
        train_loss = _epoch(model, optimizer, scaler, bundles["train"], config, device, epoch=epoch, train=True)
        validation = _epoch(model, optimizer, scaler, bundles["val"], config, device, epoch=epoch, train=False)
        scheduler.step()
        row = {"epoch": epoch, "trainLoss": train_loss, "validationLoss": validation, "metrics": {}}
        history.append(row)
        improved = validation < best_loss
        if improved:
            best_loss = validation
            stalled = 0
        else:
            stalled += 1
        _save(latest, model, optimizer, scheduler, scaler, epoch, history, best_loss, config)
        if improved:
            _save(destination / "best.pt", model, optimizer, scheduler, scaler, epoch, history, best_loss, config)
        metrics = _scores(model, bundles["val"], device, config, epoch)
        row["metrics"] = metrics
        _save(latest, model, optimizer, scheduler, scaler, epoch, history, best_loss, config)
        if improved:
            _save(destination / "best.pt", model, optimizer, scheduler, scaler, epoch, history, best_loss, config)
        _write_report(destination, config, history, best_loss)
        if stalled >= config.patience:
            break
    return _write_report(destination, config, history, best_loss)


def _write_report(destination: Path, config: TrainConfig, history: list[dict[str, object]], best_loss: float) -> dict[str, object]:
    report = _report(config, history, best_loss)
    text = json.dumps(report, indent=2) + "\n"
    (destination / "train-log.json").write_text(text, encoding="utf-8")
    expected = _ROOT / "data" / "external" / "runs" / "airportvisionnet" / config.run_id
    if destination == expected:
        (_ROOT.parent / "docs" / "research" / f"train-{config.run_id}.json").write_text(text, encoding="utf-8")
    return report


def _report(config: TrainConfig, history: list[dict[str, object]], best_loss: float) -> dict[str, object]:
    return {
        "model": MODEL_VERSION,
        "dataset": UNIFIED_RELEASE,
        "ontology": ONTOLOGY_VERSION,
        "config": asdict(config),
        "history": history,
        "bestValidationLoss": best_loss,
        "scoreThreshold": 0.05,
        "maxCandidatesPerClass": 1000,
        "yoloWeightsLoaded": False,
        "frozenTestUsed": False,
        "productionActivated": False,
    }


def _real_bundles(config: TrainConfig, _device: torch.device) -> dict[str, list]:
    samples = load_manifest()
    train = development_samples(samples, "train", representatives_only=False)
    validation = development_samples(samples, "val", representatives_only=True)
    if config.limit:
        train = train[: config.limit]
        validation = validation[: max(1, config.limit // 4)]
    print(json.dumps({"trainImages": len(train), "validationImages": len(validation), "frozenTestUsed": False}), flush=True)
    return {"train": train, "val": validation}


def _epoch(model, optimizer, scaler, rows: list, config: TrainConfig, device: torch.device, *, epoch: int, train: bool) -> float:
    model.train(train)
    total = 0.0
    seen = 0
    steps = max(1, (len(rows) + config.batch_size - 1) // config.batch_size)
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(rows), config.batch_size):
        batch = [_materialize(item, config.image_size, device) for item in rows[start : start + config.batch_size]]
        images = torch.stack([item[0] for item in batch])
        targets = [item[1] for item in batch]
        with torch.amp.autocast(device_type=device.type, enabled=config.amp and device.type == "cuda"):
            loss = airportvision_loss(model(images), targets, box_l1=config.box_l1)
            scaled = loss.total / config.accumulation
        if train:
            scaler.scale(scaled).backward()
            if (start // config.batch_size + 1) % config.accumulation == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        total += float(loss.total.detach()) * len(batch)
        seen += len(batch)
        step = start // config.batch_size + 1
        if step == 1 or step % 10 == 0 or step == steps:
            _progress(config, {
                "epoch": epoch,
                "phase": "train" if train else "validation",
                "step": step,
                "steps": steps,
                "meanLoss": total / max(seen, 1),
            })
    return total / max(seen, 1)


def _progress(config: TrainConfig, payload: dict[str, object]) -> None:
    (run_directory(config.run_id) / "progress.json").write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(json.dumps(payload), flush=True)


def _scores(model, rows: list, device: torch.device, config: TrainConfig, epoch: int) -> dict[str, object]:
    model.eval()
    predictions = []
    truths = []
    names = [name for _class_id, name in DETECTION_CLASSES]
    score_batch = max(config.batch_size, 1)
    with torch.no_grad():
        for start in range(0, len(rows), score_batch):
            batch = [_materialize(item, config.image_size, device) for item in rows[start : start + score_batch]]
            images = torch.stack([item[0] for item in batch])
            decoded = decode_detections(model(images), score_threshold=0.05, max_candidates=1000)
            for index, (_image, target) in enumerate(batch):
                det = decoded[index].detach().cpu()
                predictions.append(
                    {
                        "boxes": det[:, :4] if det.numel() else torch.zeros((0, 4)),
                        "scores": det[:, 4] if det.numel() else torch.zeros(0),
                        "labels": det[:, 5].long() if det.numel() else torch.zeros(0, dtype=torch.long),
                    }
                )
                truths.append(
                    {
                        "boxes": target["boxes"].detach().cpu(),
                        "labels": target["labels"].detach().cpu(),
                        "ignore": target["ignore_boxes"].detach().cpu(),
                    }
                )
            seen = start + len(batch)
            if seen == len(batch) or seen % (score_batch * 5) == 0 or seen == len(rows):
                _progress(config, {"epoch": epoch, "phase": "score", "step": seen, "steps": len(rows)})
    return summarize_detections(predictions, truths, names)


def _save(path: Path, model, optimizer, scheduler, scaler, epoch: int, history: list, best_loss: float, config: TrainConfig) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if config.amp else None,
            "epoch": epoch,
            "history": history,
            "bestLoss": best_loss,
            "rng": _rng_state(),
            "config": asdict(config),
            "dataset": UNIFIED_RELEASE,
            "ontology": ONTOLOGY_VERSION,
            "modelVersion": MODEL_VERSION,
            "sizeTransform": model.config.size_transform,
        },
        path,
    )


def _materialize(item, size: int, device: torch.device):
    if isinstance(item, tuple):
        image, target = item
        return image.to(device), target
    return prepare_detection(item, size, device)


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _byte_list(state: torch.Tensor) -> list[int]:
    return state.detach().cpu().to(dtype=torch.uint8).tolist()


def _rng_state() -> dict[str, object]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), numpy_state[2], numpy_state[3], numpy_state[4]),
        "torch": _byte_list(torch.get_rng_state()),
        "cuda": [_byte_list(item) for item in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None,
    }


def _restore_rng(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    kind, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([torch.tensor(item, dtype=torch.uint8) for item in state["cuda"]])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--task", default="detection")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=4101)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--box-l1", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    report = execute(
        TrainConfig(
            run_id=args.run_id,
            task=args.task,
            image_size=args.image_size,
            epochs=args.epochs,
            batch_size=args.batch_size,
            accumulation=args.accumulation,
            lr=args.lr,
            seed=args.seed,
            amp=args.amp,
            clip=args.clip,
            patience=args.patience,
            box_l1=args.box_l1,
            resume=args.resume,
            limit=args.limit or None,
        )
    )
    print(json.dumps({"epochs": len(report["history"]), "bestValidationLoss": report["bestValidationLoss"]}))


if __name__ == "__main__":
    main()
