"""Train the v0.5.0 spatial detector and the aircraft-only Medium control.

Rules are fixed in the run config before scores are written. Sixteen images are
a correctness check. The 128-image comparison starts only after that check
passes. Larger runs are not launched from this module.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.metrics import ap50_for_area_band, box_iou, summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.family import build
from app.research.airportvisionnet.v2.flip import draw_flip, flip_image, flip_target, flip_xyxy
from app.research.airportvisionnet.v2.grounded import (
    SCORE_THRESHOLD,
    GroundedConfig,
    SpatialDetector,
    assign_image,
    decode_grounded,
    grounded_loss,
    oracle_outputs,
    parameter_count,
)
from app.research.airportvisionnet.v2.recipe import new_adamw
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint

_ROOT = Path(__file__).resolve().parents[5]
RUN = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "grounded-recovery"
SIZE = 640
SEED = 4101
BATCH = 4
SHORT_STEPS = 800
COMPARE_STEPS = 960
SPATIAL_LR = 1e-3
MEDIUM_LR = 1e-4
CLASS_NAMES = ["aircraft"]


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    result = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], check=False, capture_output=True, text=True)
    return str(pid) in result.stdout


def _claim() -> bool:
    status_path = RUN / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("state") == "running" and _alive(int(status.get("pid", 0))):
            print(f"already running pid {status['pid']}", flush=True)
            return False
    RUN.mkdir(parents=True, exist_ok=True)
    _write(status_path, {"state": "running", "pid": os.getpid(), "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    return True


def _config() -> dict:
    return {
        "seed": SEED,
        "imageSize": SIZE,
        "batch": BATCH,
        "shortSteps": SHORT_STEPS,
        "compareSteps": COMPARE_STEPS,
        "spatialLearningRate": SPATIAL_LR,
        "mediumLearningRate": MEDIUM_LR,
        "weightDecay": 1e-4,
        "clip": 1.0,
        "flip": 0.5,
        "scoreThreshold": SCORE_THRESHOLD,
        "nms": 0.5,
        "maxDetections": 100,
        "shortGate": {"ap50": 0.5, "recallAt50": 0.5, "medianCenterPx": 8.0, "blankPeak": 0.05},
        "continueGate": {"ap50": 0.05, "recallAt50": 0.10, "falsePositivesPerImage": 15.0},
        "protocol": "aircraft-only; pad and quarantine are ignore; other labeled classes are aircraft background",
        "git": git_provenance(_ROOT),
    }


def _round_robin(samples: list[dict], count: int) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for sample in samples:
        groups.setdefault(str(sample.get("sequence_id")), []).append(sample)
    chosen: list[dict] = []
    index = 0
    while len(chosen) < count:
        added = False
        for key in sorted(groups):
            if index < len(groups[key]):
                chosen.append(groups[key][index])
                added = True
            if len(chosen) == count:
                break
        if not added:
            break
        index += 1
    return chosen


def _aircraft_images(samples: list[dict], count: int) -> list[dict]:
    chosen = []
    for sample in samples:
        if any(int(box["classId"]) == 0 for box in sample["detection_boxes"]):
            chosen.append(sample)
        if len(chosen) == count:
            break
    return chosen


def _pads(sample: dict, size: int) -> torch.Tensor:
    frame = letterbox_params(int(sample["width"]), int(sample["height"]), size)
    regions = []
    if frame.pad_x > 0:
        regions.append([0, 0, frame.pad_x, size])
        regions.append([frame.pad_x + frame.resized_width, 0, size, size])
    if frame.pad_y > 0:
        regions.append([0, 0, size, frame.pad_y])
        regions.append([0, frame.pad_y + frame.resized_height, size, size])
    if not regions:
        return torch.zeros((0, 4))
    return torch.tensor(regions, dtype=torch.float32)


def _aircraft_target(sample: dict, image: torch.Tensor, target: dict) -> dict:
    del image
    keep = target["labels"] == 0
    ignore = target["ignore_boxes"]
    pads = _pads(sample, SIZE).to(ignore.device)
    if pads.numel():
        ignore = torch.cat((ignore, pads))
    return {
        "boxes": target["boxes"][keep],
        "labels": torch.zeros(int(keep.sum()), dtype=torch.long, device=target["labels"].device),
        "ignore_boxes": ignore,
        "supervised": torch.tensor([True], device=target["labels"].device),
    }


def _load(sample: dict, device: torch.device) -> tuple[torch.Tensor, dict]:
    image, target = prepare_detection(sample, SIZE, device)
    return image, _aircraft_target(sample, image, target)


def _assign(target: dict, predict_p2: bool = True):
    return assign_image(
        target["boxes"],
        target["labels"],
        target["ignore_boxes"],
        target["supervised"],
        (SIZE, SIZE),
        predict_p2=predict_p2,
    )


def _lr(step: int, total: int, base: float) -> float:
    warmup = min(100, max(total // 10, 1))
    if step < warmup:
        return base * float(step + 1) / float(warmup)
    progress = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def _augment(image: torch.Tensor, target: dict, generator: torch.Generator) -> tuple[torch.Tensor, dict]:
    if draw_flip(generator, 0.5):
        image = flip_image(image)
        target = flip_target(target, SIZE)
    if float(torch.rand((), generator=generator)) < 0.8:
        brightness = 1.0 + (float(torch.rand((), generator=generator)) * 2.0 - 1.0) * 0.15
        contrast = 1.0 + (float(torch.rand((), generator=generator)) * 2.0 - 1.0) * 0.15
        mean = image.mean(dim=(1, 2), keepdim=True)
        image = ((image - mean) * contrast + mean) * brightness
        image = image.clamp(0, 1)
    return image, target


def _peak(outputs: dict) -> float:
    peak = 0.0
    for logits, quality in zip(outputs["logits"], outputs["quality"], strict=True):
        score = logits.sigmoid() * quality.sigmoid()
        peak = max(peak, float(score.max()))
    return peak


def _json_metric(value: object) -> float | None:
    if value is None:
        return None
    return float(value)


def _evaluate(model: torch.nn.Module, samples: list[dict], device: torch.device, *, spatial: bool, score_mode: str = "product") -> dict:
    model.eval()
    predictions = []
    truths = []
    centers: list[float] = []
    candidates = 0
    started = time.perf_counter()
    for sample in samples:
        image, target = _load(sample, device)
        with torch.no_grad():
            if spatial:
                outputs = model(image.unsqueeze(0))
                decoded = decode_grounded(outputs, image_size=(SIZE, SIZE), score_mode=score_mode)[0]
                candidates += int(decoded["candidates"])
                prediction = {"boxes": decoded["boxes"].cpu(), "scores": decoded["scores"].cpu(), "labels": decoded["labels"].cpu()}
            else:
                packed = decode_queries(model(image.unsqueeze(0)), (SIZE, SIZE))[0].cpu()
                if packed.numel():
                    aircraft = packed[:, 5] == 0
                    prediction = {"boxes": packed[aircraft, :4], "scores": packed[aircraft, 4], "labels": torch.zeros(int(aircraft.sum()), dtype=torch.long)}
                else:
                    prediction = {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)}
        truth = {"boxes": target["boxes"].cpu(), "labels": target["labels"].cpu(), "ignore": target["ignore_boxes"].cpu()}
        if truth["boxes"].numel() and prediction["boxes"].numel():
            gt_center = (truth["boxes"][:, :2] + truth["boxes"][:, 2:]) / 2
            pred_center = (prediction["boxes"][:, :2] + prediction["boxes"][:, 2:]) / 2
            distance = (gt_center[:, None, :] - pred_center[None, :, :]).pow(2).sum(-1).sqrt()
            nearest = distance.min(dim=1).values
            centers.extend(float(value) for value in nearest if float(value) <= 100.0)
        predictions.append(prediction)
        truths.append(truth)
    summary = summarize_detections(predictions, truths, CLASS_NAMES)
    small = ap50_for_area_band(predictions, truths, CLASS_NAMES, 0, 32 * 32)
    images = max(len(samples), 1)
    false_positive = int(summary["falsePositive"])
    ordered = sorted(centers)
    median = None if not ordered else ordered[len(ordered) // 2]
    return {
        "ap50": _json_metric(summary["ap50"]),
        "ap50To95": _json_metric(summary["ap50To95"]),
        "precisionAt50": _json_metric(summary["precisionAt50"]),
        "recallAt50": _json_metric(summary["recallAt50"]),
        "smallAp50": _json_metric(small),
        "meanMatchedIou": _json_metric(summary["meanMatchedIou"]),
        "truePositive": int(summary["truePositive"]),
        "falsePositive": false_positive,
        "groundTruth": int(summary["groundTruth"]),
        "falsePositivesPerImage": false_positive / images,
        "medianMatchedCenterPx": median,
        "candidatesAboveThreshold": candidates,
        "seconds": time.perf_counter() - started,
    }


def _matched_iou(model: SpatialDetector, samples: list[dict], device: torch.device) -> float | None:
    """GIoU quality at the assigned cells, independent of the decoded ranking."""
    values: list[float] = []
    model.eval()
    for sample in samples:
        image, target = _load(sample, device)
        levels, _stats = _assign(target)
        with torch.no_grad():
            outputs = model(image.unsqueeze(0))
        for index, level in enumerate(levels):
            positive = level["positive"]
            if not bool(positive.any()):
                continue
            from app.research.airportvisionnet.v2.grounded import distances_to_xyxy, level_grid

            stride = int(level["stride"])
            grid_x, grid_y = level_grid(stride, SIZE, SIZE, device)
            decoded = distances_to_xyxy(grid_x, grid_y, outputs["distances"][index][0], stride, outputs["offsets"][index][0])
            overlap = box_iou(decoded[positive], level["box"][positive])
            values.extend(float(value) for value in overlap.diag())
    if not values:
        return None
    values.sort()
    return values[len(values) // 2]


def _train_spatial(name: str, samples: list[dict], steps: int, device: torch.device, *, evaluate_on: list[dict] | None) -> dict:
    directory = RUN / name
    directory.mkdir(parents=True, exist_ok=True)
    config = GroundedConfig()
    model = SpatialDetector(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SPATIAL_LR, weight_decay=1e-4)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    latest = directory / "latest.pt"
    start = 0
    if latest.exists():
        payload = torch.load(latest, map_location="cpu", weights_only=False)
        scaler_state = payload.get("scaler")
        scaler = torch.cuda.amp.GradScaler() if scaler_state is not None else None
        loaded = load_research_checkpoint(latest, model, optimizer, scaler=scaler)
        start = int(loaded["globalStep"])
        if isinstance(loaded.get("extra"), dict) and "generator" in loaded["extra"]:
            generator_state = loaded["extra"]["generator"]
            generator.set_state(generator_state if isinstance(generator_state, torch.Tensor) else torch.tensor(generator_state, dtype=torch.uint8))
        print(f"{name} resume {start}", flush=True)
    clipped = 0
    updates = 0
    cursor = start
    model.train()
    while cursor < steps:
        batch_images = []
        batch_targets = []
        for offset in range(BATCH):
            sample = samples[(cursor * BATCH + offset) % len(samples)]
            image, target = _load(sample, device)
            image, target = _augment(image, target, generator)
            batch_images.append(image)
            batch_targets.append(_assign(target))
        optimizer.param_groups[0]["lr"] = _lr(cursor, steps, SPATIAL_LR)
        optimizer.zero_grad(set_to_none=True)
        loss = grounded_loss(model(torch.stack(batch_images)), batch_targets)
        if not torch.isfinite(loss["total"]):
            _write(directory / "failure.json", {"step": cursor, "reason": "non-finite loss"})
            raise RuntimeError(f"{name} non-finite loss at step {cursor}")
        loss["total"].backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        clip_scale = min(1.0, 1.0 / max(grad_norm, 1e-8))
        optimizer.step()
        cursor += 1
        updates += 1
        if clip_scale < 1:
            clipped += 1
        if updates % 25 == 0 or cursor >= steps:
            print(
                f"{name} step {cursor} loss {float(loss['total']):.4f} cls {float(loss['classification']):.4f} "
                f"box {float(loss['localization']):.4f} quality {float(loss['quality']):.4f} "
                f"pos {loss['positives']} grad {grad_norm:.3f} clip {clip_scale:.3f}",
                flush=True,
            )
            save_research_checkpoint(
                latest,
                model,
                optimizer,
                global_step=cursor,
                training={"learningRate": SPATIAL_LR, "steps": steps},
                model_config={"variant": "grounded-medium", "parameters": parameter_count(model)},
                data_order=[str(sample["image"]) for sample in samples],
                sample_position=cursor % len(samples),
                best={},
                role="snapshot",
                git=git_provenance(_ROOT),
                extra={"generator": generator.get_state(), "clipped": clipped, "updates": updates},
            )
    history = {"steps": cursor, "clippedFraction": clipped / max(updates, 1), "parameters": parameter_count(model)}
    if evaluate_on is not None:
        history["metrics"] = _evaluate(model, evaluate_on, device, spatial=True)
        history["assignedCellMedianIou"] = _matched_iou(model, samples[:16], device)
        _write(directory / "metrics.json", history)
    return history


def _dependency(model: SpatialDetector, samples: list[dict], device: torch.device) -> dict:
    model.eval()
    image, target = _load(samples[0], device)
    with torch.no_grad():
        original = decode_grounded(model(image.unsqueeze(0)), image_size=(SIZE, SIZE))[0]
        flipped_image = flip_image(image)
        flipped = decode_grounded(model(flipped_image.unsqueeze(0)), image_size=(SIZE, SIZE))[0]
        shifted_image = torch.roll(image, shifts=16, dims=2)
        shifted_image[:, :, :16] = 0
        shifted = decode_grounded(model(shifted_image.unsqueeze(0)), image_size=(SIZE, SIZE))[0]
        blank = _peak(model(torch.zeros(1, 3, SIZE, SIZE, device=device)))
        noise = _peak(model(torch.rand(1, 3, SIZE, SIZE, device=device)))
        masked = image.clone()
        if target["boxes"].numel():
            box = target["boxes"][0]
            x1, y1, x2, y2 = (int(max(0, min(SIZE - 1, float(value)))) for value in box)
            masked[:, y1:y2, x1:x2] = 0.5
        masked_out = decode_grounded(model(masked.unsqueeze(0)), image_size=(SIZE, SIZE))[0]
    def _nearest(decoded: dict, boxes: torch.Tensor) -> float | None:
        if decoded["boxes"].numel() == 0 or boxes.numel() == 0:
            return None
        gt = (boxes[:, :2] + boxes[:, 2:]) / 2
        pred = (decoded["boxes"][:, :2] + decoded["boxes"][:, 2:]) / 2
        return float((gt[:, None, :] - pred[None, :, :]).pow(2).sum(-1).sqrt().min())
    flipped_boxes = flip_xyxy(target["boxes"], SIZE)
    shifted_boxes = target["boxes"].clone()
    shifted_boxes[:, [0, 2]] += 16
    return {
        "originalNearestPx": _nearest(original, target["boxes"]),
        "flipNearestPx": _nearest(flipped, flipped_boxes),
        "shiftNearestPx": _nearest(shifted, shifted_boxes),
        "blankPeak": blank,
        "noisePeak": noise,
        "maskedPeak": _peak(model(masked.unsqueeze(0))),
        "maskedCount": int(masked_out["boxes"].shape[0]),
        "originalCount": int(original["boxes"].shape[0]),
    }


def _profile(device: torch.device) -> dict:
    model = SpatialDetector().to(device)
    rows = {"parameters": parameter_count(model)}
    for size, batch in ((640, 4), (960, 2)):
        image = torch.rand(batch, 3, size, size, device=device)
        target = assign_image(
            torch.tensor([[40.0, 40.0, 120.0, 100.0]], device=device),
            torch.tensor([0], device=device),
            torch.zeros((0, 4), device=device),
            torch.tensor([True], device=device),
            (size, size),
        )
        try:
            torch.cuda.reset_peak_memory_stats(device)
            model.train()
            started = time.perf_counter()
            loss = grounded_loss(model(image), [target for _ in range(batch)])
            loss["total"].backward()
            torch.cuda.synchronize(device)
            rows[str(size)] = {
                "batch": batch,
                "stepMs": (time.perf_counter() - started) * 1000.0,
                "peakAllocated": torch.cuda.max_memory_allocated(device),
                "peakReserved": torch.cuda.max_memory_reserved(device),
                "finite": bool(torch.isfinite(loss["total"])),
            }
        except RuntimeError as exc:
            rows[str(size)] = {"batch": batch, "error": str(exc)}
        model.zero_grad(set_to_none=True)
    _write(RUN / "hardware.json", rows)
    print(json.dumps(rows), flush=True)
    return rows


def _real_oracle(samples: list[dict], device: torch.device) -> dict:
    predictions = []
    truths = []
    unmatched = 0
    collisions = 0
    objects = 0
    for sample in samples:
        _image, target = _load(sample, device)
        levels, stats = _assign(target)
        unmatched += stats["unmatched"]
        collisions += stats["collisions"]
        objects += stats["objects"]
        outputs = oracle_outputs([(levels, stats)], classes=1)
        decoded = decode_grounded(outputs, image_size=(SIZE, SIZE))[0]
        predictions.append({"boxes": decoded["boxes"].cpu(), "scores": decoded["scores"].cpu(), "labels": decoded["labels"].cpu()})
        truths.append({"boxes": target["boxes"].cpu(), "labels": target["labels"].cpu(), "ignore": target["ignore_boxes"].cpu()})
    summary = summarize_detections(predictions, truths, CLASS_NAMES)
    payload = {
        "images": len(samples),
        "objects": objects,
        "unmatched": unmatched,
        "collisions": collisions,
        "ap50": _json_metric(summary["ap50"]),
        "recallAt50": _json_metric(summary["recallAt50"]),
        "truePositive": int(summary["truePositive"]),
        "falsePositive": int(summary["falsePositive"]),
        "groundTruth": int(summary["groundTruth"]),
    }
    _write(RUN / "oracle.json", payload)
    print(json.dumps(payload), flush=True)
    return payload


def _short_gate(metrics: dict, blank_peak: float) -> bool:
    center = metrics.get("medianMatchedCenterPx")
    return bool(
        metrics.get("ap50") is not None
        and metrics["ap50"] >= 0.5
        and (metrics.get("recallAt50") or 0) >= 0.5
        and center is not None
        and center <= 8.0
        and blank_peak < 0.05
    )


def _train_medium(samples: list[dict], steps: int, device: torch.device, validation: list[dict]) -> dict:
    from app.research.airportvisionnet.v2.criterion import set_criterion

    directory = RUN / "medium128"
    directory.mkdir(parents=True, exist_ok=True)
    model = build("medium").to(device)
    optimizer = new_adamw(model)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED + 1)
    cursor = 0
    model.train()
    while cursor < steps:
        images = []
        targets = []
        for offset in range(BATCH):
            sample = samples[(cursor * BATCH + offset) % len(samples)]
            image, target = _load(sample, device)
            image, target = _augment(image, target, generator)
            supervised = torch.zeros(18, dtype=torch.bool, device=device)
            supervised[0] = True
            targets.append({**target, "labels": target["labels"], "supervised": supervised, "detection": True, "segmentation": False})
            images.append(image)
        optimizer.param_groups[0]["lr"] = _lr(cursor, steps, MEDIUM_LR)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(torch.stack(images))
        loss = set_criterion(outputs, targets, (SIZE, SIZE), background_norm="matched", attention_weight=1.0)
        loss.total.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        cursor += 1
        if cursor % 100 == 0 or cursor >= steps:
            print(f"medium step {cursor} loss {float(loss.total):.4f} grad {grad_norm:.3f}", flush=True)
    metrics = _evaluate(model, validation, device, spatial=False)
    payload = {"steps": cursor, "parameters": parameter_count(model), "metrics": metrics}
    _write(directory / "metrics.json", payload)
    save_research_checkpoint(
        directory / "latest.pt",
        model,
        optimizer,
        global_step=cursor,
        training={"learningRate": MEDIUM_LR, "steps": steps},
        model_config={"variant": "medium-aircraft-control"},
        data_order=[str(sample["image"]) for sample in samples],
        sample_position=0,
        best=metrics,
        role="final",
        git=git_provenance(_ROOT),
    )
    return payload


def main() -> None:
    if not _claim():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The spatial training run requires CUDA.")
    torch.manual_seed(SEED)
    if not (RUN / "config.json").exists():
        _write(RUN / "config.json", _config())
    catalog = load_manifest()
    training = development_samples(catalog, "train", representatives_only=False)
    validation = development_samples(catalog, "val", representatives_only=False)
    short = _aircraft_images(training, 16)
    compare = _round_robin(training, 128)
    _write(
        RUN / "splits.json",
        {
            "short": [str(sample["image"]) for sample in short],
            "compare": [str(sample["image"]) for sample in compare],
            "compareSequences": sorted({str(sample.get("sequence_id")) for sample in compare}),
            "validationImages": len(validation),
        },
    )
    if not (RUN / "hardware.json").exists():
        _profile(device)
    if not (RUN / "oracle.json").exists():
        oracle = _real_oracle(short, device)
        if (oracle.get("ap50") or 0) < 0.95:
            _write(RUN / "status.json", {"state": "stopped", "reason": "oracle below 0.95"})
            print("oracle failed", flush=True)
            return
    if not (RUN / "aircraft16" / "metrics.json").exists():
        history = _train_spatial("aircraft16", short, SHORT_STEPS, device, evaluate_on=short)
        model = SpatialDetector().to(device)
        load_research_checkpoint(RUN / "aircraft16" / "latest.pt", model, policy="weights-only")
        dependency = _dependency(model, short, device)
        _write(RUN / "aircraft16" / "dependency.json", dependency)
        passed = _short_gate(history["metrics"], float(dependency["blankPeak"]))
        _write(RUN / "aircraft16" / "gate.json", {"passed": passed, "metrics": history["metrics"], "dependency": dependency})
        print(json.dumps({"passed": passed, **history["metrics"]}), flush=True)
        if not passed:
            _write(RUN / "status.json", {"state": "stopped", "reason": "16-image correctness gate failed"})
            return
    elif not (RUN / "aircraft16" / "gate.json").exists():
        metrics = json.loads((RUN / "aircraft16" / "metrics.json").read_text(encoding="utf-8"))
        model = SpatialDetector().to(device)
        load_research_checkpoint(RUN / "aircraft16" / "latest.pt", model, policy="weights-only")
        dependency = _dependency(model, short, device)
        passed = _short_gate(metrics["metrics"], float(dependency["blankPeak"]))
        _write(RUN / "aircraft16" / "gate.json", {"passed": passed})
        if not passed:
            _write(RUN / "status.json", {"state": "stopped", "reason": "16-image correctness gate failed"})
            return
    else:
        gate = json.loads((RUN / "aircraft16" / "gate.json").read_text(encoding="utf-8"))
        if not gate.get("passed"):
            print("16-image gate already failed", flush=True)
            return
    if not (RUN / "aircraft128" / "metrics.json").exists():
        _train_spatial("aircraft128", compare, COMPARE_STEPS, device, evaluate_on=validation)
    if not (RUN / "medium128" / "metrics.json").exists():
        _train_medium(compare, COMPARE_STEPS, device, validation)
    spatial = json.loads((RUN / "aircraft128" / "metrics.json").read_text(encoding="utf-8"))
    medium = json.loads((RUN / "medium128" / "metrics.json").read_text(encoding="utf-8"))
    spatial_metrics = spatial["metrics"]
    passed = bool(
        (spatial_metrics.get("ap50") or 0) >= 0.05
        and (spatial_metrics.get("recallAt50") or 0) >= 0.10
        and (spatial_metrics.get("falsePositivesPerImage") or 99) < 15
    )
    _write(RUN / "comparison.json", {"spatial": spatial, "medium": medium, "continueTo1024": passed})
    _write(RUN / "status.json", {"state": "complete", "continueTo1024": passed})
    print(json.dumps({"continueTo1024": passed, "spatial": spatial_metrics, "medium": medium["metrics"]}), flush=True)


def diagnose() -> None:
    """Image-dependence, per-source scores, and a P2-off probe. No more training."""
    from app.research.airportvisionnet.sanity import _overlay

    device = torch.device("cuda")
    catalog = load_manifest()
    training = development_samples(catalog, "train", representatives_only=False)
    validation = development_samples(catalog, "val", representatives_only=False)
    short = _aircraft_images(training, 16)
    compare = _round_robin(training, 128)
    probe = _round_robin(validation, 256)
    sixteen = SpatialDetector().to(device)
    load_research_checkpoint(RUN / "aircraft16" / "latest.pt", sixteen, policy="weights-only")
    _write(RUN / "aircraft16" / "dependency.json", _dependency(sixteen, short, device))
    model = SpatialDetector().to(device)
    load_research_checkpoint(RUN / "aircraft128" / "latest.pt", model, policy="weights-only")
    _write(RUN / "aircraft128" / "dependency.json", _dependency(model, compare, device))
    by_source: dict[str, list[dict]] = {}
    for sample in probe:
        by_source.setdefault(str(sample.get("source")), []).append(sample)
    source_scores = {name: _evaluate(model, rows, device, spatial=True) for name, rows in sorted(by_source.items())}
    held = {key: value.detach().clone() for key, value in model.state_dict().items()}

    def _silence_p2(module: torch.nn.Module, _inputs: tuple, output: dict) -> dict:
        output["logits"][0] = torch.full_like(output["logits"][0], -20.0)
        output["quality"][0] = torch.full_like(output["quality"][0], -20.0)
        return output

    handle = model.register_forward_hook(_silence_p2)
    without_p2 = _evaluate(model, probe, device, spatial=True)
    handle.remove()
    model.load_state_dict(held)
    with_p2 = _evaluate(model, probe, device, spatial=True)
    overlay_dir = _ROOT / "docs" / "research" / "airportvisionnet-v0.5.0-overlays"
    saved = {"falsePositive": 0, "falseNegative": 0}
    model.eval()
    for index, sample in enumerate(validation):
        if saved["falsePositive"] >= 3 and saved["falseNegative"] >= 3:
            break
        image, target = _load(sample, device)
        if target["boxes"].numel() == 0:
            continue
        with torch.no_grad():
            decoded = decode_grounded(model(image.unsqueeze(0)), image_size=(SIZE, SIZE))[0]
        boxes = decoded["boxes"]
        truth = target["boxes"]
        if boxes.numel() == 0:
            overlap = truth.new_zeros(truth.shape[0])
        else:
            overlap = box_iou(truth, boxes).max(dim=1).values
        packed = torch.cat((boxes, decoded["scores"][:, None], decoded["labels"][:, None].float()), dim=1) if boxes.numel() else boxes
        if bool((overlap < 0.5).any()) and saved["falseNegative"] < 3:
            _overlay(image, target, packed, overlay_dir / f"false-negative-{saved['falseNegative']}.jpg")
            saved["falseNegative"] += 1
        if boxes.numel() and bool((box_iou(boxes, truth).max(dim=1).values < 0.5).any()) and saved["falsePositive"] < 3:
            _overlay(image, target, packed, overlay_dir / f"false-positive-{saved['falsePositive']}.jpg")
            saved["falsePositive"] += 1
    _write(
        RUN / "diagnostics.json",
        {"probeImages": len(probe), "withP2": with_p2, "withoutP2": without_p2, "perSource": source_scores, "overlays": saved},
    )
    print(json.dumps({"withP2": with_p2["ap50"], "withoutP2": without_p2["ap50"], "sources": {name: row["ap50"] for name, row in source_scores.items()}}), flush=True)


if __name__ == "__main__":
    main()
