"""AirportVisionNet v0.5.0 dense recovery.

The run audits the frozen manifest, checks that ground-truth boxes survive
encoding and decoding, then trains an aircraft-only control before the
18-class model. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.dense_train
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import cv2
import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.records import _boxes, development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.dense import (
    STRIDE,
    DenseAirportVision,
    DenseConfig,
    DenseTargets,
    component_counts,
    decode_dense,
    dense_loss,
    targets_from_sample,
)
from app.research.airportvisionnet.v2.flip import flip_image, flip_target
from app.research.airportvisionnet.v2.medium_train import _FINGERPRINT, _MANIFEST
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.sixteen import _ROOT
from app.research.airportvisionnet.v2.supervision import supervision_matrix
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "dense-recovery"
_SIZE = 640
_SEED = 4101
_BASE_LR = 1.0e-3
_CLIP = 1.0
_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_AIRCRAFT16 = {
    "steps": 800,
    "ap50": 0.50,
    "precisionAt50": 0.40,
    "recallAt50": 0.50,
    "medianCenterPxMax": 8.0,
    "blankMaxScore": 0.05,
    "flipCenterPxMax": 8.0,
    "shiftErrorPxMax": 8.0,
}
_ACCEPT = {"ap50": 0.10, "ap50To95": 0.05, "recallAt50": 0.20, "medianCenterPxMax": 50.0}


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _num(value: object) -> float | None:
    if value is None:
        return None
    return float(f"{float(value):.6g}")


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _guard() -> None:
    path = _RUNS / "status.json"
    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    pid = int(payload.get("pid") or 0)
    if pid != os.getpid() and _alive(pid) and str(payload.get("phase") or "").startswith("v0.5.0"):
        raise RuntimeError(f"Dense training is already running as pid {pid}.")


def _ordered_training() -> tuple[dict, list[dict], list[dict]]:
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != _FINGERPRINT or int(manifest.get("selected") or 0) != 1024:
        raise RuntimeError("The frozen 1,024-image manifest does not match v0.3.5.")
    samples = load_manifest()
    training_pool = [sample for sample in samples if sample.get("split") == "train"]
    by_hash = {str(sample["sha256"]): sample for sample in training_pool}
    ordered = [by_hash[str(row["sha256"])] for row in manifest["images"]]
    validation = development_samples(samples, "val", representatives_only=False)
    if len(ordered) != 1024 or len(validation) != 1439:
        raise RuntimeError(f"Resolved {len(ordered)} training images and {len(validation)} validation images.")
    return manifest, ordered, validation


def _source_mask(target: dict) -> dict:
    """Move a box whose class the source does not supervise into the ignore set."""
    supervised = target["supervised"]
    labels = target["labels"]
    if int(labels.numel()) == 0:
        return target
    keep = supervised.to(labels.device)[labels]
    copied = {key: value for key, value in target.items()}
    unknown = target["boxes"][~keep]
    copied["boxes"] = target["boxes"][keep]
    copied["labels"] = labels[keep]
    if int(unknown.numel()):
        copied["ignore_boxes"] = torch.cat((target["ignore_boxes"], unknown), dim=0)
    return copied


def _aircraft_view(target: dict) -> dict:
    labels = target["labels"]
    keep = labels == 0
    return {
        "boxes": target["boxes"][keep],
        "labels": torch.zeros(int(keep.sum()), dtype=torch.long, device=labels.device),
        "ignore_boxes": target["ignore_boxes"],
        "supervised": torch.ones(1, dtype=torch.bool, device=labels.device),
    }


def _letterbox_target(sample: dict) -> dict:
    frame = letterbox_params(int(sample["width"]), int(sample["height"]), _SIZE)
    boxes, labels = _boxes(sample, frame, supervised_only=True)
    ignored, _ignored_labels = _boxes(sample, frame, supervised_only=False)
    supervised_ids = SOURCE_SUPERVISED_DETECTION[str(sample["source"])]
    supervised = torch.tensor([class_id in supervised_ids for class_id, _name in DETECTION_CLASSES], dtype=torch.bool)
    return _source_mask({"boxes": boxes, "labels": labels, "ignore_boxes": ignored, "supervised": supervised})


def _audit(ordered: list[dict], validation: list[dict]) -> dict:
    widths: list[float] = []
    heights: list[float] = []
    outside = 0
    below_cell = 0
    collisions = 0
    placed = 0
    objects = 0
    unknown_boxes = 0
    per_class = {name: 0 for name in _NAMES}
    per_source: dict[str, dict[str, int]] = {}
    sequences: dict[str, set[str]] = {}
    areas = {"small": 0, "medium": 0, "large": 0}
    predictions = []
    truths = []
    center_errors: list[float] = []
    for sample in ordered:
        frame = letterbox_params(int(sample["width"]), int(sample["height"]), _SIZE)
        raw_boxes, raw_labels = _boxes(sample, frame, supervised_only=True)
        allowed = SOURCE_SUPERVISED_DETECTION[str(sample["source"])]
        for label in raw_labels.tolist():
            if DETECTION_CLASSES[int(label)][0] not in allowed:
                unknown_boxes += 1
        raw = _letterbox_target(sample)
        encoded = targets_from_sample(raw, classes=18, height=_SIZE, width=_SIZE)
        below_cell += encoded.below_cell
        collisions += encoded.collisions
        placed += encoded.placed
        objects += int(raw["labels"].shape[0])
        source = str(sample["source"])
        per_source.setdefault(source, {"images": 0, "boxes": 0})
        per_source[source]["images"] += 1
        per_source[source]["boxes"] += int(raw["labels"].shape[0])
        sequences.setdefault(source, set()).add(str(sample["sequence_id"]))
        for box, label in zip(raw["boxes"], raw["labels"], strict=True):
            width = float(box[2] - box[0])
            height = float(box[3] - box[1])
            widths.append(width)
            heights.append(height)
            per_class[_NAMES[int(label)]] += 1
            if float(box.min()) < -1 or float(box[2]) > _SIZE + 1 or float(box[3]) > _SIZE + 1:
                outside += 1
            area = max(width, 0.0) * max(height, 0.0)
            areas["small" if area < 32 * 32 else "medium" if area < 96 * 96 else "large"] += 1
        decoded = decode_dense(oracle_outputs_cpu(encoded), (_SIZE, _SIZE))[0]
        predictions.append({"boxes": decoded[:, :4], "scores": decoded[:, 4], "labels": decoded[:, 5].long()})
        truths.append({"boxes": raw["boxes"], "labels": raw["labels"], "ignore": raw["ignore_boxes"]})
        center_errors.extend(_center_errors(decoded, raw["boxes"], raw["labels"]))
    checked = ordered[:8]
    mismatches = 0
    for sample in checked:
        _image, loaded = prepare_detection(sample, _SIZE, torch.device("cpu"))
        loaded = _source_mask(loaded)
        expected = _letterbox_target(sample)
        if loaded["boxes"].shape != expected["boxes"].shape or not torch.allclose(loaded["boxes"], expected["boxes"], atol=1e-4):
            mismatches += 1
    train_hashes = {str(sample["sha256"]) for sample in ordered}
    val_hashes = {str(sample["sha256"]) for sample in validation}
    train_sequences = {str(sample["sequence_id"]) for sample in ordered}
    val_sequences = {str(sample["sequence_id"]) for sample in validation}
    scored = summarize_detections(predictions, truths, _NAMES)
    ordered_widths = sorted(widths)
    report = {
        "images": len(ordered),
        "objects": objects,
        "placed": placed,
        "sameCellCollisions": collisions,
        "belowOneStride4Cell": below_cell,
        "boxesOutsideCanvas": outside,
        "loaderMismatches": mismatches,
        "loaderImagesChecked": len(checked),
        "stridePx": STRIDE,
        "size": {
            "medianWidth": ordered_widths[len(ordered_widths) // 2] if ordered_widths else None,
            "medianHeight": sorted(heights)[len(heights) // 2] if heights else None,
            "areas": areas,
        },
        "perClass": per_class,
        "perSource": per_source,
        "supervision": supervision_matrix(),
        "unknownClassPolicy": "A class the source does not supervise has heatmap weight zero. It is not a background negative. Quarantine boxes are ignore cells.",
        "leakage": {
            "sharedHashes": len(train_hashes & val_hashes),
            "sharedSequences": len(train_sequences & val_sequences),
            "trainSequences": {source: len(values) for source, values in sequences.items()},
        },
        "oracle": {
            "ap50": _num(scored["ap50"]),
            "ap50To95": _num(scored["ap50To95"]),
            "recallAt50": _num(scored["recallAt50"]),
            "medianCenterPx": _num(sorted(center_errors)[len(center_errors) // 2]) if center_errors else None,
            "matched": len(center_errors),
        },
        "unknownBoxesMovedToIgnore": unknown_boxes,
    }
    _write(_RUNS / "audit.json", report)
    return report


def oracle_outputs_cpu(encoded: DenseTargets) -> dict[str, torch.Tensor]:
    from app.research.airportvisionnet.v2.dense import oracle_outputs

    return oracle_outputs(encoded)


def _center_errors(decoded: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor) -> list[float]:
    if decoded.numel() == 0 or boxes.numel() == 0:
        return []
    used: set[int] = set()
    errors: list[float] = []
    order = torch.argsort(decoded[:, 4], descending=True)
    for index in order.tolist():
        label = int(decoded[index, 5])
        same = [gt for gt in range(int(labels.shape[0])) if int(labels[gt]) == label and gt not in used]
        if not same:
            continue
        overlap = box_iou(decoded[index : index + 1, :4], boxes[same])[0]
        best = int(overlap.argmax())
        if float(overlap[best]) < 0.5:
            continue
        gt = same[best]
        used.add(gt)
        pred = decoded[index, :4]
        truth = boxes[gt]
        dx = float((pred[0] + pred[2]) * 0.5 - (truth[0] + truth[2]) * 0.5)
        dy = float((pred[1] + pred[3]) * 0.5 - (truth[1] + truth[3]) * 0.5)
        errors.append(math.hypot(dx, dy))
    return errors


def _learning_rate(step: int, total: int) -> float:
    warmup = min(100, max(1, total // 10))
    if step <= warmup:
        return _BASE_LR * step / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return _BASE_LR * 0.5 * (1.0 + math.cos(math.pi * progress))


def _set_lr(optimizer: torch.optim.Optimizer, value: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = value


def _augment(image: torch.Tensor, target: dict, generator: torch.Generator) -> tuple[torch.Tensor, dict]:
    if float(torch.rand((), generator=generator)) < 0.5:
        image = flip_image(image)
        target = flip_target(target, float(image.shape[-1]))
    brightness = 1.0 + (float(torch.rand((), generator=generator)) - 0.5) * 0.3
    contrast = 1.0 + (float(torch.rand((), generator=generator)) - 0.5) * 0.3
    image = ((image - 0.5) * contrast + 0.5) * brightness
    return image.clamp(0, 1), target


def _step(
    model: DenseAirportVision,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    targets: list[DenseTargets],
    scaler: torch.amp.GradScaler | None,
) -> dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    if scaler is None:
        loss = dense_loss(model(images), targets)
        loss["total"].backward()
    else:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(images)
        loss = dense_loss(outputs, targets)
        scaler.scale(loss["total"]).backward()
        scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), _CLIP)
    finite = bool(torch.isfinite(grad)) and bool(torch.isfinite(loss["total"].detach()))
    if finite:
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
    return {
        "loss": float(loss["total"].detach()),
        "heatmap": float(loss["heatmap"]),
        "offset": float(loss["offset"]),
        "size": float(loss["size"]),
        "positives": float(loss["positives"]),
        "gradNorm": float(grad),
        "clipScale": 1.0 if float(grad) <= _CLIP else _CLIP / float(grad),
        "finite": finite,
    }


def _pack(decoded: torch.Tensor) -> dict[str, torch.Tensor]:
    if decoded.numel() == 0:
        return {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)}
    return {"boxes": decoded[:, :4].detach().cpu(), "scores": decoded[:, 4].detach().cpu(), "labels": decoded[:, 5].detach().cpu().long()}


def _score_batch(model: DenseAirportVision, samples: list[dict], device: torch.device, *, aircraft: bool) -> dict[str, object]:
    model.eval()
    predictions = []
    truths = []
    centers: list[float] = []
    pos_conf: list[float] = []
    neg_conf: list[float] = []
    before: list[float] = []
    after: list[float] = []
    width_error: list[float] = []
    height_error: list[float] = []
    peak_hits = 0
    ground_truth = 0
    classes = 1 if aircraft else 18
    names = ["aircraft"] if aircraft else _NAMES
    for start in range(0, len(samples), 4):
        chunk = samples[start : start + 4]
        images = []
        encoded_list = []
        raw_targets = []
        for sample in chunk:
            image, target = prepare_detection(sample, _SIZE, device)
            target = _source_mask(target)
            if aircraft:
                target = _aircraft_view(target)
            images.append(image)
            raw_targets.append(target)
            encoded_list.append(targets_from_sample(target, classes=classes, height=_SIZE, width=_SIZE))
        with torch.no_grad():
            outputs = model(torch.stack(images))
        decoded = decode_dense(outputs, (_SIZE, _SIZE))
        probability = outputs["heatmap"].float().sigmoid()
        offset = outputs["offset"].float().view(len(chunk), classes, 2, probability.shape[-2], probability.shape[-1])
        size = outputs["size"].float().view(len(chunk), classes, 2, probability.shape[-2], probability.shape[-1])
        for index, target in enumerate(raw_targets):
            predictions.append(_pack(decoded[index].detach().cpu()))
            truths.append({"boxes": target["boxes"].detach().cpu(), "labels": target["labels"].detach().cpu(), "ignore": target["ignore_boxes"].detach().cpu()})
            centers.extend(_center_errors(decoded[index].detach().cpu(), target["boxes"].detach().cpu(), target["labels"].detach().cpu()))
            encoded = encoded_list[index]
            valid = encoded.class_weight[:, None, None] & ~encoded.ignore[None, :, :]
            pos = encoded.positive
            neg = valid & ~pos
            if int(pos.sum()):
                pos_conf.append(float(probability[index][pos].mean()))
            if int(neg.sum()):
                neg_conf.append(float(probability[index][neg].mean()))
            found = torch.where(pos)
            for class_index, iy, ix in zip(found[0].tolist(), found[1].tolist(), found[2].tolist(), strict=True):
                true_cx = (ix + float(encoded.offset[class_index, 0, iy, ix])) * STRIDE
                true_cy = (iy + float(encoded.offset[class_index, 1, iy, ix])) * STRIDE
                pred_cx = (ix + float(offset[index, class_index, 0, iy, ix])) * STRIDE
                pred_cy = (iy + float(offset[index, class_index, 1, iy, ix])) * STRIDE
                before.append(math.hypot(ix * STRIDE - true_cx, iy * STRIDE - true_cy))
                after.append(math.hypot(pred_cx - true_cx, pred_cy - true_cy))
                width_error.append(abs(float(size[index, class_index, 0, iy, ix].exp()) - math.exp(float(encoded.log_size[class_index, 0, iy, ix]))) * STRIDE)
                height_error.append(abs(float(size[index, class_index, 1, iy, ix].exp()) - math.exp(float(encoded.log_size[class_index, 1, iy, ix]))) * STRIDE)
            boxes = target["boxes"].detach().cpu()
            labels = target["labels"].detach().cpu()
            pred = decoded[index].detach().cpu()
            ground_truth += int(labels.shape[0])
            for gt in range(int(labels.shape[0])):
                if pred.numel() == 0:
                    continue
                same = pred[:, 5].long() == int(labels[gt])
                if not bool(same.any()):
                    continue
                chosen = pred[same]
                truth = boxes[gt]
                cx = float((truth[0] + truth[2]) * 0.5)
                cy = float((truth[1] + truth[3]) * 0.5)
                pcx = (chosen[:, 0] + chosen[:, 2]) * 0.5
                pcy = (chosen[:, 1] + chosen[:, 3]) * 0.5
                if float(torch.stack(((pcx - cx).abs(), (pcy - cy).abs()), dim=-1).norm(dim=-1).min()) <= 8:
                    peak_hits += 1
    scored = summarize_detections(predictions, truths, names)
    ordered_centers = sorted(centers)
    duplicates = 0
    for prediction in predictions:
        if int(prediction["boxes"].shape[0]) < 2:
            continue
        for label in prediction["labels"].unique().tolist():
            chosen = prediction["boxes"][prediction["labels"] == label]
            if int(chosen.shape[0]) < 2:
                continue
            overlap = box_iou(chosen, chosen)
            duplicates += int(((overlap > 0.5).sum() - chosen.shape[0]) // 2)
    return {
        "ap50": _num(scored["ap50"]),
        "ap50To95": _num(scored["ap50To95"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "smallAp50": _num(scored["smallAp50"]),
        "truePositive": scored["truePositive"],
        "falsePositive": scored["falsePositive"],
        "groundTruth": scored["groundTruth"],
        "falsePositivesPerImage": _num(scored["falsePositive"] / max(1, len(samples))),
        "duplicatePairs": duplicates,
        "medianCenterPx": _num(ordered_centers[len(ordered_centers) // 2]) if ordered_centers else None,
        "centerP90Px": _num(ordered_centers[int(0.9 * (len(ordered_centers) - 1))]) if ordered_centers else None,
        "positiveConfidence": _num(sum(pos_conf) / len(pos_conf)) if pos_conf else None,
        "negativeConfidence": _num(sum(neg_conf) / len(neg_conf)) if neg_conf else None,
        "medianCenterBeforeOffsetPx": _num(sorted(before)[len(before) // 2]) if before else None,
        "medianCenterAfterOffsetPx": _num(sorted(after)[len(after) // 2]) if after else None,
        "medianWidthErrorPx": _num(sorted(width_error)[len(width_error) // 2]) if width_error else None,
        "medianHeightErrorPx": _num(sorted(height_error)[len(height_error) // 2]) if height_error else None,
        "heatmapPeakRecall8Px": _num(peak_hits / ground_truth) if ground_truth else None,
        "perClass": {
            name: {"groundTruth": values["groundTruth"], "ap50": _num(values["ap50"]) if values["ap50"] is not None else None}
            for name, values in scored["perClass"].items()
            if values["groundTruth"]
        },
    }


def _blank_max(model: DenseAirportVision, device: torch.device) -> float:
    model.eval()
    with torch.no_grad():
        outputs = model(torch.zeros(1, 3, _SIZE, _SIZE, device=device))
    return float(outputs["heatmap"].float().sigmoid().max())


def _prediction_centers(decoded: torch.Tensor) -> torch.Tensor:
    if decoded.numel() == 0:
        return torch.zeros((0, 2))
    return torch.stack(((decoded[:, 0] + decoded[:, 2]) * 0.5, (decoded[:, 1] + decoded[:, 3]) * 0.5), dim=-1)


def _nearest_errors(expected: torch.Tensor, found: torch.Tensor) -> list[float]:
    if expected.numel() == 0 or found.numel() == 0:
        return [1.0e6] * int(expected.shape[0])
    return torch.cdist(expected, found).min(dim=1).values.tolist()


def _equivariance(model: DenseAirportVision, samples: list[dict], device: torch.device) -> dict[str, float | int | None]:
    """Median distance from a transformed ground-truth center to the nearest detection.

    False positives are not paired with each other. A miss contributes a large
    distance, so a detector that ignores the transformed object cannot pass.
    """
    model.eval()
    flip_errors: list[float] = []
    shift_errors: list[float] = []
    for sample in samples:
        image, target = prepare_detection(sample, _SIZE, device)
        boxes = _aircraft_view(_source_mask(target))["boxes"]
        if int(boxes.shape[0]) == 0:
            continue
        truth = torch.stack(((boxes[:, 0] + boxes[:, 2]) * 0.5, (boxes[:, 1] + boxes[:, 3]) * 0.5), dim=-1)
        with torch.no_grad():
            flipped = decode_dense(model(flip_image(image).unsqueeze(0)), (_SIZE, _SIZE))[0].detach()
            shifted_image = torch.zeros_like(image)
            shifted_image[:, 16:, 16:] = image[:, :-16, :-16]
            shifted = decode_dense(model(shifted_image.unsqueeze(0)), (_SIZE, _SIZE))[0].detach()
        flipped_truth = torch.stack((_SIZE - truth[:, 0], truth[:, 1]), dim=-1)
        flip_errors.extend(_nearest_errors(flipped_truth, _prediction_centers(flipped)))
        moved = truth + 16
        keep = (moved[:, 0] >= 0) & (moved[:, 0] <= _SIZE) & (moved[:, 1] >= 0) & (moved[:, 1] <= _SIZE)
        shift_errors.extend(_nearest_errors(moved[keep], _prediction_centers(shifted)))
    def median(values: list[float]) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    return {
        "flipCenterPx": _num(median(flip_errors)),
        "shiftErrorPx": _num(median(shift_errors)),
        "flipWithin8": sum(value <= 8 for value in flip_errors),
        "flipObjects": len(flip_errors),
        "shiftWithin8": sum(value <= 8 for value in shift_errors),
        "shiftObjects": len(shift_errors),
    }


def _save_heatmap(probability: torch.Tensor, path: Path) -> None:
    peak = probability.detach().float().amax(0).cpu().numpy()
    image = (peak * 255).clip(0, 255).astype("uint8")
    color = cv2.applyColorMap(image, cv2.COLORMAP_JET)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", color)[1].tofile(str(path))


def _profile(device: torch.device) -> dict[str, object]:
    model = DenseAirportVision().to(device)
    image = torch.rand(4, 3, _SIZE, _SIZE, device=device)
    boxes = torch.tensor([[80.0, 80.0, 200.0, 180.0]], device=device)
    encoded = targets_from_sample(
        {
            "boxes": boxes,
            "labels": torch.tensor([0], device=device),
            "ignore_boxes": torch.zeros((0, 4), device=device),
            "supervised": torch.ones(18, dtype=torch.bool, device=device),
        },
        classes=18,
        height=_SIZE,
        width=_SIZE,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=_BASE_LR, weight_decay=1.0e-4)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        row = _step(model, optimizer, image, [encoded, encoded, encoded, encoded], None)
        if not row["finite"]:
            raise RuntimeError("The dense profile step was not finite.")
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    outputs = model(image[:1])
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - started) * 1000
    decode_dense(outputs, (_SIZE, _SIZE))
    report = {
        "parameters": model.parameter_count(),
        "components": component_counts(model),
        "inferenceMs": infer_ms,
        "peakAllocated": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        "peakReserved": int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else 0,
        "batch": 4,
        "finite": True,
    }
    del model, optimizer, image
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _write(_RUNS / "hardware.json", report)
    return report


def _amp_ok(model: DenseAirportVision, batch: torch.Tensor, targets: list[DenseTargets]) -> bool:
    """Four fp16 steps. One finite probe is not enough: multiclass step 4 overflowed."""
    if batch.device.type != "cuda":
        return False
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    scaler = torch.amp.GradScaler("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=_BASE_LR, weight_decay=1.0e-4)
    try:
        for _ in range(4):
            row = _step(model, optimizer, batch, targets, scaler)
            if not row["finite"]:
                print(json.dumps({"amp": False, "reason": "non-finite fp16 gradient"}), flush=True)
                return False
        return True
    except RuntimeError as exc:
        print(json.dumps({"amp": False, "reason": str(exc)}), flush=True)
        return False
    finally:
        model.load_state_dict(state)
        model.zero_grad(set_to_none=True)


def _train(
    name: str,
    samples: list[dict],
    validation: list[dict] | None,
    device: torch.device,
    *,
    aircraft: bool,
    epochs: int,
    steps: int | None,
    batch_size: int,
) -> dict[str, object]:
    directory = _RUNS / name
    directory.mkdir(parents=True, exist_ok=True)
    classes = 1 if aircraft else 18
    torch.manual_seed(_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(_SEED)
    model = DenseAirportVision(DenseConfig(classes=classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=_BASE_LR, weight_decay=1.0e-4)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(_SEED)
    latest = directory / "latest.pt"
    config = {"variant": "dense-aircraft" if aircraft else "dense", "classes": classes, "seed": _SEED}
    completed = 0
    use_amp: bool | None = None
    scaler: torch.amp.GradScaler | None = None
    if latest.is_file():
        preview = torch.load(latest, map_location="cpu", weights_only=False)
        use_amp = preview.get("scaler") is not None
        del preview
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact", scaler=scaler)
        completed = int(payload["globalStep"])
        state = (payload.get("extra") or {}).get("generator")
        if state is not None:
            generator.set_state(state)
    cached = []
    for sample in samples:
        image, target = prepare_detection(sample, _SIZE, torch.device("cpu"))
        target = _source_mask(target)
        if aircraft:
            target = _aircraft_view(target)
        cached.append((image, target))
    total = steps if steps is not None else epochs * math.ceil(len(cached) / batch_size)
    if use_amp is None:
        use_amp = True
        for start in range(0, min(len(cached), 16), 4):
            chosen = [cached[(start + offset) % len(cached)] for offset in range(min(4, len(cached)))]
            probe = torch.stack([image for image, _target in chosen]).to(device)
            probe_targets = [
                targets_from_sample(_move_target(target, device), classes=classes, height=_SIZE, width=_SIZE) for _image, target in chosen
            ]
            if not _amp_ok(model, probe, probe_targets):
                use_amp = False
                break
        scaler = torch.amp.GradScaler("cuda") if use_amp else None
    history: list[dict] = []
    best = None
    milestones = {5, 10, 20, 30, epochs} if steps is None else set()
    print(json.dumps({"train": name, "steps": total, "completed": completed, "amp": use_amp, "images": len(cached)}), flush=True)
    if steps is None and validation is not None and completed == 0 and not (directory / "epoch-0.json").is_file():
        metrics = _score_batch(model, validation, device, aircraft=aircraft)
        metrics["epoch"] = 0
        metrics["step"] = 0
        _write(directory / "epoch-0.json", metrics)
        best = metrics
        print(json.dumps({"eval": name, "epoch": 0, "ap50": metrics["ap50"]}), flush=True)
        model.train()
    while completed < total:
        step = completed + 1
        _set_lr(optimizer, _learning_rate(step, total))
        start = ((step - 1) * batch_size) % len(cached)
        chosen = [cached[(start + offset) % len(cached)] for offset in range(batch_size)]
        images = []
        targets = []
        for image, target in chosen:
            image, target = _augment(image, target, generator)
            images.append(image.to(device))
            targets.append(targets_from_sample(_move_target(target, device), classes=classes, height=_SIZE, width=_SIZE))
        row = _step(model, optimizer, torch.stack(images), targets, scaler)
        completed = step
        if not row["finite"]:
            _write(directory / "failure.json", {"step": step, "reason": "non-finite update", **row})
            raise RuntimeError(f"{name} produced a non-finite update at step {step}.")
        if step == 1 or step % 100 == 0 or step == total:
            record = {"step": step, "learningRate": optimizer.param_groups[0]["lr"], **{key: _num(value) for key, value in row.items() if key != "finite"}}
            history.append(record)
            with (directory / "updates.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps({"train": name, **record}), flush=True)
            _checkpoint(directory / "latest.pt", model, optimizer, completed, config, generator, {"history": history[-20:]}, scaler)
        epoch = step * batch_size // len(cached)
        if steps is None and validation is not None and step * batch_size % len(cached) == 0 and epoch in milestones:
            metrics = _score_batch(model, validation, device, aircraft=aircraft)
            metrics["epoch"] = epoch
            metrics["step"] = step
            _write(directory / f"epoch-{int(epoch)}.json", metrics)
            if best is None or _better(metrics, best):
                best = metrics
                _checkpoint(directory / "best.pt", model, optimizer, completed, config, generator, metrics, scaler)
            print(json.dumps({"eval": name, "epoch": epoch, "ap50": metrics["ap50"], "recall": metrics["recallAt50"], "center": metrics["medianCenterPx"]}), flush=True)
            model.train()
    return {"completed": completed, "best": best, "amp": use_amp, "directory": str(directory)}


def _move_target(target: dict, device: torch.device) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in target.items()}


def _better(candidate: dict, best: dict) -> bool:
    left = (float(candidate["ap50To95"] or -1), float(candidate["ap50"] or -1), -float(candidate["step"]))
    right = (float(best["ap50To95"] or -1), float(best["ap50"] or -1), -float(best["step"]))
    return left > right


def _checkpoint(path: Path, model, optimizer, step: int, config: dict, generator: torch.Generator, best: dict, scaler) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training={"seed": _SEED, "lr": _BASE_LR, "clip": _CLIP},
        model_config=config,
        data_order=[],
        sample_position=step,
        best=best if "ap50" in best else {"ap50": None},
        role="snapshot",
        scaler=scaler,
        git=git_provenance(_ROOT),
        extra={"generator": generator.get_state(), "fingerprint": _FINGERPRINT},
    )


def _aircraft_samples(ordered: list[dict], count: int) -> list[dict]:
    chosen = []
    for sample in ordered:
        if any(int(box["classId"]) == 0 for box in sample.get("detection_boxes") or []):
            chosen.append(sample)
        if len(chosen) == count:
            break
    if len(chosen) < min(count, 16):
        raise RuntimeError(f"Only {len(chosen)} aircraft images are in the frozen manifest prefix.")
    return chosen


def _passes_aircraft16(metrics: dict, behavior: dict) -> bool:
    center = metrics["medianCenterPx"]
    return bool(
        metrics["ap50"] is not None
        and metrics["ap50"] >= _AIRCRAFT16["ap50"]
        and (metrics["precisionAt50"] or 0) >= _AIRCRAFT16["precisionAt50"]
        and (metrics["recallAt50"] or 0) >= _AIRCRAFT16["recallAt50"]
        and center is not None
        and center <= _AIRCRAFT16["medianCenterPxMax"]
        and behavior["blankMaxScore"] < _AIRCRAFT16["blankMaxScore"]
        and behavior["flipCenterPx"] is not None
        and behavior["flipCenterPx"] <= _AIRCRAFT16["flipCenterPxMax"]
        and behavior["shiftErrorPx"] is not None
        and behavior["shiftErrorPx"] <= _AIRCRAFT16["shiftErrorPxMax"]
    )


def _run_aircraft16(samples: list[dict], device: torch.device) -> dict:
    directory = _RUNS / "aircraft16"
    result_path = directory / "result.json"
    if result_path.is_file():
        return json.loads(result_path.read_text(encoding="utf-8"))
    _train("aircraft16", samples, None, device, aircraft=True, epochs=0, steps=int(_AIRCRAFT16["steps"]), batch_size=4)
    model = DenseAirportVision(DenseConfig(classes=1)).to(device)
    load_research_checkpoint(directory / "latest.pt", model, policy="weights-only")
    metrics = _score_batch(model, samples, device, aircraft=True)
    image, target = prepare_detection(samples[0], _SIZE, device)
    behavior = {"blankMaxScore": _blank_max(model, device), **_equivariance(model, samples, device)}
    behavior["imageDependenceL1"] = _image_gap(model, samples[:2], device)
    _overlay(image, _aircraft_view(_source_mask(target)), decode_dense(model(image.unsqueeze(0)), (_SIZE, _SIZE))[0], directory / "overlays" / "image-0.jpg")
    with torch.no_grad():
        heat = model(image.unsqueeze(0))["heatmap"][0].sigmoid()
    _save_heatmap(heat, directory / "overlays" / "heatmap-0.jpg")
    passed = _passes_aircraft16(metrics, behavior)
    result = {"metrics": metrics, "behavior": behavior, "passed": passed, "gate": _AIRCRAFT16}
    _write(result_path, result)
    print(json.dumps({"aircraft16": passed, "ap50": metrics["ap50"], "center": metrics["medianCenterPx"], "blank": behavior["blankMaxScore"]}), flush=True)
    return result


def _image_gap(model: DenseAirportVision, samples: list[dict], device: torch.device) -> float | None:
    if len(samples) < 2:
        return None
    model.eval()
    heats = []
    with torch.no_grad():
        for sample in samples:
            image, _target = prepare_detection(sample, _SIZE, device)
            heats.append(model(image.unsqueeze(0))["heatmap"].float().sigmoid())
    return float((heats[0] - heats[1]).abs().mean())


def main() -> None:
    _RUNS.mkdir(parents=True, exist_ok=True)
    if not (_RUNS / "config.json").is_file():
        _write(
            _RUNS / "config.json",
            {
                "experiment": "v0.5.0-dense-recovery",
                "fingerprint": _FINGERPRINT,
                "seed": _SEED,
                "baseLearningRate": _BASE_LR,
                "clip": _CLIP,
                "warmup": "one tenth of the run, capped at 100 steps",
                "schedule": "cosine",
                "aircraft16": _AIRCRAFT16,
                "acceptance": _ACCEPT,
                "stride": STRIDE,
                "initialization": "random",
                "rejected": "clip 10 was not repeated; the query decoder was not trained",
            },
        )
    _guard()
    _write(_RUNS / "status.json", {"phase": "v0.5.0-dense", "pid": os.getpid()})
    device = _device()
    if device.type != "cuda":
        raise RuntimeError("Dense training requires the CUDA device.")
    _manifest, ordered, validation = _ordered_training()
    if not (_RUNS / "audit.json").is_file():
        audit = _audit(ordered, validation)
        print(json.dumps({"audit": True, "oracleAp50": audit["oracle"]["ap50"], "collisions": audit["sameCellCollisions"], "belowCell": audit["belowOneStride4Cell"]}), flush=True)
        if audit["loaderMismatches"] or audit["leakage"]["sharedHashes"] or audit["leakage"]["sharedSequences"]:
            raise RuntimeError("The manifest audit found a loader mismatch or split leakage.")
        center = audit["oracle"]["medianCenterPx"]
        if center is None or center > 0.5:
            raise RuntimeError("The ground-truth oracle does not recover centers.")
    if not (_RUNS / "hardware.json").is_file():
        profile = _profile(device)
        print(json.dumps({"hardware": profile["parameters"], "reserved": profile["peakReserved"]}), flush=True)
    aircraft16 = _aircraft_samples(ordered, 16)
    result = _run_aircraft16(aircraft16, device)
    if not result["passed"]:
        _write(_RUNS / "status.json", {"phase": "v0.5.0-aircraft16-failed", "pid": os.getpid(), "passed": False})
        print(json.dumps({"stopped": "aircraft16", "passed": False}), flush=True)
        return
    aircraft128 = _aircraft_samples(ordered, 128)
    if not (_RUNS / "aircraft128" / "epoch-30.json").is_file():
        _train("aircraft128", aircraft128, validation, device, aircraft=True, epochs=30, steps=None, batch_size=4)
    if not (_RUNS / "multiclass" / "epoch-30.json").is_file():
        _train("multiclass", ordered, validation, device, aircraft=False, epochs=30, steps=None, batch_size=4)
    _write(_RUNS / "status.json", {"phase": "v0.5.0-complete", "pid": os.getpid()})
    print(json.dumps({"dense": "complete"}), flush=True)


if __name__ == "__main__":
    main()
