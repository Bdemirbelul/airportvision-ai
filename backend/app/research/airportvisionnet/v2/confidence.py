"""v0.5.1 confidence recovery for the frozen spatial detector.

The encoder, fusion, levels, and box head stay as they were in v0.5.0.
The audit scores the saved checkpoint. Training adds a detached IoU quality
target on positive cells and a zero target on verified background. The
background term is either a separate mean or a focal sum divided by the
positive count. A further variant writes that IoU onto the class target.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.metrics import _class_pairs, _decisions, average_precision, summarize_detections
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.v2.grounded import (
    SCORE_THRESHOLD,
    SpatialDetector,
    decode_grounded,
    grounded_loss,
    parameter_count,
)
from app.research.airportvisionnet.v2.grounded_train import (
    BATCH,
    COMPARE_STEPS,
    SEED,
    SIZE,
    _aircraft_target,
    _assign,
    _augment,
    _evaluate,
    _lr,
    _pads,
    _round_robin,
    _write,
)
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint

_ROOT = Path(__file__).resolve().parents[5]
OLD = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "grounded-recovery"
RUN = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "grounded-confidence"
CLASS_NAMES = ["aircraft"]
MODES = ("class", "quality", "product", "geometric")


def _load_context(sample: dict, device: torch.device) -> tuple[torch.Tensor, dict, torch.Tensor, torch.Tensor]:
    image, target = prepare_detection(sample, SIZE, device)
    aircraft = _aircraft_target(sample, image, target)
    other = target["labels"] != 0
    return image, aircraft, target["boxes"][other].detach(), target["ignore_boxes"].detach()


def _centers_inside(boxes: torch.Tensor, regions: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0 or regions.numel() == 0:
        return torch.zeros(boxes.shape[0], dtype=torch.bool)
    center_x = (boxes[:, 0] + boxes[:, 2]) / 2
    center_y = (boxes[:, 1] + boxes[:, 3]) / 2
    hit = (
        (center_x[:, None] >= regions[None, :, 0])
        & (center_y[:, None] >= regions[None, :, 1])
        & (center_x[:, None] < regions[None, :, 2])
        & (center_y[:, None] < regions[None, :, 3])
    )
    return hit.any(dim=1)


def _max_iou(boxes: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    from app.research.airportvisionnet.metrics import box_iou

    if boxes.numel() == 0:
        return torch.zeros(0)
    if truth.numel() == 0:
        return torch.zeros(boxes.shape[0])
    return box_iou(boxes, truth).max(dim=1).values


def _curve(predictions: list[dict[str, torch.Tensor]], truths: list[dict[str, torch.Tensor]]) -> dict[str, object]:
    matched: list[bool] = []
    scores: list[float] = []
    ground_truth = 0
    for prediction, truth in zip(predictions, truths, strict=True):
        pairs, boxes = _class_pairs(prediction, truth, 0)
        ground_truth += len(boxes)
        kept = _decisions(pairs, boxes, 0.5, "match-then-suppress")
        for flag, score, _box, _index in kept:
            matched.append(bool(flag))
            scores.append(float(score))
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    true_positive = 0
    false_positive = 0
    points: list[tuple[float, float]] = []
    for index in order:
        if matched[index]:
            true_positive += 1
        else:
            false_positive += 1
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / ground_truth if ground_truth else 0.0
        points.append((precision, recall))
    interpolated = []
    for step in range(21):
        recall_level = step / 20
        interpolated.append(max((precision for precision, recall in points if recall >= recall_level), default=0.0))
    precision_at = {}
    for target in (0.25, 0.40):
        precision_at[str(target)] = max((precision for precision, recall in points if recall >= target), default=0.0)
    recall_at = {}
    for target in (0.30, 0.50):
        eligible = [recall for precision, recall in points if precision >= target]
        recall_at[str(target)] = max(eligible, default=0.0)
    return {
        "ap50": average_precision(matched, scores, ground_truth),
        "interpolatedPrecision": interpolated,
        "precisionAtRecall": precision_at,
        "recallAtPrecision": recall_at,
        "groundTruth": ground_truth,
    }


def _empty_counts() -> dict[str, int]:
    return {"truePositive": 0, "duplicate": 0, "poorLocalization": 0, "vehicleOrInfrastructure": 0, "pad": 0, "uncertain": 0, "background": 0}


def _add_hist(histogram: torch.Tensor, values: torch.Tensor) -> None:
    if values.numel() == 0:
        return
    index = (values.detach().clamp(0, 0.999) * histogram.numel()).to(torch.long).cpu()
    histogram += torch.bincount(index.flatten(), minlength=int(histogram.numel())).to(histogram.dtype)


def _hist_summary(histogram: torch.Tensor) -> dict[str, float]:
    total = float(histogram.sum())
    if total <= 0:
        return {"count": 0}
    cumulative = torch.cumsum(histogram, dim=0) / total
    def _quantile(level: float) -> float:
        position = int(torch.searchsorted(cumulative, torch.tensor(level)).item())
        return min(position, int(histogram.numel()) - 1) / histogram.numel()
    return {"count": total, "p50": _quantile(0.5), "p90": _quantile(0.9), "meanBin": float((histogram * (torch.arange(histogram.numel()) + 0.5) / histogram.numel()).sum() / total)}


def _audit_split(model: torch.nn.Module, samples: list[dict], device: torch.device, *, full_modes: bool) -> dict[str, object]:
    model.eval()
    counts = _empty_counts()
    level_counts = {stride: _empty_counts() for stride in (4, 8, 16, 32)}
    assigned = 0
    unassigned = 0
    below_threshold = 0
    cap_suppressed = 0
    objects = 0
    assigned_cells = 0
    map_positive = torch.zeros(20)
    map_background = torch.zeros(20)
    score_true = torch.zeros(20)
    score_false = torch.zeros(20)
    class_true = torch.zeros(20)
    class_false = torch.zeros(20)
    quality_true = torch.zeros(20)
    quality_false = torch.zeros(20)
    predictions = {mode: [] for mode in MODES}
    truths: list[dict[str, torch.Tensor]] = []
    for index, sample in enumerate(samples):
        image, aircraft, other, quarantine = _load_context(sample, device)
        pads = _pads(sample, SIZE).to(device)
        levels, _stats = _assign(aircraft)
        with torch.no_grad():
            outputs = model(image.unsqueeze(0))
        objects += int(aircraft["boxes"].shape[0])
        for level_index, level in enumerate(levels):
            quality = outputs["quality"][level_index][0, 0].sigmoid()
            class_probability = outputs["logits"][level_index][0, 0].sigmoid()
            product = class_probability * quality
            positive = level["positive"]
            ignore = level["ignore"] & ~positive
            background = ~positive & ~ignore
            _add_hist(map_positive, quality[positive])
            _add_hist(map_background, quality[background])
            assigned_cells += int(positive.sum().item())
            if not bool(positive.any()):
                continue
            kth = torch.topk(product.flatten(), min(100, int(product.numel()))).values.min()
            stored = level["box"]
            for box in aircraft["boxes"]:
                owned = positive & ((stored - box.to(stored.device)).abs().sum(-1) < 1.0)
                if bool(owned.any()) and float(product[owned].max()) < float(kth):
                    cap_suppressed += 1
        modes = MODES if full_modes else ("product",)
        decoded_by_mode = {}
        for mode in modes:
            decoded_by_mode[mode] = decode_grounded(outputs, image_size=(SIZE, SIZE), score_mode=mode, score_threshold=0.0)[0]
        product_boxes = decoded_by_mode["product"]
        truth = {"boxes": aircraft["boxes"].cpu(), "labels": aircraft["labels"].cpu(), "ignore": aircraft["ignore_boxes"].cpu()}
        truths.append(truth)
        for mode in MODES:
            if mode not in decoded_by_mode:
                predictions[mode].append({"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)})
            else:
                decoded = decoded_by_mode[mode]
                predictions[mode].append({"boxes": decoded["boxes"].cpu(), "scores": decoded["scores"].cpu(), "labels": decoded["labels"].cpu()})
        boxes = product_boxes["boxes"].detach()
        if boxes.numel() == 0:
            if index % 200 == 0:
                print(f"audit {index}/{len(samples)}", flush=True)
            continue
        aircraft_iou = _max_iou(boxes, aircraft["boxes"])
        other_iou = _max_iou(boxes, other)
        on_pad = _centers_inside(boxes, pads)
        on_quarantine = _centers_inside(boxes, quarantine)
        from app.research.airportvisionnet.metrics import box_iou

        paired = box_iou(boxes, aircraft["boxes"]) if aircraft["boxes"].numel() else torch.zeros((boxes.shape[0], 0))
        order = product_boxes["scores"].argsort(descending=True)
        used: set[int] = set()
        for pred_index in order.tolist():
            if float(product_boxes["scores"][pred_index]) < SCORE_THRESHOLD:
                below_threshold += 1
                continue
            match = int(paired[pred_index].argmax().item()) if paired.shape[1] else -1
            best = float(paired[pred_index, match]) if match >= 0 else 0.0
            if best >= 0.5 and match not in used:
                label = "truePositive"
                used.add(match)
            elif best >= 0.5:
                label = "duplicate"
            elif best >= 0.1:
                label = "poorLocalization"
            elif other_iou.numel() and float(other_iou[pred_index]) >= 0.3:
                label = "vehicleOrInfrastructure"
            elif bool(on_pad[pred_index]):
                label = "pad"
            elif bool(on_quarantine[pred_index]):
                label = "uncertain"
            else:
                label = "background"
            counts[label] += 1
            stride = int(product_boxes["level"][pred_index].item())
            level_counts[stride][label] += 1
            center_x = float((boxes[pred_index, 0] + boxes[pred_index, 2]) / 2)
            center_y = float((boxes[pred_index, 1] + boxes[pred_index, 3]) / 2)
            cell_assigned = False
            for level in levels:
                level_stride = int(level["stride"])
                row = min(max(int(center_y // level_stride), 0), int(level["positive"].shape[0]) - 1)
                col = min(max(int(center_x // level_stride), 0), int(level["positive"].shape[1]) - 1)
                if bool(level["positive"][row, col]):
                    cell_assigned = True
            if cell_assigned:
                assigned += 1
            else:
                unassigned += 1
            score = product_boxes["scores"][pred_index : pred_index + 1].cpu()
            class_score = product_boxes["classProbability"][pred_index : pred_index + 1].cpu()
            quality_score = product_boxes["qualityProbability"][pred_index : pred_index + 1].cpu()
            if label == "truePositive":
                _add_hist(score_true, score)
                _add_hist(class_true, class_score)
                _add_hist(quality_true, quality_score)
            else:
                _add_hist(score_false, score)
                _add_hist(class_false, class_score)
                _add_hist(quality_false, quality_score)
        if index % 200 == 0:
            print(f"audit {index}/{len(samples)} {counts}", flush=True)
    metrics = {}
    curves = {}
    for mode, rows in predictions.items():
        if not full_modes and mode != "product":
            continue
        kept = []
        for row in rows:
            selected = row["scores"] >= SCORE_THRESHOLD
            kept.append({"boxes": row["boxes"][selected], "scores": row["scores"][selected], "labels": row["labels"][selected]})
        summary = summarize_detections(kept, truths, CLASS_NAMES)
        metrics[mode] = {
            "ap50": summary["ap50"],
            "ap50To95": summary["ap50To95"],
            "precisionAt50": summary["precisionAt50"],
            "recallAt50": summary["recallAt50"],
            "falsePositive": summary["falsePositive"],
            "truePositive": summary["truePositive"],
            "falsePositivesPerImage": int(summary["falsePositive"]) / max(len(samples), 1),
        }
        curves[mode] = _curve(rows, truths)
    return {
        "images": len(samples),
        "objects": objects,
        "assignedCells": assigned_cells,
        "capSuppressedAssignments": cap_suppressed,
        "decodedAssigned": assigned,
        "decodedUnassigned": unassigned,
        "top100BelowThreshold": below_threshold,
        "categories": counts,
        "qualityOnPositiveCells": _hist_summary(map_positive),
        "qualityOnBackgroundCells": _hist_summary(map_background),
        "combinedScoreTruePositive": _hist_summary(score_true),
        "combinedScoreFalsePositive": _hist_summary(score_false),
        "classProbabilityTruePositive": _hist_summary(class_true),
        "classProbabilityFalsePositive": _hist_summary(class_false),
        "qualityProbabilityTruePositive": _hist_summary(quality_true),
        "qualityProbabilityFalsePositive": _hist_summary(quality_false),
        "metricsAt05": metrics,
        "curves": curves,
        "levelCounts": {str(key): value for key, value in level_counts.items()},
    }


def _blank_components(model: torch.nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        blank = model(torch.zeros(1, 3, SIZE, SIZE, device=device))
        noise = model(torch.rand(1, 3, SIZE, SIZE, device=device))
    def _peak(outputs: dict) -> dict[str, float]:
        class_peak = 0.0
        quality_peak = 0.0
        product_peak = 0.0
        above = 0
        for logits, quality in zip(outputs["logits"], outputs["quality"], strict=True):
            class_probability = logits.sigmoid()
            quality_probability = quality.sigmoid()
            product = class_probability * quality_probability
            class_peak = max(class_peak, float(class_probability.max()))
            quality_peak = max(quality_peak, float(quality_probability.max()))
            product_peak = max(product_peak, float(product.max()))
            above += int((product > SCORE_THRESHOLD).sum().item())
        return {"classPeak": class_peak, "qualityPeak": quality_peak, "productPeak": product_peak, "cellsAbove05": above}
    return {"blank": _peak(blank), "noise": _peak(noise), "definition": "peak is the maximum over every cell and class, before top-K and NMS"}


def _gradient_probe(model: torch.nn.Module, samples: list[dict], device: torch.device) -> dict[str, float]:
    model.train()
    images = []
    targets = []
    for sample in samples[:BATCH]:
        image, aircraft, _other, _quarantine = _load_context(sample, device)
        images.append(image)
        targets.append(_assign(aircraft))
    outputs = model(torch.stack(images))
    current = grounded_loss(outputs, targets)
    proposed = grounded_loss(outputs, targets, quality_target="iou", background_quality=True)
    model.zero_grad(set_to_none=True)
    proposed["total"].backward(retain_graph=True)
    proposed_norm = float(model.quality_head.weight.grad.detach().norm())
    model.zero_grad(set_to_none=True)
    current["total"].backward()
    current_norm = float(model.quality_head.weight.grad.detach().norm())
    return {
        "currentQualityHeadNorm": current_norm,
        "proposedQualityHeadNorm": proposed_norm,
        "currentQualityLoss": float(current["quality"]),
        "proposedQualityPositive": float(proposed["qualityPositive"]),
        "proposedQualityNegative": float(proposed["qualityNegative"]),
    }


def _train(
    samples: list[dict],
    validation: list[dict],
    device: torch.device,
    *,
    name: str = "background-quality",
    loss_kwargs: dict | None = None,
    seed: int = SEED,
) -> dict[str, object]:
    directory = RUN / name
    loss_kwargs = loss_kwargs or {"quality_target": "iou", "background_quality": True}
    torch.manual_seed(seed)
    directory.mkdir(parents=True, exist_ok=True)
    model = SpatialDetector().to(device)
    if parameter_count(model) != 4_709_724:
        raise RuntimeError(f"Parameter count changed to {parameter_count(model)}.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    latest = directory / "latest.pt"
    cursor = 0
    if latest.exists():
        loaded = load_research_checkpoint(latest, model, optimizer)
        cursor = int(loaded["globalStep"])
    clipped = 0
    updates = 0
    model.train()
    while cursor < COMPARE_STEPS:
        batch_images = []
        batch_targets = []
        for offset in range(BATCH):
            sample = samples[(cursor * BATCH + offset) % len(samples)]
            image, aircraft, _other, _quarantine = _load_context(sample, device)
            image, aircraft = _augment(image, aircraft, generator)
            batch_images.append(image)
            batch_targets.append(_assign(aircraft))
        optimizer.param_groups[0]["lr"] = _lr(cursor, COMPARE_STEPS, 1e-3)
        optimizer.zero_grad(set_to_none=True)
        loss = grounded_loss(model(torch.stack(batch_images)), batch_targets, **loss_kwargs)
        if not torch.isfinite(loss["total"]):
            raise RuntimeError(f"non-finite loss at step {cursor}")
        loss["total"].backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        optimizer.step()
        cursor += 1
        updates += 1
        if grad_norm > 1:
            clipped += 1
        if updates % 25 == 0 or cursor >= COMPARE_STEPS:
            print(
                f"background step {cursor} loss {float(loss['total'].detach()):.4f} "
                f"q+ {float(loss['qualityPositive']):.4f} q-mean {float(loss['qualityNegative']):.4f} "
                f"q-contrib {float(loss['qualityNegativeContribution']):.4f} "
                f"grad {grad_norm:.3f}",
                flush=True,
            )
            save_research_checkpoint(
                latest,
                model,
                optimizer,
                global_step=cursor,
                training={"learningRate": 1e-3, "steps": COMPARE_STEPS, **{key: str(value) for key, value in loss_kwargs.items()}},
                model_config={"variant": "grounded-medium", "parameters": parameter_count(model)},
                data_order=[str(sample["image"]) for sample in samples],
                sample_position=cursor % len(samples),
                best={},
                role="snapshot",
                git=git_provenance(_ROOT),
                extra={"generator": generator.get_state(), "clipped": clipped, "updates": updates},
            )
    metrics = _evaluate(model, validation, device, spatial=True)
    training_metrics = _evaluate(model, samples, device, spatial=True)
    payload = {
        "steps": cursor,
        "parameters": parameter_count(model),
        "clippedFraction": clipped / max(updates, 1),
        "validation": metrics,
        "training": training_metrics,
    }
    _write(directory / "metrics.json", payload)
    return payload


def _train_iou_class(samples: list[dict], validation: list[dict], device: torch.device) -> dict[str, object]:
    """Same background-quality loss, with detached IoU as the positive class target."""
    return _train(
        samples,
        validation,
        device,
        name="iou-class",
        loss_kwargs={"quality_target": "iou", "background_quality": True, "class_target": "iou"},
    )


def _output_peak(outputs: dict) -> dict[str, float]:
    class_peak = 0.0
    quality_peak = 0.0
    product_peak = 0.0
    above = 0
    for logits, quality in zip(outputs["logits"], outputs["quality"], strict=True):
        class_probability = logits.sigmoid()
        quality_probability = quality.sigmoid()
        product = class_probability * quality_probability
        class_peak = max(class_peak, float(class_probability.max()))
        quality_peak = max(quality_peak, float(quality_probability.max()))
        product_peak = max(product_peak, float(product.max()))
        above += int((product > SCORE_THRESHOLD).sum().item())
    return {"classPeak": class_peak, "qualityPeak": quality_peak, "productPeak": product_peak, "cellsAbove05": above}


def _gradient_report(model: torch.nn.Module, samples: list[dict], device: torch.device) -> dict[str, object]:
    """One frozen batch. Measures the v0.5.0 loss, the separate-mean background loss, and focal background loss."""
    model.train()
    images = []
    targets = []
    for sample in samples[:BATCH]:
        image, aircraft, _other, _quarantine = _load_context(sample, device)
        images.append(image)
        targets.append(_assign(aircraft))
    specs = (
        ("v050", {}),
        ("backgroundMean", {"quality_target": "iou", "background_quality": True, "negative_quality": "mean"}),
        ("backgroundFocal", {"quality_target": "iou", "background_quality": True, "negative_quality": "focal"}),
    )
    rows: dict[str, object] = {}
    for name, kwargs in specs:
        model.zero_grad(set_to_none=True)
        outputs = model(torch.stack(images))
        for key in ("logits", "distances", "offsets", "quality"):
            for tensor in outputs[key]:
                tensor.retain_grad()
        loss = grounded_loss(outputs, targets, **kwargs)
        loss["total"].backward()
        levels: dict[str, dict[str, float]] = {}
        positive_class = 0.0
        negative_class = 0.0
        positive_quality = 0.0
        negative_quality = 0.0
        box_grad = 0.0
        for index, stride in enumerate((4, 8, 16, 32)):
            logit_grad = outputs["logits"][index].grad
            quality_grad = outputs["quality"][index].grad
            distance_grad = outputs["distances"][index].grad
            offset_grad = outputs["offsets"][index].grad
            levels[str(stride)] = {
                "logits": 0.0 if logit_grad is None else float(logit_grad.norm()),
                "quality": 0.0 if quality_grad is None else float(quality_grad.norm()),
                "distances": 0.0 if distance_grad is None else float(distance_grad.norm()),
                "offsets": 0.0 if offset_grad is None else float(offset_grad.norm()),
            }
            if logit_grad is None or quality_grad is None or distance_grad is None:
                continue
            for batch_index, (level_targets, _stats) in enumerate(targets):
                positive = level_targets[index]["positive"]
                background = ~positive & ~level_targets[index]["ignore"]
                positive_class += float(logit_grad[batch_index][:, positive].pow(2).sum())
                negative_class += float(logit_grad[batch_index][:, background].pow(2).sum())
                positive_quality += float(quality_grad[batch_index][:, positive].pow(2).sum())
                negative_quality += float(quality_grad[batch_index][:, background].pow(2).sum())
                box_grad += float(distance_grad[batch_index][:, positive].pow(2).sum())
        heads = {}
        for head_name in ("class_head", "quality_head", "box_head", "offset_head"):
            weight = getattr(model, head_name).weight.grad
            heads[head_name] = float(weight.detach().norm()) if weight is not None else 0.0
        rows[name] = {
            "loss": float(loss["total"].detach()),
            "qualityPositive": float(loss["qualityPositive"]),
            "qualityNegativeMean": float(loss["qualityNegative"]),
            "qualityNegativeContribution": float(loss["qualityNegativeContribution"]),
            "heads": heads,
            "levels": levels,
            "positiveClassGradNorm": positive_class ** 0.5,
            "negativeClassGradNorm": negative_class ** 0.5,
            "positiveQualityGradNorm": positive_quality ** 0.5,
            "negativeQualityGradNorm": negative_quality ** 0.5,
            "boxGradNorm": box_grad ** 0.5,
        }
    return rows


def _scene_probes(model: torch.nn.Module, samples: list[dict], device: torch.device) -> dict[str, object]:
    from app.research.airportvisionnet.metrics import box_iou
    from app.research.airportvisionnet.v2.grounded_train import _dependency

    model.eval()
    dependency = _dependency(model, samples, device)
    components = _blank_components(model, device)
    image, aircraft, _other, _quarantine = _load_context(samples[0], device)
    boxes = aircraft["boxes"]
    with torch.no_grad():
        masked = image.clone()
        for box in boxes:
            x1, y1, x2, y2 = (int(max(0, min(SIZE - 1, float(value)))) for value in box)
            if x2 > x1 and y2 > y1:
                masked[:, y1:y2, x1:x2] = 0.5
        masked_outputs = model(masked.unsqueeze(0))
        masked_decoded = decode_grounded(masked_outputs, image_size=(SIZE, SIZE))[0]
        blank_outputs = model(torch.zeros(1, 3, SIZE, SIZE, device=device))
        blank_decoded = decode_grounded(blank_outputs, image_size=(SIZE, SIZE))[0]
        from app.research.airportvisionnet.geometry import letterbox_params

        frame = letterbox_params(int(samples[0]["width"]), int(samples[0]["height"]), SIZE)
        content_left = int(frame.pad_x)
        content_top = int(frame.pad_y)
        content_right = int(frame.pad_x + frame.resized_width)
        content_bottom = int(frame.pad_y + frame.resized_height)
        found = None
        window = 160
        if content_right - content_left >= window and content_bottom - content_top >= window:
            for top in range(content_top, content_bottom - window + 1, 40):
                for left in range(content_left, content_right - window + 1, 40):
                    candidate = torch.tensor([[float(left), float(top), float(left + window), float(top + window)]], device=device)
                    clear = boxes.numel() == 0 or float(box_iou(candidate, boxes).max()) == 0.0
                    if clear:
                        found = (left, top)
                        break
                if found is not None:
                    break
        if found is None:
            crop_report: dict[str, object] = {"found": False, "window": window}
        else:
            left, top = found
            canvas = torch.full_like(image, 0.5)
            canvas[:, top : top + window, left : left + window] = image[:, top : top + window, left : left + window]
            crop_outputs = model(canvas.unsqueeze(0))
            crop_decoded = decode_grounded(crop_outputs, image_size=(SIZE, SIZE))[0]
            crop_report = {
                "found": True,
                "left": left,
                "top": top,
                "window": window,
                "peaks": _output_peak(crop_outputs),
                "decodedCount": int(crop_decoded["boxes"].shape[0]),
            }
    return {
        **dependency,
        **components,
        "blankDecodedCount": int(blank_decoded["boxes"].shape[0]),
        "objectMasked": {**_output_peak(masked_outputs), "decodedCount": int(masked_decoded["boxes"].shape[0]), "aircraftBoxes": int(boxes.shape[0])},
        "backgroundCrop": crop_report,
    }


def _save_overlays(model: torch.nn.Module, validation: list[dict], device: torch.device, name: str) -> dict[str, object]:
    from app.research.airportvisionnet.metrics import box_iou
    from app.research.airportvisionnet.sanity import _overlay
    from app.research.airportvisionnet.v2.grounded_train import _load

    model.eval()
    overlay_dir = _ROOT / "docs" / "research" / "airportvisionnet-v0.5.1-overlays"
    worst = None
    best = None
    with torch.no_grad():
        for index, sample in enumerate(validation[:40]):
            image, target = _load(sample, device)
            decoded = decode_grounded(model(image.unsqueeze(0)), image_size=(SIZE, SIZE))[0]
            truth = target["boxes"]
            count = int(decoded["boxes"].shape[0])
            if truth.numel() == 0 or count == 0:
                true_positive = 0
                false_positive = count
            else:
                overlap = box_iou(decoded["boxes"], truth).max(dim=1).values
                true_positive = int((overlap >= 0.5).sum().item())
                false_positive = count - true_positive
            record = (image, target, decoded["boxes"])
            if worst is None or false_positive > worst[0]:
                worst = (false_positive, index, record)
            if best is None or true_positive > best[0]:
                best = (true_positive, index, record)
    saved = {}
    if worst is not None:
        path = overlay_dir / f"{name}-false-positive.jpg"
        _overlay(worst[2][0], worst[2][1], worst[2][2], path)
        saved["falsePositive"] = {"path": str(path), "count": worst[0], "validationIndex": worst[1]}
    if best is not None:
        path = overlay_dir / f"{name}-true-positive.jpg"
        _overlay(best[2][0], best[2][1], best[2][2], path)
        saved["truePositive"] = {"path": str(path), "count": best[0], "validationIndex": best[1]}
    return saved


def _claim_run() -> bool:
    status_path = RUN / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("state") == "running" and int(status.get("pid", 0)) > 0:
            result = subprocess.run(["tasklist", "/FI", f"PID eq {int(status['pid'])}"], check=False, capture_output=True, text=True)
            if str(status["pid"]) in result.stdout:
                print(f"already running pid {status['pid']}", flush=True)
                return False
    RUN.mkdir(parents=True, exist_ok=True)
    _write(status_path, {"state": "running", "pid": os.getpid()})
    return True


def main() -> None:
    if not _claim_run():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("The confidence run requires CUDA.")
    torch.manual_seed(SEED)
    catalog = load_manifest()
    training = _round_robin(development_samples(catalog, "train", representatives_only=False), 128)
    validation = development_samples(catalog, "val", representatives_only=False)
    _write(
        RUN / "config.json",
        {
            "seed": SEED,
            "steps": COMPARE_STEPS,
            "qualityTarget": "detached IoU on positives, 0 on verified background",
            "qualityNormalization": "positive mean plus negative mean; focal negatives are summed and divided by the positive count",
            "focalNegativeQuality": "focal_binary gamma 2 alpha 0.25 on verified background only",
            "parameters": 4709724,
            "checkpoint": str(OLD / "aircraft128" / "latest.pt"),
            "git": git_provenance(_ROOT),
        },
    )
    if not (RUN / "forensic.json").exists():
        model = SpatialDetector().to(device)
        load_research_checkpoint(OLD / "aircraft128" / "latest.pt", model, policy="weights-only")
        print("forensic validation", flush=True)
        validation_report = _audit_split(model, validation, device, full_modes=True)
        print("forensic training", flush=True)
        training_report = _audit_split(model, training, device, full_modes=False)
        probe = _gradient_probe(model, training, device)
        blank = _blank_components(model, device)
        _write(RUN / "forensic.json", {"validation": validation_report, "training": training_report, "gradients": probe, "blank": blank})
        print(json.dumps({"validation": validation_report["categories"], "metrics": validation_report["metricsAt05"], "blank": blank}), flush=True)
    if not (RUN / "background-quality" / "metrics.json").exists():
        _train(training, validation, device)
    if not (RUN / "background-quality" / "dependency.json").exists():
        trained = SpatialDetector().to(device)
        load_research_checkpoint(RUN / "background-quality" / "latest.pt", trained, policy="weights-only")
        from app.research.airportvisionnet.v2.grounded_train import _dependency

        _write(RUN / "background-quality" / "dependency.json", {**_dependency(trained, training, device), **_blank_components(trained, device)})
        class_metrics = _evaluate(trained, validation, device, spatial=True, score_mode="class")
        _write(RUN / "background-quality" / "class-score.json", class_metrics)
    if not (RUN / "iou-class" / "metrics.json").exists():
        _train_iou_class(training, validation, device)
    if not (RUN / "iou-class-seed-4102" / "metrics.json").exists():
        _train(
            training,
            validation,
            device,
            name="iou-class-seed-4102",
            loss_kwargs={"quality_target": "iou", "background_quality": True, "class_target": "iou"},
            seed=4102,
        )
    if not (RUN / "gradient-diagnostics.json").exists():
        frozen = SpatialDetector().to(device)
        load_research_checkpoint(OLD / "aircraft128" / "latest.pt", frozen, policy="weights-only")
        print("gradient diagnostics", flush=True)
        _write(RUN / "gradient-diagnostics.json", _gradient_report(frozen, training, device))
    for inspected in ("background-quality", "iou-class"):
        _inspect_checkpoint(inspected, training, validation, device)
    if not (RUN / "focal-quality" / "metrics.json").exists():
        _train(
            training,
            validation,
            device,
            name="focal-quality",
            loss_kwargs={"quality_target": "iou", "background_quality": True, "negative_quality": "focal"},
            seed=SEED,
        )
    _inspect_checkpoint("focal-quality", training, validation, device)
    _write(RUN / "status.json", {"state": "complete", "pid": os.getpid()})


def _inspect_checkpoint(name: str, training: list[dict], validation: list[dict], device: torch.device) -> None:
    directory = RUN / name
    if not (directory / "latest.pt").exists():
        return
    scene_path = directory / "scene-probes.json"
    overlay_path = directory / "overlays.json"
    if scene_path.exists() and overlay_path.exists():
        return
    model = SpatialDetector().to(device)
    load_research_checkpoint(directory / "latest.pt", model, policy="weights-only")
    if not scene_path.exists():
        print(f"scene {name}", flush=True)
        _write(scene_path, _scene_probes(model, training, device))
    if not overlay_path.exists():
        print(f"overlay {name}", flush=True)
        _write(overlay_path, _save_overlays(model, validation, device, name))


if __name__ == "__main__":
    main()
