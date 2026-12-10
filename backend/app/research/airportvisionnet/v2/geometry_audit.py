"""Geometric decomposition of the v0.2.2 four-image checkpoints.

Oracle substitutions are upper bounds. They use the checkpoint's assignment
and do not train. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.geometry_audit
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.criterion import supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.stability_probe import _duplicates

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "stability"
_RECORD = _DOCS / "airportvisionnet-v0.2.3-geometry-audit.json"


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _paired_iou(boxes: torch.Tensor, truth: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.new_zeros(0)
    return box_iou(cxcywh_to_xyxy(boxes, height, width), cxcywh_to_xyxy(truth, height, width)).diag().reshape(-1)


def _score_tensors(logits: torch.Tensor, boxes: torch.Tensor, targets: list[dict], image_size: tuple[int, int]) -> dict[str, object]:
    decoded = decode_queries({"logits": logits, "boxes": boxes}, image_size, score_threshold=0.05)
    scored = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    return {
        "ap50": _num(float(scored["ap50"])),
        "precisionAt50": _num(float(scored["precisionAt50"])),
        "recallAt50": _num(float(scored["recallAt50"])),
        "meanMatchedIou": _num(float(scored["meanMatchedIou"])),
        "decoded": int(sum(int(rows.shape[0]) for rows in decoded)),
        "perClass": {
            name: {
                "groundTruth": values["groundTruth"],
                "ap50": _num(float(values["ap50"])),
                "precisionAt50": _num(float(values["precisionAt50"])),
                "recallAt50": _num(float(values["recallAt50"])),
            }
            for name, values in scored["perClass"].items()
            if values["groundTruth"]
        },
    }


def _resolution(targets: list[dict], image_size: tuple[int, int]) -> dict[str, object]:
    height, width = image_size
    rows = []
    for image_index, target in enumerate(targets):
        boxes = target["boxes"].detach().float().cpu()
        labels = target["labels"].detach().cpu()
        for box, label in zip(boxes, labels, strict=True):
            box_w = float(box[2] - box[0])
            box_h = float(box[3] - box[1])
            rows.append(
                {
                    "image": image_index,
                    "className": _NAMES[int(label)],
                    "widthPx": _num(box_w),
                    "heightPx": _num(box_h),
                    "area": _num(box_w * box_h),
                    "stride4Cells": _num(box_w / 4.0),
                    "stride8Cells": _num(box_w / 8.0),
                    "stride16Cells": _num(box_w / 16.0),
                }
            )
    widths = [row["widthPx"] for row in rows]
    return {
        "input": [height, width],
        "tokenizedStrides": [8, 16, 32],
        "exposedUntokenizedStride": 4,
        "objects": len(rows),
        "narrowerThan2px": sum(1 for value in widths if value < 2),
        "narrowerThan4px": sum(1 for value in widths if value < 4),
        "narrowerThan8px": sum(1 for value in widths if value < 8),
        "narrowerThan16px": sum(1 for value in widths if value < 16),
        "shorterThan8px": sum(1 for row in rows if row["heightPx"] < 8),
        "minWidthPx": _num(min(widths)),
        "minHeightPx": _num(min(row["heightPx"] for row in rows)),
        "rows": rows,
    }


def _attention_geometry(
    weights: torch.Tensor,
    coordinates: torch.Tensor,
    query_index: torch.Tensor,
    truth: torch.Tensor,
    height: int,
    width: int,
) -> dict[str, torch.Tensor]:
    """Per matched query: entropy fraction, variance in px, mass inside the box."""
    distribution = weights.float().mean(0)
    chosen = distribution[query_index]
    entropy = -(chosen * chosen.clamp(min=1e-12).log()).sum(-1)
    uniform = math.log(chosen.shape[-1])
    coords = coordinates.float()
    mean = torch.matmul(chosen, coords)
    delta = coords.unsqueeze(0) - mean.unsqueeze(1)
    variance = (chosen.unsqueeze(-1) * delta.square()).sum(1)
    std_px = variance.sqrt() * torch.tensor([width, height], device=variance.device, dtype=variance.dtype)
    inside = (
        (coords[:, 0] >= (truth[:, 0] - truth[:, 2] * 0.5).unsqueeze(1))
        & (coords[:, 0] <= (truth[:, 0] + truth[:, 2] * 0.5).unsqueeze(1))
        & (coords[:, 1] >= (truth[:, 1] - truth[:, 3] * 0.5).unsqueeze(1))
        & (coords[:, 1] <= (truth[:, 1] + truth[:, 3] * 0.5).unsqueeze(1))
    )
    pad = 8.0 / float(width)
    around = (
        (coords[:, 0] >= (truth[:, 0] - truth[:, 2] * 0.5 - pad).unsqueeze(1))
        & (coords[:, 0] <= (truth[:, 0] + truth[:, 2] * 0.5 + pad).unsqueeze(1))
        & (coords[:, 1] >= (truth[:, 1] - truth[:, 3] * 0.5 - pad).unsqueeze(1))
        & (coords[:, 1] <= (truth[:, 1] + truth[:, 3] * 0.5 + pad).unsqueeze(1))
    )
    return {
        "entropyFraction": entropy / uniform,
        "stdXPx": std_px[:, 0],
        "stdYPx": std_px[:, 1],
        "massInside": (chosen * inside.to(chosen.dtype)).sum(-1),
        "massAround": (chosen * around.to(chosen.dtype)).sum(-1),
    }


def _classify(iou: float, iou_gt_wh: float, iou_gt_center: float, class_ok: bool) -> str:
    if iou >= 0.5 and class_ok:
        return "correct"
    if iou >= 0.5 and not class_ok:
        return "classification"
    size_fixes = iou_gt_wh >= 0.5
    center_fixes = iou_gt_center >= 0.5
    if size_fixes and center_fixes:
        return "either-component"
    if size_fixes:
        return "width-height"
    if center_fixes:
        return "center"
    return "combined"


def _rows_for_image(
    outputs: dict[str, torch.Tensor],
    target: dict,
    image_index: int,
    image_size: tuple[int, int],
) -> tuple[list[dict[str, object]], dict[str, torch.Tensor]]:
    height, width = image_size
    logits = outputs["logits"][image_index].float()
    boxes = outputs["boxes"][image_index].float()
    roles = supervision_roles(logits, boxes, target, image_size)
    query_index = roles["query_index"]
    target_index = roles["target_index"]
    truth = roles["normalized"][target_index]
    chosen = boxes[query_index]
    labels = target["labels"]
    assert isinstance(labels, torch.Tensor)
    probability = torch.softmax(logits, dim=-1)
    predicted_class = probability[:, :-1].argmax(-1)
    confidence = probability[:, :-1].max(-1).values
    paired = _paired_iou(chosen, truth, height, width)
    gt_wh = torch.cat((chosen[:, :2], truth[:, 2:]), dim=-1)
    gt_center = torch.cat((truth[:, :2], chosen[:, 2:]), dim=-1)
    iou_wh = _paired_iou(gt_wh, truth, height, width)
    iou_center = _paired_iou(gt_center, truth, height, width)
    pixels = cxcywh_to_xyxy(chosen, height, width)
    truth_pixels = cxcywh_to_xyxy(truth, height, width)
    giou = 1.0 - giou_loss(pixels, truth_pixels)
    l1 = (chosen - truth).abs().sum(-1)
    attention = _attention_geometry(outputs["weights"][image_index], outputs["coordinates"], query_index, truth, height, width)
    all_iou = box_iou(cxcywh_to_xyxy(boxes, height, width), truth_pixels)
    rows = []
    for row_index in range(int(query_index.shape[0])):
        gt_label = int(labels[target_index[row_index]])
        pred_label = int(predicted_class[query_index[row_index]])
        gt_w = float(truth[row_index, 2]) * width
        gt_h = float(truth[row_index, 3]) * height
        pred_w = float(chosen[row_index, 2]) * width
        pred_h = float(chosen[row_index, 3]) * height
        center_px = float(torch.stack(((chosen[row_index, 0] - truth[row_index, 0]) * width, (chosen[row_index, 1] - truth[row_index, 1]) * height)).norm())
        short_side = max(min(gt_w, gt_h), 1e-3)
        kind = _classify(float(paired[row_index]), float(iou_wh[row_index]), float(iou_center[row_index]), pred_label == gt_label)
        rows.append(
            {
                "image": image_index,
                "className": _NAMES[gt_label],
                "predictedClass": _NAMES[pred_label],
                "query": int(query_index[row_index]),
                "kind": kind,
                "iou": _num(float(paired[row_index])),
                "iouWithGroundTruthSize": _num(float(iou_wh[row_index])),
                "iouWithGroundTruthCenter": _num(float(iou_center[row_index])),
                "giou": _num(float(giou[row_index])),
                "l1": _num(float(l1[row_index])),
                "centerPx": _num(center_px),
                "centerOverShortSide": _num(center_px / short_side),
                "gtWhPx": [_num(gt_w), _num(gt_h)],
                "predWhPx": [_num(pred_w), _num(pred_h)],
                "widthRatio": _num(pred_w / max(gt_w, 1e-3)),
                "heightRatio": _num(pred_h / max(gt_h, 1e-3)),
                "aspectError": _num(abs((pred_w / max(pred_h, 1e-3)) - (gt_w / max(gt_h, 1e-3)))),
                "area": _num(gt_w * gt_h),
                "stride8Cells": _num(gt_w / 8.0),
                "confidence": _num(float(confidence[query_index[row_index]])),
                "entropyFraction": _num(float(attention["entropyFraction"][row_index])),
                "stdPx": [_num(float(attention["stdXPx"][row_index])), _num(float(attention["stdYPx"][row_index]))],
                "massInside": _num(float(attention["massInside"][row_index])),
                "massAround": _num(float(attention["massAround"][row_index])),
                "bestQueryIou": _num(float(all_iou[:, row_index].max())),
                "assignedIsBest": bool(int(all_iou[:, row_index].argmax()) == int(query_index[row_index])),
            }
        )
    return rows, {"query": query_index, "target": target_index, "truth": truth}


def _apply_oracle(
    outputs: dict[str, torch.Tensor],
    targets: list[dict],
    pairs: list[dict[str, torch.Tensor]],
    image_size: tuple[int, int],
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = outputs["logits"].float().clone()
    boxes = outputs["boxes"].float().clone()
    for index, target in enumerate(targets):
        query_index = pairs[index]["query"]
        truth = pairs[index]["truth"]
        labels = target["labels"]
        assert isinstance(labels, torch.Tensor)
        chosen_labels = labels[pairs[index]["target"]]
        if mode == "groundTruthSize":
            boxes[index, query_index, 2:] = truth[:, 2:]
        elif mode == "groundTruthCenter":
            boxes[index, query_index, :2] = truth[:, :2]
        elif mode == "groundTruthGeometry":
            boxes[index, query_index] = truth
        elif mode == "groundTruthClass":
            logits[index, query_index] = -20
            logits[index, query_index, chosen_labels] = 8
        elif mode == "groundTruthDetection":
            boxes[index, query_index] = truth
            logits[index, query_index] = -20
            logits[index, query_index, chosen_labels] = 8
        else:
            raise ValueError(mode)
    return logits, boxes


def _summarize_rows(rows: list[dict[str, object]]) -> dict[str, object]:
    kinds: dict[str, int] = {}
    for row in rows:
        kind = str(row["kind"])
        kinds[kind] = kinds.get(kind, 0) + 1
    misses = [row for row in rows if float(row["iou"]) < 0.5]
    return {
        "objects": len(rows),
        "below50": len(misses),
        "kinds": kinds,
        "meanIou": _num(sum(float(row["iou"]) for row in rows) / max(len(rows), 1)),
        "meanIouWithGroundTruthSize": _num(sum(float(row["iouWithGroundTruthSize"]) for row in rows) / max(len(rows), 1)),
        "meanIouWithGroundTruthCenter": _num(sum(float(row["iouWithGroundTruthCenter"]) for row in rows) / max(len(rows), 1)),
        "assignedIsBest": sum(1 for row in rows if row["assignedIsBest"]),
        "classMismatch": sum(1 for row in rows if row["predictedClass"] != row["className"]),
        "centerOverShortSideAboveHalf": sum(1 for row in misses if float(row["centerOverShortSide"]) > 0.5),
        "widthRatioMedianOnMisses": _num(sorted(float(row["widthRatio"]) for row in misses)[len(misses) // 2]) if misses else None,
    }


def _wh_dependence(model: AirportVisionNetV2, image: torch.Tensor) -> dict[str, float]:
    model.eval()
    images = image.unsqueeze(0)

    def _sizes(batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(batch)["boxes"][0, :, 2:].float()

    base = _sizes(images)
    blank = _sizes(torch.zeros_like(images))
    flipped = _sizes(images.flip(-1))
    features = model.encoder(images)
    with torch.no_grad():
        pooled = {name: value.mean(dim=(-2, -1), keepdim=True).expand_as(value) for name, value in features.items()}
        shuffled = {}
        for name, value in features.items():
            flat = value.flatten(2)
            order = torch.arange(flat.shape[-1] - 1, -1, -1, device=flat.device)
            shuffled[name] = flat[..., order].reshape_as(value)
        mean_boxes = model.decoder(pooled)["boxes"][0, :, 2:]
        shuffled_boxes = model.decoder(shuffled)["boxes"][0, :, 2:]

    def _zoom(factor_x: float, factor_y: float) -> torch.Tensor:
        theta = images.new_tensor([[factor_x, 0.0, 0.0], [0.0, factor_y, 0.0]]).unsqueeze(0)
        grid = F.affine_grid(theta, images.shape, align_corners=False)
        sampled = F.grid_sample(images, grid, align_corners=False)
        return _sizes(sampled)

    def _shift(dx: int) -> torch.Tensor:
        return _sizes(torch.roll(images, shifts=dx, dims=-1))

    zoom_in = _zoom(0.5, 0.5)
    aspect = _zoom(2.0 / 3.0, 1.0)
    shifted = _shift(16)

    def _delta(other: torch.Tensor) -> float:
        return _num(float((base - other).abs().mean()))

    return {
        "blankL1": _delta(blank),
        "shuffleL1": _delta(shuffled_boxes),
        "spatialMeanL1": _delta(mean_boxes),
        "flipL1": _delta(flipped),
        "zoomInL1": _delta(zoom_in),
        "zoomInWidthRatio": _num(float((zoom_in[:, 0] / base[:, 0].clamp(min=1e-6)).median())),
        "aspectWidthRatio": _num(float((aspect[:, 0] / base[:, 0].clamp(min=1e-6)).median())),
        "aspectHeightRatio": _num(float((aspect[:, 1] / base[:, 1].clamp(min=1e-6)).median())),
        "shift16L1": _delta(shifted),
        "baseMedianWhPx": [_num(float(base[:, 0].median() * images.shape[-1])), _num(float(base[:, 1].median() * images.shape[-2]))],
    }


def _sigmoid_stats(model: AirportVisionNetV2, images: torch.Tensor) -> dict[str, float]:
    model.eval()
    decoder = model.decoder
    features = model.encoder(images)
    keys, values, _coordinates = decoder._banks(features)
    queries = decoder.query_embed.weight.unsqueeze(0).expand(keys.shape[0], -1, -1).contiguous()
    identity = F.layer_norm(decoder.query_embed.weight, (decoder.dim,)).unsqueeze(0)
    hidden = queries
    for layer in decoder.layers:
        hidden, _weights = layer(hidden, keys, values, identity)
    raw = decoder.box_head(decoder.final_norm(hidden))
    size_logits = raw[..., 2:].detach().float()
    size = size_logits.sigmoid()
    return {
        "sizeLogitMean": _num(float(size_logits.mean())),
        "sizeLogitAbsMean": _num(float(size_logits.abs().mean())),
        "saturatedLow": _num(float((size < 0.02).float().mean())),
        "saturatedHigh": _num(float((size > 0.98).float().mean())),
        "sizeMedian": _num(float(size.median())),
    }


def main() -> None:
    device = _device()
    image, cone = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    height, width = int(four_images.shape[-2]), int(four_images.shape[-1])
    report: dict[str, object] = {
        "resolution": _resolution(four_targets, (height, width)),
        "descriptions": descriptions,
        "seeds": {},
        "note": "Oracle metrics replace matched-query outputs after the checkpoint assignment. They are upper bounds, not model accuracy.",
    }
    modes = ("groundTruthSize", "groundTruthCenter", "groundTruthGeometry", "groundTruthClass", "groundTruthDetection")
    for seed in (4101, 4102, 4103):
        model = AirportVisionNetV2().to(device).eval()
        load_checkpoint(_RUNS / f"four-image-attention-1-seed-{seed}.pt", model)
        with torch.no_grad():
            outputs = model(four_images)
        rows: list[dict[str, object]] = []
        pairs = []
        for index, target in enumerate(four_targets):
            image_rows, pair = _rows_for_image(outputs, target, index, (height, width))
            rows.extend(image_rows)
            pairs.append(pair)
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)
        duplicates = []
        unmatched_fp = 0
        for index, target in enumerate(four_targets):
            boxes = decoded[index][:, :4].detach().cpu() if decoded[index].numel() else torch.zeros((0, 4))
            truth = target["boxes"].detach().cpu()
            duplicates.append(_duplicates(boxes, truth))
            if boxes.numel() and truth.numel():
                overlap = box_iou(boxes, truth)
                unmatched_fp += int((overlap.max(-1).values < 0.5).sum())
            else:
                unmatched_fp += int(boxes.shape[0])
        oracles = {}
        fixed = {}
        for mode in modes:
            logits, boxes = _apply_oracle(outputs, four_targets, pairs, (height, width), mode)
            oracles[mode] = _score_tensors(logits, boxes, four_targets, (height, width))
            recovered = []
            for index, target in enumerate(four_targets):
                truth = pairs[index]["truth"]
                chosen = boxes[index, pairs[index]["query"]]
                recovered.append(_paired_iou(chosen, truth, height, width))
            joined = torch.cat(recovered)
            fixed[mode] = {
                "meanIou": _num(float(joined.mean())),
                "recall50": _num(float((joined >= 0.5).float().mean())),
            }
        baseline = _score_tensors(outputs["logits"], outputs["boxes"], four_targets, (height, width))
        baseline["counts"] = _counts(model, four_images, four_targets)
        report["seeds"][str(seed)] = {
            "summary": _summarize_rows(rows),
            "baselineDetection": baseline,
            "fixedAssignment": fixed,
            "oracleDetection": oracles,
            "duplicates": duplicates,
            "unmatchedFalsePositives": unmatched_fp,
            "sigmoid": _sigmoid_stats(model, four_images),
            "widthHeightDependence": _wh_dependence(model, four_images[0]),
            "objects": rows,
        }
        print(json.dumps({"seed": seed, "summary": report["seeds"][str(seed)]["summary"], "fixed": fixed, "oracleAp": {mode: oracles[mode]["ap50"] for mode in modes}}), flush=True)
    one = AirportVisionNetV2().to(device).eval()
    load_checkpoint(_RUNS / "one-image-attention-1-seed-4101.pt", one)
    report["oneImageWidthHeight"] = _wh_dependence(one, image)
    report["oneImageSigmoid"] = _sigmoid_stats(one, image.unsqueeze(0))
    _DOCS.mkdir(parents=True, exist_ok=True)
    _RECORD.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(_RECORD)}), flush=True)


if __name__ == "__main__":
    main()
