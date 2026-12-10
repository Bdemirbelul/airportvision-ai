"""Four training images, corrected center head. Not a validation or test score.

The one-image configuration is unchanged: center encoding, parameter L1, seed
4101, AdamW at 1e-3, 160 steps, threshold 0.05, objectness-tail coefficient 0.
Each step sees all four images, so every image receives 160 updates.
Decode does not receive quarantine boxes. Experiment A checkpoints are not read
or written, and the default model stays positive-distance with the prior off.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import _level_boxes, _slot_views, decode_detections
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.metrics import box_iou, center_inside, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.records import _boxes, development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.targets import assign_level, center_match
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_OVERLAYS = Path(__file__).resolve().parents[3] / "data" / "external" / "runs" / "sanity"
_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_SIZE = 320
_STEPS = 160


def _describe(sample: dict) -> dict[str, object]:
    frame = letterbox_params(int(sample["width"]), int(sample["height"]), _SIZE)
    boxes, labels = _boxes(sample, frame, supervised_only=True)
    ignored, _ignored_labels = _boxes(sample, frame, supervised_only=False)
    counts: dict[str, int] = {}
    areas = []
    centers = []
    for box, label in zip(boxes, labels, strict=True):
        width = float(box[2] - box[0])
        height = float(box[3] - box[1])
        areas.append(width * height)
        centers.append(((float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5))
        name = _NAMES[int(label)]
        counts[name] = counts.get(name, 0) + 1
    small = sum(1 for area in areas if area < 32 * 32)
    large = sum(1 for area in areas if area >= 96 * 96)
    mean_center = None
    if centers:
        mean_center = [sum(item[0] for item in centers) / len(centers), sum(item[1] for item in centers) / len(centers)]
    return {
        "sha256": str(sample["sha256"]),
        "sequence": sample.get("sequence_id"),
        "source": sample.get("source"),
        "image": str(sample.get("image")),
        "counts": counts,
        "boxes": len(areas),
        "small": small,
        "medium": len(areas) - small - large,
        "large": large,
        "maxSide": 0.0
        if not areas
        else max(max(float(box[2] - box[0]), float(box[3] - box[1])) for box in boxes),
        "meanCenter": mean_center,
        "quarantine": int(ignored.shape[0]),
    }


def _first(described: list[tuple[dict, dict]], predicate) -> tuple[dict, dict]:
    found = next((pair for pair in described if predicate(pair[1])), None)
    if found is None:
        raise RuntimeError("The four-image selection rule matched nothing.")
    return found


def select_images(samples: list[dict]) -> list[dict]:
    """Four ground representatives chosen by a fixed rule, in SHA-256 order.

    The first image is the same cone frame as the one-image gate. The other three
    come from the other ground sequences and add a large aircraft, a worker and
    vest group, and a tug. Source supervision is left intact.
    """
    ordered = sorted(samples, key=lambda sample: str(sample["sha256"]))
    ground = [sample for sample in ordered if sample.get("source") == "airport-ground-operations" and sample.get("detection_boxes")]
    described = [(sample, _describe(sample)) for sample in ground]
    cone = _first(described, lambda row: int(row["counts"].get("cone", 0)) >= 3)
    cone_sequence = str(cone[1]["sequence"])
    aircraft = _first(
        described,
        lambda row: str(row["sequence"]) != cone_sequence
        and int(row["counts"].get("cone", 0)) == 0
        and int(row["counts"].get("aircraft", 0)) > 0
        and float(row["maxSide"]) >= 150.0
        and int(row["quarantine"]) > 0,
    )
    workers = _first(
        described,
        lambda row: row["sha256"] != aircraft[1]["sha256"]
        and str(row["sequence"]) != cone_sequence
        and int(row["counts"].get("worker", 0)) >= 4
        and int(row["counts"].get("safety-vest", 0)) >= 3,
    )
    used = {cone[1]["sha256"], aircraft[1]["sha256"], workers[1]["sha256"]}
    tug = _first(
        described,
        lambda row: row["sha256"] not in used and int(row["counts"].get("tug", 0)) > 0 and str(row["sequence"]) != cone_sequence,
    )
    cone[1]["role"] = "cone-anchor"
    aircraft[1]["role"] = "large-aircraft"
    workers[1]["role"] = "workers-and-vests"
    tug[1]["role"] = "tug"
    return [{"sample": sample, "description": description} for sample, description in (cone, aircraft, workers, tug)]


def _shapes() -> tuple[tuple[int, int, int], ...]:
    return tuple((stride, _SIZE // stride, _SIZE // stride) for stride in (8, 16, 32))


def _claim_maps(match):
    if match is None:
        return [None]
    return [match.claims, *match.extra_claims]


def _coverage(
    target: dict,
    device: torch.device,
    center_assignment: str = "greedy",
    max_offset: float = 0.5,
    prediction_slots: int = 1,
) -> dict[str, object]:
    supervised = torch.zeros(target["boxes"].shape[0], dtype=torch.bool)
    levels = []
    max_gap = 0.0
    match = (
        center_match(target["boxes"], _shapes(), max_offset=max_offset, slots=prediction_slots)
        if center_assignment == "global"
        else None
    )
    for stride in (8, 16, 32):
        positives = 0
        level_unassigned = 0
        placed = set()
        for claims in _claim_maps(match):
            if claims is not None:
                placed.update(box_index for box_index, _row, _column in claims.get(stride, ()))
            assigned = assign_level(
                _SIZE // stride,
                _SIZE // stride,
                stride,
                target["boxes"],
                target["labels"],
                target["ignore_boxes"],
                target["supervised"],
                device,
                "center",
                True,
                None if claims is None else claims.get(stride, ()),
            )
            positive = assigned.class_index >= 0
            positives += int(positive.sum())
            level_unassigned = assigned.unassigned
            if bool(positive.any()):
                ys = (torch.arange(_SIZE // stride, device=device) + 0.5) * stride
                xs = (torch.arange(_SIZE // stride, device=device) + 0.5) * stride
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                center_x = grid_x + assigned.box[..., 0] * stride
                center_y = grid_y + assigned.box[..., 1] * stride
                restored = torch.stack(
                    (
                        center_x - assigned.box[..., 2] * stride * 0.5,
                        center_y - assigned.box[..., 3] * stride * 0.5,
                        center_x + assigned.box[..., 2] * stride * 0.5,
                        center_y + assigned.box[..., 3] * stride * 0.5,
                    ),
                    dim=-1,
                )
                overlap = box_iou(restored[positive], target["boxes"])
                best = overlap.argmax(dim=1)
                supervised[best] = True
                max_gap = max(max_gap, float((1.0 - overlap.max(dim=1).values).max()))
        if match is not None:
            level_unassigned = int(target["boxes"].shape[0]) - len(placed)
        levels.append({"stride": stride, "positives": positives, "unassigned": level_unassigned})
    if match is None:
        supervised_count = int(supervised.sum())
        unmatched = [index for index, flag in enumerate(supervised.tolist()) if not flag]
    else:
        unmatched = [int(index) for index in match.unmatched]
        supervised_count = int(target["boxes"].shape[0]) - len(unmatched)
    return {
        "levels": levels,
        "boxesSupervised": supervised_count,
        "boxes": int(supervised.shape[0]),
        "unmatched": unmatched,
        "maxReconstructionGap": max_gap,
    }


def _paint(
    image: torch.Tensor,
    target: dict,
    decoded: torch.Tensor,
    path: Path,
    center_assignment: str,
    max_offset: float = 0.5,
    prediction_slots: int = 1,
) -> None:
    import cv2

    canvas = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype("uint8").copy()
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    boxes = target["boxes"].detach().cpu()
    labels = target["labels"].detach().cpu()
    ignore = target["ignore_boxes"].detach().cpu()
    supervised = target["supervised"].detach().cpu()
    match = (
        center_match(boxes, _shapes(), max_offset=max_offset, slots=prediction_slots) if center_assignment == "global" else None
    )
    claimed: set[int] = set()
    for stride in (8, 16, 32):
        for claims in _claim_maps(match):
            assigned = assign_level(
                _SIZE // stride,
                _SIZE // stride,
                stride,
                boxes,
                labels,
                ignore,
                supervised,
                torch.device("cpu"),
                "center",
                claims=None if claims is None else claims.get(stride, ()),
            )
            positive = assigned.class_index >= 0
            cells = positive.nonzero(as_tuple=False)
            if bool(positive.any()):
                ys = (torch.arange(_SIZE // stride) + 0.5) * stride
                xs = (torch.arange(_SIZE // stride) + 0.5) * stride
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                center_x = grid_x + assigned.box[..., 0] * stride
                center_y = grid_y + assigned.box[..., 1] * stride
                restored = torch.stack(
                    (
                        center_x - assigned.box[..., 2] * stride * 0.5,
                        center_y - assigned.box[..., 3] * stride * 0.5,
                        center_x + assigned.box[..., 2] * stride * 0.5,
                        center_y + assigned.box[..., 3] * stride * 0.5,
                    ),
                    dim=-1,
                )
                for row, column in cells.tolist():
                    cv2.circle(canvas, (int((column + 0.5) * stride), int((row + 0.5) * stride)), 2, (255, 180, 0), -1)
                    cell = restored[int(row), int(column)]
                    hits = [index for index in range(boxes.shape[0]) if torch.allclose(cell, boxes[index], atol=1e-3)]
                    if hits:
                        claimed.add(hits[0])
    unmatched = set(match.unmatched) if match is not None else set(range(int(boxes.shape[0]))) - claimed
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = (int(value) for value in box)
        color = (0, 255, 255) if index in unmatched else (0, 220, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2 if index in unmatched else 1)
    if decoded.numel():
        for box in decoded[:, :4].detach().cpu():
            x1, y1, x2, y2 = (int(value) for value in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 220), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", canvas)[1].tofile(str(path))


def _empty_ignore(ignore: torch.Tensor) -> torch.Tensor:
    return torch.zeros((0, 4), dtype=ignore.dtype)


def _measure(
    model: AirportVisionNet,
    prepared: list[tuple[torch.Tensor, dict]],
    device: torch.device,
    center_assignment: str = "greedy",
    max_offset: float = 0.5,
    prediction_slots: int = 1,
) -> dict[str, object]:
    model.eval()
    positive_objectness: list[float] = []
    negative_objectness: list[float] = []
    ignored_objectness: list[float] = []
    cell_ious: list[float] = []
    correct = 0
    positives = 0
    per_image = []
    predictions = []
    truths = []
    unmasked_truths = []
    with torch.no_grad():
        for index, (image, target) in enumerate(prepared):
            outputs = model(image.unsqueeze(0))
            decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)[0].detach().cpu()
            labels = [int(value) for value in decoded[:, 5].tolist()] if decoded.numel() else []
            ignore = target["ignore_boxes"].detach().cpu()
            in_ignore = center_inside(decoded[:, :4], ignore) if decoded.numel() else torch.zeros(0, dtype=torch.bool)
            image_ious: list[float] = []
            image_correct = 0
            image_positives = 0
            match = (
                center_match(target["boxes"], _shapes(), max_offset=max_offset, slots=prediction_slots)
                if center_assignment == "global"
                else None
            )
            claim_maps = _claim_maps(match)
            for level, stride in zip(outputs["detection"], outputs["strides"], strict=True):
                for slot_index, (box_map, objectness_map, logits_map) in enumerate(_slot_views(level)):
                    assigned = assign_level(
                        int(box_map.shape[2]),
                        int(box_map.shape[3]),
                        int(stride),
                        target["boxes"],
                        target["labels"],
                        target["ignore_boxes"],
                        target["supervised"],
                        device,
                        "center",
                        claims=None if claim_maps[slot_index] is None else claim_maps[slot_index].get(int(stride), ()),
                    )
                    positive = assigned.class_index >= 0
                    objectness = objectness_map[0, 0].sigmoid()
                    positive_objectness.extend(float(value) for value in objectness[positive])
                    negative_objectness.extend(
                        float(value) for value in objectness[(assigned.objectness == 0) & (assigned.objectness_weights > 0)]
                    )
                    ignored_objectness.extend(float(value) for value in objectness[assigned.objectness_weights == 0])
                    count = int(positive.sum())
                    image_positives += count
                    positives += count
                    if count:
                        predicted_class = logits_map[0].argmax(dim=0)
                        image_correct += int((predicted_class[positive] == assigned.class_index[positive]).sum())
                        correct += int((predicted_class[positive] == assigned.class_index[positive]).sum())
                        predicted = _level_boxes(box_map, int(stride), "center")[0].permute(1, 2, 0)
                        height, width = positive.shape
                        ys = (torch.arange(height, device=device) + 0.5) * int(stride)
                        xs = (torch.arange(width, device=device) + 0.5) * int(stride)
                        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                        center_x = grid_x + assigned.box[..., 0] * int(stride)
                        center_y = grid_y + assigned.box[..., 1] * int(stride)
                        restored = torch.stack(
                            (
                                center_x - assigned.box[..., 2] * int(stride) * 0.5,
                                center_y - assigned.box[..., 3] * int(stride) * 0.5,
                                center_x + assigned.box[..., 2] * int(stride) * 0.5,
                                center_y + assigned.box[..., 3] * int(stride) * 0.5,
                            ),
                            dim=-1,
                        )
                        values = box_iou(predicted[positive], restored[positive]).diag()
                        image_ious.extend(float(value) for value in values)
                        cell_ious.extend(float(value) for value in values)
            prediction = {
                "boxes": decoded[:, :4] if decoded.numel() else torch.zeros((0, 4)),
                "scores": decoded[:, 4] if decoded.numel() else torch.zeros(0),
                "labels": decoded[:, 5].long() if decoded.numel() else torch.zeros(0, dtype=torch.long),
            }
            truth = {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
                "ignore": ignore,
            }
            unmasked = {**truth, "ignore": _empty_ignore(ignore)}
            predictions.append(prediction)
            truths.append(truth)
            unmasked_truths.append(unmasked)
            image_summary = summarize_detections([prediction], [unmasked], _NAMES)
            present = {
                name: values
                for name, values in image_summary["perClass"].items()
                if isinstance(values, dict) and values.get("groundTruth")
            }
            per_image.append(
                {
                    "index": index,
                    "positiveCells": image_positives,
                    "classificationAccuracy": None if image_positives == 0 else image_correct / image_positives,
                    "meanCellIou": None if not image_ious else sum(image_ious) / len(image_ious),
                    "decodedBoxes": int(decoded.shape[0]),
                    "decodedInsideIgnore": int(in_ignore.sum()),
                    "decodedClassIndexes": sorted(set(labels)),
                    "decodedClassNames": sorted({_NAMES[label] for label in set(labels)}),
                    "ap50": image_summary["ap50"],
                    "precisionAt50": image_summary["precisionAt50"],
                    "recallAt50": image_summary["recallAt50"],
                    "groundTruth": image_summary["groundTruth"],
                    "perClass": present,
                    "decoded": decoded,
                }
            )
    summary = summarize_detections(predictions, unmasked_truths, _NAMES, ignore_policy="suppress-before-match")
    protocol = summarize_detections(predictions, truths, _NAMES, ignore_policy="suppress-before-match")
    corrected = summarize_detections(predictions, truths, _NAMES, ignore_policy="match-then-suppress")
    present = {
        name: values for name, values in summary["perClass"].items() if isinstance(values, dict) and values.get("groundTruth")
    }
    return {
        "positiveCells": positives,
        "classificationAccuracy": None if positives == 0 else correct / positives,
        "positiveObjectnessMean": None if not positive_objectness else sum(positive_objectness) / len(positive_objectness),
        "negativeObjectnessMean": None if not negative_objectness else sum(negative_objectness) / len(negative_objectness),
        "negativeObjectnessMax": None if not negative_objectness else max(negative_objectness),
        "negativeCellsAboveDecodeGate": sum(1 for value in negative_objectness if value > 0.05),
        "ignoredObjectnessMean": None if not ignored_objectness else sum(ignored_objectness) / len(ignored_objectness),
        "ignoredObjectnessMax": None if not ignored_objectness else max(ignored_objectness),
        "ignoredCellsAboveDecodeGate": sum(1 for value in ignored_objectness if value > 0.05),
        "meanCellIou": None if not cell_ious else sum(cell_ious) / len(cell_ious),
        "ap50": summary["ap50"],
        "precisionAt50": summary["precisionAt50"],
        "recallAt50": summary["recallAt50"],
        "groundTruth": summary["groundTruth"],
        "perClass": present,
        "protocolAp50IgnoringQuarantineCenters": protocol["ap50"],
        "correctedIgnoreAp50": corrected["ap50"],
        "correctedIgnorePrecisionAt50": corrected["precisionAt50"],
        "correctedIgnoreRecallAt50": corrected["recallAt50"],
        "legacySuppressBeforeMatchAp50": protocol["ap50"],
        "perImage": per_image,
    }


def _gate(measured: dict[str, object], coverage: list[dict[str, object]]) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if any(int(row["boxesSupervised"]) != int(row["boxes"]) for row in coverage):
        reasons.append("A representable ground-truth box received no positive cell.")
    if any(float(row["maxReconstructionGap"]) > 1e-3 for row in coverage):
        reasons.append("An assigned box did not reconstruct.")
    mean_iou = measured["meanCellIou"]
    if mean_iou is None or float(mean_iou) < 0.75:
        reasons.append("Aggregate positive-cell IoU is below 0.75.")
    for image in measured["perImage"]:
        if image["positiveCells"] and (image["meanCellIou"] is None or float(image["meanCellIou"]) < 0.5):
            reasons.append(f"Image {image['index']} positive-cell IoU is below 0.5.")
    supervised_names = {name for row in coverage for name in row.get("supervisedNames", [])}
    foreign = []
    for image in measured["perImage"]:
        for name in image["decodedClassNames"]:
            if name not in supervised_names:
                foreign.append(name)
    if foreign:
        reasons.append("Decoded a class this source does not annotate: " + ", ".join(sorted(set(foreign))) + ".")
    per_class = measured["perClass"]
    assert isinstance(per_class, dict)
    silent = [name for name, values in per_class.items() if isinstance(values, dict) and int(values["groundTruth"]) > 0 and float(values["recallAt50"] or 0) == 0]
    if silent:
        reasons.append("Ground truth with zero recall: " + ", ".join(silent) + ".")
    nonzero = [name for name, values in per_class.items() if isinstance(values, dict) and float(values["ap50"] or 0) > 0]
    if len(per_class) >= 2 and len(nonzero) <= 1:
        reasons.append("Detections collapsed onto one class.")
    return ("PASS" if not reasons else "FAIL"), reasons


def run(
    prepared: list[tuple[torch.Tensor, dict]],
    descriptions: list[dict[str, object]],
    prior: float,
    form: str,
    center_assignment: str = "greedy",
    center_offset_limit: float = 0.5,
    prediction_slots: int = 1,
) -> dict[str, object]:
    torch.manual_seed(4101)
    device = prepared[0][0].device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = AirportVisionNet(
        AirportVisionNetConfig(
            box_encoding="center",
            center_offset_limit=center_offset_limit,
            prediction_slots=prediction_slots,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    clip_hits = 0
    last_norm = 0.0
    images = torch.stack([image for image, _target in prepared])
    targets = [target for _image, target in prepared]
    for _step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(
            model(images),
            targets,
            objectness_tail=0.0,
            ignore_objectness_prior=prior,
            ignore_prior_form=form,
            center_assignment=center_assignment,
        )
        assert loss.main is not None and loss.auxiliary is not None
        loss.main.backward(retain_graph=prior > 0 and form == "logit")
        last_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if last_norm > 1.0:
            clip_hits += 1
        if prior > 0 and form == "logit":
            loss.auxiliary.backward()
        optimizer.step()
        losses.append(float(loss.total.detach()))
    model.eval()
    with torch.no_grad():
        sample = prepared[0][0].unsqueeze(0)
        warmup = model(sample)
        decode_detections(warmup, score_threshold=0.05, max_candidates=1000)
        started = time.perf_counter()
        for _ in range(20):
            timed = model(sample)
            decode_detections(timed, score_threshold=0.05, max_candidates=1000)
        latency_ms = (time.perf_counter() - started) / 20 * 1000.0
    coverage = []
    for description, (_image, target) in zip(descriptions, prepared, strict=True):
        row = _coverage(target, device, center_assignment, center_offset_limit, prediction_slots)
        supervised = target["supervised"].detach().cpu()
        row["supervisedNames"] = [_NAMES[index] for index, flag in enumerate(supervised.tolist()) if flag]
        row["sha256"] = description["sha256"]
        coverage.append(row)
    measured = _measure(model, prepared, device, center_assignment, center_offset_limit, prediction_slots)
    slot_tag = f"-slots-{prediction_slots}" if prediction_slots != 1 else ""
    slug = f"four-image-{center_assignment}-offset-{center_offset_limit:g}{slot_tag}-{form}-prior-{prior:g}"
    for image_row, (image, target) in zip(measured["perImage"], prepared, strict=True):
        decoded = image_row.pop("decoded")
        overlay = _OVERLAYS / f"{slug}-{image_row['index']}.jpg"
        _overlay(image, target, decoded, overlay)
        marked = overlay.with_name(overlay.stem + "-assignment.jpg")
        _paint(image, target, decoded, marked, center_assignment, center_offset_limit, prediction_slots)
        image_row["overlay"] = str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")
        image_row["assignmentOverlay"] = str(marked.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")
        image_row["sha256"] = descriptions[image_row["index"]]["sha256"]
    gate, reasons = _gate(measured, coverage)
    finite = all(value == value and abs(value) != float("inf") for value in losses)
    measured.update(
        {
            "boxEncoding": "center",
            "centerOffsetLimit": center_offset_limit,
            "predictionSlots": prediction_slots,
            "parameterCount": model.parameter_count(),
            "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "latencyMs": latency_ms,
            "assignment": center_assignment,
            "centerParameterL1": 1.0,
            "ignoreObjectnessPrior": prior,
            "ignorePriorForm": form,
            "ignorePriorBackward": "after-clip" if form == "logit" and prior > 0 else "inside-clipped-loss",
            "objectnessTail": 0.0,
            "inferenceUsesIgnoreMask": False,
            "steps": _STEPS,
            "seed": 4101,
            "scoreThreshold": 0.05,
            "imagesPerStep": len(prepared),
            "initialLoss": losses[0],
            "finalLoss": losses[-1],
            "lossFinite": finite,
            "clipHits": clip_hits,
            "finalPreclipNorm": last_norm,
            "coverage": coverage,
            "sanityGate": gate,
            "gateReasons": reasons,
            "frozenTestUsed": False,
        }
    )
    print(
        json.dumps(
            {
                "prior": prior,
                "form": form,
                "gate": gate,
                "ap50": measured["ap50"],
                "recall": measured["recallAt50"],
                "cellIou": measured["meanCellIou"],
                "ignored": measured["ignoredObjectnessMean"],
                "reasons": reasons,
            }
        ),
        flush=True,
    )
    return measured


def main() -> None:
    torch.manual_seed(4101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = development_samples(load_manifest(), "train", representatives_only=True)
    selected = select_images(train)
    descriptions = [row["description"] for row in selected]
    if "select" in sys.argv[1:]:
        print(json.dumps(descriptions, indent=2))
        return
    prepared = [prepare_detection(row["sample"], _SIZE, device) for row in selected]
    runs = [
        run(prepared, descriptions, 0.0, "logit"),
        run(prepared, descriptions, 10.0, "logit"),
        run(prepared, descriptions, 10.0, "probability"),
    ]
    path = _DOCS / "four-image-sanity.json"
    path.write_text(
        json.dumps(
            {
                "images": descriptions,
                "runs": runs,
                "oneImageReference": "docs/research/geometry-recovery.json",
                "frozenTestUsed": False,
                "defaultModelUnchanged": True,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(path)}), flush=True)


if __name__ == "__main__":
    main()
