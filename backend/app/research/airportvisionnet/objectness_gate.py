"""One-image comparison of the negative-objectness tail penalty.

The score threshold stays 0.05. Experiment A checkpoints are not read or written.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.loss import airportvision_loss, decode_ltrb
from app.research.airportvisionnet.metrics import box_iou, center_inside, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _images_with, _overlay
from app.research.airportvisionnet.targets import assign_level
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_OVERLAYS = Path(__file__).resolve().parents[3] / "data" / "external" / "runs" / "sanity"
_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_CONE = CANONICAL_TO_DETECTION[25]


def _quantile(values: list[float], point: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(point * (len(ordered) - 1)))))
    return ordered[index]


def _measure(model: AirportVisionNet, image: torch.Tensor, target: dict, device: torch.device) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        outputs = model(image.unsqueeze(0))
        positive_objectness: list[float] = []
        negative_objectness: list[float] = []
        ignored_objectness: list[float] = []
        cell_ious: list[float] = []
        target_versus_truth: list[float] = []
        correct = 0
        positives = 0
        outside = 0
        clamped = 0
        levels = []
        truths = target["boxes"]
        for level, stride in zip(outputs["detection"], outputs["strides"], strict=True):
            assigned = assign_level(
                int(level["logits"].shape[2]),
                int(level["logits"].shape[3]),
                int(stride),
                target["boxes"],
                target["labels"],
                target["ignore_boxes"],
                target["supervised"],
                device,
            )
            positive = assigned.class_index >= 0
            ignored = assigned.objectness_weights == 0
            objectness = level["objectness"][0, 0].sigmoid()
            positive_objectness.extend(float(value) for value in objectness[positive])
            negative_objectness.extend(float(value) for value in objectness[(assigned.objectness == 0) & (assigned.objectness_weights > 0)])
            ignored_objectness.extend(float(value) for value in objectness[ignored])
            positives += int(positive.sum())
            outside_cell = positive & (assigned.box.min(dim=-1).values == 0)
            outside += int(outside_cell.sum())
            distances = level["box"][0]
            clamped += int(((distances <= torch.exp(torch.tensor(-3.99, device=device))) | (distances >= torch.exp(torch.tensor(3.99, device=device)))).sum())
            height, width = positive.shape
            ys = (torch.arange(height, device=device) + 0.5) * int(stride)
            xs = (torch.arange(width, device=device) + 0.5) * int(stride)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            restored = torch.stack(
                (
                    grid_x - assigned.box[..., 0] * int(stride),
                    grid_y - assigned.box[..., 1] * int(stride),
                    grid_x + assigned.box[..., 2] * int(stride),
                    grid_y + assigned.box[..., 3] * int(stride),
                ),
                dim=-1,
            )
            predicted = decode_ltrb(level["box"], int(stride))[0].permute(1, 2, 0)
            level_ious: list[float] = []
            if bool(positive.any()):
                level_ious = [float(value) for value in box_iou(predicted[positive], restored[positive]).diag()]
                cell_ious.extend(level_ious)
                matched = box_iou(restored[positive], truths).max(dim=1).values
                target_versus_truth.extend(float(value) for value in matched)
                predicted_class = level["logits"][0].argmax(dim=0)
                correct += int((predicted_class[positive] == assigned.class_index[positive]).sum())
            levels.append(
                {
                    "stride": int(stride),
                    "positives": int(positive.sum()),
                    "outsideCenters": int(outside_cell.sum()),
                    "meanCellIou": None if not level_ious else sum(level_ious) / len(level_ious),
                }
            )
        decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)[0].detach().cpu()
        summary = summarize_detections(
            [
                {
                    "boxes": decoded[:, :4] if decoded.numel() else torch.zeros((0, 4)),
                    "scores": decoded[:, 4] if decoded.numel() else torch.zeros(0),
                    "labels": decoded[:, 5].long() if decoded.numel() else torch.zeros(0, dtype=torch.long),
                }
            ],
            [{"boxes": truths.detach().cpu(), "labels": target["labels"].detach().cpu(), "ignore": target["ignore_boxes"].detach().cpu()}],
            _NAMES,
        )
        labels = [int(value) for value in decoded[:, 5].tolist()] if decoded.numel() else []
        ignore = target["ignore_boxes"].detach().cpu()
        in_ignore = center_inside(decoded[:, :4], ignore) if decoded.numel() else torch.zeros(0, dtype=torch.bool)
        outside_labels = [label for label, flag in zip(labels, in_ignore.tolist(), strict=True) if not flag]
        duplicates = 0
        if decoded.shape[0] > 1:
            overlap = box_iou(decoded[:, :4], decoded[:, :4])
            same = decoded[:, 5:6] == decoded[:, 5:6].T
            duplicates = int(((overlap > 0.5) & same).triu(diagonal=1).sum())
    cone = summary["perClass"]["cone"]
    negative_above = sum(1 for value in negative_objectness if value > 0.05)
    return {
        "positiveCells": positives,
        "positiveObjectnessMean": None if not positive_objectness else sum(positive_objectness) / len(positive_objectness),
        "negativeObjectnessMean": None if not negative_objectness else sum(negative_objectness) / len(negative_objectness),
        "negativeObjectnessP50": _quantile(negative_objectness, 0.50),
        "negativeObjectnessP90": _quantile(negative_objectness, 0.90),
        "negativeObjectnessP99": _quantile(negative_objectness, 0.99),
        "negativeObjectnessMax": None if not negative_objectness else max(negative_objectness),
        "negativeCells": len(negative_objectness),
        "negativeCellsAboveDecodeGate": negative_above,
        "ignoredCells": len(ignored_objectness),
        "ignoredObjectnessMean": None if not ignored_objectness else sum(ignored_objectness) / len(ignored_objectness),
        "classificationAccuracy": None if positives == 0 else correct / positives,
        "meanCellIou": None if not cell_ious else sum(cell_ious) / len(cell_ious),
        "meanTargetIouAgainstGroundTruth": None if not target_versus_truth else sum(target_versus_truth) / len(target_versus_truth),
        "outsideCenterPositives": outside,
        "clampedDistanceOutputs": clamped,
        "levels": levels,
        "decodedBoxes": int(decoded.shape[0]),
        "decodedInsideIgnore": int(in_ignore.sum()),
        "decodedOutsideIgnore": int((~in_ignore).sum()) if decoded.numel() else 0,
        "decodedClassIndexes": sorted(set(labels)),
        "decodedClassIndexesOutsideIgnore": sorted(set(outside_labels)),
        "duplicatePairsAbove50": duplicates,
        "coneAp50": cone["ap50"] if isinstance(cone, dict) else None,
        "conePrecisionAt50": cone["precisionAt50"] if isinstance(cone, dict) else None,
        "coneRecallAt50": cone["recallAt50"] if isinstance(cone, dict) else None,
        "falsePositivesAt50": int(decoded.shape[0])
        - (0 if not isinstance(cone, dict) or cone["recallAt50"] is None else int(round(float(cone["recallAt50"]) * truths.shape[0]))),
        "groundTruthCones": int(truths.shape[0]),
        "decoded": decoded,
    }


def assignment_report(target: dict, device: torch.device) -> dict[str, object]:
    """Count, before training, which ground-truth cones contain a cell center."""
    covered = torch.zeros(target["boxes"].shape[0], dtype=torch.bool)
    for stride, height, width in ((8, 40, 40), (16, 20, 20), (32, 10, 10)):
        assigned = assign_level(
            height,
            width,
            stride,
            target["boxes"],
            target["labels"],
            target["ignore_boxes"],
            target["supervised"],
            device,
        )
        positive = assigned.class_index >= 0
        if not bool(positive.any()):
            continue
        ys = (torch.arange(height, device=device) + 0.5) * stride
        xs = (torch.arange(width, device=device) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        restored = torch.stack(
            (
                grid_x - assigned.box[..., 0] * stride,
                grid_y - assigned.box[..., 1] * stride,
                grid_x + assigned.box[..., 2] * stride,
                grid_y + assigned.box[..., 3] * stride,
            ),
            dim=-1,
        )
        interior = positive & (assigned.box.min(dim=-1).values > 0)
        if bool(interior.any()):
            match = box_iou(restored[interior], target["boxes"]).argmax(dim=1)
            covered[match] = True
    return {"conesWithAnInteriorCell": int(covered.sum()), "cones": int(covered.shape[0])}


def run(coefficient: float) -> dict[str, object]:
    torch.manual_seed(4101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    sample = _images_with(train, 25, 1)[0]
    image, target = prepare_detection(sample, 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[_CONE] = True
    target["supervised"] = mask
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _step in range(160):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(model(image.unsqueeze(0)), [target], objectness_tail=coefficient)
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.total.detach()))
    measured = _measure(model, image, target, device)
    decoded = measured.pop("decoded")
    overlay = _OVERLAYS / f"cone-objectness-tail-{coefficient:g}.jpg"
    _overlay(image, target, decoded, overlay)
    cones = int(target["boxes"].shape[0])
    only_cone = measured["decodedClassIndexes"] in ([], [_CONE])
    ap50 = measured["coneAp50"]
    cell_iou = measured["meanCellIou"]
    passed = bool(
        only_cone
        and measured["decodedBoxes"] <= 2 * cones
        and ap50 is not None
        and float(ap50) >= 0.75
        and cell_iou is not None
        and float(cell_iou) >= 0.75
    )
    measured.update(
        {
            "objectnessTail": coefficient,
            "steps": 160,
            "seed": 4101,
            "imageSize": 320,
            "scoreThreshold": 0.05,
            "initialLoss": losses[0],
            "finalLoss": losses[-1],
            "overlay": str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
            "onlyConeClass": only_cone,
            "sanityGate": "PASS" if passed else "FAIL",
            "frozenTestUsed": False,
        }
    )
    print(
        json.dumps(
            {
                key: measured[key]
                for key in (
                    "objectnessTail",
                    "sanityGate",
                    "coneAp50",
                    "meanCellIou",
                    "decodedBoxes",
                    "decodedInsideIgnore",
                    "decodedOutsideIgnore",
                    "negativeCellsAboveDecodeGate",
                    "decodedClassIndexesOutsideIgnore",
                )
            }
        ),
        flush=True,
    )
    return measured


def main() -> None:
    torch.manual_seed(4101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    image, target = prepare_detection(_images_with(train, 25, 1)[0], 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[_CONE] = True
    target["supervised"] = mask
    coverage = assignment_report(target, device)
    runs = [run(coefficient) for coefficient in (0.0, 10.0, 100.0)]
    path = _DOCS / "objectness-gate.json"
    path.write_text(
        json.dumps({"assignment": coverage, "runs": runs, "threshold": 0.05, "frozenTestUsed": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(path), "assignment": coverage}))


if __name__ == "__main__":
    main()
