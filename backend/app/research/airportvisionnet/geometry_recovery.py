"""One-image geometry correction. The objectness-tail penalty stays off.

Inference does not receive quarantined boxes. Experiment A checkpoints are not
read or written.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import _level_boxes, decode_detections
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.metrics import box_iou, center_inside, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _images_with, _overlay
from app.research.airportvisionnet.targets import assign_level
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_CONE = CANONICAL_TO_DETECTION[25]


def _interior_coverage(boxes: torch.Tensor) -> list[dict[str, int]]:
    rows = []
    for stride in (4, 8, 16, 32):
        centers = (torch.arange(320 // stride) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(centers, centers, indexing="ij")
        covered = 0
        for box in boxes:
            x1, y1, x2, y2 = (float(value) for value in box)
            covered += int(((grid_x > x1) & (grid_x < x2) & (grid_y > y1) & (grid_y < y2)).any())
        rows.append({"stride": stride, "conesWithInteriorCenter": covered, "cones": int(boxes.shape[0])})
    return rows


def _center_coverage(target: dict, device: torch.device, level_select: bool) -> dict[str, object]:
    supervised = torch.zeros(target["boxes"].shape[0], dtype=torch.bool)
    levels = []
    max_error = 0.0
    for stride in (8, 16, 32):
        assigned = assign_level(
            320 // stride,
            320 // stride,
            stride,
            target["boxes"],
            target["labels"],
            target["ignore_boxes"],
            target["supervised"],
            device,
            "center",
            level_select,
        )
        positive = assigned.class_index >= 0
        if bool(positive.any()):
            ys = (torch.arange(320 // stride, device=device) + 0.5) * stride
            xs = (torch.arange(320 // stride, device=device) + 0.5) * stride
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
            matched = overlap.max(dim=1).values
            max_error = max(max_error, float((1.0 - matched).max()))
        levels.append({"stride": stride, "positives": int(positive.sum()), "unassigned": assigned.unassigned})
    return {
        "levels": levels,
        "conesSupervised": int(supervised.sum()),
        "cones": int(supervised.shape[0]),
        "maxReconstructionGap": max_error,
    }


def _measure(model: AirportVisionNet, image: torch.Tensor, target: dict, device: torch.device) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        starter = time.perf_counter()
        warmup = model(image.unsqueeze(0))
        decode_detections(warmup, score_threshold=0.05, max_candidates=1000)
        iterations = 20
        start = time.perf_counter()
        for _ in range(iterations):
            outputs = model(image.unsqueeze(0))
            decoded_batch = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)
        latency_ms = (time.perf_counter() - start) / iterations * 1000.0
        del warmup
        outputs = model(image.unsqueeze(0))
        decoded = decoded_batch[0].detach().cpu()
        positive_objectness: list[float] = []
        negative_objectness: list[float] = []
        ignored_objectness: list[float] = []
        cell_ious: list[float] = []
        per_stride: list[dict[str, object]] = []
        correct = 0
        positives = 0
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
                "center",
            )
            positive = assigned.class_index >= 0
            objectness = level["objectness"][0, 0].sigmoid()
            positive_objectness.extend(float(value) for value in objectness[positive])
            negative_objectness.extend(
                float(value) for value in objectness[(assigned.objectness == 0) & (assigned.objectness_weights > 0)]
            )
            ignored_objectness.extend(float(value) for value in objectness[assigned.objectness_weights == 0])
            positives += int(positive.sum())
            if bool(positive.any()):
                predicted_class = level["logits"][0].argmax(dim=0)
                correct += int((predicted_class[positive] == assigned.class_index[positive]).sum())
                predicted = _level_boxes(level["box"], int(stride), "center")[0].permute(1, 2, 0)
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
                level_ious = box_iou(predicted[positive], restored[positive]).diag()
                cell_ious.extend(float(value) for value in level_ious)
                per_stride.append(
                    {
                        "stride": int(stride),
                        "positives": int(positive.sum()),
                        "unassigned": assigned.unassigned,
                        "meanCellIou": float(level_ious.mean()),
                    }
                )
            else:
                per_stride.append(
                    {"stride": int(stride), "positives": 0, "unassigned": assigned.unassigned, "meanCellIou": None}
                )
        labels = [int(value) for value in decoded[:, 5].tolist()] if decoded.numel() else []
        ignore = target["ignore_boxes"].detach().cpu()
        in_ignore = center_inside(decoded[:, :4], ignore) if decoded.numel() else torch.zeros(0, dtype=torch.bool)
        summary = summarize_detections(
            [
                {
                    "boxes": decoded[:, :4] if decoded.numel() else torch.zeros((0, 4)),
                    "scores": decoded[:, 4] if decoded.numel() else torch.zeros(0),
                    "labels": decoded[:, 5].long() if decoded.numel() else torch.zeros(0, dtype=torch.long),
                }
            ],
            [
                {
                    "boxes": target["boxes"].detach().cpu(),
                    "labels": target["labels"].detach().cpu(),
                    "ignore": ignore,
                }
            ],
            _NAMES,
        )
        duplicates = 0
        if decoded.shape[0] > 1:
            overlap = box_iou(decoded[:, :4], decoded[:, :4])
            same = decoded[:, 5:6] == decoded[:, 5:6].T
            duplicates = int(((overlap > 0.5) & same).triu(diagonal=1).sum())
    cone = summary["perClass"]["cone"]
    return {
        "latencyMs": latency_ms,
        "positiveCells": positives,
        "classificationAccuracy": None if positives == 0 else correct / positives,
        "positiveObjectnessMean": None if not positive_objectness else sum(positive_objectness) / len(positive_objectness),
        "negativeObjectnessMean": None if not negative_objectness else sum(negative_objectness) / len(negative_objectness),
        "negativeObjectnessMax": None if not negative_objectness else max(negative_objectness),
        "negativeCellsAboveDecodeGate": sum(1 for value in negative_objectness if value > 0.05),
        "ignoredObjectnessMean": None if not ignored_objectness else sum(ignored_objectness) / len(ignored_objectness),
        "meanCellIou": None if not cell_ious else sum(cell_ious) / len(cell_ious),
        "perStride": per_stride,
        "ignoredObjectnessMax": None if not ignored_objectness else max(ignored_objectness),
        "ignoredCellsAboveDecodeGate": sum(1 for value in ignored_objectness if value > 0.05),
        "decodedBoxes": int(decoded.shape[0]),
        "decodedInsideIgnore": int(in_ignore.sum()),
        "decodedClassIndexes": sorted(set(labels)),
        "duplicatePairsAbove50": duplicates,
        "coneAp50": cone["ap50"] if isinstance(cone, dict) else None,
        "conePrecisionAt50": cone["precisionAt50"] if isinstance(cone, dict) else None,
        "coneRecallAt50": cone["recallAt50"] if isinstance(cone, dict) else None,
        "decoded": decoded,
        "timingOrigin": starter,
    }


def run(prior: float) -> dict[str, object]:
    torch.manual_seed(4101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    image, target = prepare_detection(_images_with(train, 25, 1)[0], 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[_CONE] = True
    target["supervised"] = mask
    coverage = _center_coverage(target, device, True)
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    losses = []
    for _step in range(160):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(
            model(image.unsqueeze(0)),
            [target],
            objectness_tail=0.0,
            ignore_objectness_prior=prior,
            center_assignment="greedy",
        )
        assert loss.main is not None and loss.auxiliary is not None
        # The quarantine term is applied after the clip so a large ignore
        # gradient cannot shrink the localization step.
        loss.main.backward(retain_graph=prior > 0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if prior > 0:
            loss.auxiliary.backward()
        optimizer.step()
        losses.append(float(loss.total.detach()))
    measured = _measure(model, image, target, device)
    decoded = measured.pop("decoded")
    measured.pop("timingOrigin")
    overlay = (
        Path(__file__).resolve().parents[3]
        / "data"
        / "external"
        / "runs"
        / "sanity"
        / f"cone-center-l1-split-prior-{prior:g}.jpg"
    )
    _overlay(image, target, decoded, overlay)
    only_cone = measured["decodedClassIndexes"] in ([], [_CONE])
    passed = bool(
        coverage["conesSupervised"] == coverage["cones"]
        and coverage["maxReconstructionGap"] < 1e-3
        and only_cone
        and measured["decodedBoxes"] <= 2 * coverage["cones"]
        and measured["coneAp50"] is not None
        and float(measured["coneAp50"]) >= 0.75
        and measured["meanCellIou"] is not None
        and float(measured["meanCellIou"]) >= 0.75
    )
    measured.update(
        {
            "boxEncoding": "center",
            "assignment": "closest-stride",
            "centerParameterL1": 1.0,
            "ignorePriorBackward": "after-clip",
            "positiveCellsAreFullOneHot": True,
            "ignorePriorStopsAtObjectnessHead": True,
            "objectnessTail": 0.0,
            "ignoreObjectnessPrior": prior,
            "inferenceUsesIgnoreMask": False,
            "steps": 160,
            "seed": 4101,
            "scoreThreshold": 0.05,
            "initialLoss": losses[0],
            "finalLoss": losses[-1],
            "coverage": coverage,
            "onlyConeClass": only_cone,
            "overlay": str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
            "sanityGate": "PASS" if passed else "FAIL",
            "frozenTestUsed": False,
        }
    )
    print(
        json.dumps(
            {
                key: measured[key]
                for key in (
                    "ignoreObjectnessPrior",
                    "sanityGate",
                    "coneAp50",
                    "meanCellIou",
                    "decodedBoxes",
                    "decodedClassIndexes",
                    "ignoredObjectnessMean",
                    "latencyMs",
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
    _image, target = prepare_detection(_images_with(train, 25, 1)[0], 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[_CONE] = True
    target["supervised"] = mask
    priors = tuple(float(value) for value in sys.argv[1:]) or (0.0, 10.0)
    fresh = [run(prior) for prior in priors]
    path = _DOCS / "geometry-recovery.json"
    previous: dict[str, object] = {}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
    kept = []
    for row in previous.get("runs", []):
        if isinstance(row, dict) and row.get("ignorePriorBackward") != "after-clip":
            row.setdefault("assignment", "every-representable-stride")
            row.setdefault("ignorePriorStopsAtObjectnessHead", False)
            kept.append(row)
    path.write_text(
        json.dumps(
            {
                "positiveDistanceInteriorCoverage": _interior_coverage(target["boxes"].detach().cpu()),
                "centerRepresentableCoverage": _center_coverage(target, device, False),
                "centerClosestStrideCoverage": _center_coverage(target, device, True),
                "runs": kept + fresh,
                "baselineArchive": "docs/research/cone-one-image-baseline.json",
                "objectnessTail": 0.0,
                "frozenTestUsed": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(path)}))


if __name__ == "__main__":
    main()
