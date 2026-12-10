"""Collision audit and the matched four-image rerun.

Greedy assignment is the previous closest-stride rule. Global assignment is the
minimum-cost maximum-cardinality matcher. Both use the center head, seed 4101,
160 steps, and quarantine prior 10. Decode does not receive ignore boxes.
"""

from __future__ import annotations

import json
import math

import torch

from app.research.airportvisionnet.four_image_sanity import _coverage, _measure, _shapes, run, select_images
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.records import _boxes, development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _images_with
from app.research.airportvisionnet.targets import _center_mask, _closest_stride, assign_level, center_match
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES

_DOCS_NAME = "assignment-recovery.json"
_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_MIN_SIDE = math.exp(-4.0)


def prepare_images(selected: list[dict], device: torch.device) -> list[tuple[torch.Tensor, dict]]:
    return [prepare_detection(row["sample"], 320, device) for row in selected]


def _original_box(sample: dict, index: int) -> dict[str, float]:
    box = sample["detection_boxes"][index]
    width = int(sample["width"])
    height = int(sample["height"])
    box_width = float(box["width"]) * width
    box_height = float(box["height"]) * height
    center_x = float(box["cx"]) * width
    center_y = float(box["cy"]) * height
    return {
        "cx": float(box["cx"]),
        "cy": float(box["cy"]),
        "normalizedWidth": float(box["width"]),
        "normalizedHeight": float(box["height"]),
        "x1": center_x - box_width / 2,
        "y1": center_y - box_height / 2,
        "x2": center_x + box_width / 2,
        "y2": center_y + box_height / 2,
        "width": box_width,
        "height": box_height,
        "area": box_width * box_height,
    }


def _candidates(box: torch.Tensor) -> list[dict[str, object]]:
    rows = []
    center_x = float(box[0] + box[2]) * 0.5
    center_y = float(box[1] + box[3]) * 0.5
    width = float(box[2] - box[0])
    height = float(box[3] - box[1])
    size = max(width * height, 1.0e-6) ** 0.5
    for stride, grid_height, grid_width in _shapes():
        cells = []
        representable = _MIN_SIDE <= width / stride <= math.exp(4.0) and _MIN_SIDE <= height / stride <= math.exp(4.0)
        if representable:
            for row in range(grid_height):
                for column in range(grid_width):
                    cell_x = (column + 0.5) * stride
                    cell_y = (row + 0.5) * stride
                    dx = abs(center_x - cell_x) / stride
                    dy = abs(center_y - cell_y) / stride
                    if dx <= 0.5 + 1.0e-4 and dy <= 0.5 + 1.0e-4:
                        cost = abs(math.log(size) - math.log(stride)) + 0.05 * (dx + dy) + 1.0e-4 * stride
                        cells.append({"row": row, "column": column, "cost": cost})
        rows.append({"stride": stride, "representable": representable, "cells": cells})
    return rows


def _greedy_owner(boxes: torch.Tensor, labels: torch.Tensor, ignore: torch.Tensor, supervised: torch.Tensor, stride: int, row: int, column: int) -> int | None:
    assigned = assign_level(
        320 // stride,
        320 // stride,
        stride,
        boxes,
        labels,
        ignore,
        supervised,
        torch.device("cpu"),
        "center",
    )
    if int(assigned.class_index[row, column]) < 0:
        return None
    ys = (torch.arange(320 // stride) + 0.5) * stride
    xs = (torch.arange(320 // stride) + 0.5) * stride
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
    )[row, column]
    hits = [index for index in range(boxes.shape[0]) if torch.allclose(restored, boxes[index], atol=1e-3)]
    return hits[0] if hits else None


def audit(selected: list[dict], prepared: list[tuple[torch.Tensor, dict]]) -> list[dict[str, object]]:
    report = []
    for row, (_image, target) in zip(selected, prepared, strict=True):
        boxes = target["boxes"].detach().cpu()
        labels = target["labels"].detach().cpu()
        ignore = target["ignore_boxes"].detach().cpu()
        supervised = target["supervised"].detach().cpu()
        greedy_claimed: set[int] = set()
        for stride in (8, 16, 32):
            assigned = assign_level(320 // stride, 320 // stride, stride, boxes, labels, ignore, supervised, torch.device("cpu"), "center")
            positive = assigned.class_index >= 0
            if not bool(positive.any()):
                continue
            ys = (torch.arange(320 // stride) + 0.5) * stride
            xs = (torch.arange(320 // stride) + 0.5) * stride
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
            for cell in restored[positive]:
                hits = [index for index in range(boxes.shape[0]) if torch.allclose(cell, boxes[index], atol=1e-3)]
                if hits:
                    greedy_claimed.add(hits[0])
        matched = center_match(boxes, _shapes())
        sample = row["sample"]
        frame = letterbox_params(int(sample["width"]), int(sample["height"]), 320)
        objects = []
        for index in range(int(boxes.shape[0])):
            if index in greedy_claimed:
                continue
            box = boxes[index]
            width = float(box[2] - box[0])
            height = float(box[3] - box[1])
            candidates = _candidates(box)
            preferred_pairs = [
                (item, cell) for item in candidates for cell in item["cells"] if _closest_stride(box.view(1, 4), int(item["stride"]))[0]
            ]
            preferred = min(preferred_pairs, key=lambda pair: float(pair[1]["cost"]), default=None)
            winner = None
            competitors = []
            if preferred is not None:
                item, cell = preferred
                stride = int(item["stride"])
                grid = 320 // stride
                ys = (torch.arange(grid) + 0.5) * stride
                xs = (torch.arange(grid) + 0.5) * stride
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                claim = _center_mask(grid_x, grid_y, boxes, stride) & _closest_stride(boxes, stride)[:, None, None]
                for other in claim[:, int(cell["row"]), int(cell["column"])].nonzero(as_tuple=False).flatten().tolist():
                    other_box = boxes[int(other)]
                    competitors.append(
                        {
                            "index": int(other),
                            "className": _NAMES[int(labels[int(other)])],
                            "area": float((other_box[2] - other_box[0]) * (other_box[3] - other_box[1])),
                        }
                    )
                winner_index = _greedy_owner(boxes, labels, ignore, supervised, stride, int(cell["row"]), int(cell["column"]))
                if winner_index is not None:
                    winner_box = boxes[winner_index]
                    winner = {
                        "index": winner_index,
                        "className": _NAMES[int(labels[winner_index])],
                        "width": float(winner_box[2] - winner_box[0]),
                        "height": float(winner_box[3] - winner_box[1]),
                        "area": float((winner_box[2] - winner_box[0]) * (winner_box[3] - winner_box[1])),
                        "stride": stride,
                        "row": int(cell["row"]),
                        "column": int(cell["column"]),
                    }
            global_slot = None
            for stride, claims in matched.claims.items():
                for box_index, cell_row, cell_column in claims:
                    if box_index == index:
                        global_slot = {"stride": stride, "row": cell_row, "column": cell_column}
            original = _original_box(sample, index)
            has_candidate = any(item["cells"] for item in candidates)
            if original["width"] <= 0.0 or original["height"] <= 0.0:
                category = "C"
            elif not has_candidate:
                category = "B"
            else:
                category = "A"
            objects.append(
                {
                    "index": index,
                    "className": _NAMES[int(labels[index])],
                    "category": category,
                    "original": original,
                    "letterbox": {
                        "x1": float(box[0]),
                        "y1": float(box[1]),
                        "x2": float(box[2]),
                        "y2": float(box[3]),
                        "width": width,
                        "height": height,
                        "area": width * height,
                    },
                    "sourceSize": [int(sample["width"]), int(sample["height"])],
                    "resizedSize": [frame.resized_width, frame.resized_height],
                    "scale": frame.resized_width / frame.source_width,
                    "pad": [frame.pad_x, frame.pad_y],
                    "candidates": candidates,
                    "competitors": competitors,
                    "greedyWinner": winner,
                    "globalSlot": global_slot,
                    "anotherSlotAvailable": global_slot is not None,
                    "capacityLimited": has_candidate and global_slot is None,
                    "eligible": True,
                }
            )
        report.append(
            {
                "role": row["description"]["role"],
                "sha256": row["description"]["sha256"],
                "greedyAssigned": len(greedy_claimed),
                "boxes": int(boxes.shape[0]),
                "globalAssigned": int(boxes.shape[0]) - len(matched.unmatched),
                "globalUnmatched": list(matched.unmatched),
                "globalByStride": {str(stride): len(claims) for stride, claims in matched.claims.items()},
                "objects": objects,
            }
        )
    return report


def _one_image(device: torch.device) -> dict[str, object]:
    torch.manual_seed(4101)
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    image, target = prepare_detection(_images_with(train, 25, 1)[0], 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[CANONICAL_TO_DETECTION[25]] = True
    target["supervised"] = mask
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = image.unsqueeze(0)
    for _step in range(160):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(model(batch), [target], objectness_tail=0.0, ignore_objectness_prior=10.0, center_assignment="global")
        assert loss.main is not None and loss.auxiliary is not None
        loss.main.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        loss.auxiliary.backward()
        optimizer.step()
    match = center_match(target["boxes"], _shapes())
    coverage = _coverage(target, device, "global")
    measured = _measure(model, [(image, target)], device, "global")
    for image_row in measured["perImage"]:
        image_row.pop("decoded", None)
    names = measured["perImage"][0]["decodedClassNames"]
    passed = bool(
        match.unmatched == ()
        and int(coverage["boxesSupervised"]) == int(coverage["boxes"])
        and float(coverage["maxReconstructionGap"]) < 1.0e-3
        and names == ["cone"]
        and measured["meanCellIou"] is not None
        and float(measured["meanCellIou"]) >= 0.75
        and measured["perClass"].get("cone", {}).get("ap50") is not None
        and float(measured["perClass"]["cone"]["ap50"]) >= 0.75
        and measured["perImage"][0]["decodedBoxes"] <= 8
    )
    return {
        "assignment": "global",
        "unmatched": list(match.unmatched),
        "maxReconstructionGap": coverage["maxReconstructionGap"],
        "boxes": int(target["boxes"].shape[0]),
        "coneAp50": measured["perClass"].get("cone", {}).get("ap50"),
        "meanCellIou": measured["meanCellIou"],
        "decodedBoxes": measured["perImage"][0]["decodedBoxes"],
        "decodedClassNames": names,
        "precisionAt50": measured["precisionAt50"],
        "recallAt50": measured["recallAt50"],
        "ignoredObjectnessMean": measured["ignoredObjectnessMean"],
        "sanityGate": "PASS" if passed else "FAIL",
    }


def _counts(measured: dict[str, object]) -> dict[str, int]:
    ground_truth = int(measured["groundTruth"])
    recall = measured["recallAt50"]
    precision = measured["precisionAt50"]
    true_positive = 0 if recall is None else int(round(float(recall) * ground_truth))
    if precision is None or float(precision) == 0.0:
        false_positive = 0
    else:
        false_positive = int(round(true_positive * (1.0 - float(precision)) / float(precision)))
    return {
        "truePositives": true_positive,
        "falsePositives": false_positive,
        "falseNegatives": ground_truth - true_positive,
    }


def main() -> None:
    from pathlib import Path

    torch.manual_seed(4101)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = select_images(development_samples(load_manifest(), "train", representatives_only=True))
    prepared = [prepare_detection(row["sample"], 320, device) for row in selected]
    for row, (_image, target) in zip(selected, prepared, strict=True):
        source_boxes, _labels = _boxes(row["sample"], letterbox_params(int(row["sample"]["width"]), int(row["sample"]["height"]), 320), supervised_only=True)
        if int(source_boxes.shape[0]) != int(target["boxes"].shape[0]):
            raise RuntimeError("Letterboxed boxes do not match the prepared target.")
    collision_audit = audit(selected, prepared)
    print(json.dumps({"auditUnmatchedGlobal": [row["globalUnmatched"] for row in collision_audit]}), flush=True)
    descriptions = [row["description"] for row in selected]
    greedy = run(prepared, descriptions, 10.0, "logit", "greedy")
    greedy["counts"] = _counts(greedy)
    corrected = run(prepared, descriptions, 10.0, "logit", "global")
    corrected["counts"] = _counts(corrected)
    one_image = _one_image(device)
    print(json.dumps({"oneImage": one_image["sanityGate"], "coneAp50": one_image["coneAp50"]}), flush=True)
    path = Path(__file__).resolve().parents[4] / "docs" / "research" / _DOCS_NAME
    path.write_text(
        json.dumps(
            {
                "audit": collision_audit,
                "greedy": greedy,
                "global": corrected,
                "oneImage": one_image,
                "frozenTestUsed": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(path)}), flush=True)


if __name__ == "__main__":
    import sys

    if "audit" in sys.argv[1:]:
        torch.manual_seed(4101)
        device = torch.device("cpu")
        selected = select_images(development_samples(load_manifest(), "train", representatives_only=True))
        prepared = [prepare_detection(row["sample"], 320, device) for row in selected]
        print(json.dumps(audit(selected, prepared), indent=2))
    else:
        main()
