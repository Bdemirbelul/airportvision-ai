"""Prediction-capacity check for the one unmatched aircraft.

The half-stride matcher is the Experiment B.4 baseline. A wider center offset
is used only when that matcher leaves a representable box without a slot.
The archived geometry JSON is not rewritten.
"""

from __future__ import annotations

import json
import math

import torch

from app.research.airportvisionnet.four_image_sanity import _shapes, run, select_images
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.targets import center_match
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_MIN_SIDE = math.exp(-4.0)
_CLUSTER = (2, 5, 10, 11)


def prepare_images(selected: list[dict], device: torch.device) -> list[tuple[torch.Tensor, dict]]:
    return [prepare_detection(row["sample"], 320, device) for row in selected]


def _cell_candidates(box: torch.Tensor, max_offset: float) -> list[dict[str, float | int | bool]]:
    center_x = float(box[0] + box[2]) * 0.5
    center_y = float(box[1] + box[3]) * 0.5
    width = float(box[2] - box[0])
    height = float(box[3] - box[1])
    tolerance = 1.0e-4 if max_offset <= 0.5 else -1.0e-3
    rows = []
    for stride, grid_height, grid_width in _shapes():
        representable = _MIN_SIDE <= width / stride <= math.exp(4.0) and _MIN_SIDE <= height / stride <= math.exp(4.0)
        if not representable:
            continue
        for row in range(grid_height):
            for column in range(grid_width):
                dx = (center_x - (column + 0.5) * stride) / stride
                dy = (center_y - (row + 0.5) * stride) / stride
                if abs(dx) <= max_offset + tolerance and abs(dy) <= max_offset + tolerance:
                    rows.append(
                        {
                            "stride": stride,
                            "row": row,
                            "column": column,
                            "dx": dx,
                            "dy": dy,
                            "insideHalfCell": abs(dx) <= 0.5 + 1.0e-4 and abs(dy) <= 0.5 + 1.0e-4,
                        }
                    )
    return rows


def _coverage(prepared: list[tuple[torch.Tensor, dict]], max_offset: float) -> list[dict[str, object]]:
    rows = []
    for image, target in prepared:
        del image
        match = center_match(target["boxes"], _shapes(), max_offset=max_offset)
        rows.append(
            {
                "boxes": int(target["boxes"].shape[0]),
                "assigned": int(target["boxes"].shape[0]) - len(match.unmatched),
                "unmatched": list(match.unmatched),
                "byStride": {str(stride): len(claims) for stride, claims in match.claims.items()},
            }
        )
    return rows


def _cluster_graph(target: dict) -> list[dict[str, object]]:
    boxes = target["boxes"].detach().cpu()
    labels = target["labels"].detach().cpu()
    rows = []
    for index in _CLUSTER:
        box = boxes[index]
        rows.append(
            {
                "index": index,
                "className": _NAMES[int(labels[index])],
                "center": [float(box[0] + box[2]) * 0.5, float(box[1] + box[3]) * 0.5],
                "width": float(box[2] - box[0]),
                "height": float(box[3] - box[1]),
                "halfCell": _cell_candidates(box, 0.5),
                "wider": _cell_candidates(box, 0.75),
            }
        )
    return rows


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
    import sys
    from pathlib import Path

    device = torch.device("cpu" if "cpu" in sys.argv[1:] else ("cuda" if torch.cuda.is_available() else "cpu"))
    selected = select_images(development_samples(load_manifest(), "train", representatives_only=True))
    prepared = [prepare_detection(row["sample"], 320, torch.device("cpu")) for row in selected]
    audit = {
        "half": _coverage(prepared, 0.5),
        "wider": _coverage(prepared, 0.75),
        "cluster": _cluster_graph(prepared[3][1]),
    }
    print(json.dumps({"half": audit["half"], "wider": audit["wider"]}), flush=True)
    if "audit" in sys.argv[1:]:
        path = Path(__file__).resolve().parents[4] / "docs" / "research" / "capacity-audit.json"
        path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        return
    descriptions = [row["description"] for row in selected]
    gpu_prepared = [prepare_detection(row["sample"], 320, device) for row in selected]
    path = Path(__file__).resolve().parents[4] / "docs" / "research" / "capacity-recovery.json"
    if "slots" in sys.argv[1:]:
        record = json.loads(path.read_text(encoding="utf-8"))
        second = run(gpu_prepared, descriptions, 10.0, "logit", "global", 0.5, 2)
        second["counts"] = _counts(second)
        record["secondSlot"] = second
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"wrote": str(path), "slots": second["counts"], "ap50": second["ap50"]}), flush=True)
        return
    baseline = run(gpu_prepared, descriptions, 10.0, "logit", "global", 0.5)
    baseline["counts"] = _counts(baseline)
    corrected = run(gpu_prepared, descriptions, 10.0, "logit", "global", 0.75)
    corrected["counts"] = _counts(corrected)
    path.write_text(
        json.dumps({"audit": audit, "baseline": baseline, "widerOffset": corrected, "frozenTestUsed": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"wrote": str(path)}), flush=True)


if __name__ == "__main__":
    main()
