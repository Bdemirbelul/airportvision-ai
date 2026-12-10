"""Read-only probe of the Experiment A best checkpoint.

Scores the 930 validation representatives by source and records whether each
class logit ever exceeds the decode gate. It does not write checkpoints.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_ROOT = Path(__file__).resolve().parents[3]
_DOCS = _ROOT.parent / "docs" / "research"
_CHECKPOINT = _ROOT / "data" / "external" / "runs" / "airportvisionnet" / "experiment-a-640" / "best.pt"


def class_response(outputs: dict[str, object]) -> torch.Tensor:
    """Maximum sigmoid probability of each class across detection levels. Shape (N, C)."""
    levels = outputs["detection"]
    if not isinstance(levels, list):
        raise ValueError("The detection output is missing.")
    maxima = []
    for level in levels:
        logits = level["logits"]
        maxima.append(logits.sigmoid().amax(dim=(2, 3)))
    return torch.stack(maxima, dim=0).amax(dim=0)


def box_coverage(boxes: torch.Tensor, size: int = 640) -> dict[str, int]:
    """Count ground-truth boxes that receive no positive cell at strides 8, 16, or 32."""
    if boxes.numel() == 0:
        return {"boxes": 0, "uncovered": 0}
    uncovered = 0
    for box in boxes.detach().cpu():
        if not any(_claimed(box, stride, size) for stride in (8, 16, 32)):
            uncovered += 1
    return {"boxes": int(boxes.shape[0]), "uncovered": uncovered}


def _claimed(box: torch.Tensor, stride: int, size: int) -> bool:
    centers = (torch.arange(size // stride) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(centers, centers, indexing="ij")
    x1, y1, x2, y2 = (float(value) for value in box)
    inside = (grid_x > x1) & (grid_x < x2) & (grid_y > y1) & (grid_y < y2)
    if bool(inside.any()):
        return True
    distance = (grid_x - (x1 + x2) * 0.5).abs() + (grid_y - (y1 + y2) * 0.5).abs()
    return bool((distance <= stride * 1.5).any())


def probe(limit: int | None = None) -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(_CHECKPOINT, map_location=device, weights_only=False)
    model = AirportVisionNet().to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    rows = development_samples(load_manifest(), "val", representatives_only=True)
    if limit is not None:
        rows = rows[:limit]
    names = [name for _class_id, name in DETECTION_CLASSES]
    by_source: dict[str, dict[str, list]] = defaultdict(lambda: {"predictions": [], "truths": []})
    maxima = []
    coverage = {"boxes": 0, "uncovered": 0}
    with torch.no_grad():
        for start in range(0, len(rows), 16):
            batch = [prepare_detection(sample, 640, device) for sample in rows[start : start + 16]]
            images = torch.stack([item[0] for item in batch])
            outputs = model(images)
            decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)
            response = class_response(outputs).detach().cpu()
            maxima.append(response)
            for index, (sample, (_image, target)) in enumerate(zip(rows[start : start + 16], batch, strict=True)):
                det = decoded[index].detach().cpu()
                record = by_source[str(sample["source"])]
                record["predictions"].append(
                    {
                        "boxes": det[:, :4] if det.numel() else torch.zeros((0, 4)),
                        "scores": det[:, 4] if det.numel() else torch.zeros(0),
                        "labels": det[:, 5].long() if det.numel() else torch.zeros(0, dtype=torch.long),
                    }
                )
                record["truths"].append(
                    {
                        "boxes": target["boxes"].detach().cpu(),
                        "labels": target["labels"].detach().cpu(),
                        "ignore": target["ignore_boxes"].detach().cpu(),
                    }
                )
                counted = box_coverage(target["boxes"])
                coverage["boxes"] += counted["boxes"]
                coverage["uncovered"] += counted["uncovered"]
            print(json.dumps({"scored": min(start + 16, len(rows)), "images": len(rows)}), flush=True)
    stacked = torch.cat(maxima, dim=0)
    peak = stacked.max(dim=0).values
    above = (stacked > 0.05).sum(dim=0)
    sources = {}
    for source, record in sorted(by_source.items()):
        summary = summarize_detections(record["predictions"], record["truths"], names)
        sources[source] = {
            "images": len(record["predictions"]),
            "ap50": summary["ap50"],
            "precisionAt50": summary["precisionAt50"],
            "recallAt50": summary["recallAt50"],
            "perClass": {
                name: values
                for name, values in summary["perClass"].items()
                if isinstance(values, dict) and values.get("groundTruth")
            },
        }
    return {
        "checkpoint": "backend/data/external/runs/airportvisionnet/experiment-a-640/best.pt",
        "epoch": payload.get("epoch"),
        "images": len(rows),
        "frozenTestUsed": False,
        "assignment": coverage,
        "maxClassProbability": {name: float(value) for name, value in zip(names, peak, strict=True)},
        "imagesWithClassProbabilityAboveDecodeGate": {name: int(value) for name, value in zip(names, above, strict=True)},
        "bySource": sources,
    }


def main() -> None:
    report = probe()
    path = _DOCS / "checkpoint-probe.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(path), "assignment": report["assignment"]}))


if __name__ == "__main__":
    main()
