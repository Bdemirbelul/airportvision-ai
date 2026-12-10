"""Count what the Experiment A checkpoint emits on validation representatives.

This is a read-only pass. It does not write checkpoints or touch the test split.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.metrics import box_iou, center_inside
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_ROOT = Path(__file__).resolve().parents[3]
_DOCS = _ROOT.parent / "docs" / "research"
_CHECKPOINT = _ROOT / "data" / "external" / "runs" / "airportvisionnet" / "experiment-a-640" / "best.pt"
_NAMES = [name for _class_id, name in DETECTION_CLASSES]


def _area(boxes: torch.Tensor) -> torch.Tensor:
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)


def census() -> dict[str, object]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(_CHECKPOINT, map_location=device, weights_only=False)
    model = AirportVisionNet().to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    rows = development_samples(load_manifest(), "val", representatives_only=True)
    decoded_labels: dict[str, Counter] = defaultdict(Counter)
    omitted = Counter()
    errors: dict[str, Counter] = defaultdict(Counter)
    per_class: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    with torch.no_grad():
        for start in range(0, len(rows), 16):
            batch = [prepare_detection(sample, 640, device) for sample in rows[start : start + 16]]
            images = torch.stack([item[0] for item in batch])
            outputs = model(images)
            decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)
            for sample, (_image, target), det in zip(rows[start : start + 16], batch, decoded, strict=True):
                source = str(sample["source"])
                det = det.detach().cpu()
                boxes = det[:, :4] if det.numel() else torch.zeros((0, 4))
                labels = det[:, 5].long() if det.numel() else torch.zeros(0, dtype=torch.long)
                ignore = target["ignore_boxes"].detach().cpu()
                truths = target["boxes"].detach().cpu()
                truth_labels = target["labels"].detach().cpu()
                inside = center_inside(boxes, ignore) if boxes.numel() else torch.zeros(0, dtype=torch.bool)
                omitted[source] += int(inside.sum())
                keep = ~inside
                boxes = boxes[keep]
                labels = labels[keep]
                for label in labels.tolist():
                    decoded_labels[source][_NAMES[int(label)]] += 1
                if boxes.shape[0] > 1:
                    overlap = box_iou(boxes, boxes)
                    different = labels[:, None] != labels[None, :]
                    errors[source]["crossClassPairsAbove50"] += int(((overlap > 0.5) & different).triu(diagonal=1).sum())
                for class_index, name in enumerate(_NAMES):
                    predicted = boxes[labels == class_index]
                    truth = truths[truth_labels == class_index]
                    if truth.numel() == 0 and predicted.numel() == 0:
                        continue
                    ious = box_iou(predicted, truth) if predicted.numel() and truth.numel() else predicted.new_zeros((predicted.shape[0], truth.shape[0]))
                    if predicted.numel() and truth.numel():
                        best_prediction = ious.max(dim=1).values
                        per_class[source][name]["truePositive"] += int((best_prediction >= 0.5).sum())
                        per_class[source][name]["localization"] += int(((best_prediction > 0) & (best_prediction < 0.5)).sum())
                        per_class[source][name]["noOverlap"] += int((best_prediction == 0).sum())
                        best_truth = ious.max(dim=0).values
                    else:
                        per_class[source][name]["noOverlap"] += int(predicted.shape[0])
                        best_truth = torch.zeros(truth.shape[0])
                    misses = best_truth < 0.5
                    per_class[source][name]["miss"] += int(misses.sum())
                    if truth.numel():
                        small = _area(truth) < 32 * 32
                        per_class[source][name]["smallGroundTruth"] += int(small.sum())
                        per_class[source][name]["smallMiss"] += int((small & misses).sum())
            print(json.dumps({"censused": min(start + 16, len(rows))}), flush=True)
    return {
        "checkpoint": "backend/data/external/runs/airportvisionnet/experiment-a-640/best.pt",
        "epoch": payload.get("epoch"),
        "images": len(rows),
        "frozenTestUsed": False,
        "decodedLabels": {source: dict(counter) for source, counter in sorted(decoded_labels.items())},
        "predictionsOmittedInsideQuarantine": dict(omitted),
        "crossClassPairsAbove50": {source: int(counter["crossClassPairsAbove50"]) for source, counter in sorted(errors.items())},
        "perClass": {
            source: {name: dict(counter) for name, counter in sorted(classes.items()) if sum(counter.values())}
            for source, classes in sorted(per_class.items())
        },
        "definitions": {
            "truePositive": "decoded box of the class with IoU >= 0.5 against a same-class verified box",
            "localization": "same-class overlap exists and the best IoU is below 0.5",
            "noOverlap": "decoded box of the class does not overlap a same-class verified box",
            "miss": "verified box whose best same-class decoded IoU is below 0.5",
            "omitted": "decoded box whose center lies in a quarantined region; excluded from the other counts",
        },
    }


def main() -> None:
    report = census()
    path = _DOCS / "prediction-census.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(path), "decoded": report["decodedLabels"]}))


if __name__ == "__main__":
    main()
