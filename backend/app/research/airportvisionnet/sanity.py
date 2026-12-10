"""Training-only memorization checks. The scores are not validation or test scores.

Augmentation is disabled. Experiment A checkpoints are not read or written.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.targets import assign_level
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_ROOT = Path(__file__).resolve().parents[3]
_DOCS = _ROOT.parent / "docs" / "research"
_OVERLAYS = _ROOT / "data" / "external" / "runs" / "sanity"
_NAMES = [name for _class_id, name in DETECTION_CLASSES]
_COMPACT = {class_id: index for index, (class_id, _name) in enumerate(DETECTION_CLASSES)}


def _images_with(samples: list[dict], class_id: int, count: int) -> list[dict]:
    chosen = []
    for sample in samples:
        boxes = [box for box in sample.get("detection_boxes") or [] if int(box["classId"]) == class_id]
        if not boxes:
            continue
        clone = dict(sample)
        clone["detection_boxes"] = boxes
        chosen.append(clone)
        if len(chosen) == count:
            return chosen
    raise RuntimeError(f"Only {len(chosen)} training images contain class {class_id}.")


def _balanced(samples: list[dict], count: int) -> list[dict]:
    buckets: dict[int, list[dict]] = {class_id: [] for class_id, _name in DETECTION_CLASSES}
    for sample in samples:
        present = {int(box["classId"]) for box in sample.get("detection_boxes") or []}
        for class_id in present:
            if len(buckets[class_id]) < 4:
                buckets[class_id].append(sample)
    order = []
    seen: set[str] = set()
    while len(order) < count:
        grew = False
        for class_id, _name in DETECTION_CLASSES:
            while buckets[class_id] and len(order) < count:
                sample = buckets[class_id].pop()
                key = str(sample["image"])
                if key in seen:
                    continue
                seen.add(key)
                order.append(sample)
                grew = True
                break
        if not grew:
            break
    if len(order) < count:
        raise RuntimeError(f"Only {len(order)} balanced images were available.")
    return order


def _score(model, prepared, device) -> dict[str, object]:
    names_needed = _NAMES
    predictions = []
    truths = []
    correct = 0
    positives = 0
    model.eval()
    with torch.no_grad():
        for image, target in prepared:
            outputs = model(image.unsqueeze(0))
            decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)[0].detach().cpu()
            predictions.append(
                {
                    "boxes": decoded[:, :4] if decoded.numel() else torch.zeros((0, 4)),
                    "scores": decoded[:, 4] if decoded.numel() else torch.zeros(0),
                    "labels": decoded[:, 5].long() if decoded.numel() else torch.zeros(0, dtype=torch.long),
                }
            )
            truths.append(
                {
                    "boxes": target["boxes"].detach().cpu(),
                    "labels": target["labels"].detach().cpu(),
                    "ignore": target["ignore_boxes"].detach().cpu(),
                }
            )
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
                positives += int(positive.sum())
                if bool(positive.any()):
                    predicted = level["logits"][0].argmax(dim=0)
                    correct += int((predicted[positive] == assigned.class_index[positive]).sum())
    summary = summarize_detections(predictions, truths, names_needed)
    present = {
        name: values
        for name, values in summary["perClass"].items()
        if isinstance(values, dict) and values.get("groundTruth")
    }
    return {
        "classificationAccuracy": None if positives == 0 else correct / positives,
        "positiveCells": positives,
        "ap50": summary["ap50"],
        "precisionAt50": summary["precisionAt50"],
        "recallAt50": summary["recallAt50"],
        "meanMatchedIou": summary["meanMatchedIou"],
        "classesWithGroundTruth": len(present),
        "classesWithNonzeroAp50": sum(1 for values in present.values() if float(values["ap50"] or 0) > 0),
        "perClass": present,
    }


def _overlay(image: torch.Tensor, target: dict, decoded: torch.Tensor, path: Path) -> None:
    canvas = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype("uint8").copy()
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    for box in target["boxes"].detach().cpu():
        x1, y1, x2, y2 = (int(value) for value in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 1)
    if decoded.numel():
        for box in decoded[:, :4].detach().cpu():
            x1, y1, x2, y2 = (int(value) for value in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 220), 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", canvas)[1].tofile(str(path))


def run_case(
    name: str,
    records: list[dict],
    steps: int,
    seed: int = 4101,
    only_compact: set[int] | None = None,
) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prepared = []
    for sample in records:
        image, target = prepare_detection(sample, 320, device)
        if only_compact is not None:
            mask = torch.zeros_like(target["supervised"])
            for index in only_compact:
                mask[index] = True
            target["supervised"] = mask
        prepared.append((image, target))
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    stopped = "budget"
    losses = []
    for step in range(1, steps + 1):
        model.train()
        batch = [prepared[(step + index) % len(prepared)] for index in range(min(4, len(prepared)))]
        images = torch.stack([item[0] for item in batch])
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(model(images), [item[1] for item in batch])
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.total.detach()))
        if step >= 40 and step % 20 == 0:
            snapshot = _score(model, prepared, device)
            if snapshot["ap50"] is not None and float(snapshot["ap50"]) >= 0.75:
                stopped = "ap50"
                break
    result = _score(model, prepared, device)
    result.update({
        "name": name,
        "images": len(records),
        "steps": step,
        "stopped": stopped,
        "initialLoss": losses[0],
        "finalLoss": losses[-1],
        "augmentation": False,
        "split": "train",
        "frozenTestUsed": False,
    })
    model.eval()
    with torch.no_grad():
        decoded = decode_detections(model(prepared[0][0].unsqueeze(0)), score_threshold=0.05)[0]
    _overlay(prepared[0][0], prepared[0][1], decoded, _OVERLAYS / f"{name}.jpg")
    result["overlay"] = f"backend/data/external/runs/sanity/{name}.jpg"
    print(json.dumps({"case": name, "steps": step, "ap50": result["ap50"], "accuracy": result["classificationAccuracy"]}), flush=True)
    return result


def main() -> None:
    samples = load_manifest()
    train = development_samples(samples, "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    cone = 25
    cases = [
        run_case("one-image-cone", _images_with(train, cone, 1), 160, only_compact={_COMPACT[cone]}),
        run_case("four-image-cone", _images_with(train, cone, 4), 200, only_compact={_COMPACT[cone]}),
        run_case("sixteen-image-ground", [sample for sample in train if sample["source"] == "airport-ground-operations"][:16], 200),
        run_case("thirty-two-image-balanced", _balanced(train, 32), 200),
    ]
    path = _DOCS / "sanity-memorization.json"
    path.write_text(json.dumps({"cases": cases, "claim": "training-image memorization, not a test score"}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(path)}))


if __name__ == "__main__":
    main()
