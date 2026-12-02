"""Compare three partial-supervision segmentation objectives on training images.

Per-class IoU uses only supervised pixels. It is not a scene-segmentation score
and it is not computed on ground:02 or the test split.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import load_manifest, training_memorization_samples
from app.research.airportvisionnet.segment import class_weights_from_counts, partial_iou, segmentation_objective
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_SEGMENTATION, SEGMENTATION_CLASSES
from app.research.airportvisionnet.geometry import letterbox_params as network_letterbox
from app.research.unified.masks import coco_shapes, semantic_mask

_ROOT = Path(__file__).resolve().parents[3]
_SIZE = 320
_STEPS = 60


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = training_memorization_samples(load_manifest(), 24)
    prepared = [_prepare(sample) for sample in records]
    counts = torch.zeros(len(SEGMENTATION_CLASSES))
    for _image, mask in prepared[:16]:
        for class_index in range(len(SEGMENTATION_CLASSES)):
            counts[class_index] += int((mask == class_index).sum())
    weights = class_weights_from_counts(counts).to(device)
    global_aircraft = 271458444 / 278273047
    results = []
    for mode in ("cross-entropy", "balanced-cross-entropy", "balanced-cross-entropy-dice"):
        results.append(_fit(prepared, mode, weights, device))
    report = {
        "trainingImages": 16,
        "developmentImages": 8,
        "sequences": ["ground:03", "ground:04", "ground:05"],
        "frozenTestUsed": False,
        "aircraftShareAllGroundImages": global_aircraft,
        "trainingPixelCounts": {name: int(counts[index]) for index, (_class_id, name) in enumerate(SEGMENTATION_CLASSES)},
        "weights": {name: float(weights[index]) for index, (_class_id, name) in enumerate(SEGMENTATION_CLASSES)},
        "backgroundPixels": 0,
        "results": results,
        "claim": "partial-supervision IoU on annotated pixels only",
    }
    path = _ROOT.parent / "docs" / "research" / "segmentation-balance.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"weights": report["weights"], "results": [{key: row[key] for key in ("mode", "initialLoss", "finalLoss", "developmentIou")} for row in results]}, indent=2))


def _fit(prepared: list[tuple[torch.Tensor, torch.Tensor]], mode: str, weights: torch.Tensor, device: torch.device) -> dict[str, object]:
    torch.manual_seed(4101)
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    train = prepared[:16]
    holdout = prepared[16:]
    first = None
    last = None
    for step in range(1, _STEPS + 1):
        batch = [train[(step + index) % len(train)] for index in range(4)]
        images = torch.stack([item[0] for item in batch]).to(device)
        target = torch.stack([item[1] for item in batch]).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = segmentation_objective(model(images)["segmentation"], _coarse(target), mode, weights)
        loss.backward()
        optimizer.step()
        last = float(loss.detach())
        if first is None:
            first = last
    model.eval()
    scores: Counter = Counter()
    present: Counter = Counter()
    with torch.no_grad():
        for image, mask in holdout:
            logits = model(image.unsqueeze(0).to(device))["segmentation"]
            coarse = _coarse(mask.unsqueeze(0).to(device))
            prediction = logits.argmax(dim=1)
            for class_index, value in partial_iou(prediction, coarse, len(SEGMENTATION_CLASSES)).items():
                if value is not None:
                    scores[class_index] += value
                    present[class_index] += 1
    names = {index: name for index, (_class_id, name) in enumerate(SEGMENTATION_CLASSES)}
    return {
        "mode": mode,
        "initialLoss": first,
        "finalLoss": last,
        "developmentIou": {names[index]: scores[index] / present[index] for index in present},
    }


def _coarse(mask: torch.Tensor) -> torch.Tensor:
    from app.research.airportvisionnet.loss import downsample_mask

    return downsample_mask(mask, 4)


def _prepare(sample: dict) -> tuple[torch.Tensor, torch.Tensor]:
    path = Path(str(sample["image"]))
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    frame = network_letterbox(int(sample["width"]), int(sample["height"]), _SIZE)
    resized = cv2.resize(image, (frame.resized_width, frame.resized_height), interpolation=cv2.INTER_LINEAR)
    canvas = np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8)
    canvas[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized
    tensor = torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    mask = _mask(sample)
    resized_mask = cv2.resize(mask, (frame.resized_width, frame.resized_height), interpolation=cv2.INTER_NEAREST)
    full = np.full((_SIZE, _SIZE), 255, dtype=np.uint8)
    full[frame.pad_y : frame.pad_y + frame.resized_height, frame.pad_x : frame.pad_x + frame.resized_width] = resized_mask
    return tensor, torch.from_numpy(full)


def _payload(split: str) -> dict:
    cache = getattr(_payload, "cache", None)
    if cache is None:
        cache = {}
        setattr(_payload, "cache", cache)
    if split not in cache:
        root = _ROOT / "data" / "external" / "sources" / "airport-ground-operations"
        cache[split] = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
    return cache[split]


def _mask(sample: dict) -> np.ndarray:
    split = "valid" if "valid" in Path(str(sample["image"])).parts else "train"
    payload = _payload(split)
    categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
    annotations = []
    image_id = None
    name = Path(str(sample["image"])).name
    for record in payload["images"]:
        if record["file_name"] == name:
            image_id = int(record["id"])
            break
    for annotation in payload["annotations"]:
        if int(annotation["image_id"]) == image_id:
            annotations.append(annotation)
    shapes, _counts = coco_shapes(annotations, categories, "airport-ground-operations")
    aliases = {class_name: class_id for class_id, class_name in SEGMENTATION_CLASSES}
    raster = semantic_mask(int(sample["width"]), int(sample["height"]), shapes, aliases)
    compact = np.full(raster.mask.shape, 255, dtype=np.uint8)
    for class_id, index in CANONICAL_TO_SEGMENTATION.items():
        compact[raster.mask == class_id] = index
    return compact


if __name__ == "__main__":
    main()
