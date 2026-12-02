"""Memorization check on 16 verified training images.

The loss curve is not a test metric. Sequences assigned to validation or test
in airport-unified-v1.0.0 are not used.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.model import AirportVisionNet, convolution_flops
from app.research.airportvisionnet.vocabulary import (
    CANONICAL_TO_DETECTION,
    CANONICAL_TO_SEGMENTATION,
    DETECTION_CLASSES,
    SEGMENTATION_CLASSES,
    SOURCE_SUPERVISED_DETECTION,
)
from app.research.unified import UNIFIED_RELEASE
from app.research.unified.masks import coco_shapes, semantic_mask

_ROOT = Path(__file__).resolve().parents[3]
_IMAGE_SIZE = 320
_STEPS = 40


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_path = _ROOT / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    chosen = _choose(manifest["samples"])
    masks = _masks_for(chosen)
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    history = []
    for step in range(1, _STEPS + 1):
        batch = [chosen[(step + index) % len(chosen)] for index in range(4)]
        images = torch.stack([_image(item["image"]) for item in batch]).to(device)
        samples = [_target(item, masks[item["sample_id"]], device) for item in batch]
        optimizer.zero_grad(set_to_none=True)
        record = airportvision_loss(model(images), samples)
        record.total.backward()
        if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None):
            raise RuntimeError(f"Non-finite gradient at step {step}.")
        optimizer.step()
        history.append(
            {
                "step": step,
                "total": float(record.total.detach()),
                "classification": float(record.classification),
                "localization": float(record.localization),
                "objectness": float(record.objectness),
                "segmentation": float(record.segmentation),
                "positives": record.positives,
                "supervisedPixels": record.supervised_pixels,
            }
        )
    elapsed = time.perf_counter() - started
    example = torch.rand(1, 3, _IMAGE_SIZE, _IMAGE_SIZE, device=device)
    flops = convolution_flops(model, example)
    checkpoint = _ROOT / "data" / "external" / "runs" / "airportvisionnet-0.1.0-micro.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": _STEPS}, checkpoint)
    report = {
        "model": "airportvisionnet-0.1.0",
        "yoloWeightsLoaded": False,
        "parameters": model.parameter_count(),
        "convolutionFlopsAt320": flops,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "peakMemoryBytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None,
        "images": len(chosen),
        "steps": _STEPS,
        "seconds": elapsed,
        "imagesPerSecond": ( _STEPS * 4) / elapsed,
        "initialLoss": history[0]["total"],
        "finalLoss": history[-1]["total"],
        "history": history,
        "checkpoint": checkpoint.name,
        "generalization": "not-measured",
        "fullyTrained": False,
    }
    docs = _ROOT.parent / "docs" / "research" / "airportvisionnet-micro.json"
    docs.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _preview(model, chosen[0], masks[chosen[0]["sample_id"]], device)
    print(json.dumps({key: report[key] for key in ("parameters", "device", "initialLoss", "finalLoss", "peakMemoryBytes", "seconds")}, indent=2))


def _choose(samples: list[dict]) -> list[dict]:
    seen = set()
    chosen = []
    for sample in samples:
        if sample.get("source") != "airport-ground-operations" or sample.get("split") != "train":
            continue
        if sample.get("detection_supervision") != "available" or not sample.get("instance_polygons"):
            continue
        stem = Path(str(sample["image"])).name.split(".rf.")[0]
        if stem in seen:
            continue
        seen.add(stem)
        chosen.append(sample)
        if len(chosen) == 16:
            break
    if len(chosen) < 16:
        raise RuntimeError(f"Only {len(chosen)} verified training images were available.")
    return chosen


def _image(path: str) -> torch.Tensor:
    buffer = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Could not decode {path}.")
    resized = cv2.resize(image, (_IMAGE_SIZE, _IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(rgb).permute(2, 0, 1)


def _target(sample: dict, mask: np.ndarray, device: torch.device) -> dict[str, torch.Tensor | bool]:
    scale_x = _IMAGE_SIZE / int(sample["width"])
    scale_y = _IMAGE_SIZE / int(sample["height"])
    boxes = []
    labels = []
    for box in sample.get("detection_boxes") or []:
        compact = CANONICAL_TO_DETECTION.get(int(box["classId"]))
        if compact is None:
            continue
        width = float(box["width"]) * int(sample["width"]) * scale_x
        height = float(box["height"]) * int(sample["height"]) * scale_y
        cx = float(box["cx"]) * _IMAGE_SIZE
        cy = float(box["cy"]) * _IMAGE_SIZE
        boxes.append([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])
        labels.append(compact)
    ignored = []
    for box in sample.get("quarantined_boxes") or []:
        width = float(box["width"]) * int(sample["width"]) * scale_x
        height = float(box["height"]) * int(sample["height"]) * scale_y
        cx = float(box["cx"]) * _IMAGE_SIZE
        cy = float(box["cy"]) * _IMAGE_SIZE
        ignored.append([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])
    supervised_ids = SOURCE_SUPERVISED_DETECTION["airport-ground-operations"]
    supervised = torch.tensor([class_id in supervised_ids for class_id, _name in DETECTION_CLASSES], dtype=torch.bool)
    resized = cv2.resize(mask, (_IMAGE_SIZE, _IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    return {
        "detection": True,
        "segmentation": True,
        "boxes": torch.tensor(boxes, dtype=torch.float32, device=device) if boxes else torch.zeros((0, 4), device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device) if labels else torch.zeros((0,), dtype=torch.long, device=device),
        "ignore_boxes": torch.tensor(ignored, dtype=torch.float32, device=device) if ignored else torch.zeros((0, 4), device=device),
        "supervised": supervised.to(device),
        "mask": torch.from_numpy(resized).to(device),
    }


def _masks_for(samples: list[dict]) -> dict[str, np.ndarray]:
    grouped = _coco_index()
    aliases = {name: class_id for class_id, name in SEGMENTATION_CLASSES}
    masks = {}
    for sample in samples:
        path = Path(str(sample["image"]))
        split = "valid" if "valid" in path.parts else ("test" if "test" in path.parts else "train")
        record = grouped[split][path.name]
        shapes, _counts = coco_shapes(record["annotations"], grouped[split]["categories"], "airport-ground-operations")
        result = semantic_mask(int(sample["width"]), int(sample["height"]), shapes, aliases)
        compact = np.full(result.mask.shape, 255, dtype=np.uint8)
        for class_id, index in CANONICAL_TO_SEGMENTATION.items():
            compact[result.mask == class_id] = index
        masks[sample["sample_id"]] = compact
    return masks


def _coco_index() -> dict[str, dict]:
    root = _ROOT / "data" / "external" / "sources" / "airport-ground-operations"
    index = {}
    for split in ("train", "valid", "test"):
        payload = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
        by_id: dict[int, list[dict]] = {}
        for annotation in payload["annotations"]:
            by_id.setdefault(int(annotation["image_id"]), []).append(annotation)
        names = {}
        for record in payload["images"]:
            names[str(record["file_name"])] = {"annotations": by_id.get(int(record["id"]), [])}
        names["categories"] = categories
        index[split] = names
    return index


def _preview(model: AirportVisionNet, sample: dict, mask: np.ndarray, device: torch.device) -> None:
    model.eval()
    image = _image(sample["image"]).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(image)
    prediction = outputs["segmentation"][0].argmax(dim=0).cpu().numpy()
    canvas = np.zeros((_IMAGE_SIZE, _IMAGE_SIZE, 3), dtype=np.uint8)
    colors = ((0, 0, 180), (0, 140, 0), (180, 180, 0), (0, 180, 180), (180, 0, 180))
    coarse = cv2.resize(mask, (prediction.shape[1], prediction.shape[0]), interpolation=cv2.INTER_NEAREST)
    for class_index, color in enumerate(colors):
        canvas_mask = cv2.resize((prediction == class_index).astype(np.uint8), (_IMAGE_SIZE, _IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
        canvas[canvas_mask > 0] = color
    truth = np.zeros_like(canvas)
    full = cv2.resize(coarse, (_IMAGE_SIZE, _IMAGE_SIZE), interpolation=cv2.INTER_NEAREST)
    for class_index, color in enumerate(colors):
        truth[full == class_index] = color
    original = (_image(sample["image"]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
    sheet = cv2.hconcat([original, truth, canvas])
    path = _ROOT / "data" / "external" / "runs" / "airportvisionnet-micro-preview.jpg"
    cv2.imwrite(str(path), sheet)
    model.train()


if __name__ == "__main__":
    main()
