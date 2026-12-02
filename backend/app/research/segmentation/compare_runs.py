"""Compare a finished v2 test evaluation with the preserved v1 evaluation.

This reads metrics that were already computed. It does not train and it does not
choose a checkpoint.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from app.research.segmentation.experiment import build_model
from app.research.segmentation.supervised import _colorize, _to_uint8, _write_png, resize_pair
from app.research.segmentation.torchdata import SemanticSegmentationDataset


def write_metric_comparison(v1_evaluation: Path, v2_evaluation: Path, destination: Path) -> dict[str, object]:
    v1 = json.loads(v1_evaluation.read_text(encoding="utf-8"))
    v2 = json.loads(v2_evaluation.read_text(encoding="utf-8"))
    if v1.get("split") != "test" or v2.get("split") != "test":
        raise ValueError("The comparison requires both evaluations to be the held-out test split.")
    classes = []
    for left, right in zip(v1["classes"], v2["classes"], strict=True):
        if left["name"] != right["name"]:
            raise ValueError("The class order does not match.")
        delta = None
        if left["iou"] is not None and right["iou"] is not None:
            delta = float(right["iou"]) - float(left["iou"])
        classes.append(
            {
                "id": left["id"],
                "name": left["name"],
                "v1Iou": left["iou"],
                "v2Iou": right["iou"],
                "deltaIou": delta,
                "v1Dice": left["dice"],
                "v2Dice": right["dice"],
                "support": right["support"],
            }
        )
    improved = [row["name"] for row in classes if row["deltaIou"] is not None and row["deltaIou"] > 0.02]
    declined = [row["name"] for row in classes if row["deltaIou"] is not None and row["deltaIou"] < -0.02]
    difficult = [row["name"] for row in classes if row["v2Iou"] is not None and row["v2Iou"] < 0.05]
    report = {
        "v1Miou": v1["miou"],
        "v2Miou": v2["miou"],
        "deltaMiou": None if v1["miou"] is None or v2["miou"] is None else float(v2["miou"]) - float(v1["miou"]),
        "v1Dice": v1["dice"],
        "v2Dice": v2["dice"],
        "v1PixelAccuracy": v1["pixelAccuracy"],
        "v2PixelAccuracy": v2["pixelAccuracy"],
        "classes": classes,
        "improvedByMoreThan0.02Iou": improved,
        "declinedByMoreThan0.02Iou": declined,
        "stillBelow0.05Iou": difficult,
        "airportClassesClaimed": False,
        "statement": "AeroScapes classes are aerial scene labels. They are not runway, apron, terminal, or AVSS research ids.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def write_visual_comparison(
    v1_checkpoint: Path,
    v2_checkpoint: Path,
    dataset_dir: Path,
    destination: Path,
    *,
    image_size: int = 512,
    limit: int = 6,
) -> None:
    """Save image, ground truth, v1, and v2 for test frames that contain a small class."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v1_model = _load(v1_checkpoint, 12, device)
    v2_model = _load(v2_checkpoint, 12, device)
    data = SemanticSegmentationDataset(dataset_dir, split="test", transform=lambda image, labels: resize_pair(image, labels, image_size))
    wanted = {1, 2, 3, 4, 5, 6, 7, 8}
    destination.mkdir(parents=True, exist_ok=True)
    saved = 0
    for index in range(len(data)):
        image, labels = data[index]
        present = {int(value) for value in torch.unique(labels).tolist()}
        if not present & wanted:
            continue
        strip = _strip(v1_model, v2_model, image, labels, device)
        _write_png(destination / f"compare-{saved:02d}.png", strip)
        saved += 1
        if saved >= limit:
            break
    if saved == 0:
        raise ValueError("No test frame contained a small AeroScapes class.")


def _load(checkpoint: Path, num_classes: int, device: torch.device) -> torch.nn.Module:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model(str(payload["experiment"]), num_classes, pretrained=False).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model


def _strip(v1_model, v2_model, image: torch.Tensor, labels: torch.Tensor, device: torch.device) -> np.ndarray:
    batch = image.unsqueeze(0).to(device)
    with torch.no_grad():
        v1_pred = torch.argmax(v1_model(batch), dim=1)[0].cpu().numpy()
        v2_pred = torch.argmax(v2_model(batch), dim=1)[0].cpu().numpy()
    original = _to_uint8(image)
    ground_truth = _colorize(labels.numpy())
    return np.concatenate([original, ground_truth, _colorize(v1_pred), _colorize(v2_pred)], axis=1)
