"""Detection-only memorization on training sequences 03, 04, and 05.

The measured IoU is not a validation or test score.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.loss import airportvision_loss, decode_ltrb
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.records import load_manifest, prepare_detection, training_memorization_samples
from app.research.airportvisionnet.targets import assign_level

_ROOT = Path(__file__).resolve().parents[3]
_SIZE = 320
_STEPS = 500


def run_case(count: int, box_l1: float, seed: int = 4101) -> dict[str, object]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = training_memorization_samples(load_manifest(), count)
    prepared = [prepare_detection(sample, _SIZE, device) for sample in records]
    model = AirportVisionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    history = []
    stopped = "budget"
    levels = _positive_levels(prepared, device)
    for step in range(1, _STEPS + 1):
        batch = [prepared[(step + index) % len(prepared)] for index in range(min(4, len(prepared)))]
        images = torch.stack([item[0] for item in batch])
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        record = airportvision_loss(outputs, [item[1] for item in batch], box_l1=box_l1)
        record.total.backward()
        if not all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None):
            raise RuntimeError(f"Non-finite gradient at step {step}.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        box_grad = _box_gradient(model)
        optimizer.step()
        iou = _cell_iou(outputs, [item[1] for item in batch])
        history.append(
            {
                "step": step,
                "localization": float(record.localization),
                "classification": float(record.classification),
                "objectness": float(record.objectness),
                "cellIou": iou,
                "boxGrad": box_grad,
                "positives": record.positives,
            }
        )
        if step >= 40 and iou >= 0.75:
            stopped = "cell-iou"
            break
        if step >= 120 and all(item["cellIou"] <= history[-120]["cellIou"] + 0.01 for item in history[-120:]):
            stopped = "plateau"
            break
    overlay = _overlay(model, prepared[0], device, records[0]["sample_id"])
    return {
        "images": count,
        "stepsRun": history[-1]["step"],
        "stopped": stopped,
        "boxL1": box_l1,
        "seed": seed,
        "size": _SIZE,
        "augmentation": False,
        "split": "train",
        "sequences": ["ground:03", "ground:04", "ground:05"],
        "positiveCellsByLevel": levels,
        "initialLocalization": history[0]["localization"],
        "finalLocalization": history[-1]["localization"],
        "initialCellIou": history[0]["cellIou"],
        "finalCellIou": history[-1]["cellIou"],
        "finalBoxGrad": history[-1]["boxGrad"],
        "history": history[:: max(1, len(history) // 20)],
        "overlay": overlay,
        "generalization": "not-measured",
    }


def _positive_levels(prepared: list[tuple[torch.Tensor, dict]], device: torch.device) -> dict[str, int]:
    counts = {"8": 0, "16": 0, "32": 0}
    _image, sample = prepared[0]
    for stride, key in ((8, "8"), (16, "16"), (32, "32")):
        height = _SIZE // stride
        target = assign_level(height, height, stride, sample["boxes"], sample["labels"], sample["ignore_boxes"], sample["supervised"], device)
        counts[key] = target.positives
    return counts


def _cell_iou(outputs: dict[str, object], samples: list[dict]) -> float:
    detection = outputs["detection"]
    strides = outputs["strides"]
    assert isinstance(detection, list) and isinstance(strides, tuple)
    values: list[torch.Tensor] = []
    with torch.no_grad():
        for batch_index, sample in enumerate(samples):
            for level, stride in zip(detection, strides, strict=True):
                height = level["box"].shape[-1]
                target = assign_level(
                    height,
                    height,
                    int(stride),
                    sample["boxes"],
                    sample["labels"],
                    sample["ignore_boxes"],
                    sample["supervised"],
                    level["box"].device,
                )
                positive = target.class_index >= 0
                if not bool(positive.any()):
                    continue
                decoded = decode_ltrb(level["box"][batch_index : batch_index + 1], int(stride))[0].permute(1, 2, 0)
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=level["box"].device) + 0.5) * stride,
                    (torch.arange(height, device=level["box"].device) + 0.5) * stride,
                    indexing="ij",
                )
                truth = torch.stack(
                    (
                        grid_x - target.box[..., 0] * stride,
                        grid_y - target.box[..., 1] * stride,
                        grid_x + target.box[..., 2] * stride,
                        grid_y + target.box[..., 3] * stride,
                    ),
                    dim=-1,
                )
                values.append(box_iou(decoded[positive], truth[positive]).diag())
    if not values:
        return 0.0
    return float(torch.cat(values).mean())


def _box_gradient(model: AirportVisionNet) -> float:
    total = 0.0
    for head in model.detection_heads:
        gradient = head.box.weight.grad
        if gradient is not None:
            total += float(gradient.detach().abs().mean())
    return total


def _overlay(model: AirportVisionNet, prepared: tuple[torch.Tensor, dict], device: torch.device, name: str) -> str:
    model.eval()
    image, sample = prepared
    with torch.no_grad():
        decoded = decode_detections(model(image.unsqueeze(0)), score_threshold=0.05)[0]
    canvas = (image.detach().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1].copy()
    for box in sample["boxes"].detach().cpu():
        x1, y1, x2, y2 = [int(value) for value in box.tolist()]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 1)
    for box in decoded[:20, :4].detach().cpu():
        x1, y1, x2, y2 = [int(value) for value in box.tolist()]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 220), 1)
    path = _ROOT / "data" / "external" / "runs" / "localization" / f"{name}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)
    model.train()
    return path.name


def main() -> None:
    pure = run_case(4, 0.0)
    use_l1 = 1.0 if float(pure["finalCellIou"]) < 0.5 else 0.0
    cases = [pure]
    if use_l1:
        cases.append(run_case(4, use_l1))
    for count in (16, 32):
        cases.append(run_case(count, use_l1))
    report = {"boxL1Selected": use_l1, "cases": cases, "testMetric": False}
    destination = _ROOT.parent / "docs" / "research" / "localization-overfit.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{key: case[key] for key in ("images", "stepsRun", "stopped", "boxL1", "initialCellIou", "finalCellIou", "initialLocalization", "finalLocalization")} for case in cases], indent=2))


if __name__ == "__main__":
    main()
