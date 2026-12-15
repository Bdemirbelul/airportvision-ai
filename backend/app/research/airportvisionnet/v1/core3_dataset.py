"""Loader for a three-class manifest.

Class ids are 0 aircraft, 1 person, and 2 truck. This is not the 18-class
dataset, and it does not start training.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from app.research.airportvisionnet.v1.batching import SupervisedSample
from app.research.airportvisionnet.v1.core3 import CORE_INDEX, CORE_NAMES, interpret_record
from app.research.airportvisionnet.v1.dataset import letterbox_image, load_image
from app.research.airportvisionnet.v1.objectives import TaskAvailability
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, pad_rectangles


def _xyxy(box: dict, width: int, height: int) -> torch.Tensor:
    box_width = float(box["width"]) * width
    box_height = float(box["height"]) * height
    cx = float(box["cx"]) * width
    cy = float(box["cy"]) * height
    return torch.tensor([cx - box_width / 2, cy - box_height / 2, cx + box_width / 2, cy + box_height / 2], dtype=torch.float32)


class Core3Dataset(Dataset):
    def __init__(self, manifest_path: str | Path, split: str, *, resolution: int = 640) -> None:
        self.path = Path(manifest_path)
        self.resolution = resolution
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        classes = list(payload.get("classes") or [])
        if classes != list(CORE_NAMES):
            raise ValueError("Core3Dataset requires the aircraft, person, truck class list.")
        self.rows = [row for row in payload["samples"] if str(row.get("split")) == split]
        self.sample_repeats = [1 for _ in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> SupervisedSample:
        row = self.rows[index]
        interpreted = interpret_record(row)
        image_path = Path(str(row["image"]))
        if not image_path.is_absolute():
            image_path = self.path.parent / image_path
        image = load_image(image_path)
        height, width = int(row["height"]), int(row["width"])
        if tuple(image.shape[-2:]) != (height, width):
            raise ValueError(f"{image_path.name} decoded to {tuple(image.shape[-2:])}, manifest says {(height, width)}.")
        canvas, frame = letterbox_image(image, self.resolution)
        boxes = []
        labels = []
        for box in interpreted["boxes"]:
            if str(box.get("tier")) not in {"gold", "silver"}:
                continue
            boxes.append(apply_letterbox(_xyxy(box, width, height).view(1, 4), frame)[0])
            labels.append(int(CORE_INDEX[str(box["className"])]))
        if boxes:
            box_tensor = torch.stack(boxes)
            label_tensor = torch.tensor(labels, dtype=torch.long)
        else:
            box_tensor = torch.zeros((0, 4), dtype=torch.float32)
            label_tensor = torch.zeros((0,), dtype=torch.long)
        ignore_source = [_xyxy(box, width, height) for box in row.get("ignore_regions") or [] if "cx" in box]
        pads = pad_rectangles(frame)
        if ignore_source:
            ignore = torch.cat((apply_letterbox(torch.stack(ignore_source), frame), pads), dim=0)
        else:
            ignore = pads
        supervision = torch.tensor(interpreted["class_supervision"], dtype=torch.bool)
        return SupervisedSample(
            canvas,
            str(row.get("source") or ""),
            str(row.get("sha256") or ""),
            box_tensor,
            label_tensor,
            None,
            TaskAvailability(True, False, False),
            original_size=(height, width),
            canvas_size=(self.resolution, self.resolution),
            ignore_boxes=ignore,
            class_supervision=supervision,
            letterbox=frame,
            camera_id=None if row.get("camera_id") is None else str(row.get("camera_id")),
            sequence_id=None if row.get("sequence_id") is None else str(row.get("sequence_id")),
            coordinate_system="canvas",
        )
