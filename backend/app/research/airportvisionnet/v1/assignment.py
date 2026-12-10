"""Adaptive assignment.

Matching scores may use detached predictions. The selected cells are discrete,
so the match itself does not carry a gradient. A ground-truth box whose center
lies outside the canvas, or whose sides do not fit any level's bins, is
reported and left unmatched. Distances are never clamped into range.

At random initialization predicted overlap is unreliable. Geometry is the
fallback until the best candidate IoU reaches ``min_predicted_iou``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.config import SIZE_RANGES, STRIDES, ModelConfig
from app.research.airportvisionnet.v1.diagnostics import AssignmentReport
from app.research.airportvisionnet.v1.geometry import box_iou, level_centers, representable, sides_from_reference
from app.research.airportvisionnet.v1.supervision import centers_inside, compose_ignore


@dataclass
class LevelTarget:
    stride: int
    positive: torch.Tensor
    ignore: torch.Tensor
    label: torch.Tensor
    box: torch.Tensor
    distance: torch.Tensor
    offset: torch.Tensor
    supervised: torch.Tensor


@dataclass
class _Candidate:
    score: float
    gt: int
    level: int
    row: int
    col: int
    offset: torch.Tensor
    distance: torch.Tensor
    box: torch.Tensor
    fallback: bool


def _nearest(center: float, stride: int, limit: int) -> int:
    index = int(round(center / stride - 0.5))
    return min(max(index, 0), limit - 1)


def assign_image(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    ignore_boxes: torch.Tensor,
    supervised: torch.Tensor,
    image_size: tuple[int, int],
    config: ModelConfig,
    predictions: dict[str, list[torch.Tensor]] | None = None,
) -> tuple[list[LevelTarget], AssignmentReport]:
    height, width = image_size
    device = boxes.device if boxes.numel() else supervised.device
    dtype = torch.float32
    report = AssignmentReport(objects=int(boxes.shape[0]) if boxes.ndim == 2 else 0)
    ignore_regions = compose_ignore(ignore_boxes.to(device=device), boxes, labels, supervised)
    levels: list[LevelTarget] = []
    grids: list[tuple[torch.Tensor, torch.Tensor]] = []
    for stride in STRIDES:
        grid_y, grid_x = level_centers(stride, height, width, device, dtype)
        rows, cols = grid_y.shape
        ignore = centers_inside(torch.stack((grid_x.reshape(-1), grid_y.reshape(-1)), dim=1), ignore_regions.to(device=device)).reshape(rows, cols)
        levels.append(
            LevelTarget(
                stride=stride,
                positive=torch.zeros(rows, cols, dtype=torch.bool, device=device),
                ignore=ignore,
                label=torch.zeros(rows, cols, dtype=torch.long, device=device),
                box=torch.zeros(4, rows, cols, dtype=dtype, device=device),
                distance=torch.zeros(4, rows, cols, dtype=dtype, device=device),
                offset=torch.zeros(2, rows, cols, dtype=dtype, device=device),
                supervised=supervised.to(device=device),
            )
        )
        grids.append((grid_y, grid_x))

    candidates: list[_Candidate] = []
    pred_boxes = None
    pred_probs = None
    if predictions is not None:
        pred_boxes = [item.detach() for item in predictions["boxes"]]
        pred_probs = [item.detach() for item in predictions["scores"]]

    for gt_index in range(report.objects):
        box = boxes[gt_index].to(dtype=dtype)
        label = int(labels[gt_index].item())
        if not bool(supervised[label]):
            continue
        center_x = float((box[0] + box[2]) * 0.5)
        center_y = float((box[1] + box[3]) * 0.5)
        if center_x < 0 or center_y < 0 or center_x >= width or center_y >= height:
            report.outside_canvas += 1
            report.unmatched += 1
            report.reasons.append(f"object {gt_index} center is outside the canvas")
            continue
        max_side = float(max(box[2] - box[0], box[3] - box[1]))
        preferred = [index for index, (low, high) in enumerate(SIZE_RANGES) if low < max_side <= high or (index == 0 and max_side <= high)]
        gathered: list[_Candidate] = []
        for level, stride in enumerate(STRIDES):
            grid_y, grid_x = grids[level]
            rows, cols = grid_y.shape
            nearest_row = _nearest(center_y, stride, rows)
            nearest_col = _nearest(center_x, stride, cols)
            radius = config.center_radius * stride
            for row in range(rows):
                for col in range(cols):
                    cell_x = float(grid_x[row, col])
                    cell_y = float(grid_y[row, col])
                    delta_x = (center_x - cell_x) / stride
                    delta_y = (center_y - cell_y) / stride
                    inside = bool(box[0] <= cell_x < box[2] and box[1] <= cell_y < box[3])
                    near = (cell_x - center_x) ** 2 + (cell_y - center_y) ** 2 <= radius ** 2
                    half_cell = abs(delta_x) <= 0.5 + 1e-4 and abs(delta_y) <= 0.5 + 1e-4
                    is_nearest = row == nearest_row and col == nearest_col
                    if not (inside or (near and half_cell) or is_nearest):
                        continue
                    if not half_cell:
                        continue
                    sides_center = sides_from_reference(box, box.new_tensor(center_x), box.new_tensor(center_y), stride)
                    sides_cell = sides_from_reference(box, box.new_tensor(cell_x), box.new_tensor(cell_y), stride)
                    if inside and representable(sides_cell, config.reg_max):
                        offset = torch.zeros(2, dtype=dtype)
                        sides = sides_cell
                        fallback = False
                    elif representable(sides_center, config.reg_max):
                        offset = torch.tensor([delta_x, delta_y], dtype=dtype)
                        sides = sides_center
                        fallback = True
                    else:
                        continue
                    distance = (cell_x - center_x) ** 2 + (cell_y - center_y) ** 2
                    geometric = 1.0 / (1.0 + distance ** 0.5 / stride)
                    gathered.append(
                        _Candidate(geometric, gt_index, level, row, col, offset, sides, box, fallback)
                    )
        if not gathered:
            report.unrepresentable += 1
            report.unmatched += 1
            report.reasons.append(f"object {gt_index} does not fit the distance bins on any level")
            continue
        usable = [item for item in gathered if item.level in preferred] or gathered
        if pred_boxes is not None and pred_probs is not None:
            scored: list[_Candidate] = []
            best_iou = 0.0
            for item in usable:
                predicted = pred_boxes[item.level][:, item.row, item.col].reshape(1, 4)
                overlap = float(box_iou(predicted, item.box.reshape(1, 4))[0, 0])
                best_iou = max(best_iou, overlap)
                probability = float(pred_probs[item.level][label, item.row, item.col])
                aligned = (max(probability, 0.0) ** config.assign_alpha) * (max(overlap, 0.0) ** config.assign_beta)
                scored.append(_Candidate(aligned, item.gt, item.level, item.row, item.col, item.offset, item.distance, item.box, item.fallback))
            if best_iou >= config.min_predicted_iou:
                usable = scored
        usable.sort(key=lambda item: item.score, reverse=True)
        candidates.extend(usable[: config.assign_topk * 4])

    candidates.sort(key=lambda item: item.score, reverse=True)
    taken: set[tuple[int, int, int]] = set()
    kept: dict[int, int] = {}
    for item in candidates:
        if kept.get(item.gt, 0) >= config.assign_topk:
            continue
        key = (item.level, item.row, item.col)
        if key in taken:
            report.collisions += 1
            continue
        taken.add(key)
        kept[item.gt] = kept.get(item.gt, 0) + 1
        level = levels[item.level]
        level.positive[item.row, item.col] = True
        level.label[item.row, item.col] = int(labels[item.gt].item())
        level.box[:, item.row, item.col] = item.box.to(device=device)
        level.distance[:, item.row, item.col] = item.distance.to(device=device)
        level.offset[:, item.row, item.col] = item.offset.to(device=device)
        level.ignore[item.row, item.col] = False
        report.positives_per_level[item.level] += 1
        if item.fallback:
            report.fallback_cells += 1
    placed_objects = sum(1 for gt in range(report.objects) if kept.get(gt, 0) > 0 and bool(supervised[int(labels[gt].item())]))
    supervised_objects = sum(1 for gt in range(report.objects) if bool(supervised[int(labels[gt].item())]))
    report.placed = placed_objects
    already = report.outside_canvas + report.unrepresentable
    report.unmatched = supervised_objects - placed_objects
    if report.unmatched > already:
        report.reasons.append(f"{report.unmatched - already} objects lost their cells to collisions or an empty candidate list")
    return levels, report
