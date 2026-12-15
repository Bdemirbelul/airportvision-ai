"""Vectorized adaptive assignment.

Ordinary positives are cells whose centers lie in a scale-aware region around
the object center and inside the ground-truth box. A half-cell offset is used
only when no cell center can represent the object. Matching scores may use
detached predictions. The selected cells are discrete, so the match itself
does not carry a gradient.

Candidate locations are a bounded sample around each object. The routine does
not allocate a ground-truth by full-grid tensor and does not synchronize once
per cell. Distances outside ``[0, reg_max]`` are reported and left unmatched.
They are never clamped into range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.config import SIZE_RANGES, STRIDES, ModelConfig
from app.research.airportvisionnet.v1.diagnostics import AssignmentReport
from app.research.airportvisionnet.v1.geometry import aligned_iou, sides_from_reference, sides_representable
from app.research.airportvisionnet.v1.scale import distance_unit
from app.research.airportvisionnet.v1.supervision import centers_inside, compose_ignore

# Stride-frame keeps the historical 0.01 tie-break. Reference-frame adds more
# than the maximum geometric score, so a representable nominal level is filled
# before any other level. The geometric score itself favors a coarser stride
# at the same pixel distance, and 0.01 does not overcome that.
PREFERRED_LEVEL_BONUS = {"stride": 0.01, "reference": 1.0}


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
class _Record:
    score: float
    gt: int
    level: int
    row: int
    col: int
    offset_x: float
    offset_y: float
    sides: tuple[float, float, float, float]
    fallback: bool


def _sample_axes(budget: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    side = max(1, int(math.ceil(math.sqrt(budget))))
    axis = torch.linspace(-1.0, 1.0, side, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(axis, axis, indexing="ij")
    gx = gx.reshape(-1)[:budget]
    gy = gy.reshape(-1)[:budget]
    if gx.numel() < budget:
        pad = budget - int(gx.numel())
        gx = torch.cat((gx, gx.new_zeros(pad)))
        gy = torch.cat((gy, gy.new_zeros(pad)))
    return gx, gy


def _ordinary_candidates(
    boxes: torch.Tensor,
    stride: int,
    rows: int,
    cols: int,
    reg_max: int,
    radius_strides: float,
    center_fraction: float,
    budget: int,
    unit_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return row, col, valid, sides ``(N, K, 4)``, and center distance ``(N, K)``."""
    device = boxes.device
    count = int(boxes.shape[0])
    gx, gy = _sample_axes(budget, device)
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    width = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
    height = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    radius = torch.maximum(
        torch.full((count,), float(radius_strides) * stride, device=device, dtype=torch.float32),
        torch.minimum(width, height) * float(center_fraction),
    )
    radius = torch.minimum(radius, (0.5 * torch.maximum(width, height)).clamp(min=1.0))
    sample_x = cx[:, None] + gx.view(1, -1) * radius[:, None]
    sample_y = cy[:, None] + gy.view(1, -1) * radius[:, None]
    col = torch.div(sample_x, stride, rounding_mode="floor").long()
    row = torch.div(sample_y, stride, rounding_mode="floor").long()
    cell_x = (col.to(torch.float32) + 0.5) * stride
    cell_y = (row.to(torch.float32) + 0.5) * stride
    on_map = (row >= 0) & (col >= 0) & (row < rows) & (col < cols)
    inside = (
        (cell_x >= boxes[:, None, 0])
        & (cell_x <= boxes[:, None, 2])
        & (cell_y >= boxes[:, None, 1])
        & (cell_y <= boxes[:, None, 3])
    )
    sides = sides_from_reference(boxes[:, None, :], cell_x, cell_y, stride, unit_scale)
    distance = torch.sqrt((cell_x - cx[:, None]) ** 2 + (cell_y - cy[:, None]) ** 2)
    valid = on_map & inside & sides_representable(sides, reg_max) & (distance <= radius[:, None] + stride * 0.51)
    return row, col, valid, sides, distance


def _fallback_candidates(
    boxes: torch.Tensor,
    stride: int,
    rows: int,
    cols: int,
    reg_max: int,
    image_size: tuple[int, int],
    unit_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Nearest cell with a half-cell residual. Valid only when the center is on the canvas."""
    height, width = image_size
    cx = (boxes[:, 0] + boxes[:, 2]) * 0.5
    cy = (boxes[:, 1] + boxes[:, 3]) * 0.5
    on_canvas = (cx >= 0) & (cy >= 0) & (cx < width) & (cy < height)
    col = torch.round(cx / stride - 0.5).long().clamp(0, cols - 1)
    row = torch.round(cy / stride - 0.5).long().clamp(0, rows - 1)
    cell_x = (col.to(torch.float32) + 0.5) * stride
    cell_y = (row.to(torch.float32) + 0.5) * stride
    delta_x = (cx - cell_x) / stride
    delta_y = (cy - cell_y) / stride
    half = (delta_x.abs() <= 0.5 + 1.0e-4) & (delta_y.abs() <= 0.5 + 1.0e-4)
    sides = sides_from_reference(boxes, cx, cy, stride, unit_scale)
    valid = on_canvas & half & sides_representable(sides, reg_max)
    offset = torch.stack((delta_x, delta_y), dim=-1)
    return row, col, valid, sides, offset


def _task_scores(
    predictions: dict[str, list[torch.Tensor]],
    level: int,
    labels: torch.Tensor,
    row: torch.Tensor,
    col: torch.Tensor,
    valid: torch.Tensor,
    boxes: torch.Tensor,
    alpha: float,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    pred_boxes = predictions["boxes"][level].detach().float()
    pred_scores = predictions["scores"][level].detach().float()
    rows = row.clamp(0, pred_boxes.shape[-2] - 1)
    cols = col.clamp(0, pred_boxes.shape[-1] - 1)
    gathered = pred_boxes[:, rows, cols].permute(1, 2, 0).reshape(-1, 4)
    truth = boxes[:, None, :].expand(-1, row.shape[1], 4).reshape(-1, 4)
    overlap = aligned_iou(gathered, truth).view(row.shape)
    class_index = labels.long().clamp(0, pred_scores.shape[0] - 1)
    probability = pred_scores[class_index[:, None], rows, cols]
    score = probability.clamp(min=1.0e-6).pow(alpha) * overlap.clamp(min=1.0e-6).pow(beta)
    best = torch.where(valid, overlap, overlap.new_zeros(())).amax(dim=1)
    return score, best


def _paint_ignore(levels: list[LevelTarget], boxes: torch.Tensor) -> None:
    for level in levels:
        grid_y = (torch.arange(level.positive.shape[0], device=boxes.device, dtype=torch.float32) + 0.5) * level.stride
        grid_x = (torch.arange(level.positive.shape[1], device=boxes.device, dtype=torch.float32) + 0.5) * level.stride
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        for box in boxes:
            inside = (xx >= box[0]) & (xx <= box[2]) & (yy >= box[1]) & (yy <= box[3])
            level.ignore = level.ignore | inside
        level.ignore = level.ignore & ~level.positive


def _assign_legacy(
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
    boxes = boxes.to(device=device, dtype=torch.float32)
    labels = labels.to(device=device)
    supervised = supervised.to(device=device, dtype=torch.bool)
    report = AssignmentReport(objects=int(boxes.shape[0]) if boxes.ndim == 2 else 0)
    report.strategy = "legacy"
    report.positives_per_class = [0 for _ in range(config.num_classes)]
    ignore_regions = compose_ignore(ignore_boxes.to(device=device, dtype=torch.float32), boxes, labels, supervised)
    levels: list[LevelTarget] = []
    shapes: list[tuple[int, int]] = []
    for stride in STRIDES:
        rows, cols = height // stride, width // stride
        ys = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(cols, device=device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        centers = torch.stack((xx.reshape(-1), yy.reshape(-1)), dim=1)
        ignore = centers_inside(centers, ignore_regions).reshape(rows, cols)
        shapes.append((rows, cols))
        levels.append(
            LevelTarget(
                stride=stride,
                positive=torch.zeros(rows, cols, dtype=torch.bool, device=device),
                ignore=ignore,
                label=torch.zeros(rows, cols, dtype=torch.long, device=device),
                box=torch.zeros(4, rows, cols, dtype=torch.float32, device=device),
                distance=torch.zeros(4, rows, cols, dtype=torch.float32, device=device),
                offset=torch.zeros(2, rows, cols, dtype=torch.float32, device=device),
                supervised=supervised,
            )
        )
    if boxes.ndim != 2 or boxes.shape[0] == 0:
        return levels, report

    label_list = [int(value) for value in labels.detach().cpu().tolist()]
    supervised_list = [bool(value) for value in supervised.detach().cpu().tolist()]
    active = [
        index
        for index, label in enumerate(label_list)
        if 0 <= label < len(supervised_list) and supervised_list[label]
    ]
    if not active:
        return levels, report
    active_index = torch.tensor(active, device=device, dtype=torch.long)
    active_boxes = boxes[active_index]
    active_labels = labels[active_index]
    cx = (active_boxes[:, 0] + active_boxes[:, 2]) * 0.5
    cy = (active_boxes[:, 1] + active_boxes[:, 3]) * 0.5
    outside = (cx < 0) | (cy < 0) | (cx >= width) | (cy >= height)
    report.outside_canvas = int(outside.sum())
    for index in torch.nonzero(outside, as_tuple=False).flatten().tolist():
        report.reasons.append(f"object {active[int(index)]} has its center outside the canvas")

    frame = getattr(config, "distance_frame", "stride")
    if frame == "reference" and height != width:
        raise ValueError("Reference-frame assignment expects a square canvas.")
    unit_scale = distance_unit(frame, height, int(getattr(config, "reference_canvas", 640)))
    size = torch.maximum(active_boxes[:, 2] - active_boxes[:, 0], active_boxes[:, 3] - active_boxes[:, 1])
    nominal = size / unit_scale
    preferred = torch.zeros(active_boxes.shape[0], dtype=torch.long, device=device)
    for level_index, (low, high) in enumerate(SIZE_RANGES):
        preferred = torch.where((nominal > low) & (nominal <= high), torch.full_like(preferred, level_index), preferred)
    report.preferred_levels = [int(value) for value in preferred.detach().cpu().tolist()]

    ordinary_valid: list[torch.Tensor] = []
    ordinary_pack: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for level_index, stride in enumerate(STRIDES):
        rows, cols = shapes[level_index]
        row, col, valid, sides, distance = _ordinary_candidates(
            active_boxes,
            stride,
            rows,
            cols,
            config.reg_max,
            config.center_radius,
            config.center_fraction,
            config.candidate_budget,
            unit_scale,
        )
        valid = valid & ~outside[:, None]
        ordinary_valid.append(valid)
        ordinary_pack.append((row, col, sides, distance))
    covered = torch.stack([item.any(dim=1) for item in ordinary_valid], dim=1).any(dim=1)

    level_geometry = []
    level_task: list[tuple[torch.Tensor, torch.Tensor] | None] = []
    global_best = torch.zeros(active_boxes.shape[0], device=device)
    for level_index, stride in enumerate(STRIDES):
        row, col, sides, distance = ordinary_pack[level_index]
        valid = ordinary_valid[level_index]
        geometric = 1.0 / (1.0 + distance / stride)
        bonus = PREFERRED_LEVEL_BONUS["reference" if frame == "reference" else "stride"]
        geometric = geometric + (preferred == level_index).to(geometric.dtype)[:, None] * bonus
        level_geometry.append(geometric)
        if predictions is None:
            level_task.append(None)
            continue
        task, best = _task_scores(
            predictions,
            level_index,
            active_labels,
            row,
            col,
            valid,
            active_boxes,
            config.assign_alpha,
            config.assign_beta,
        )
        level_task.append((task, best))
        global_best = torch.maximum(global_best, best)
    records: list[_Record] = []
    seen: set[tuple[int, int, int, int]] = set()
    for level_index, stride in enumerate(STRIDES):
        row, col, sides, distance = ordinary_pack[level_index]
        valid = ordinary_valid[level_index]
        geometric = level_geometry[level_index]
        if predictions is None or level_task[level_index] is None:
            score = geometric
        else:
            task, _best = level_task[level_index]
            object_uses_task = global_best >= config.min_predicted_iou
            score = torch.where(object_uses_task[:, None], task, geometric)
        score = score.masked_fill(~valid, -1.0)
        pool = min(config.assign_pool, int(score.shape[1]))
        top_score, top_slot = torch.topk(score, pool, dim=1)
        keep = top_score > -0.5
        gt_i, slot_i = torch.nonzero(keep, as_tuple=True)
        if gt_i.numel() == 0:
            continue
        chosen_slot = top_slot[gt_i, slot_i]
        chosen_row = row[gt_i, chosen_slot]
        chosen_col = col[gt_i, chosen_slot]
        chosen_sides = sides[gt_i, chosen_slot]
        chosen_score = top_score[gt_i, slot_i]
        gt_cpu = gt_i.detach().cpu().tolist()
        row_cpu = chosen_row.detach().cpu().tolist()
        col_cpu = chosen_col.detach().cpu().tolist()
        score_cpu = chosen_score.detach().cpu().tolist()
        sides_cpu = chosen_sides.detach().cpu().tolist()
        for local_gt, cell_row, cell_col, cell_score, cell_sides in zip(gt_cpu, row_cpu, col_cpu, score_cpu, sides_cpu):
            key = (int(local_gt), level_index, int(cell_row), int(cell_col))
            if key in seen:
                continue
            seen.add(key)
            records.append(
                _Record(
                    score=float(cell_score),
                    gt=int(local_gt),
                    level=level_index,
                    row=int(cell_row),
                    col=int(cell_col),
                    offset_x=0.0,
                    offset_y=0.0,
                    sides=(float(cell_sides[0]), float(cell_sides[1]), float(cell_sides[2]), float(cell_sides[3])),
                    fallback=False,
                )
            )

    need_fallback = (~covered) & (~outside)
    if bool(need_fallback.any()):
        fallback_boxes = active_boxes
        any_fallback = torch.zeros(active_boxes.shape[0], dtype=torch.bool, device=device)
        for level_index, stride in enumerate(STRIDES):
            rows, cols = shapes[level_index]
            row, col, valid, sides, offset = _fallback_candidates(
                fallback_boxes, stride, rows, cols, config.reg_max, image_size, unit_scale
            )
            valid = valid & need_fallback & ~any_fallback
            any_fallback = any_fallback | valid
            if not bool(valid.any()):
                continue
            local = torch.nonzero(valid, as_tuple=False).flatten()
            distance = torch.sqrt(offset[local, 0] ** 2 + offset[local, 1] ** 2) * stride
            geometric = 1.0 / (1.0 + distance / stride)
            for cursor, local_gt in enumerate(local.detach().cpu().tolist()):
                key = (int(local_gt), level_index, int(row[local_gt]), int(col[local_gt]))
                if key in seen:
                    continue
                seen.add(key)
                side = sides[int(local_gt)].detach().cpu().tolist()
                records.append(
                    _Record(
                        score=float(geometric[cursor]),
                        gt=int(local_gt),
                        level=level_index,
                        row=int(row[local_gt]),
                        col=int(col[local_gt]),
                        offset_x=float(offset[int(local_gt), 0]),
                        offset_y=float(offset[int(local_gt), 1]),
                        sides=(float(side[0]), float(side[1]), float(side[2]), float(side[3])),
                        fallback=True,
                    )
                )
        missing = need_fallback & ~any_fallback
        report.unrepresentable = int(missing.sum())
        for index in torch.nonzero(missing, as_tuple=False).flatten().tolist():
            report.reasons.append(
                f"object {active[int(index)]} is not representable: every side exceeds reg_max on every stride"
            )
    else:
        report.unrepresentable = 0

    by_object: list[list[_Record]] = [[] for _ in active]
    for record in records:
        by_object[record.gt].append(record)
    for group in by_object:
        group.sort(key=lambda item: (-item.score, item.level, item.row, item.col))
        del group[config.assign_pool :]

    ordered = [record for group in by_object for record in group]
    ordered.sort(key=lambda item: (-item.score, item.gt, item.level, item.row, item.col))
    taken: dict[tuple[int, int, int], int] = {}
    counts = [0 for _ in active]
    chosen: list[_Record] = []
    for record in ordered:
        if counts[record.gt] >= config.assign_topk:
            continue
        key = (record.level, record.row, record.col)
        owner = taken.get(key)
        if owner is not None and owner != record.gt:
            report.collisions += 1
            continue
        if owner == record.gt:
            continue
        taken[key] = record.gt
        counts[record.gt] += 1
        chosen.append(record)
    for local_gt, group in enumerate(by_object):
        if counts[local_gt] > 0 or not group:
            continue
        reassigned = False
        for record in group:
            key = (record.level, record.row, record.col)
            owner = taken.get(key)
            if owner is None:
                taken[key] = local_gt
                counts[local_gt] = 1
                chosen.append(record)
                reassigned = True
                break
            if owner != local_gt:
                report.collisions += 1
        if not reassigned:
            report.reasons.append(
                f"object {active[local_gt]} had candidates but every cell was claimed by a higher-scoring object"
            )

    for record in chosen:
        level = levels[record.level]
        level.positive[record.row, record.col] = True
        level.label[record.row, record.col] = active_labels[record.gt]
        level.box[:, record.row, record.col] = active_boxes[record.gt]
        level.distance[:, record.row, record.col] = torch.tensor(record.sides, dtype=torch.float32, device=device)
        level.offset[0, record.row, record.col] = record.offset_x
        level.offset[1, record.row, record.col] = record.offset_y
        if record.fallback:
            report.fallback_cells += 1
        report.positives_per_level[record.level] += 1
        class_index = int(active_labels[record.gt])
        if 0 <= class_index < len(report.positives_per_class):
            report.positives_per_class[class_index] += 1
    report.placed = sum(1 for count in counts if count > 0)
    report.unmatched = len(active) - report.placed
    if report.unmatched and not report.reasons:
        report.reasons.append(f"{report.unmatched} supervised objects remained unmatched")
    _paint_ignore(levels, active_boxes[~outside] if bool((~outside).any()) else active_boxes[:0])
    return levels, report


def assign_image(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    ignore_boxes: torch.Tensor,
    supervised: torch.Tensor,
    image_size: tuple[int, int],
    config: ModelConfig,
    predictions: dict[str, list[torch.Tensor]] | None = None,
) -> tuple[list[LevelTarget], AssignmentReport]:
    """Dispatch assignment. The default mode is the historical legacy assigner."""
    mode = str(getattr(config, "assignment_mode", "legacy"))
    if mode == "legacy":
        return _assign_legacy(boxes, labels, ignore_boxes, supervised, image_size, config, predictions)
    if mode not in ("geometry_adaptive", "task_aligned"):
        raise ValueError(f"assignment_mode must be legacy, geometry_adaptive, or task_aligned. Received {mode!r}.")
    from app.research.airportvisionnet.v1.assignment_dynamic import assign_dynamic

    return assign_dynamic(boxes, labels, ignore_boxes, supervised, image_size, config, predictions, mode)
