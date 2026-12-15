"""Opt-in assignment candidates. The historical assigner stays in ``assignment.py``.

Both candidate modes share this file's candidate list, budget, conflict pass,
and the single routine that writes ``LevelTarget`` masks. Geometry-adaptive
assignment never reads a class score. Task-aligned assignment may, and every
prediction it reads is detached.

A cell receives one class and one box. Two pyramid levels may both supervise
the same object. That is two regression cells, not one cell with two targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.assignment import LevelTarget, _paint_ignore
from app.research.airportvisionnet.v1.config import SIZE_RANGES, STRIDES, ModelConfig
from app.research.airportvisionnet.v1.diagnostics import AssignmentReport
from app.research.airportvisionnet.v1.geometry import aligned_iou, sides_from_reference, sides_representable
from app.research.airportvisionnet.v1.scale import distance_unit
from app.research.airportvisionnet.v1.supervision import centers_inside, compose_ignore


@dataclass
class _Cell:
    score: float
    gt: int
    level: int
    row: int
    col: int
    offset_x: float
    offset_y: float
    sides: tuple[float, float, float, float]
    fallback: bool


def transition_weight(config: ModelConfig) -> float:
    """Map the explicit transition name to a mixing weight in ``[0, 1]``.

    ``geometric`` ignores predictions. ``geometry_dominant`` keeps three
    quarters of the geometric score. ``prediction`` uses the task term when
    any candidate clears ``min_predicted_iou``. ``progressive`` uses
    ``assignment_progress`` and nothing else. The weight is not a loss
    coefficient and it is not read from a checkpoint.
    """
    name = str(config.assignment_transition)
    if name == "geometric":
        return 0.0
    if name == "geometry_dominant":
        return 0.25
    if name == "prediction":
        return 1.0
    if name == "progressive":
        return float(config.assignment_progress)
    raise ValueError(f"Unknown assignment transition {name!r}.")


def positive_budget(covered_cells: int, valid_cells: int, assign_topk: int, divisor: int) -> int:
    """How many positives an object may receive before conflict resolution.

    ``covered_cells`` is the box area in units of the finest compatible cell.
    The request is that area divided by ``divisor``, and at least one when a
    valid cell exists. ``assign_topk`` is the ceiling, so a larger canvas
    cannot raise the count past the historical cap. A zero valid-cell count
    requests nothing. Invalid targets are not invented to fill the budget.
    """
    if valid_cells <= 0 or assign_topk < 1 or divisor < 1:
        return 0
    requested = max(1, int(covered_cells) // int(divisor))
    return min(int(assign_topk), int(valid_cells), requested)


def _blank_levels(
    image_size: tuple[int, int],
    supervised: torch.Tensor,
    ignore_regions: torch.Tensor,
    device: torch.device,
) -> tuple[list[LevelTarget], list[tuple[int, int]]]:
    height, width = image_size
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
    return levels, shapes


def _preferred_level(span_reference: float) -> int:
    chosen = 0
    for level_index, (low, high) in enumerate(SIZE_RANGES):
        if low < span_reference <= high:
            chosen = level_index
    return chosen


def _too_coarse(stride: int, span: float, factor: float) -> bool:
    """Coarser than P2 and larger than ``factor`` times the object span."""
    if int(stride) == int(STRIDES[0]):
        return False
    return float(stride) > float(factor) * max(float(span), 1.0e-6)


def _level_geometry(
    box: torch.Tensor,
    stride: int,
    rows: int,
    cols: int,
    reg_max: int,
    unit_scale: float,
    span: float,
    coarse_factor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inside-box cells whose four sides fit ``[0, reg_max]`` and whose stride fits the object.

    Returns row, col, sides ``(K, 4)``, and geometric score ``(K,)``. An empty
    return means this level contributes no ordinary candidate. Sides are not clamped.
    """
    device = box.device
    ys = (torch.arange(rows, device=device, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(cols, device=device, dtype=torch.float32) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    x1, y1, x2, y2 = (float(value) for value in box.detach().tolist())
    inside = (grid_x >= x1) & (grid_x <= x2) & (grid_y >= y1) & (grid_y <= y2)
    limit = 2.0 * float(reg_max) * float(stride) * float(unit_scale)
    too_fine = span > limit + 1.0e-3
    too_coarse = _too_coarse(stride, span, coarse_factor)
    if too_fine or too_coarse or not bool(inside.any()):
        empty_i = torch.zeros(0, dtype=torch.long, device=device)
        empty_s = torch.zeros((0, 4), dtype=torch.float32, device=device)
        empty_g = torch.zeros(0, dtype=torch.float32, device=device)
        return empty_i, empty_i, empty_s, empty_g
    sides = sides_from_reference(box.view(1, 4), grid_x, grid_y, stride, unit_scale)
    valid = inside & sides_representable(sides, reg_max)
    row, col = torch.nonzero(valid, as_tuple=True)
    if row.numel() == 0:
        empty_i = torch.zeros(0, dtype=torch.long, device=device)
        empty_s = torch.zeros((0, 4), dtype=torch.float32, device=device)
        empty_g = torch.zeros(0, dtype=torch.float32, device=device)
        return empty_i, empty_i, empty_s, empty_g
    cell_x = (col.to(torch.float32) + 0.5) * stride
    cell_y = (row.to(torch.float32) + 0.5) * stride
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    distance = torch.sqrt((cell_x - cx) ** 2 + (cell_y - cy) ** 2)
    # Distance is measured against the object, not the stride. A coarser cell
    # is therefore not automatically a higher score at the same pixel offset.
    geometric = 1.0 / (1.0 + distance / max(span * 0.5, float(stride)))
    return row, col, sides[row, col], geometric


def _fallback_cell(
    box: torch.Tensor,
    stride: int,
    rows: int,
    cols: int,
    reg_max: int,
    image_size: tuple[int, int],
    unit_scale: float,
    span: float,
    coarse_factor: float,
) -> _Cell | None:
    """Nearest on-canvas cell when no ordinary cell exists. Invalid sides stay unmatched."""
    height, width = image_size
    x1, y1, x2, y2 = (float(value) for value in box.detach().tolist())
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    if not (0.0 <= cx < width and 0.0 <= cy < height):
        return None
    limit = 2.0 * float(reg_max) * float(stride) * float(unit_scale)
    if span > limit + 1.0e-3:
        return None
    if _too_coarse(stride, span, coarse_factor):
        return None
    col = int(min(cols - 1, max(0, round(cx / stride - 0.5))))
    row = int(min(rows - 1, max(0, round(cy / stride - 0.5))))
    cell_x = (col + 0.5) * stride
    cell_y = (row + 0.5) * stride
    delta_x = (cx - cell_x) / stride
    delta_y = (cy - cell_y) / stride
    if abs(delta_x) > 0.5 + 1.0e-4 or abs(delta_y) > 0.5 + 1.0e-4:
        return None
    sides = sides_from_reference(
        box.view(1, 4),
        torch.tensor([cx], dtype=torch.float32, device=box.device),
        torch.tensor([cy], dtype=torch.float32, device=box.device),
        stride,
        unit_scale,
    )[0]
    if not bool(sides_representable(sides.view(1, 4), reg_max)[0]):
        return None
    distance = ((cx - cell_x) ** 2 + (cy - cell_y) ** 2) ** 0.5
    geometric = 1.0 / (1.0 + distance / max(span * 0.5, float(stride)))
    side = tuple(float(value) for value in sides.detach().tolist())
    return _Cell(geometric, 0, 0, row, col, delta_x, delta_y, side, True)  # type: ignore[arg-type]


def _prediction_maps(
    predictions: dict[str, list[torch.Tensor]] | None,
    level: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Detached box map ``(4, H, W)`` and class-probability map ``(C, H, W)``.

    Quality maps are ignored. Multiplying a factorized quality probability
    into this score would count localization again beside IoU.
    """
    if predictions is None:
        return None, None
    boxes = predictions.get("boxes")
    scores = predictions.get("scores")
    if not isinstance(boxes, list) or not isinstance(scores, list):
        return None, None
    if level >= len(boxes) or level >= len(scores):
        return None, None
    box_map = boxes[level].detach().float()
    score_map = scores[level].detach().float()
    if box_map.ndim == 4:
        box_map = box_map[0]
    if score_map.ndim == 4:
        score_map = score_map[0]
    if float(score_map.min()) < 0.0 or float(score_map.max()) > 1.0:
        score_map = score_map.sigmoid()
    return box_map, score_map


def _task_score(
    geometric: torch.Tensor,
    box_map: torch.Tensor,
    score_map: torch.Tensor,
    label: int,
    row: torch.Tensor,
    col: torch.Tensor,
    gt_box: torch.Tensor,
    alpha: float,
    beta: float,
    weight: float,
) -> tuple[torch.Tensor, float]:
    """``(1 - w) * G + w * p^α * IoU^β * G``, with ``p`` and IoU detached.

    A zero IoU is clamped only inside the task term. The caller drops the
    task term entirely when every candidate IoU is below ``min_predicted_iou``,
    so an uninitialized decoder cannot zero the geometric ranking.
    """
    gathered = box_map[:, row, col].transpose(0, 1)
    truth = gt_box.detach().float().view(1, 4).expand(gathered.shape[0], 4)
    overlap = aligned_iou(gathered, truth)
    probability = score_map[int(label), row, col].clamp(min=1.0e-6).pow(float(alpha))
    task = probability * overlap.clamp(min=1.0e-6).pow(float(beta)) * geometric
    mixed = (1.0 - float(weight)) * geometric + float(weight) * task
    best = float(overlap.max()) if overlap.numel() else 0.0
    return mixed, best


def _write_cells(
    levels: list[LevelTarget],
    chosen: list[_Cell],
    labels: torch.Tensor,
    boxes: torch.Tensor,
    report: AssignmentReport,
) -> None:
    """Write one class and one box into each selected cell. This is the only writer."""
    seen_objects: list[set[int]] = [set() for _ in levels]
    for cell in chosen:
        level = levels[cell.level]
        level.positive[cell.row, cell.col] = True
        level.label[cell.row, cell.col] = int(labels[cell.gt])
        level.box[:, cell.row, cell.col] = boxes[cell.gt].detach()
        level.distance[:, cell.row, cell.col] = torch.tensor(cell.sides, dtype=torch.float32, device=boxes.device)
        level.offset[0, cell.row, cell.col] = cell.offset_x
        level.offset[1, cell.row, cell.col] = cell.offset_y
        if cell.fallback:
            report.fallback_cells += 1
        report.positives_per_level[cell.level] += 1
        class_index = int(labels[cell.gt])
        if 0 <= class_index < len(report.positives_per_class):
            report.positives_per_class[class_index] += 1
        seen_objects[cell.level].add(cell.gt)
    report.objects_per_level = [len(group) for group in seen_objects]


def assign_dynamic(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    ignore_boxes: torch.Tensor,
    supervised: torch.Tensor,
    image_size: tuple[int, int],
    config: ModelConfig,
    predictions: dict[str, list[torch.Tensor]] | None,
    mode: str,
) -> tuple[list[LevelTarget], AssignmentReport]:
    height, width = image_size
    device = boxes.device if boxes.numel() else supervised.device
    boxes = boxes.to(device=device, dtype=torch.float32)
    labels = labels.to(device=device)
    supervised = supervised.to(device=device, dtype=torch.bool)
    report = AssignmentReport(objects=int(boxes.shape[0]) if boxes.ndim == 2 else 0)
    report.strategy = mode
    report.predictions_received = predictions is not None
    report.positives_per_class = [0 for _ in range(config.num_classes)]
    ignore_regions = compose_ignore(ignore_boxes.to(device=device, dtype=torch.float32), boxes, labels, supervised)
    levels, shapes = _blank_levels(image_size, supervised, ignore_regions, device)
    if boxes.ndim != 2 or boxes.shape[0] == 0:
        return levels, report

    label_list = [int(value) for value in labels.detach().cpu().tolist()]
    supervised_list = [bool(value) for value in supervised.detach().cpu().tolist()]
    active = [index for index, label in enumerate(label_list) if 0 <= label < len(supervised_list) and supervised_list[label]]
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
    weight = 0.0 if mode == "geometry_adaptive" else transition_weight(config)
    use_predictions = mode == "task_aligned" and predictions is not None and weight > 0.0

    pools: list[list[_Cell]] = []
    budgets: list[int] = []
    spans: list[float] = []
    preferred_levels: list[int] = []
    unrepresentable_flags: list[bool] = []
    for local_gt in range(int(active_boxes.shape[0])):
        box = active_boxes[local_gt]
        width_px = max(0.0, float(box[2] - box[0]))
        height_px = max(0.0, float(box[3] - box[1]))
        span = max(width_px, height_px)
        spans.append(span)
        span_reference = span / unit_scale if unit_scale else span
        preferred = _preferred_level(span_reference)
        preferred_levels.append(preferred)
        gathered: list[_Cell] = []
        finest_stride: int | None = None
        covered = 0
        if not bool(outside[local_gt]):
            for level_index, stride in enumerate(STRIDES):
                rows, cols = shapes[level_index]
                row, col, sides, geometric = _level_geometry(
                    box, stride, rows, cols, config.reg_max, unit_scale, span, config.geometry_coarse_factor
                )
                if row.numel() == 0:
                    continue
                if finest_stride is None:
                    finest_stride = stride
                    covered = max(1, int(torch.ceil(box.new_tensor(width_px / stride)).item()) * int(torch.ceil(box.new_tensor(height_px / stride)).item()))
                penalty = 1.0e-3 * abs(level_index - preferred)
                rank = geometric - penalty
                rank = rank - row.to(torch.float32) * 1.0e-9 - col.to(torch.float32) * 1.0e-12
                score = rank
                best_iou = 0.0
                if use_predictions:
                    box_map, score_map = _prediction_maps(predictions, level_index)
                    if box_map is not None and score_map is not None:
                        mixed, best_iou = _task_score(
                            geometric,
                            box_map,
                            score_map,
                            int(active_labels[local_gt]),
                            row,
                            col,
                            box,
                            config.assign_alpha,
                            config.assign_beta,
                            weight,
                        )
                        score = mixed - penalty - row.to(torch.float32) * 1.0e-9 - col.to(torch.float32) * 1.0e-12
                # The IoU gate is applied after every level is seen. Store IoU
                # beside the cell by keeping geometric scores when this level's
                # best overlap is still unknown globally. A second pass below
                # replaces the score when the object is uninformative.
                side_rows = sides.detach().cpu().tolist()
                score_rows = score.detach().cpu().tolist()
                for cursor in range(int(row.numel())):
                    side = side_rows[cursor]
                    gathered.append(
                        _Cell(
                            score=float(score_rows[cursor]),
                            gt=local_gt,
                            level=level_index,
                            row=int(row[cursor]),
                            col=int(col[cursor]),
                            offset_x=0.0,
                            offset_y=0.0,
                            sides=(float(side[0]), float(side[1]), float(side[2]), float(side[3])),
                            fallback=False,
                        )
                    )
                if use_predictions and best_iou < config.min_predicted_iou:
                    # Mark by a negative sentinel on a parallel list. Recomputed below.
                    pass
        pools.append(gathered)
        unrepresentable_flags.append(False)
        budgets.append(0)

    if use_predictions:
        for local_gt, group in enumerate(pools):
            if not group or bool(outside[local_gt]):
                continue
            best = 0.0
            box = active_boxes[local_gt]
            for level_index, stride in enumerate(STRIDES):
                rows, cols = shapes[level_index]
                level_cells = [cell for cell in group if cell.level == level_index]
                if not level_cells:
                    continue
                box_map, score_map = _prediction_maps(predictions, level_index)
                if box_map is None or score_map is None:
                    continue
                row = torch.tensor([cell.row for cell in level_cells], device=device, dtype=torch.long)
                col = torch.tensor([cell.col for cell in level_cells], device=device, dtype=torch.long)
                geometric = torch.tensor(
                    [1.0 / (1.0 + 0.0) for _ in level_cells],
                    device=device,
                    dtype=torch.float32,
                )
                # Geometric values were already folded into ``cell.score``.
                # Recompute overlap only for the gate.
                gathered = box_map[:, row, col].transpose(0, 1)
                truth = box.detach().float().view(1, 4).expand(gathered.shape[0], 4)
                overlap = aligned_iou(gathered, truth)
                best = max(best, float(overlap.max()) if overlap.numel() else 0.0)
                if best >= config.min_predicted_iou:
                    break
            if best >= config.min_predicted_iou:
                continue
            # Predictions are uninformative. Restore the geometric rank that
            # ``_level_geometry`` would have used, which is already the score
            # when the task mix collapsed. Recompute from stored sides' cells.
            restored: list[_Cell] = []
            preferred = preferred_levels[local_gt]
            span = spans[local_gt]
            for cell in group:
                stride = STRIDES[cell.level]
                cell_x = (cell.col + 0.5) * stride
                cell_y = (cell.row + 0.5) * stride
                center_x = float((active_boxes[local_gt, 0] + active_boxes[local_gt, 2]) * 0.5)
                center_y = float((active_boxes[local_gt, 1] + active_boxes[local_gt, 3]) * 0.5)
                distance = ((cell_x - center_x) ** 2 + (cell_y - center_y) ** 2) ** 0.5
                geometric = 1.0 / (1.0 + distance / max(span * 0.5, float(stride)))
                penalty = 1.0e-3 * abs(cell.level - preferred)
                rank = geometric - penalty - cell.row * 1.0e-9 - cell.col * 1.0e-12
                restored.append(
                    _Cell(rank, cell.gt, cell.level, cell.row, cell.col, cell.offset_x, cell.offset_y, cell.sides, cell.fallback)
                )
            pools[local_gt] = restored

    for local_gt, group in enumerate(pools):
        if bool(outside[local_gt]):
            budgets[local_gt] = 0
            continue
        if not group:
            fallback_cell = None
            span = spans[local_gt]
            for level_index, stride in enumerate(STRIDES):
                rows, cols = shapes[level_index]
                candidate = _fallback_cell(
                    active_boxes[local_gt],
                    stride,
                    rows,
                    cols,
                    config.reg_max,
                    image_size,
                    unit_scale,
                    span,
                    config.geometry_coarse_factor,
                )
                if candidate is None:
                    continue
                candidate.gt = local_gt
                candidate.level = level_index
                fallback_cell = candidate
                break
            if fallback_cell is None:
                unrepresentable_flags[local_gt] = True
                report.unrepresentable += 1
                report.reasons.append(
                    f"object {active[local_gt]} is not representable: no stride has a valid side inside reg_max"
                )
                budgets[local_gt] = 0
                continue
            group = [fallback_cell]
            pools[local_gt] = group
        group.sort(key=lambda item: (-item.score, item.level, item.row, item.col))
        del group[config.assign_pool :]
        width_px = max(0.0, float(active_boxes[local_gt, 2] - active_boxes[local_gt, 0]))
        height_px = max(0.0, float(active_boxes[local_gt, 3] - active_boxes[local_gt, 1]))
        stride = min(STRIDES[cell.level] for cell in group)
        covered = max(1, math.ceil(width_px / stride) * math.ceil(height_px / stride))
        budgets[local_gt] = positive_budget(covered, len(group), config.assign_topk, config.positive_budget_divisor)

    report.preferred_levels = preferred_levels
    report.positive_budgets = list(budgets)
    small_reference = [span / unit_scale <= float(config.small_object_span) for span in spans]
    ordered = [cell for group in pools for cell in group]
    ordered.sort(key=lambda item: (0 if small_reference[item.gt] else 1, -item.score, item.gt, item.level, item.row, item.col))
    taken: dict[tuple[int, int, int], int] = {}
    counts = [0 for _ in pools]
    chosen: list[_Cell] = []
    for cell in ordered:
        if counts[cell.gt] >= budgets[cell.gt]:
            continue
        key = (cell.level, cell.row, cell.col)
        owner = taken.get(key)
        if owner is not None and owner != cell.gt:
            report.collisions += 1
            continue
        if owner == cell.gt:
            continue
        taken[key] = cell.gt
        counts[cell.gt] += 1
        chosen.append(cell)
    for local_gt, group in enumerate(pools):
        if counts[local_gt] > 0 or not group or budgets[local_gt] <= 0:
            continue
        recovered = False
        for cell in group:
            key = (cell.level, cell.row, cell.col)
            if key in taken:
                report.collisions += 1
                continue
            taken[key] = local_gt
            counts[local_gt] = 1
            chosen.append(cell)
            recovered = True
            break
        if not recovered:
            report.coverage_lost += 1
            report.reasons.append(
                f"object {active[local_gt]} had candidates but every cell was claimed by a higher-priority object"
            )
    _write_cells(levels, chosen, active_labels, active_boxes, report)
    report.placed = sum(1 for count in counts if count > 0)
    report.unmatched = len(active) - report.placed
    if report.unmatched and not report.reasons:
        report.reasons.append(f"{report.unmatched} supervised objects remained unmatched")
    _paint_ignore(levels, active_boxes[~outside] if bool((~outside).any()) else active_boxes[:0])
    return levels, report
