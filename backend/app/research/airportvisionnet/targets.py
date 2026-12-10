"""Anchor-free assignment.

Positive-distance targets use a cell only when its center lies inside the box.
``assign_level`` without claims keeps the center-offset nearest cell, and only at
the detection stride closest to the box size. The smaller box keeps a shared cell.
``center_match`` is the collision-free alternative: one ground-truth box per slot,
maximum coverage, then minimum scale cost, across every supplied stride. A
location inside a quarantined box, and not inside a supervised box, is ignored.
Every other location is a negative for the classes that source actually annotates.
A class absent from the source label set is not a negative.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import torch

_MIN_SIDE = math.exp(-4.0)
_MAX_SIDE = math.exp(4.0)


@dataclass
class AssignedTargets:
    class_index: torch.Tensor
    box: torch.Tensor
    objectness: torch.Tensor
    class_weights: torch.Tensor
    objectness_weights: torch.Tensor
    prior_weights: torch.Tensor
    positives: int
    unassigned: int


def _interior_mask(grid_x: torch.Tensor, grid_y: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """Cells whose centers lie strictly inside each box."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return (
        (grid_x > x1[:, None, None])
        & (grid_x < x2[:, None, None])
        & (grid_y > y1[:, None, None])
        & (grid_y < y2[:, None, None])
    )


def _center_mask(grid_x: torch.Tensor, grid_y: torch.Tensor, boxes: torch.Tensor, stride: int) -> torch.Tensor:
    """One nearest cell per box, and only when the center offset is at most half a stride."""
    center_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
    center_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
    dx = (center_x[:, None, None] - grid_x) / stride
    dy = (center_y[:, None, None] - grid_y) / stride
    representable = (dx.abs() <= 0.5) & (dy.abs() <= 0.5)
    distance = dx.abs() + dy.abs()
    flat_distance = distance.flatten(1)
    nearest = flat_distance.min(dim=1).values
    flat_ok = representable.flatten(1) & (flat_distance == nearest[:, None])
    chosen = torch.zeros_like(flat_ok)
    index = flat_ok.float().argmax(dim=1)
    rows = torch.arange(boxes.shape[0], device=boxes.device)
    chosen[rows, index] = flat_ok.any(dim=1)
    return chosen.view_as(representable)


def _closest_stride(boxes: torch.Tensor, stride: int) -> torch.Tensor:
    """True for boxes whose size is closer to this detection stride than to 8, 16, or 32.

    Ties resolve to the finer stride. Size is the geometric mean of width and height.
    """
    width = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
    height = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    size = (width * height).clamp(min=1e-6).sqrt()
    choices = torch.tensor((8.0, 16.0, 32.0), device=boxes.device, dtype=size.dtype)
    preferred = choices[(size[:, None] - choices[None, :]).abs().argmin(dim=1)]
    return preferred == float(stride)


@dataclass(frozen=True)
class CenterMatch:
    """One owner per slot. ``claims`` is slot 0. ``extra_claims`` holds later slots."""

    claims: dict[int, tuple[tuple[int, int, int], ...]]
    unmatched: tuple[int, ...]
    matched_cost: float
    extra_claims: tuple[dict[int, tuple[tuple[int, int, int], ...]], ...] = ()


def _min_cost_matching(n_left: int, n_right: int, edges: list[tuple[int, int, float]]) -> list[int]:
    """Minimum-cost maximum-cardinality bipartite matching.

    Every edge cost must be non-negative. The result is deterministic when equal
    costs are presented in a stable edge order: the heap breaks ties by node id.
    """
    match = [-1] * n_left
    if n_left == 0 or n_right == 0 or not edges:
        return match
    source = 0
    left0 = 1
    right0 = 1 + n_left
    sink = right0 + n_right
    count = sink + 1
    graph: list[list[list[float | int]]] = [[] for _ in range(count)]

    def add(origin: int, destination: int, capacity: int, cost: float) -> None:
        graph[origin].append([destination, len(graph[destination]), capacity, cost])
        graph[destination].append([origin, len(graph[origin]) - 1, 0, -cost])

    for left in range(n_left):
        add(source, left0 + left, 1, 0.0)
    for right in range(n_right):
        add(right0 + right, sink, 1, 0.0)
    for left, right, cost in edges:
        add(left0 + left, right0 + right, 1, float(cost))
    infinite = 1.0e18
    potential = [0.0] * count
    while True:
        distance = [infinite] * count
        distance[source] = 0.0
        parent_node = [-1] * count
        parent_edge = [-1] * count
        heap = [(0.0, source)]
        while heap:
            current, node = heapq.heappop(heap)
            if current > distance[node]:
                continue
            for edge_index, edge in enumerate(graph[node]):
                destination, _reverse, capacity, cost = edge
                if int(capacity) <= 0:
                    continue
                reduced = float(current) + float(cost) + potential[node] - potential[int(destination)]
                if reduced + 1.0e-12 < distance[int(destination)]:
                    distance[int(destination)] = reduced
                    parent_node[int(destination)] = node
                    parent_edge[int(destination)] = edge_index
                    heapq.heappush(heap, (reduced, int(destination)))
        if distance[sink] >= infinite / 2:
            break
        for node, value in enumerate(distance):
            if value < infinite / 2:
                potential[node] += value
        node = sink
        while node != source:
            origin = parent_node[node]
            edge_index = parent_edge[node]
            edge = graph[origin][edge_index]
            reverse = int(edge[1])
            edge[2] = int(edge[2]) - 1
            graph[node][reverse][2] = int(graph[node][reverse][2]) + 1
            node = origin
    for left in range(n_left):
        for edge in graph[left0 + left]:
            destination = int(edge[0])
            if right0 <= destination < right0 + n_right and int(edge[2]) == 0 and float(edge[3]) >= 0.0:
                match[left] = destination - right0
    return match


def _extra_slot_claims(
    boxes: torch.Tensor,
    shapes: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]],
    remaining: set[int],
    max_offset: float,
    slot_index: int,
) -> tuple[dict[int, tuple[tuple[int, int, int], ...]], tuple[int, ...], float]:
    """Give leftover boxes a free later slot on a cell they can already represent."""
    claims: dict[int, list[tuple[int, int, int]]] = {int(stride): [] for stride, _height, _width in shapes}
    if not remaining:
        return {stride: tuple(rows) for stride, rows in claims.items()}, (), 0.0
    order = sorted(remaining)
    tolerance = 1.0e-4 if float(max_offset) <= 0.5 else -1.0e-3
    slots: list[tuple[int, int, int]] = []
    slot_of: dict[tuple[int, int, int], int] = {}
    edges: list[tuple[int, int, float]] = []
    for left, box_index in enumerate(order):
        box = boxes[box_index]
        center_x = float(box[0] + box[2]) * 0.5
        center_y = float(box[1] + box[3]) * 0.5
        width = max(float(box[2] - box[0]), 0.0)
        height = max(float(box[3] - box[1]), 0.0)
        size = max(width * height, 1.0e-6) ** 0.5
        for stride, grid_height, grid_width in shapes:
            stride = int(stride)
            if not (_MIN_SIDE <= width / stride <= _MAX_SIDE and _MIN_SIDE <= height / stride <= _MAX_SIDE):
                continue
            for row in range(int(grid_height)):
                for column in range(int(grid_width)):
                    dx = (center_x - (column + 0.5) * stride) / stride
                    dy = (center_y - (row + 0.5) * stride) / stride
                    if abs(dx) <= float(max_offset) + tolerance and abs(dy) <= float(max_offset) + tolerance:
                        key = (stride, row, column)
                        if key not in slot_of:
                            slot_of[key] = len(slots)
                            slots.append(key)
                        cost = abs(math.log(size) - math.log(stride)) + 0.05 * (abs(dx) + abs(dy)) + 1.0e-4 * stride + 1.0e-3 * slot_index
                        edges.append((left, slot_of[key], cost))
    edges.sort(key=lambda edge: (edge[0], edge[1], edge[2]))
    paired = _min_cost_matching(len(order), len(slots), edges)
    edge_cost = {(left, right): value for left, right, value in edges}
    still: list[int] = []
    matched_cost = 0.0
    for left, right in enumerate(paired):
        if right < 0:
            still.append(order[left])
            continue
        stride, row, column = slots[right]
        claims[stride].append((order[left], row, column))
        matched_cost += edge_cost[(left, right)]
    return {stride: tuple(sorted(rows)) for stride, rows in claims.items()}, tuple(still), matched_cost


def center_match(
    boxes: torch.Tensor,
    shapes: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]],
    max_offset: float = 0.5,
    slots: int = 1,
) -> CenterMatch:
    """Assign each box to at most one cell across the given feature maps.

    A cell is a candidate when the center offset is within ``max_offset`` strides
    and the width and height fall inside the head's ``exp`` range at that stride.
    The default half-stride matches ``tanh`` scaled by 0.5. A larger limit is
    valid only when the head emits that larger offset. The wider pass keeps the
    half-stride matching and gives a free wider cell only to a box that still
    has no slot, so an occupied cell is not overwritten. Matching maximizes the
    number of assigned boxes, then minimizes scale error.
    """
    if int(slots) < 1:
        raise ValueError("A feature cell needs at least one prediction slot.")
    if int(slots) > 1:
        primary = center_match(boxes, shapes, max_offset=max_offset, slots=1)
        extras = []
        remaining = set(primary.unmatched)
        matched_cost = primary.matched_cost
        for slot_index in range(1, int(slots)):
            extra, still, extra_cost = _extra_slot_claims(boxes, shapes, remaining, max_offset, slot_index)
            extras.append(extra)
            remaining = set(still)
            matched_cost += extra_cost
        return CenterMatch(primary.claims, tuple(sorted(remaining)), matched_cost, tuple(extras))
    if float(max_offset) > 0.5:
        base = center_match(boxes, shapes, max_offset=0.5)
        if not base.unmatched:
            return base
        preserved = base
        blocked = {(stride, row, column) for stride, claims_ in base.claims.items() for _box, row, column in claims_}
        only = set(base.unmatched)
    else:
        preserved = None
        blocked = set()
        only = None
    strides = [int(stride) for stride, _height, _width in shapes]
    claims: dict[int, list[tuple[int, int, int]]] = {stride: [] for stride in strides}
    if boxes.ndim != 2 or boxes.shape[0] == 0:
        return CenterMatch(claims={stride: tuple(rows) for stride, rows in claims.items()}, unmatched=(), matched_cost=0.0)
    slots: list[tuple[int, int, int]] = []
    slot_index: dict[tuple[int, int, int], int] = {}
    edges: list[tuple[int, int, float]] = []
    widths = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
    heights = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    centers_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
    centers_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
    for stride, grid_height, grid_width in shapes:
        stride = int(stride)
        ys = (torch.arange(grid_height, device=boxes.device) + 0.5) * stride
        xs = (torch.arange(grid_width, device=boxes.device) + 0.5) * stride
        offset_x = (centers_x[:, None, None] - xs[None, None, :]) / stride
        offset_y = (centers_y[:, None, None] - ys[None, :, None]) / stride
        # Half a stride keeps the historical closed test. A wider limit stays
        # strictly inside the open range of ``tanh * limit``.
        tolerance = 1.0e-4 if float(max_offset) <= 0.5 else -1.0e-3
        near = (offset_x.abs() <= float(max_offset) + tolerance) & (offset_y.abs() <= float(max_offset) + tolerance)
        representable = (
            (widths / stride >= _MIN_SIDE)
            & (widths / stride <= _MAX_SIDE)
            & (heights / stride >= _MIN_SIDE)
            & (heights / stride <= _MAX_SIDE)
        )
        near = near & representable[:, None, None]
        size = (widths * heights).clamp(min=1.0e-6).sqrt()
        scale = (size.log() - math.log(stride)).abs()
        cost = scale[:, None, None] + 0.05 * (offset_x.abs() + offset_y.abs()) + 1.0e-4 * stride
        hits = near.nonzero(as_tuple=False)
        for box_index, row, column in hits.tolist():
            if only is not None and int(box_index) not in only:
                continue
            key = (stride, int(row), int(column))
            if key in blocked:
                continue
            if key not in slot_index:
                slot_index[key] = len(slots)
                slots.append(key)
            edges.append((int(box_index), slot_index[key], float(cost[int(box_index), int(row), int(column)])))
    edges.sort(key=lambda edge: (edge[0], edge[1], edge[2]))
    paired = _min_cost_matching(int(boxes.shape[0]), len(slots), edges)
    matched_cost = 0.0
    edge_cost = {(left, right): value for left, right, value in edges}
    unmatched: list[int] = []
    for box_index, right in enumerate(paired):
        if right < 0:
            unmatched.append(box_index)
            continue
        stride, row, column = slots[right]
        claims[stride].append((box_index, row, column))
        matched_cost += edge_cost[(box_index, right)]
    if preserved is not None:
        for stride, rows in preserved.claims.items():
            claims.setdefault(stride, [])
            claims[stride].extend(rows)
        matched_cost += preserved.matched_cost
        unmatched = [index for index in unmatched if index in only]
    for stride in claims:
        claims[stride].sort()
    return CenterMatch(
        claims={stride: tuple(rows) for stride, rows in claims.items()},
        unmatched=tuple(unmatched),
        matched_cost=matched_cost,
    )


def assign_level(
    height: int,
    width: int,
    stride: int,
    boxes: torch.Tensor,
    class_index: torch.Tensor,
    ignore_boxes: torch.Tensor,
    supervised: torch.Tensor,
    device: torch.device,
    encoding: str = "ltrb",
    level_select: bool = True,
    claims: tuple[tuple[int, int, int], ...] | list[tuple[int, int, int]] | None = None,
) -> AssignedTargets:
    """Build one feature level's targets.

    ``boxes`` and ``ignore_boxes`` are xyxy in input pixels. ``supervised`` is a
    boolean vector over the compact detection classes.
    """
    boxes = boxes.to(device)
    class_index = class_index.to(device)
    ignore_boxes = ignore_boxes.to(device)
    supervised = supervised.to(device)
    classes = int(supervised.shape[0])
    ys = (torch.arange(height, device=device) + 0.5) * stride
    xs = (torch.arange(width, device=device) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    assigned = torch.full((height, width), -1, device=device, dtype=torch.long)
    chosen = torch.zeros((height, width, 4), device=device)
    unassigned = int(boxes.shape[0]) if boxes.ndim == 2 else 0
    if claims is not None:
        occupied: set[tuple[int, int]] = set()
        owned = torch.zeros(int(boxes.shape[0]) if boxes.ndim == 2 else 0, dtype=torch.bool, device=device)
        for box_index, row, column in claims:
            if not (0 <= row < height and 0 <= column < width):
                raise ValueError(f"Claim {(row, column)} is outside the {height}x{width} grid.")
            if (row, column) in occupied:
                raise RuntimeError(f"Cell {(row, column)} was claimed by two ground-truth boxes.")
            occupied.add((row, column))
            assigned[row, column] = int(class_index[box_index])
            chosen[row, column] = boxes[box_index]
            owned[box_index] = True
        unassigned = int((~owned).sum()) if owned.numel() else 0
    elif boxes.numel():
        if encoding == "center":
            claim = _center_mask(grid_x, grid_y, boxes, stride)
            if level_select:
                claim = claim & _closest_stride(boxes, stride)[:, None, None]
        elif encoding == "ltrb":
            claim = _interior_mask(grid_x, grid_y, boxes)
        else:
            raise ValueError(f"Unknown box encoding {encoding}.")
        box_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        ranked_area = torch.where(claim, box_area[:, None, None], torch.tensor(float("inf"), device=device))
        best = ranked_area.argmin(dim=0)
        positive_cells = claim.any(dim=0)
        chosen = boxes[best]
        chosen = torch.where(positive_cells.unsqueeze(-1), chosen, torch.zeros_like(chosen))
        assigned = torch.where(positive_cells, class_index.to(dtype=torch.long)[best], assigned)
        owners = torch.zeros(boxes.shape[0], dtype=torch.bool, device=device)
        if bool(positive_cells.any()):
            owners[best[positive_cells].unique()] = True
        unassigned = int((~owners).sum())
    ignored = torch.zeros((height, width), dtype=torch.bool, device=device)
    if ignore_boxes.numel():
        x1, y1, x2, y2 = ignore_boxes.unbind(-1)
        ignored = (
            (grid_x > x1[:, None, None])
            & (grid_x < x2[:, None, None])
            & (grid_y > y1[:, None, None])
            & (grid_y < y2[:, None, None])
        ).any(dim=0)
    positive = assigned >= 0
    ignored = ignored & ~positive
    negative = ~positive & ~ignored
    class_weights = supervised.view(1, 1, classes).expand(height, width, classes).clone()
    class_weights[ignored] = False
    # A positive cell is that one class. Every other logit at that cell is a negative,
    # including classes this source does not annotate elsewhere. Background cells stay
    # on the source mask so an unlabeled class is not a background negative.
    class_weights[positive] = True
    # Away from objects, classes this source does not annotate stay out of the focal
    # loss. The prior mask can hold those logits near initialization. Ignored cells
    # stay out of both masks, so a quarantined box adds no target.
    prior_weights = (~supervised).view(1, 1, classes).expand(height, width, classes).clone()
    prior_weights[ignored] = False
    prior_weights[positive] = False
    objectness = positive.to(dtype=torch.float32)
    objectness_weights = (positive | negative).to(dtype=torch.float32)
    if encoding == "center":
        center_x = (chosen[..., 0] + chosen[..., 2]) * 0.5
        center_y = (chosen[..., 1] + chosen[..., 3]) * 0.5
        encoded = torch.stack(
            (
                (center_x - grid_x) / stride,
                (center_y - grid_y) / stride,
                (chosen[..., 2] - chosen[..., 0]).clamp(min=0) / stride,
                (chosen[..., 3] - chosen[..., 1]).clamp(min=0) / stride,
            ),
            dim=-1,
        )
    else:
        encoded = torch.stack(
            (
                (grid_x - chosen[..., 0]).clamp(min=0) / stride,
                (grid_y - chosen[..., 1]).clamp(min=0) / stride,
                (chosen[..., 2] - grid_x).clamp(min=0) / stride,
                (chosen[..., 3] - grid_y).clamp(min=0) / stride,
            ),
            dim=-1,
        )
    return AssignedTargets(
        class_index=assigned,
        box=encoded,
        objectness=objectness,
        class_weights=class_weights,
        objectness_weights=objectness_weights,
        prior_weights=prior_weights,
        positives=int(positive.sum()),
        unassigned=unassigned,
    )
