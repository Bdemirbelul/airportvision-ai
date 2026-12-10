"""Deterministic one-to-one matching of queries to ground-truth boxes.

The assignment minimizes a square cost. Extra query columns are dummies whose
cost is strictly above every real pair, so every ground-truth box is assigned
when the query budget is large enough. Equal real costs prefer the earlier
query by a query-index penalty of 1e-6. The penalty is far below the
classification, L1, and GIoU terms.
"""

from __future__ import annotations

import torch

_TIE = 1.0e-6


class QueryCapacityError(RuntimeError):
    """The query budget cannot hold every eligible ground-truth box."""


def hungarian(cost: list[list[float]]) -> list[int]:
    """Minimum-cost assignment. ``result[row] = column`` for a square matrix."""
    count = len(cost)
    if count == 0:
        return []
    if any(len(row) != count for row in cost):
        raise ValueError("Hungarian matching expects a square cost.")
    dual_row = [0.0] * (count + 1)
    dual_column = [0.0] * (count + 1)
    column_row = [0] * (count + 1)
    way = [0] * (count + 1)
    for row in range(1, count + 1):
        column_row[0] = row
        column = 0
        minimum = [float("inf")] * (count + 1)
        used = [False] * (count + 1)
        while True:
            used[column] = True
            current_row = column_row[column]
            delta = float("inf")
            next_column = 0
            for candidate in range(1, count + 1):
                if used[candidate]:
                    continue
                value = cost[current_row - 1][candidate - 1] - dual_row[current_row] - dual_column[candidate]
                if value < minimum[candidate]:
                    minimum[candidate] = value
                    way[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for update in range(count + 1):
                if used[update]:
                    dual_row[column_row[update]] += delta
                    dual_column[update] -= delta
                else:
                    minimum[update] -= delta
            column = next_column
            if column_row[column] == 0:
                break
        while True:
            previous = way[column]
            column_row[column] = column_row[previous]
            column = previous
            if column == 0:
                break
    assignment = [-1] * count
    for column in range(1, count + 1):
        assignment[column_row[column] - 1] = column - 1
    return assignment


def match_queries(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Assign every column to one row.

    ``cost`` has shape ``(queries, ground_truth)``. The return tensors are
    query indices and ground-truth indices on the same device.
    """
    if cost.ndim != 2:
        raise ValueError("Matching cost must be a matrix.")
    queries, ground_truth = cost.shape
    if ground_truth > queries:
        raise QueryCapacityError(
            f"Query budget {queries} cannot assign {ground_truth} ground-truth boxes."
        )
    if ground_truth == 0:
        empty = torch.zeros(0, dtype=torch.long, device=cost.device)
        return empty, empty
    penalty = torch.arange(queries, device=cost.device, dtype=cost.dtype).unsqueeze(1) * _TIE
    ranked = cost.detach().float() + penalty
    if not torch.isfinite(ranked).all():
        raise ValueError("Matching cost must be finite. A non-finite cost would not terminate.")
    width = queries
    dummy = float(ranked.max()) + 1.0
    square = [[dummy] * width for _ in range(width)]
    values = ranked.tolist()
    for row in range(queries):
        for column in range(ground_truth):
            square[row][column] = float(values[row][column])
    assigned = hungarian(square)
    query_index = []
    target_index = []
    for row, column in enumerate(assigned):
        if column < ground_truth:
            query_index.append(row)
            target_index.append(column)
    if len(target_index) != ground_truth:
        raise RuntimeError(
            f"Matcher returned {len(target_index)} pairs for {ground_truth} ground-truth boxes."
        )
    return (
        torch.tensor(query_index, dtype=torch.long, device=cost.device),
        torch.tensor(target_index, dtype=torch.long, device=cost.device),
    )
