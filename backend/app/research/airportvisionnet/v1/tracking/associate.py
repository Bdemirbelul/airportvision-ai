"""Minimum-cost bipartite matching.

The solver is the Jonker-Volgenant Hungarian algorithm on a square cost
matrix. A rectangular problem is padded with constant-cost dummy rows or
columns so every real row still receives the minimum-cost injection.
"""

from __future__ import annotations

import torch


def _hungarian(cost: list[list[float]]) -> list[int]:
    size = len(cost)
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    parent = [0] * (size + 1)
    way = [0] * (size + 1)
    for row in range(1, size + 1):
        parent[0] = row
        column = 0
        minimum = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[column] = True
            current = parent[column]
            delta = float("inf")
            next_column = 0
            for candidate in range(1, size + 1):
                if used[candidate]:
                    continue
                value = cost[current - 1][candidate - 1] - u[current] - v[candidate]
                if value < minimum[candidate]:
                    minimum[candidate] = value
                    way[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            for candidate in range(size + 1):
                if used[candidate]:
                    u[parent[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if parent[column] == 0:
                break
        while True:
            previous = way[column]
            parent[column] = parent[previous]
            column = previous
            if column == 0:
                break
    assignment = [-1] * size
    for column in range(1, size + 1):
        if parent[column]:
            assignment[parent[column] - 1] = column - 1
    return assignment


def linear_sum_assignment(cost: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return row and column indices that minimize ``cost``."""
    if cost.ndim != 2:
        raise ValueError("Assignment cost must be a matrix.")
    matrix = cost.detach().to(dtype=torch.float64, device="cpu")
    rows, cols = matrix.shape
    if rows == 0 or cols == 0:
        empty = torch.zeros(0, dtype=torch.long)
        return empty, empty
    transposed = rows > cols
    if transposed:
        matrix = matrix.transpose(0, 1).contiguous()
        rows, cols = cols, rows
    width = max(rows, cols)
    square = [[0.0 for _ in range(width)] for _ in range(width)]
    values = matrix.tolist()
    for row in range(rows):
        for col in range(cols):
            square[row][col] = float(values[row][col])
    assigned = _hungarian(square)
    row_index = []
    col_index = []
    for row, col in enumerate(assigned):
        if row < rows and col < cols:
            row_index.append(row)
            col_index.append(col)
    row_tensor = torch.tensor(row_index, dtype=torch.long)
    col_tensor = torch.tensor(col_index, dtype=torch.long)
    if transposed:
        return col_tensor, row_tensor
    return row_tensor, col_tensor
