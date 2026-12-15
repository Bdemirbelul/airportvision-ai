"""Negative-supervision budgets for AirportVisionNet.

Historical strategies stay in ``detection_loss``. This module is the budget
and the selection rule for the two v1.3 modes. Selection ranks detached
losses and returns the original tensors, so the chosen elements keep their
gradients and the ranking signal does not.

Definitions, for one image and one supervised class. ``P_c`` is the number of
positive class-cells of class ``c`` on that image, summed across pyramid
levels. ``A_c`` is the number of verified-background class-cells. ``r`` is
``hard_negative_ratio`` (the existing contract, default 3).

``positive_relative``:

    k_c = min(A_c, r * max(P_c, 1))

``class_balanced_hard_negative``:

    P* = max_c P_c
    k_c = min(A_c, r * max(P*, 1))

``max(P, 1)`` is one positive-equivalent. An image with no objects therefore
receives ``r`` hard negatives per supervised class, once per image. It does
not receive one budget per pyramid level and it does not receive one term per
background cell. A class with no verified-background cells has ``A_c = 0`` and
is omitted. An unsupervised class never enters ``A_c``.

The two modes match on an empty image. They differ when positive counts
differ: ``positive_relative`` scales each class by its own positives, and
``class_balanced_hard_negative`` gives every class the budget of the busiest
class so a rare class is not given a smaller negative set.

These limits are not resolved by picking a mode. No mode has a measured AP50.

- ``positive_relative`` gives an absent class only ``r`` negatives on that
  image. A large background can contain more than ``r`` hard cells, so the
  class can be under-covered. The same ``r`` cells are still supervised when
  the class is absent.
- ``class_balanced_hard_negative`` copies the busiest class's budget onto
  every class, including classes with no object in the image. A rare class
  can receive a large negative set on an image dominated by another class.
- ``hard_negative_per_class`` repeats the budget on every pyramid level, so
  an empty level still contributes ``r`` negatives. That is the historical
  B1 rule and is left unchanged.
"""

from __future__ import annotations

import torch

POSITIVE_BUDGET_STRATEGIES: tuple[str, ...] = (
    "positive_relative",
    "class_balanced_hard_negative",
    "hybrid_background",
)


def image_negative_budget(
    strategy: str,
    positives_per_class: list[int],
    available_per_class: list[int],
    ratio: int,
    floor: int = 0,
    cap: int | None = None,
) -> list[int]:
    """One integer budget per class. The result is never larger than the cells that exist."""
    if strategy not in POSITIVE_BUDGET_STRATEGIES:
        raise ValueError(f"Unknown positive-budget strategy {strategy!r}.")
    if ratio < 1:
        raise ValueError("The hard-negative ratio must be at least 1.")
    if len(positives_per_class) != len(available_per_class):
        raise ValueError("Positive counts and available counts must have one entry per class.")
    positives = [int(value) for value in positives_per_class]
    if any(value < 0 for value in positives):
        raise ValueError("A positive count cannot be negative.")
    if strategy == "positive_relative":
        raw = [ratio * max(count, 1) for count in positives]
    elif strategy == "hybrid_background":
        if floor < 1 or cap is None or cap < floor:
            raise ValueError("hybrid_background needs a positive floor and a cap at least that large.")
        # max(positive-relative, floor) gives an absent class more than r cells.
        # The cap blocks the busiest class from copying its count onto everyone
        # and blocks the budget from growing with the canvas.
        raw = [min(int(cap), max(ratio * max(count, 1), int(floor))) for count in positives]
    else:
        reference = max(positives) if positives else 0
        raw = [ratio * max(reference, 1) for _ in positives]
    budgets: list[int] = []
    for available, requested in zip(available_per_class, raw, strict=True):
        count = int(available)
        if count < 0:
            raise ValueError("An available-cell count cannot be negative.")
        budgets.append(min(count, requested) if count else 0)
    return budgets


def select_hard_negatives(values: torch.Tensor, limit: int) -> torch.Tensor:
    """Top-``limit`` losses. The index comes from detached values; the result keeps grad."""
    if values.ndim != 1:
        raise ValueError("Hard-negative selection expects a flat vector of losses.")
    count = int(values.numel())
    if count == 0 or limit <= 0:
        return values[:0]
    keep = min(count, int(limit))
    index = torch.topk(values.detach(), keep, sorted=True).indices
    return values.index_select(0, index)


def hybrid_negative_indices(values: torch.Tensor, limit: int) -> torch.Tensor:
    """Half the budget is the hardest cells. The rest is a stride through the remainder.

    Ranking uses detached values. The returned indices address the original
    tensor, so a later ``index_select`` keeps the live gradient. The stride
    is deterministic and does not depend on the canvas size.
    """
    if values.ndim != 1:
        raise ValueError("Hybrid selection expects a flat vector of losses.")
    count = int(values.numel())
    if count == 0 or limit <= 0:
        return torch.zeros(0, dtype=torch.long, device=values.device)
    keep = min(count, int(limit))
    hard_count = min(keep, max(1, (keep + 1) // 2))
    hard = torch.topk(values.detach(), hard_count, sorted=True).indices
    if hard_count == keep:
        return hard
    available = torch.ones(count, dtype=torch.bool, device=values.device)
    available[hard] = False
    rest = torch.arange(count, device=values.device)[available]
    need = keep - hard_count
    if int(rest.numel()) <= need:
        extra = rest
    else:
        step = float(rest.numel()) / float(need)
        positions = (torch.arange(need, device=values.device, dtype=torch.float32) * step).long()
        positions = positions.clamp(max=int(rest.numel()) - 1)
        extra = rest[positions]
    return torch.cat((hard, extra))
