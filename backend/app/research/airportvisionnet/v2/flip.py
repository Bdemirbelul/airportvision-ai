"""Horizontal flip for the letterboxed network input.

The flip is applied after letterboxing, on the tensor the detector consumes.
Canvas edge ``x`` moves to ``width - x``. Normalized center boxes follow
``cx' = 1 - cx``. Class labels are unchanged: the detection ontology has no
directional class. Gaussian attention targets are rebuilt by the loss from
the flipped boxes. The augmentation is off unless a caller sets a positive
probability.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.matcher import match_queries
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

FLIP_LEVELS = ((80, 80), (40, 40), (20, 20))
PROBABILITY = 0.5


def directional_class_names() -> list[str]:
    needles = ("left", "right", "port", "starboard")
    return [name for _class_id, name in DETECTION_CLASSES if any(needle in name for needle in needles)]


def flip_xyxy(boxes: torch.Tensor, width: float) -> torch.Tensor:
    """Flip pixel xyxy boxes about a canvas of ``width`` edge units."""
    if boxes.numel() == 0:
        return boxes.clone()
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack((width - x2, y1, width - x1, y2), dim=-1)


def flip_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Flip normalized center boxes. Width and height stay put."""
    if boxes.numel() == 0:
        return boxes.clone()
    cx, cy, width, height = boxes.unbind(-1)
    return torch.stack((1.0 - cx, cy, width, height), dim=-1)


def flip_image(image: torch.Tensor) -> torch.Tensor:
    """Flip the width axis of a CHW or NCHW tensor."""
    return image.flip(-1)


def flip_target(target: dict, width: float) -> dict:
    """Flip boxes, ignore boxes, and the mask. Labels and supervision stay."""
    flipped = {key: value.clone() if torch.is_tensor(value) else value for key, value in target.items()}
    flipped["boxes"] = flip_xyxy(target["boxes"], width)
    flipped["ignore_boxes"] = flip_xyxy(target["ignore_boxes"], width)
    mask = target.get("mask")
    if torch.is_tensor(mask) and mask.ndim >= 2:
        flipped["mask"] = mask.flip(-1)
    return flipped


def draw_flip(generator: torch.Generator, probability: float) -> bool:
    """One Bernoulli draw from ``generator``. Probability 0 draws nothing."""
    if probability < 0 or probability > 1:
        raise ValueError("Flip probability must lie in [0, 1].")
    if probability == 0:
        return False
    if probability == 1:
        return True
    return float(torch.rand((), generator=generator)) < probability


def horizontal_token_permutation(levels: tuple[tuple[int, int], ...] = FLIP_LEVELS) -> torch.Tensor:
    """Index map that sends each token to the token at the flipped column.

    Feature maps are row-major and concatenated in ``levels`` order, matching
    the decoder banks stride 8, 16, and 32.
    """
    indexes: list[int] = []
    offset = 0
    for height, width in levels:
        for y in range(height):
            for x in range(width):
                indexes.append(offset + y * width + (width - 1 - x))
        offset += height * width
    return torch.tensor(indexes, dtype=torch.long)


def flip_attention(weights: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Move attention mass to the flipped token. ``weights`` ends in tokens."""
    return weights.index_select(-1, permutation.to(weights.device))


def query_correspondence(original: torch.Tensor, flipped: torch.Tensor, size: int) -> dict[str, float]:
    """Compare ``T(D(I))`` with ``D(T(I))`` at the same query index.

    ``original`` and ``flipped`` are normalized cxcywh, shape ``(queries, 4)``.
    """
    transformed = flip_cxcywh(original)
    delta = (transformed[:, :2] - flipped[:, :2]) * size
    center = delta.norm(dim=-1)
    width = (transformed[:, 2] - flipped[:, 2]).abs() * size
    height = (transformed[:, 3] - flipped[:, 3]).abs() * size
    left = cxcywh_to_xyxy(transformed, size, size)
    right = cxcywh_to_xyxy(flipped, size, size)
    overlap = box_iou(left, right).diag()
    return {
        "centerPx": float(center.mean()),
        "widthPx": float(width.mean()),
        "heightPx": float(height.mean()),
        "iou": float(overlap.mean()),
        "belowHalfIou": float((overlap < 0.5).float().mean()),
    }


def permutation_correspondence(original: torch.Tensor, flipped: torch.Tensor, size: int) -> dict[str, torch.Tensor | float]:
    """Hungarian match of ``T(D(I))`` to ``D(T(I))``. Query identity is not required."""
    transformed = flip_cxcywh(original)
    cost = torch.cdist(transformed[:, :2], flipped[:, :2])
    left_index, right_index = match_queries(cost)
    matched_left = transformed[left_index]
    matched_right = flipped[right_index]
    delta = (matched_left[:, :2] - matched_right[:, :2]) * size
    overlap = box_iou(cxcywh_to_xyxy(matched_left, size, size), cxcywh_to_xyxy(matched_right, size, size)).diag()
    return {
        "left": left_index,
        "right": right_index,
        "centerPx": float(delta.norm(dim=-1).mean()) if left_index.numel() else 0.0,
        "iou": float(overlap.mean()) if overlap.numel() else 0.0,
        "belowHalfIou": float((overlap < 0.5).float().mean()) if overlap.numel() else 0.0,
        "overlap": overlap,
    }
