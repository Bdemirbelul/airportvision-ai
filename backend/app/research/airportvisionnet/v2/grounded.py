"""AirportVisionNet v0.5.0 spatially grounded detector.

Each feature cell predicts a class score, four non-negative distances from its
own location, and a localization-quality score. The box center is that cell.
There is no query and no attention expectation.

P2 through P5 stay in the network. A location is positive only inside a ground
truth box, near that box center, and inside the level's size range. One cell
keeps the smaller box when two objects claim it. A verified object that misses
every range still receives the nearest stride-4 cell, and that fallback is
counted instead of dropped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.loss import focal_binary, giou_loss
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.v2.encoder import ConvNorm, ResidualBlock

SCORE_THRESHOLD = 0.05
NMS_IOU = 0.5
MAX_DETECTIONS = 100
LEVEL_TOPK = 100
PRIOR_LOGIT = -4.59512
CENTER_RADIUS = 1.5
STRIDES: tuple[int, ...] = (4, 8, 16, 32)
SIZE_RANGES: tuple[tuple[float, float], ...] = ((0.0, 64.0), (64.0, 128.0), (128.0, 256.0), (256.0, 1.0e8))


@dataclass(frozen=True)
class GroundedConfig:
    classes: int = 1
    stem_channels: int = 48
    stage_channels: tuple[int, int, int] = (96, 160, 256)
    residual_depth: int = 2
    fused_channels: int = 64
    head_blocks: int = 2
    predict_p2: bool = True


class Stage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int) -> None:
        super().__init__()
        self.down = ConvNorm(in_channels, out_channels, stride=2)
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(depth)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(features))


class BidirectionalPyramid(nn.Module):
    """Top-down semantic path, then a bottom-up spatial path. Both use sums."""

    def __init__(self, in_channels: tuple[int, int, int, int], out_channels: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(channels, out_channels, 1, bias=False) for channels in in_channels)
        self.top_smooth = nn.ModuleList(ConvNorm(out_channels, out_channels) for _ in range(3))
        self.downsample = nn.ModuleList(ConvNorm(out_channels, out_channels, stride=2) for _ in range(3))
        self.bottom_smooth = nn.ModuleList(ConvNorm(out_channels, out_channels) for _ in range(3))

    def forward(self, levels: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]) -> list[torch.Tensor]:
        lateral = [layer(level) for layer, level in zip(self.lateral, levels, strict=True)]
        top_down = [lateral[-1]]
        for index in range(2, -1, -1):
            lifted = F.interpolate(top_down[0], size=lateral[index].shape[-2:], mode="nearest")
            top_down.insert(0, self.top_smooth[2 - index](lateral[index] + lifted))
        fused = [top_down[0]]
        for index in range(3):
            reduced = self.downsample[index](fused[-1])
            if reduced.shape[-2:] != top_down[index + 1].shape[-2:]:
                reduced = F.interpolate(reduced, size=top_down[index + 1].shape[-2:], mode="nearest")
            fused.append(self.bottom_smooth[index](top_down[index + 1] + reduced))
        return fused


class Tower(nn.Module):
    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*(ConvNorm(channels, channels) for _ in range(blocks)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.blocks(features)


class SpatialDetector(nn.Module):
    """Medium-capacity encoder with a distance head on every active level."""

    def __init__(self, config: GroundedConfig | None = None) -> None:
        super().__init__()
        self.config = config or GroundedConfig()
        stem = self.config.stem_channels
        c3, c4, c5 = self.config.stage_channels
        fused = self.config.fused_channels
        self.stride2 = ConvNorm(3, stem, stride=2)
        self.stride4 = ConvNorm(stem, stem, stride=2)
        self.stride8 = Stage(stem, c3, self.config.residual_depth)
        self.stride16 = Stage(c3, c4, self.config.residual_depth)
        self.stride32 = Stage(c4, c5, self.config.residual_depth)
        self.pyramid = BidirectionalPyramid((stem, c3, c4, c5), fused)
        self.classification_tower = Tower(fused, self.config.head_blocks)
        self.localization_tower = Tower(fused, self.config.head_blocks)
        self.class_head = nn.Conv2d(fused, self.config.classes, 3, padding=1)
        self.box_head = nn.Conv2d(fused, 4, 3, padding=1)
        self.offset_head = nn.Conv2d(fused, 2, 3, padding=1)
        self.quality_head = nn.Conv2d(fused, 1, 3, padding=1)
        self.level_scale = nn.Parameter(torch.zeros(4))
        self._initialize()

    def _initialize(self) -> None:
        for layer in (self.class_head, self.quality_head):
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.constant_(layer.bias, PRIOR_LOGIT)
        nn.init.normal_(self.box_head.weight, std=0.001)
        nn.init.zeros_(self.box_head.bias)
        nn.init.normal_(self.offset_head.weight, std=0.001)
        nn.init.zeros_(self.offset_head.bias)

    def forward(self, images: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        level4 = self.stride4(self.stride2(images))
        level8 = self.stride8(level4)
        level16 = self.stride16(level8)
        level32 = self.stride32(level16)
        fused = self.pyramid((level4, level8, level16, level32))
        classes: list[torch.Tensor] = []
        boxes: list[torch.Tensor] = []
        offsets: list[torch.Tensor] = []
        quality: list[torch.Tensor] = []
        for index, features in enumerate(fused):
            classes.append(self.class_head(self.classification_tower(features)))
            localized = self.localization_tower(features)
            distance = F.softplus(self.box_head(localized))
            boxes.append(distance * self.level_scale[index].exp())
            offsets.append(torch.tanh(self.offset_head(localized)) * 0.5)
            quality.append(self.quality_head(features))
        return {"strides": torch.tensor(STRIDES), "logits": classes, "distances": boxes, "offsets": offsets, "quality": quality}


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def level_grid(stride: int, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rows = height // stride
    cols = width // stride
    ys = (torch.arange(rows, device=device) + 0.5) * stride
    xs = (torch.arange(cols, device=device) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    return grid_x, grid_y


def distances_to_xyxy(
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
    distances: torch.Tensor,
    stride: int,
    offset: torch.Tensor | None = None,
) -> torch.Tensor:
    """``distances`` is ``(4, H, W)`` in stride units. Offset is at most half a cell."""
    anchor_x = grid_x
    anchor_y = grid_y
    if offset is not None:
        anchor_x = grid_x + offset[0] * stride
        anchor_y = grid_y + offset[1] * stride
    left = anchor_x - distances[0] * stride
    top = anchor_y - distances[1] * stride
    right = anchor_x + distances[2] * stride
    bottom = anchor_y + distances[3] * stride
    return torch.stack((left, top, right, bottom), dim=-1)


def centerness(left: torch.Tensor, top: torch.Tensor, right: torch.Tensor, bottom: torch.Tensor) -> torch.Tensor:
    horizontal = torch.minimum(left, right) / torch.maximum(left, right).clamp(min=1e-6)
    vertical = torch.minimum(top, bottom) / torch.maximum(top, bottom).clamp(min=1e-6)
    return torch.sqrt(horizontal.clamp(min=0) * vertical.clamp(min=0))


def _write_owner(
    target: dict[str, torch.Tensor],
    candidate: torch.Tensor,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    stride: int,
    grid_x: torch.Tensor,
    grid_y: torch.Tensor,
) -> tuple[int, int]:
    """Smallest box wins each cell. Returns positive cells and collision cells."""
    if boxes.numel() == 0 or not bool(candidate.any()):
        return 0, 0
    areas = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).clamp(min=0)
    masked = torch.where(candidate, areas[:, None, None], torch.full((), float("inf"), device=boxes.device))
    owner = masked.argmin(dim=0)
    chosen = candidate.any(dim=0)
    collisions = int((candidate.sum(dim=0) > 1).sum().item())
    selected = boxes[owner]
    selected_label = labels[owner]
    left = (grid_x - selected[..., 0]) / stride
    top = (grid_y - selected[..., 1]) / stride
    right = (selected[..., 2] - grid_x) / stride
    bottom = (selected[..., 3] - grid_y) / stride
    target["positive"] |= chosen
    target["label"] = torch.where(chosen, selected_label, target["label"])
    distance = torch.stack((left, top, right, bottom), dim=0)
    target["distance"] = torch.where(chosen.unsqueeze(0), distance, target["distance"])
    quality = centerness(left * stride, top * stride, right * stride, bottom * stride)
    target["quality"] = torch.where(chosen, quality, target["quality"])
    target["box"] = torch.where(chosen.unsqueeze(-1), selected, target["box"])
    return int(chosen.sum().item()), collisions


def assign_image(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    ignore_boxes: torch.Tensor,
    class_weight: torch.Tensor,
    image_size: tuple[int, int],
    *,
    predict_p2: bool = True,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, int]]:
    """Build one image of spatial targets. ``class_weight`` selects supervised classes."""
    height, width = image_size
    device = boxes.device
    active = [index for index, stride in enumerate(STRIDES) if predict_p2 or stride != 4]
    if class_weight.numel() and labels.numel():
        eligible = (labels >= 0) & (labels < class_weight.numel()) & class_weight[labels.clamp(min=0)]
        eligible = eligible & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    else:
        eligible = torch.zeros(boxes.shape[0], dtype=torch.bool, device=device)
    kept_boxes = boxes[eligible]
    kept_labels = labels[eligible]
    invalid = int(boxes.shape[0] - int(eligible.sum().item()))
    level_targets: list[dict[str, torch.Tensor]] = []
    claimed = torch.zeros(kept_boxes.shape[0], dtype=torch.bool, device=device)
    placed = 0
    collisions = 0
    if kept_boxes.numel():
        sides = torch.maximum(kept_boxes[:, 2] - kept_boxes[:, 0], kept_boxes[:, 3] - kept_boxes[:, 1])
        below_cell = int((sides < 4).sum().item())
    else:
        below_cell = 0
    for index, stride in enumerate(STRIDES):
        grid_x, grid_y = level_grid(stride, height, width, device)
        shape = grid_x.shape
        target = {
            "stride": torch.tensor(stride),
            "positive": torch.zeros(shape, dtype=torch.bool, device=device),
            "label": torch.full(shape, -1, dtype=torch.long, device=device),
                "distance": torch.zeros((4, *shape), device=device),
                "delta": torch.zeros((2, *shape), device=device),
                "quality": torch.zeros(shape, device=device),
            "box": torch.zeros((*shape, 4), device=device),
            "ignore": torch.zeros(shape, dtype=torch.bool, device=device),
            "active": torch.tensor(index in active, device=device),
        }
        if ignore_boxes.numel():
            for region in ignore_boxes:
                inside = (grid_x >= region[0]) & (grid_y >= region[1]) & (grid_x < region[2]) & (grid_y < region[3])
                target["ignore"] |= inside
        if index in active and kept_boxes.numel():
            x1, y1, x2, y2 = kept_boxes[:, 0], kept_boxes[:, 1], kept_boxes[:, 2], kept_boxes[:, 3]
            left = grid_x[None] - x1[:, None, None]
            top = grid_y[None] - y1[:, None, None]
            right = x2[:, None, None] - grid_x[None]
            bottom = y2[:, None, None] - grid_y[None]
            inside_box = (left > 0) & (top > 0) & (right > 0) & (bottom > 0)
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            near = (grid_x[None] - cx[:, None, None]).abs() <= CENTER_RADIUS * stride
            near = near & ((grid_y[None] - cy[:, None, None]).abs() <= CENTER_RADIUS * stride)
            reach = torch.maximum(torch.maximum(left, right), torch.maximum(top, bottom))
            low, high = SIZE_RANGES[index]
            candidate = inside_box & near & (reach > low) & (reach <= high)
            cells, level_collisions = _write_owner(target, candidate, kept_boxes, kept_labels, stride, grid_x, grid_y)
            placed += cells
            collisions += level_collisions
            claimed |= candidate.any(dim=(1, 2))
        level_targets.append(target)

    fallback = 0
    unmatched = invalid
    if kept_boxes.numel() and not bool(claimed.all()):
        finest = 0 if predict_p2 else 1
        stride = STRIDES[finest]
        grid_x, grid_y = level_grid(stride, height, width, device)
        missing = (~claimed).nonzero().flatten()
        for box_index in missing.tolist():
            x1 = float(kept_boxes[box_index, 0])
            y1 = float(kept_boxes[box_index, 1])
            x2 = float(kept_boxes[box_index, 2])
            y2 = float(kept_boxes[box_index, 3])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            if cx < 0 or cy < 0 or cx > width or cy > height:
                unmatched += 1
                continue
            nearest = (grid_x - cx).pow(2) + (grid_y - cy).pow(2)
            flat = int(nearest.argmin().item())
            row, col = divmod(flat, grid_x.shape[1])
            delta_x = (cx - float(grid_x[row, col])) / stride
            delta_y = (cy - float(grid_y[row, col])) / stride
            if max(abs(delta_x), abs(delta_y)) > 0.5:
                unmatched += 1
                continue
            target = level_targets[finest]
            if bool(target["positive"][row, col]):
                collisions += 1
                unmatched += 1
                continue
            left = cx - x1
            top = cy - y1
            right = x2 - cx
            bottom = y2 - cy
            target["positive"][row, col] = True
            target["label"][row, col] = kept_labels[box_index]
            target["delta"][:, row, col] = torch.tensor((delta_x, delta_y), device=device)
            target["distance"][:, row, col] = torch.tensor((left / stride, top / stride, right / stride, bottom / stride), device=device)
            target["quality"][row, col] = centerness(
                torch.tensor(left, device=device),
                torch.tensor(top, device=device),
                torch.tensor(right, device=device),
                torch.tensor(bottom, device=device),
            )
            target["box"][row, col] = kept_boxes[box_index]
            fallback += 1
            placed += 1
    stats = {
        "placed": placed,
        "collisions": collisions,
        "fallback": fallback,
        "unmatched": unmatched,
        "belowCell": below_cell,
        "objects": int(kept_boxes.shape[0]),
    }
    return level_targets, stats


def detection_score(class_probability: torch.Tensor, quality_probability: torch.Tensor, mode: str) -> torch.Tensor:
    """Rank cells. Geometric mean is monotone with the product, so it does not reorder it."""
    if mode == "class":
        return class_probability
    if mode == "quality":
        return quality_probability.expand_as(class_probability)
    product = class_probability * quality_probability
    if mode == "product":
        return product
    if mode == "geometric":
        return product.sqrt()
    raise ValueError(f"Unknown score mode {mode!r}.")


def grounded_loss(
    outputs: dict[str, list[torch.Tensor]],
    targets: list[tuple[list[dict[str, torch.Tensor]], dict[str, int]]],
    *,
    classification_weight: float = 1.0,
    box_weight: float = 2.0,
    quality_weight: float = 1.0,
    offset_weight: float = 1.0,
    quality_target: str = "centerness",
    background_quality: bool = False,
    class_target: str = "hard",
    negative_quality: str = "mean",
) -> dict[str, torch.Tensor | int]:
    """Focal classification, GIoU, and quality.

    The default keeps v0.5.0: centerness on positive cells only, one divisor
    equal to the positive count. ``background_quality`` adds a verified-background
    target of 0. Positive and negative quality terms are averaged separately, so
    the dense background count cannot rescale the positive term. ``focal`` keeps
    that positive term and replaces the negative mean with ``focal_binary``
    (gamma 2, alpha 0.25) summed over verified background and divided by the
    positive count, so an easy cell near zero does not dilute a peaked cell.
    An IoU target is detached from the box.
    """
    device = outputs["logits"][0].device
    if quality_target not in {"centerness", "iou"}:
        raise ValueError(f"Unknown quality target {quality_target!r}.")
    if class_target not in {"hard", "iou"}:
        raise ValueError(f"Unknown class target {class_target!r}.")
    if negative_quality not in {"mean", "focal"}:
        raise ValueError(f"Unknown negative quality mode {negative_quality!r}.")
    classification = torch.zeros((), device=device)
    localization = torch.zeros((), device=device)
    quality_positive = torch.zeros((), device=device)
    quality_negative = torch.zeros((), device=device)
    offset_loss = torch.zeros((), device=device)
    positives = 0
    negatives = 0
    quality_positives = 0
    quality_negatives = 0
    positive_logit_sum = 0.0
    negative_logit_sum = 0.0
    for batch_index, (levels, _stats) in enumerate(targets):
        for level_index, target in enumerate(levels):
            if not bool(target["active"]):
                continue
            logits = outputs["logits"][level_index][batch_index]
            distances = outputs["distances"][level_index][batch_index]
            offset = outputs["offsets"][level_index][batch_index]
            quality_logit = outputs["quality"][level_index][batch_index, 0]
            classes = logits.shape[0]
            positive = target["positive"]
            ignore = target["ignore"] & ~positive
            label = target["label"].clamp(min=0)
            class_map = torch.zeros_like(logits)
            positives += int(positive.sum().item())
            negatives += int((~positive & ~ignore).sum().item()) * classes
            decoded = None
            if int(positive.sum()) > 0:
                positive_logit_sum += float(logits[:, positive].detach().sum())
                decoded = distances_to_xyxy(
                    *level_grid(int(target["stride"]), positive.shape[0] * int(target["stride"]), positive.shape[1] * int(target["stride"]), device),
                    distances,
                    int(target["stride"]),
                    offset,
                )
                localization = localization + giou_loss(decoded[positive], target["box"][positive]).sum()
                offset_loss = offset_loss + (offset[:, positive] - target["delta"][:, positive]).abs().sum()
                if quality_target == "iou" or class_target == "iou":
                    overlap = box_iou(decoded[positive], target["box"][positive]).diag().detach()
                else:
                    overlap = None
                if class_target == "iou":
                    rows, cols = positive.nonzero(as_tuple=True)
                    class_map[label[rows, cols], rows, cols] = overlap
                else:
                    class_map.scatter_(0, label.unsqueeze(0), positive.unsqueeze(0).float())
                target_quality = overlap if quality_target == "iou" else target["quality"][positive]
                quality_positive = quality_positive + F.binary_cross_entropy_with_logits(
                    quality_logit[positive], target_quality, reduction="sum"
                )
                quality_positives += int(positive.sum().item())
            else:
                class_map.scatter_(0, label.unsqueeze(0), positive.unsqueeze(0).float())
            class_loss = focal_binary(logits, class_map)
            supervised = (~ignore).unsqueeze(0).expand_as(class_loss)
            classification = classification + class_loss[supervised].sum()
            background = ~positive & ~ignore
            if int(background.sum()) > 0:
                negative_logit_sum += float(logits[:, background].detach().sum())
                if background_quality:
                    background_target = torch.zeros_like(quality_logit[background])
                    if negative_quality == "focal":
                        quality_negative = quality_negative + focal_binary(quality_logit[background], background_target).sum()
                    else:
                        quality_negative = quality_negative + F.binary_cross_entropy_with_logits(
                            quality_logit[background], background_target, reduction="sum"
                        )
                    quality_negatives += int(background.sum().item())
    normalizer = max(positives, 1)
    quality_term = quality_positive
    if background_quality and negative_quality == "focal":
        quality_term = quality_positive + quality_negative
        negative_contribution = quality_negative.detach() / normalizer
    elif background_quality:
        quality_term = quality_positive + quality_negative * normalizer / max(quality_negatives, 1)
        negative_contribution = quality_negative.detach() / max(quality_negatives, 1)
    else:
        negative_contribution = quality_negative.detach()
    total = classification_weight * classification + box_weight * localization + quality_weight * quality_term + offset_weight * offset_loss
    return {
        "total": total / normalizer,
        "classification": classification.detach() / normalizer,
        "localization": localization.detach() / normalizer,
        "quality": (quality_positive.detach() / max(quality_positives, 1)) + (quality_negative.detach() / max(quality_negatives, 1) if background_quality else 0.0),
        "qualityPositive": quality_positive.detach() / max(quality_positives, 1),
        "qualityNegative": quality_negative.detach() / max(quality_negatives, 1),
        "qualityNegativeContribution": negative_contribution,
        "offset": offset_loss.detach() / normalizer,
        "positives": positives,
        "negatives": negatives,
        "positiveLogit": positive_logit_sum / max(positives, 1),
        "negativeLogit": negative_logit_sum / max(negatives, 1),
    }


def _nms(boxes: torch.Tensor, scores: torch.Tensor, limit: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() and len(keep) < MAX_DETECTIONS:
        current = int(order[0].item())
        keep.append(current)
        if order.numel() == 1:
            break
        overlap = box_iou(boxes[current : current + 1], boxes[order[1:]]).squeeze(0)
        order = order[1:][overlap <= limit]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_grounded(
    outputs: dict[str, list[torch.Tensor]],
    *,
    score_threshold: float = SCORE_THRESHOLD,
    image_size: tuple[int, int] = (640, 640),
    score_mode: str = "product",
) -> list[dict[str, torch.Tensor]]:
    """Default score is class probability times quality, matching v0.5.0."""
    batch = outputs["logits"][0].shape[0]
    height, width = image_size
    decoded: list[dict[str, torch.Tensor]] = []
    for batch_index in range(batch):
        pieces_boxes: list[torch.Tensor] = []
        pieces_scores: list[torch.Tensor] = []
        pieces_labels: list[torch.Tensor] = []
        pieces_class: list[torch.Tensor] = []
        pieces_quality: list[torch.Tensor] = []
        pieces_level: list[torch.Tensor] = []
        candidates = 0
        for level_index, stride in enumerate(STRIDES):
            logits = outputs["logits"][level_index][batch_index].float()
            distances = outputs["distances"][level_index][batch_index].float()
            quality = outputs["quality"][level_index][batch_index, 0].float().sigmoid()
            probability = detection_score(logits.sigmoid(), quality.unsqueeze(0), score_mode)
            candidates += int((probability > score_threshold).sum().item())
            flat = probability.flatten()
            count = min(LEVEL_TOPK, int(flat.numel()))
            values, indices = torch.topk(flat, count)
            selected = values >= score_threshold
            values = values[selected]
            indices = indices[selected]
            if indices.numel() == 0:
                continue
            cells_per_map = probability.shape[1] * probability.shape[2]
            classes = torch.div(indices, cells_per_map, rounding_mode="floor")
            cells = indices % cells_per_map
            rows = torch.div(cells, probability.shape[2], rounding_mode="floor")
            cols = cells % probability.shape[2]
            grid_x = (cols.float() + 0.5) * stride
            grid_y = (rows.float() + 0.5) * stride
            distance = distances[:, rows, cols]
            shift = outputs["offsets"][level_index][batch_index][:, rows, cols]
            anchor_x = grid_x + shift[0] * stride
            anchor_y = grid_y + shift[1] * stride
            boxes = torch.stack(
                (
                    anchor_x - distance[0] * stride,
                    anchor_y - distance[1] * stride,
                    anchor_x + distance[2] * stride,
                    anchor_y + distance[3] * stride,
                ),
                dim=1,
            )
            pieces_boxes.append(boxes)
            pieces_scores.append(values)
            pieces_labels.append(classes)
            pieces_class.append(logits.sigmoid()[classes, rows, cols])
            pieces_quality.append(quality[rows, cols])
            pieces_level.append(torch.full((values.shape[0],), stride, device=values.device))
        if not pieces_boxes:
            device = outputs["logits"][0].device
            empty = torch.zeros(0, device=device)
            decoded.append(
                {
                    "boxes": torch.zeros((0, 4), device=device),
                    "scores": empty,
                    "labels": torch.zeros(0, dtype=torch.long, device=device),
                    "classProbability": empty,
                    "qualityProbability": empty,
                    "level": empty,
                    "candidates": torch.tensor(candidates),
                }
            )
            continue
        boxes = torch.cat(pieces_boxes)
        scores = torch.cat(pieces_scores)
        labels = torch.cat(pieces_labels)
        class_probability = torch.cat(pieces_class)
        quality_probability = torch.cat(pieces_quality)
        level = torch.cat(pieces_level)
        kept_boxes: list[torch.Tensor] = []
        kept_scores: list[torch.Tensor] = []
        kept_labels: list[torch.Tensor] = []
        kept_class: list[torch.Tensor] = []
        kept_quality: list[torch.Tensor] = []
        kept_level: list[torch.Tensor] = []
        for class_index in labels.unique().tolist():
            chosen = labels == class_index
            keep = _nms(boxes[chosen], scores[chosen], NMS_IOU)
            kept_boxes.append(boxes[chosen][keep])
            kept_scores.append(scores[chosen][keep])
            kept_labels.append(labels[chosen][keep])
            kept_class.append(class_probability[chosen][keep])
            kept_quality.append(quality_probability[chosen][keep])
            kept_level.append(level[chosen][keep])
        boxes = torch.cat(kept_boxes)
        scores = torch.cat(kept_scores)
        labels = torch.cat(kept_labels)
        class_probability = torch.cat(kept_class)
        quality_probability = torch.cat(kept_quality)
        level = torch.cat(kept_level)
        order = scores.argsort(descending=True)[:MAX_DETECTIONS]
        boxes = boxes[order].clamp(0, max(height, width))
        decoded.append(
            {
                "boxes": boxes,
                "scores": scores[order],
                "labels": labels[order],
                "classProbability": class_probability[order],
                "qualityProbability": quality_probability[order],
                "level": level[order],
                "candidates": torch.tensor(candidates),
            }
        )
    return decoded


def oracle_outputs(targets: list[tuple[list[dict[str, torch.Tensor]], dict[str, int]]], classes: int) -> dict[str, list[torch.Tensor]]:
    """Turn assignment maps into logits that decode back to the assigned boxes."""
    logits: list[list[torch.Tensor]] = [[] for _ in STRIDES]
    distances: list[list[torch.Tensor]] = [[] for _ in STRIDES]
    offsets: list[list[torch.Tensor]] = [[] for _ in STRIDES]
    quality: list[list[torch.Tensor]] = [[] for _ in STRIDES]
    for levels, _stats in targets:
        for index, target in enumerate(levels):
            shape = target["positive"].shape
            device = target["positive"].device
            class_logit = torch.full((classes, *shape), PRIOR_LOGIT, device=device)
            quality_logit = torch.full((1, *shape), PRIOR_LOGIT, device=device)
            distance = torch.zeros((4, *shape), device=device)
            offset = torch.zeros((2, *shape), device=device)
            positive = target["positive"]
            if int(positive.sum()) > 0:
                selected = target["label"][positive]
                class_logit[selected, positive] = -PRIOR_LOGIT
                quality_logit[0, positive] = -PRIOR_LOGIT
                distance[:, positive] = target["distance"][:, positive]
                offset[:, positive] = target["delta"][:, positive]
            logits[index].append(class_logit)
            distances[index].append(distance)
            offsets[index].append(offset)
            quality[index].append(quality_logit)
    return {
        "strides": torch.tensor(STRIDES),
        "logits": [torch.stack(level) for level in logits],
        "distances": [torch.stack(level) for level in distances],
        "offsets": [torch.stack(level) for level in offsets],
        "quality": [torch.stack(level) for level in quality],
    }
