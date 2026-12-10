"""AirportVisionNet v0.5.0 dense detector.

Center-based detection on a stride-4 map. There is no object query, no
attention, and no matching. One object owns the feature cell that contains
its center. The class heatmap, the subpixel offset, and the box size are
read from that cell at training time and at inference time.

A cell center in image pixels is ``(index + offset) * stride``. Width and
height are ``exp(raw) * stride``, so a decoded box cannot invert. The same
three tensors build the training targets and the decoded boxes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.model import FeaturePyramid
from app.research.airportvisionnet.v2.encoder import ConvNorm, Stage
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

STRIDE = 4
MIN_RADIUS = 1
SCORE_THRESHOLD = 0.05
NMS_IOU = 0.5
MAX_DETECTIONS = 100
TOPK_PER_CLASS = 100
HEATMAP_BIAS = -4.59512
SIZE_BIAS = math.log(8.0)


@dataclass(frozen=True)
class DenseConfig:
    classes: int = len(DETECTION_CLASSES)
    stem_channels: int = 48
    stage_channels: tuple[int, int, int] = (96, 160, 256)
    residual_depth: int = 2
    fused_channels: int = 64
    stride: int = STRIDE

    @property
    def name(self) -> str:
        return "dense-aircraft" if self.classes == 1 else "dense"


class DenseEncoder(nn.Module):
    """The v0.2 residual tower, predicting from the stride-4 fused map.

    Stride 32 exists only as the top of the pyramid. No head reads it.
    """

    def __init__(self, config: DenseConfig) -> None:
        super().__init__()
        stem = config.stem_channels
        c3, c4, c5 = config.stage_channels
        self.stride2 = ConvNorm(3, stem, stride=2)
        self.stride4 = ConvNorm(stem, stem, stride=2)
        self.stride8 = Stage(stem, c3, config.residual_depth)
        self.stride16 = Stage(c3, c4, config.residual_depth)
        self.stride32 = Stage(c4, c5, config.residual_depth)
        self.pyramid = FeaturePyramid((stem, c3, c4, c5), config.fused_channels)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        level4 = self.stride4(self.stride2(images))
        level8 = self.stride8(level4)
        level16 = self.stride16(level8)
        level32 = self.stride32(level16)
        fused4, fused8, fused16, fused32 = self.pyramid((level4, level8, level16, level32))
        return {"stride4": fused4, "stride8": fused8, "stride16": fused16, "stride32": fused32}


class PredictionHead(nn.Module):
    def __init__(self, channels: int, outputs: int, bias: float) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm = nn.GroupNorm(8, channels)
        self.act = nn.SiLU()
        self.out = nn.Conv2d(channels, outputs, 1)
        nn.init.normal_(self.out.weight, std=0.001)
        nn.init.constant_(self.out.bias, bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.out(self.act(self.norm(self.conv(features))))


class DenseAirportVision(nn.Module):
    """Class heatmaps, per-class offsets, and per-class log sizes at stride 4."""

    def __init__(self, config: DenseConfig | None = None) -> None:
        super().__init__()
        self.config = config or DenseConfig()
        self.encoder = DenseEncoder(self.config)
        fused = self.config.fused_channels
        classes = self.config.classes
        self.heatmap = PredictionHead(fused, classes, HEATMAP_BIAS)
        self.offset = PredictionHead(fused, classes * 2, 0.0)
        self.size = PredictionHead(fused, classes * 2, SIZE_BIAS)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if int(images.shape[-1]) % 32 or int(images.shape[-2]) % 32:
            raise ValueError("Dense input height and width must be multiples of 32.")
        features = self.encoder(images)
        return {
            "version": "0.5.0",
            "variant": self.config.name,
            "heatmap": self.heatmap(features["stride4"]),
            "offset": self.offset(features["stride4"]),
            "size": self.size(features["stride4"]),
            "features": features,
        }


def gaussian_radius(height: float, width: float, min_overlap: float = 0.7) -> float:
    """CornerNet radius for a box of ``height`` by ``width`` in feature pixels."""
    if height <= 0 or width <= 0:
        return 0.0

    def root(a: float, b: float, c: float) -> float:
        disc = b * b - 4 * a * c
        if disc <= 0 or a == 0:
            return 0.0
        return (b + math.sqrt(disc)) / (2 * a)

    r1 = root(1.0, height + width, width * height * (1 - min_overlap) / (1 + min_overlap))
    r2 = root(4.0, 2 * (height + width), (1 - min_overlap) * width * height)
    r3 = root(4 * min_overlap, -2 * min_overlap * (height + width), (min_overlap - 1) * width * height)
    finite = [value for value in (r1, r2, r3) if value > 0]
    return min(finite) if finite else 0.0


def _paint(heatmap: torch.Tensor, class_index: int, iy: int, ix: int, radius: int) -> None:
    diameter = radius * 2 + 1
    sigma = diameter / 6.0
    ys = torch.arange(diameter, device=heatmap.device, dtype=heatmap.dtype)
    xs = torch.arange(diameter, device=heatmap.device, dtype=heatmap.dtype)
    gy = (ys[:, None] - radius).pow(2)
    gx = (xs[None, :] - radius).pow(2)
    stamp = torch.exp(-(gx + gy) / (2 * sigma * sigma))
    height, width = int(heatmap.shape[-2]), int(heatmap.shape[-1])
    top = max(0, iy - radius)
    left = max(0, ix - radius)
    bottom = min(height, iy + radius + 1)
    right = min(width, ix + radius + 1)
    stamp = stamp[top - (iy - radius) : top - (iy - radius) + (bottom - top), left - (ix - radius) : left - (ix - radius) + (right - left)]
    region = heatmap[class_index, top:bottom, left:right]
    region.copy_(torch.maximum(region, stamp))


@dataclass
class DenseTargets:
    heatmap: torch.Tensor
    offset: torch.Tensor
    log_size: torch.Tensor
    positive: torch.Tensor
    class_weight: torch.Tensor
    ignore: torch.Tensor
    collisions: int
    below_cell: int
    placed: int
    skipped: int


def encode_targets(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    ignore_boxes: torch.Tensor,
    supervised: torch.Tensor,
    *,
    classes: int,
    height: int,
    width: int,
    stride: int = STRIDE,
    min_radius: int = MIN_RADIUS,
) -> DenseTargets:
    """Paint one Gaussian per object and store regression at its center cell.

    Same-class centers that fall in one cell keep the smaller box. Different
    classes keep their own offset and size, so they do not overwrite each
    other. A verified center is painted even when it lies in an ignore box.
    Ignore cells suppress background loss only. Unknown classes are not
    background: their heatmap weight stays zero.
    """
    if stride <= 0 or height % stride or width % stride:
        raise ValueError("The image size must be a positive multiple of the stride.")
    feature_h = height // stride
    feature_w = width // stride
    device = boxes.device
    heatmap = torch.zeros((classes, feature_h, feature_w), device=device)
    offset = torch.zeros((classes, 2, feature_h, feature_w), device=device)
    log_size = torch.zeros((classes, 2, feature_h, feature_w), device=device)
    positive = torch.zeros((classes, feature_h, feature_w), dtype=torch.bool, device=device)
    ignore = torch.zeros((feature_h, feature_w), dtype=torch.bool, device=device)
    if ignore_boxes.numel():
        ys = (torch.arange(feature_h, device=device) + 0.5) * stride
        xs = (torch.arange(feature_w, device=device) + 0.5) * stride
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        for box in ignore_boxes:
            ignore |= (grid_x >= box[0]) & (grid_x <= box[2]) & (grid_y >= box[1]) & (grid_y <= box[3])
    collisions = 0
    below_cell = 0
    placed = 0
    skipped = 0
    claimed: dict[tuple[int, int, int], tuple[float, float, float, float, int, int]] = {}
    for index in range(int(boxes.shape[0])):
        label = int(labels[index])
        if label < 0 or label >= classes or not bool(supervised[label]):
            skipped += 1
            continue
        x1, y1, x2, y2 = (float(value) for value in boxes[index])
        box_w = x2 - x1
        box_h = y2 - y1
        if box_w <= 0 or box_h <= 0:
            skipped += 1
            continue
        if box_w < stride or box_h < stride:
            below_cell += 1
        fx = ((x1 + x2) * 0.5) / stride
        fy = ((y1 + y2) * 0.5) / stride
        ix = int(math.floor(fx))
        iy = int(math.floor(fy))
        if ix < 0 or iy < 0 or ix >= feature_w or iy >= feature_h:
            skipped += 1
            continue
        area = box_w * box_h
        key = (label, iy, ix)
        previous = claimed.get(key)
        if previous is not None and previous[0] <= area:
            collisions += 1
            continue
        if previous is not None:
            collisions += 1
        claimed[key] = (area, fx - ix, fy - iy, box_w, box_h, label)
    for (label, iy, ix), (area, dx, dy, box_w, box_h, _label) in claimed.items():
        del area
        offset[label, 0, iy, ix] = dx
        offset[label, 1, iy, ix] = dy
        log_size[label, 0, iy, ix] = math.log(max(box_w / stride, 1.0e-3))
        log_size[label, 1, iy, ix] = math.log(max(box_h / stride, 1.0e-3))
        positive[label, iy, ix] = True
        radius = max(min_radius, int(gaussian_radius(math.ceil(box_h / stride), math.ceil(box_w / stride))))
        _paint(heatmap, label, iy, ix, radius)
        heatmap[label, iy, ix] = 1.0
        placed += 1
    return DenseTargets(
        heatmap=heatmap,
        offset=offset,
        log_size=log_size,
        positive=positive,
        class_weight=supervised.to(device=device, dtype=torch.bool),
        ignore=ignore,
        collisions=collisions,
        below_cell=below_cell,
        placed=placed,
        skipped=skipped,
    )


def dense_loss(outputs: dict[str, torch.Tensor], targets: list[DenseTargets]) -> dict[str, torch.Tensor]:
    """Modified focal loss plus L1 offset and log-size losses.

    Regression is divided by the number of placed centers. Unknown classes
    contribute no term. Ignore cells contribute no negative term. A verified
    center inside an ignore box remains a positive.
    """
    logits = outputs["heatmap"].float()
    batch, classes, height, width = logits.shape
    if len(targets) != batch:
        raise ValueError("Each image needs one dense target.")
    heatmap = torch.stack([item.heatmap for item in targets]).to(logits.device)
    offset_t = torch.stack([item.offset for item in targets]).to(logits.device)
    size_t = torch.stack([item.log_size for item in targets]).to(logits.device)
    positive = torch.stack([item.positive for item in targets]).to(logits.device)
    class_weight = torch.stack([item.class_weight for item in targets]).to(logits.device)
    ignore = torch.stack([item.ignore for item in targets]).to(logits.device)
    prediction = logits.sigmoid().clamp(1.0e-4, 1.0 - 1.0e-4)
    supervised = class_weight[:, :, None, None]
    positive = positive & supervised
    negative = supervised & ~ignore[:, None, :, :] & ~positive
    positive_loss = torch.log(prediction) * (1.0 - prediction).pow(2) * positive
    negative_loss = torch.log(1.0 - prediction) * prediction.pow(2) * (1.0 - heatmap).pow(4) * negative
    count = positive.sum().clamp(min=1).to(prediction.dtype)
    heatmap_loss = -(positive_loss.sum() + negative_loss.sum()) / count
    offset = outputs["offset"].float().view(batch, classes, 2, height, width)
    size = outputs["size"].float().view(batch, classes, 2, height, width)
    offset_loss = (offset - offset_t).abs().sum(dim=2)
    size_loss = (size - size_t).abs().sum(dim=2)
    offset_loss = offset_loss[positive].sum() / count
    size_loss = size_loss[positive].sum() / count
    total = heatmap_loss + offset_loss + size_loss
    return {
        "total": total,
        "heatmap": heatmap_loss.detach(),
        "offset": offset_loss.detach(),
        "size": size_loss.detach(),
        "positives": positive.sum().detach(),
    }


def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = torch.argsort(scores, descending=True)
    keep: list[int] = []
    while int(order.numel()):
        current = int(order[0])
        keep.append(current)
        if int(order.numel()) == 1:
            break
        overlap = box_iou(boxes[current : current + 1], boxes[order[1:]])[0]
        order = order[1:][overlap <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_dense(
    outputs: dict[str, torch.Tensor],
    image_size: tuple[int, int],
    *,
    stride: int = STRIDE,
    score_threshold: float = SCORE_THRESHOLD,
    nms_iou: float = NMS_IOU,
    max_detections: int = MAX_DETECTIONS,
    topk_per_class: int = TOPK_PER_CLASS,
) -> list[torch.Tensor]:
    """Local heatmap maxima, then class-wise NMS. Flat low scores emit nothing."""
    probability = outputs["heatmap"].float().sigmoid()
    batch, classes, height, width = probability.shape
    pooled = F.max_pool2d(probability, kernel_size=3, stride=1, padding=1)
    offset = outputs["offset"].float().view(batch, classes, 2, height, width)
    size = outputs["size"].float().view(batch, classes, 2, height, width)
    image_h, image_w = image_size
    decoded: list[torch.Tensor] = []
    for image in range(batch):
        boxes: list[torch.Tensor] = []
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        for class_index in range(classes):
            peaks = (probability[image, class_index] >= pooled[image, class_index]) & (
                probability[image, class_index] >= score_threshold
            )
            ys, xs = torch.where(peaks)
            if int(ys.numel()) == 0:
                continue
            values = probability[image, class_index, ys, xs]
            if int(values.numel()) > topk_per_class:
                chosen = torch.topk(values, topk_per_class).indices
                ys, xs, values = ys[chosen], xs[chosen], values[chosen]
            ox = offset[image, class_index, 0, ys, xs]
            oy = offset[image, class_index, 1, ys, xs]
            sw = size[image, class_index, 0, ys, xs].exp()
            sh = size[image, class_index, 1, ys, xs].exp()
            cx = (xs.to(ox.dtype) + ox) * stride
            cy = (ys.to(oy.dtype) + oy) * stride
            box_w = sw * stride
            box_h = sh * stride
            box = torch.stack((cx - box_w * 0.5, cy - box_h * 0.5, cx + box_w * 0.5, cy + box_h * 0.5), dim=-1)
            box[:, 0::2] = box[:, 0::2].clamp(0, image_w)
            box[:, 1::2] = box[:, 1::2].clamp(0, image_h)
            keep = _nms(box, values, nms_iou)
            boxes.append(box[keep])
            scores.append(values[keep])
            labels.append(torch.full((int(keep.numel()),), class_index, device=probability.device, dtype=torch.long))
        if not boxes:
            decoded.append(torch.zeros((0, 6), device=probability.device))
            continue
        packed = torch.cat(
            (
                torch.cat(boxes),
                torch.cat(scores)[:, None],
                torch.cat(labels).to(torch.float32)[:, None],
            ),
            dim=-1,
        )
        if int(packed.shape[0]) > max_detections:
            packed = packed[torch.topk(packed[:, 4], max_detections).indices]
        decoded.append(packed)
    return decoded


def targets_from_sample(target: dict, *, classes: int, height: int, width: int) -> DenseTargets:
    return encode_targets(
        target["boxes"],
        target["labels"],
        target["ignore_boxes"],
        target["supervised"],
        classes=classes,
        height=height,
        width=width,
    )


def oracle_outputs(encoded: DenseTargets) -> dict[str, torch.Tensor]:
    """Network tensors that decode back to the encoded centers and sizes."""
    peak = encoded.heatmap.clamp(1.0e-4, 1.0 - 1.0e-4)
    logits = torch.log(peak / (1.0 - peak))
    return {
        "heatmap": logits.unsqueeze(0),
        "offset": encoded.offset.flatten(0, 1).unsqueeze(0),
        "size": encoded.log_size.flatten(0, 1).unsqueeze(0),
    }


def component_counts(model: DenseAirportVision) -> dict[str, int]:
    buckets = {"encoder": 0, "pyramid": 0, "heatmap": 0, "offset": 0, "size": 0, "other": 0}
    for name, parameter in model.named_parameters():
        count = int(parameter.numel())
        if name.startswith("encoder.pyramid"):
            buckets["pyramid"] += count
        elif name.startswith("encoder."):
            buckets["encoder"] += count
        elif name.startswith("heatmap."):
            buckets["heatmap"] += count
        elif name.startswith("offset."):
            buckets["offset"] += count
        elif name.startswith("size."):
            buckets["size"] += count
        else:
            buckets["other"] += count
    return buckets
