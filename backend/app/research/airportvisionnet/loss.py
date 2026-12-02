"""Task losses for AirportVisionNet.

Detection uses focal classification, GIoU localization, and binary objectness.
Segmentation uses ignore-masked cross-entropy. Both are established losses.
The airport-specific rule is the mask: a missing task, a class the source does
not annotate, and an ignored pixel add nothing.

L = m_det * L_det + m_seg * L_seg
L_det = (L_cls + L_box + L_obj) / max(1, N_pos) when any detection sample is present
L_seg = sum_valid CE / max(1, N_valid)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.targets import assign_level
from app.research.unified import IGNORE_INDEX


@dataclass
class LossRecord:
    total: torch.Tensor
    detection: torch.Tensor
    segmentation: torch.Tensor
    classification: torch.Tensor
    localization: torch.Tensor
    objectness: torch.Tensor
    positives: int
    supervised_pixels: int


def focal_binary(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25) -> torch.Tensor:
    probability = logits.sigmoid()
    entropy = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probability_t = probability * target + (1.0 - probability) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return alpha_t * (1.0 - probability_t).pow(gamma) * entropy


def giou_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Standard generalized IoU on xyxy boxes. Returns one value per box."""
    left = torch.maximum(prediction[..., 0], target[..., 0])
    top = torch.maximum(prediction[..., 1], target[..., 1])
    right = torch.minimum(prediction[..., 2], target[..., 2])
    bottom = torch.minimum(prediction[..., 3], target[..., 3])
    intersection = (right - left).clamp(min=0) * (bottom - top).clamp(min=0)
    area_prediction = (prediction[..., 2] - prediction[..., 0]).clamp(min=0) * (prediction[..., 3] - prediction[..., 1]).clamp(min=0)
    area_target = (target[..., 2] - target[..., 0]).clamp(min=0) * (target[..., 3] - target[..., 1]).clamp(min=0)
    union = area_prediction + area_target - intersection
    iou = intersection / union.clamp(min=1e-6)
    enclose_left = torch.minimum(prediction[..., 0], target[..., 0])
    enclose_top = torch.minimum(prediction[..., 1], target[..., 1])
    enclose_right = torch.maximum(prediction[..., 2], target[..., 2])
    enclose_bottom = torch.maximum(prediction[..., 3], target[..., 3])
    enclose = (enclose_right - enclose_left).clamp(min=0) * (enclose_bottom - enclose_top).clamp(min=0)
    return 1.0 - (iou - (enclose - union) / enclose.clamp(min=1e-6))


def decode_ltrb(prediction: torch.Tensor, stride: int) -> torch.Tensor:
    """Convert one level's positive ltrb distances into xyxy pixels."""
    _batch, _channels, height, width = prediction.shape
    device = prediction.device
    ys = (torch.arange(height, device=device) + 0.5) * stride
    xs = (torch.arange(width, device=device) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    left = grid_x - prediction[:, 0] * stride
    top = grid_y - prediction[:, 1] * stride
    right = grid_x + prediction[:, 2] * stride
    bottom = grid_y + prediction[:, 3] * stride
    return torch.stack((left, top, right, bottom), dim=1)


def downsample_mask(mask: torch.Tensor, stride: int, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """Keep a coarse cell only when every pixel in the block has the same supervised class."""
    _batch, height, width = mask.shape
    cells_y = height // stride
    cells_x = width // stride
    blocks = mask[:, : cells_y * stride, : cells_x * stride].reshape(_batch, cells_y, stride, cells_x, stride)
    flat = blocks.permute(0, 1, 3, 2, 4).reshape(_batch, cells_y, cells_x, stride * stride)
    first = flat[..., 0]
    uniform = (flat == first.unsqueeze(-1)).all(dim=-1)
    supervised = uniform & (first != ignore_index)
    output = torch.full((mask.shape[0], cells_y, cells_x), ignore_index, dtype=mask.dtype, device=mask.device)
    output[supervised] = first[supervised]
    return output


def airportvision_loss(
    outputs: dict[str, object],
    samples: list[dict[str, torch.Tensor | bool]],
    ignore_index: int = IGNORE_INDEX,
    box_l1: float = 0.0,
) -> LossRecord:
    detection = outputs["detection"]
    strides = outputs["strides"]
    if not isinstance(detection, list) or not isinstance(strides, tuple):
        raise ValueError("The detection output is missing.")
    device = detection[0]["box"].device
    zero = detection[0]["box"].sum() * 0.0
    classification = zero
    localization = zero
    objectness = zero
    positives = 0
    detection_samples = 0
    for batch_index, sample in enumerate(samples):
        if not sample.get("detection"):
            continue
        detection_samples += 1
        boxes = sample["boxes"]
        labels = sample["labels"]
        ignored = sample["ignore_boxes"]
        supervised = sample["supervised"]
        assert isinstance(boxes, torch.Tensor)
        assert isinstance(labels, torch.Tensor)
        assert isinstance(ignored, torch.Tensor)
        assert isinstance(supervised, torch.Tensor)
        for level, stride in zip(detection, strides, strict=True):
            level_box = level["box"][batch_index]
            _channels, height, width = level_box.shape
            target = assign_level(height, width, stride, boxes, labels, ignored, supervised, device)
            positives += target.positives
            logits = level["logits"][batch_index].permute(1, 2, 0)
            class_target = torch.zeros_like(logits)
            positive = target.class_index >= 0
            if bool(positive.any()):
                class_target[positive, target.class_index[positive]] = 1.0
            selected = focal_binary(logits, class_target)[target.class_weights]
            classification = classification + (selected.sum() if selected.numel() else zero)
            objectness_logits = level["objectness"][batch_index, 0]
            objectness_loss = nn.functional.binary_cross_entropy_with_logits(
                objectness_logits, target.objectness, reduction="none"
            )
            objectness = objectness + (objectness_loss * target.objectness_weights).sum()
            if target.positives:
                decoded = decode_ltrb(level["box"][batch_index : batch_index + 1], stride)[0].permute(1, 2, 0)
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=device) + 0.5) * stride,
                    (torch.arange(width, device=device) + 0.5) * stride,
                    indexing="ij",
                )
                target_box = torch.stack(
                    (
                        grid_x - target.box[..., 0] * stride,
                        grid_y - target.box[..., 1] * stride,
                        grid_x + target.box[..., 2] * stride,
                        grid_y + target.box[..., 3] * stride,
                    ),
                    dim=-1,
                )
                localization = localization + giou_loss(decoded[positive], target_box[positive]).sum()
                if box_l1:
                    predicted_ltrb = level["box"][batch_index].permute(1, 2, 0)
                    localization = localization + box_l1 * nn.functional.smooth_l1_loss(
                        predicted_ltrb[positive], target.box[positive], reduction="sum"
                    )
    normalizer = max(positives, 1)
    if detection_samples == 0:
        detection_loss = zero
        classification = zero
        localization = zero
        objectness = zero
    else:
        detection_loss = (classification + localization + objectness) / normalizer
    segmentation_logits = outputs["segmentation"]
    assert isinstance(segmentation_logits, torch.Tensor)
    pixel_losses = []
    supervised_pixels = 0
    segmentation_on = False
    for batch_index, sample in enumerate(samples):
        if not sample.get("segmentation"):
            continue
        segmentation_on = True
        mask = sample["mask"]
        assert isinstance(mask, torch.Tensor)
        coarse = downsample_mask(mask.unsqueeze(0), int(outputs["segmentation_stride"]), ignore_index)[0]
        valid = coarse != ignore_index
        supervised_pixels += int(valid.sum())
        if bool(valid.any()):
            per_pixel = nn.functional.cross_entropy(
                segmentation_logits[batch_index : batch_index + 1],
                coarse.unsqueeze(0).long(),
                ignore_index=ignore_index,
                reduction="none",
            )[0]
            pixel_losses.append(per_pixel[valid].sum())
    if segmentation_on and pixel_losses:
        segmentation_loss = torch.stack(pixel_losses).sum() / max(supervised_pixels, 1)
    elif segmentation_on:
        segmentation_loss = segmentation_logits.sum() * 0.0
    else:
        segmentation_loss = segmentation_logits.sum() * 0.0
    detection_flag = 1.0 if detection_samples else 0.0
    segmentation_flag = 1.0 if segmentation_on and supervised_pixels else 0.0
    total = detection_loss * detection_flag + segmentation_loss * segmentation_flag
    return LossRecord(
        total=total,
        detection=detection_loss.detach(),
        segmentation=segmentation_loss.detach(),
        classification=(classification / normalizer).detach() if detection_samples else classification.detach(),
        localization=(localization / normalizer).detach() if detection_samples else localization.detach(),
        objectness=(objectness / normalizer).detach() if detection_samples else objectness.detach(),
        positives=positives,
        supervised_pixels=supervised_pixels,
    )
