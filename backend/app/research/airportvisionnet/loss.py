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

from app.research.airportvisionnet.decode import _level_boxes
from app.research.airportvisionnet.targets import assign_level, center_match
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
    main: torch.Tensor | None = None
    auxiliary: torch.Tensor | None = None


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


def cap_overlap_term(overlap: torch.Tensor, parameter: torch.Tensor) -> torch.Tensor:
    """Shrink an overlap term until its detached value is at most the parameter loss.

    A smaller overlap term is returned unchanged. The scale is detached, so the
    gradient direction of the overlap term stays and its magnitude cannot exceed
    the parameter term.
    """
    cap = parameter.detach().abs().clamp(min=1.0e-6)
    return overlap * (cap / overlap.detach().abs().clamp(min=cap))


def airportvision_loss(
    outputs: dict[str, object],
    samples: list[dict[str, torch.Tensor | bool]],
    ignore_index: int = IGNORE_INDEX,
    box_l1: float = 0.0,
    class_prior: float = 0.0,
    objectness_tail: float = 0.0,
    objectness_tail_threshold: float = 0.05,
    ignore_objectness_prior: float = 0.0,
    ignore_prior_form: str = "logit",
    center_assignment: str = "global",
    extra_slot_negatives: bool = False,
    balance_giou: bool = False,
    stop_giou_trunk: bool = False,
) -> LossRecord:
    detection = outputs["detection"]
    strides = outputs["strides"]
    if not isinstance(detection, list) or not isinstance(strides, tuple):
        raise ValueError("The detection output is missing.")
    device = detection[0]["box"].device
    zero = detection[0]["box"].sum() * 0.0
    classification = zero
    localization = zero
    giou_localization = zero
    parameter_localization = zero
    objectness = zero
    prior_terms: list[torch.Tensor] = []
    tail_terms: list[torch.Tensor] = []
    ignore_terms: list[torch.Tensor] = []
    positives = 0
    encoding = str(outputs.get("box_encoding", "ltrb"))
    if center_assignment not in {"global", "greedy"}:
        raise ValueError(f"Unknown center assignment {center_assignment}.")
    shapes = tuple(
        (int(stride), int(level["box"].shape[-2]), int(level["box"].shape[-1]))
        for level, stride in zip(detection, strides, strict=True)
    )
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
        prediction_slots = int(outputs.get("prediction_slots", 1))
        if prediction_slots > 1 and center_assignment != "global":
            raise ValueError("Extra prediction slots require global center assignment.")
        match = None
        if encoding == "center" and center_assignment == "global" and boxes.numel():
            match = center_match(
                boxes,
                shapes,
                max_offset=float(outputs.get("center_offset_limit", 0.5)),
                slots=prediction_slots,
            )
        claim_maps = [None] if match is None else [match.claims, *match.extra_claims]
        for level, stride in zip(detection, strides, strict=True):
            raw_box = level["box"][batch_index]
            if stop_giou_trunk:
                if "box_stopped" not in level:
                    raise KeyError("stop_giou_trunk requires box_stopped on each detection level.")
                raw_stopped = level["box_stopped"][batch_index]
            else:
                raw_stopped = raw_box
            raw_objectness = level["objectness"][batch_index]
            raw_logits = level["logits"][batch_index]
            raw_head = level["objectness_head"][batch_index] if "objectness_head" in level else raw_objectness
            if raw_box.ndim == 3:
                packed = [(raw_box, raw_stopped, raw_objectness[0], raw_logits, raw_head[0])]
            else:
                packed = [
                    (raw_box[slot], raw_stopped[slot], raw_objectness[slot], raw_logits[slot], raw_head[slot])
                    for slot in range(raw_box.shape[0])
                ]
            for slot_index, (level_box, stopped_box, objectness_logits, logits_nchw, head_logits) in enumerate(packed):
                _channels, height, width = level_box.shape
                claims = None if match is None else claim_maps[slot_index].get(int(stride), ())
                # Slot 0 keeps the single-slot negative mask. Another slot supervises
                # only the box it was given, so its empty cells do not add a second
                # background loss through the shared trunk.
                target = assign_level(
                    height,
                    width,
                    stride,
                    boxes,
                    labels,
                    ignored,
                    supervised,
                    device,
                    encoding,
                    claims=claims,
                )
                quarantine_mask = target.objectness_weights == 0
                if slot_index > 0 and not extra_slot_negatives:
                    positive_cells = target.objectness > 0
                    target.objectness_weights = positive_cells.to(dtype=target.objectness_weights.dtype)
                    target.class_weights = target.class_weights * positive_cells.unsqueeze(-1)
                positives += target.positives
                logits = logits_nchw.permute(1, 2, 0)
                class_target = torch.zeros_like(logits)
                positive = target.class_index >= 0
                if bool(positive.any()):
                    class_target[positive, target.class_index[positive]] = 1.0
                selected = focal_binary(logits, class_target)[target.class_weights]
                classification = classification + (selected.sum() if selected.numel() else zero)
                if class_prior and bool(target.prior_weights.any()):
                    inactive = target.prior_weights
                    prior_terms.append(
                        nn.functional.mse_loss(logits[inactive], torch.full_like(logits[inactive], -4.0), reduction="mean")
                    )
                objectness_loss = nn.functional.binary_cross_entropy_with_logits(
                    objectness_logits, target.objectness, reduction="none"
                )
                objectness = objectness + (objectness_loss * target.objectness_weights).sum()
                if objectness_tail:
                    probability = objectness_logits.sigmoid()
                    valid_negative = (target.objectness_weights > 0) & (target.objectness == 0)
                    tail = valid_negative & (probability > objectness_tail_threshold)
                    if bool(tail.any()):
                        excess = (probability[tail] - objectness_tail_threshold).clamp(min=0)
                        tail_terms.append(excess.square().mean())
                if ignore_objectness_prior:
                    quarantined = quarantine_mask
                    if bool(quarantined.any()):
                        # Prefer the objectness conv evaluated on detached features.
                        if ignore_prior_form == "probability":
                            excess = (head_logits.sigmoid() - objectness_tail_threshold).clamp(min=0)
                            ignore_terms.append(excess.square().mean())
                        elif ignore_prior_form == "logit":
                            ignore_terms.append(
                                nn.functional.mse_loss(
                                    head_logits[quarantined],
                                    torch.full_like(head_logits[quarantined], -4.0),
                                    reduction="mean",
                                )
                            )
                        else:
                            raise ValueError(f"Unknown ignore prior form {ignore_prior_form}.")
                if target.positives:
                    overlap_box = stopped_box if stop_giou_trunk else level_box
                    decoded = _level_boxes(overlap_box.unsqueeze(0), stride, encoding)[0].permute(1, 2, 0)
                    grid_y, grid_x = torch.meshgrid(
                        (torch.arange(height, device=device) + 0.5) * stride,
                        (torch.arange(width, device=device) + 0.5) * stride,
                        indexing="ij",
                    )
                    if encoding == "center":
                        center_x = grid_x + target.box[..., 0] * stride
                        center_y = grid_y + target.box[..., 1] * stride
                        target_box = torch.stack(
                            (
                                center_x - target.box[..., 2] * stride * 0.5,
                                center_y - target.box[..., 3] * stride * 0.5,
                                center_x + target.box[..., 2] * stride * 0.5,
                                center_y + target.box[..., 3] * stride * 0.5,
                            ),
                            dim=-1,
                        )
                    else:
                        target_box = torch.stack(
                            (
                                grid_x - target.box[..., 0] * stride,
                                grid_y - target.box[..., 1] * stride,
                                grid_x + target.box[..., 2] * stride,
                                grid_y + target.box[..., 3] * stride,
                            ),
                            dim=-1,
                        )
                    giou_localization = giou_localization + giou_loss(decoded[positive], target_box[positive]).sum()
                    # GIoU is flat in the center offset while a prediction strictly contains its
                    # target. Center encoding therefore always regresses dx, dy, width, and height.
                    parameter_l1 = max(box_l1, 1.0) if encoding == "center" else box_l1
                    if parameter_l1:
                        predicted_box = level_box.permute(1, 2, 0)
                        parameter_localization = parameter_localization + parameter_l1 * nn.functional.smooth_l1_loss(
                            predicted_box[positive], target.box[positive], reduction="sum"
                        )
    if balance_giou:
        # GIoU is O(1) per box. Smooth L1 on a stride-unit residual is much smaller,
        # so the shared trunk otherwise follows GIoU and moves center pre-activations
        # that the box head itself is not stepping. Cap GIoU at the detached
        # parameter loss; leave it unchanged when it is already the smaller term.
        giou_localization = cap_overlap_term(giou_localization, parameter_localization)
    localization = giou_localization + parameter_localization
    normalizer = max(positives, 1)
    if detection_samples == 0:
        detection_loss = zero
        classification = zero
        localization = zero
        objectness = zero
    else:
        prior_loss = torch.stack(prior_terms).mean() if prior_terms else zero
        tail_loss = torch.stack(tail_terms).mean() if tail_terms else zero
        ignore_loss = torch.stack(ignore_terms).mean() if ignore_terms else zero
        base_loss = (
            (classification + localization + objectness) / normalizer
            + class_prior * prior_loss
            + objectness_tail * tail_loss
        )
        # The logit penalty stays on its own backward so a caller can apply it
        # after clipping. The probability penalty is part of the clipped loss.
        if ignore_prior_form == "probability":
            main_loss = base_loss + ignore_objectness_prior * ignore_loss
            auxiliary = ignore_loss.detach() * 0.0
        else:
            main_loss = base_loss
            auxiliary = ignore_objectness_prior * ignore_loss
        detection_loss = main_loss + auxiliary
        classification = classification + class_prior * prior_loss * normalizer
        objectness = objectness + objectness_tail * tail_loss * normalizer + ignore_objectness_prior * ignore_loss * normalizer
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
    if detection_samples:
        main = main_loss * detection_flag + segmentation_loss * segmentation_flag
        auxiliary_loss = auxiliary * detection_flag
    else:
        main = segmentation_loss * segmentation_flag
        auxiliary_loss = detection_loss * 0.0
    total = main + auxiliary_loss
    return LossRecord(
        total=total,
        detection=detection_loss.detach(),
        segmentation=segmentation_loss.detach(),
        classification=(classification / normalizer).detach() if detection_samples else classification.detach(),
        localization=(localization / normalizer).detach() if detection_samples else localization.detach(),
        objectness=(objectness / normalizer).detach() if detection_samples else objectness.detach(),
        positives=positives,
        supervised_pixels=supervised_pixels,
        main=main,
        auxiliary=auxiliary_loss,
    )
