"""Future multi-task objective. This module does not train.

``L_total = λ_det L_det + λ_seg L_seg + λ_temp L_temp + λ_aux L_aux``

A task that is absent contributes nothing and does not invent targets.
Active terms keep the normalization already applied inside each task loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.segmentation import segmentation_loss


@dataclass(frozen=True)
class TaskWeights:
    detection: float = 1.0
    segmentation: float = 1.0
    temporal: float = 0.0
    auxiliary: float = 1.0


@dataclass(frozen=True)
class TaskAvailability:
    detection: bool = False
    segmentation: bool = False
    temporal: bool = False


def detector_only_weights() -> TaskWeights:
    return TaskWeights(detection=1.0, segmentation=0.0, temporal=0.0, auxiliary=1.0)


def temporal_consistency(
    current: list[torch.Tensor] | None,
    previous: list[torch.Tensor] | None,
    valid: bool,
    flows: list[torch.Tensor | None] | None = None,
    valid_mask: list[torch.Tensor | None] | None = None,
    confidence: list[torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """Masked motion-aligned temporal term.

    A single RGB image has ``valid=False`` and contributes a connected zero.
    Without a flow field the term is also zero: unaligned features are not
    treated as a penalty for legitimate object motion. ``flows`` are forward
    displacements. Sampling ``previous`` at ``current - forward`` is exact for
    a pure translation and only a small-motion approximation otherwise.
    """
    from app.research.airportvisionnet.v1.temporal import warp_features

    anchor = current[0] if current else (previous[0] if previous else None)
    if anchor is None:
        raise ValueError("Temporal consistency needs at least one feature tensor to anchor the graph.")
    if not valid or previous is None or current is None or flows is None:
        return anchor.float().sum() * 0.0
    if len(current) != len(previous) or len(flows) != len(current):
        raise ValueError("Temporal consistency compares one previous map and one flow per level.")
    total = anchor.float().sum() * 0.0
    used = 0
    for index, (left, right, flow) in enumerate(zip(current, previous, flows, strict=True)):
        if flow is None or left.shape != right.shape:
            continue
        aligned = warp_features(right.detach(), flow)
        residual = (left.float() - aligned.float()).abs()
        mask = torch.ones(left.shape[0], 1, left.shape[-2], left.shape[-1], dtype=torch.float32, device=left.device)
        if valid_mask is not None and valid_mask[index] is not None:
            region = valid_mask[index]
            assert region is not None
            mask = mask * region.float().view(left.shape[0], 1, *left.shape[-2:])
        if confidence is not None and confidence[index] is not None:
            weight = confidence[index]
            assert weight is not None
            mask = mask * weight.float().view(left.shape[0], 1, *left.shape[-2:]).clamp(0.0, 1.0)
        if float(mask.sum()) <= 0.0:
            continue
        total = total + (residual * mask).sum() / mask.sum().clamp(min=1.0)
        used += 1
    if used == 0:
        return anchor.float().sum() * 0.0
    return total / used


def multitask_loss(
    *,
    availability: TaskAvailability,
    weights: TaskWeights,
    detection_outputs: dict | None = None,
    detection_targets: list | None = None,
    detection_config=None,
    segmentation_outputs: dict | None = None,
    segmentation_target: torch.Tensor | None = None,
    current_features: list[torch.Tensor] | None = None,
    previous_features: list[torch.Tensor] | None = None,
    temporal_flows: list[torch.Tensor | None] | None = None,
    temporal_valid_mask: list[torch.Tensor | None] | None = None,
    temporal_confidence: list[torch.Tensor | None] | None = None,
    auxiliary: torch.Tensor | None = None,
) -> dict[str, torch.Tensor | int]:
    """Sum the available tasks. Missing supervision is not filled with fake boxes or masks."""
    terms: list[torch.Tensor] = []
    report: dict[str, torch.Tensor | int] = {"active_tasks": 0}
    if availability.detection:
        if detection_outputs is None or detection_targets is None or detection_config is None:
            raise ValueError("Detection is marked available but no detection batch was provided.")
        detected = detection_loss(detection_outputs, detection_targets, detection_config)
        terms.append(weights.detection * detected["total"])
        report["detection"] = detected["total"].detach()
        report["classification"] = detected["classification"]
        report["classification_positive"] = detected["classification_positive"]
        report["classification_negative"] = detected["classification_negative"]
        report["positives"] = detected["positives"]
        report["negatives"] = detected["negatives"]
        report["localization"] = detected["localization"]
        report["distribution"] = detected["distribution"]
        report["reference"] = detected["reference"]
        for key, value in detected.items():
            if key in {"positive_iou_sum", "quality_target_sum", "offset_abs_sum", "saturated_sides"} or str(key).startswith(
                "positive_iou_class_"
            ):
                report[key] = value.detach() if isinstance(value, torch.Tensor) else value
        report["active_tasks"] = int(report["active_tasks"]) + 1
    if availability.segmentation:
        if segmentation_outputs is None or segmentation_target is None:
            raise ValueError("Segmentation is marked available but no mask was provided.")
        segmented = segmentation_loss(segmentation_outputs, segmentation_target, supervise=True)
        terms.append(weights.segmentation * segmented["total"])
        report["segmentation"] = segmented["total"].detach()
        report["valid_pixels"] = segmented["valid_pixels"]
        report["active_tasks"] = int(report["active_tasks"]) + 1
    if availability.temporal:
        if weights.temporal != 0.0:
            temporal = temporal_consistency(
                current_features,
                previous_features,
                previous_features is not None and temporal_flows is not None,
                temporal_flows,
                temporal_valid_mask,
                temporal_confidence,
            )
            terms.append(weights.temporal * temporal)
            report["temporal"] = temporal.detach()
            report["active_tasks"] = int(report["active_tasks"]) + 1
    if auxiliary is not None and weights.auxiliary != 0.0:
        terms.append(weights.auxiliary * auxiliary)
        report["auxiliary"] = auxiliary.detach()
    if not terms:
        anchor = None
        if detection_outputs is not None:
            anchor = detection_outputs["cls_logits"][0]
        elif segmentation_outputs is not None and isinstance(segmentation_outputs.get("logits"), torch.Tensor):
            anchor = segmentation_outputs["logits"]
        elif current_features:
            anchor = current_features[0]
        if anchor is None:
            raise ValueError("A multi-task loss with no active task still needs one tensor to anchor a zero.")
        total = anchor.float().sum() * 0.0
    else:
        total = terms[0]
        for term in terms[1:]:
            total = total + term
    report["total"] = total
    return report
