"""Stage construction and the batch loss used by an authorized run.

``compute_batch_loss`` reads class supervision from the batch. It does not
replace that vector with an all-classes mask. Tests call it on the toy
network. ``--execute`` is what would call it on a profile, and this package
does not pass that flag.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.adapters import EvidenceAdapter
from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.batching import validate_batch
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.multitask import MultiTaskModel, TaskRequest
from app.research.airportvisionnet.v1.objectives import TaskAvailability, TaskWeights, multitask_loss
from app.research.airportvisionnet.v1.segmentation import IGNORE_INDEX, SegmentationDecoder
from app.research.airportvisionnet.v1.temporal_runtime import MultiScaleTemporal


def amp_plan(precision: str, device: str) -> dict[str, object]:
    """Describe autocast and gradient scaling. BF16 does not use an FP16 scaler."""
    if precision == "off":
        return {"autocast": False, "dtype": None, "scaler": False}
    if precision not in {"fp16", "bf16"}:
        raise ValueError("AMP precision must be off, fp16, or bf16.")
    if not str(device).startswith("cuda"):
        raise RuntimeError(f"{precision} autocast is connected for CUDA. CPU execution stays FP32.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for mixed precision and is not available.")
    if precision == "fp16":
        return {"autocast": True, "dtype": torch.float16, "scaler": True}
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 was requested and this CUDA device does not support it. No scaler was created.")
    return {"autocast": True, "dtype": torch.bfloat16, "scaler": False}


def build_stage_model(stage: str, detector: AirportVisionNetV1, *, decoder_width: int = 32) -> torch.nn.Module:
    """Attach the modules a stage needs. Stage A stays the standalone RGB detector."""
    if stage == "A":
        return detector
    channels = int(detector.config.fused_channels)
    segmentation = SegmentationDecoder(channels, width=decoder_width, depth=1, auxiliary=False) if stage in {"B", "C", "F"} else None
    adapter = EvidenceAdapter(channels) if stage in {"D", "F"} else None
    temporal = MultiScaleTemporal(channels) if stage in {"E", "F"} else None
    if stage == "E":
        segmentation = None
        adapter = None
    return MultiTaskModel(detector, segmentation=segmentation, adapter=adapter, temporal=temporal)


def coverage_for_model(vector: torch.Tensor | None, num_classes: int) -> torch.Tensor:
    """Slice a dataset supervision vector onto the model classes. Never invent True bits."""
    if vector is None:
        raise ValueError("The batch has no class-supervision vector. Refusing to mark every class supervised.")
    if vector.ndim != 1 or vector.dtype != torch.bool:
        raise ValueError("Class supervision is a one-dimensional boolean vector.")
    if vector.numel() == num_classes:
        return vector
    if vector.numel() > num_classes and not bool(vector[num_classes:].any()):
        return vector[:num_classes]
    raise ValueError(
        f"Class supervision has length {vector.numel()} and the model has {num_classes} classes. "
        "A supervised class outside the model is not dropped silently."
    )


def compute_batch_loss(model: torch.nn.Module, batch: dict[str, object], stage: str) -> torch.Tensor:
    """Multi-task loss for one micro-batch. Missing tasks are not filled in."""
    validate_batch(batch)
    images = batch["images"]
    assert isinstance(images, torch.Tensor)
    request = _request(model, stage)
    if isinstance(model, MultiTaskModel):
        evidence = batch.get("evidence") if isinstance(batch.get("evidence"), dict) else None
        flows = batch.get("temporal_flows")
        outputs = model.forward_tasks(
            images,
            request,
            evidence=evidence if request.spatial_evidence else None,
            flows=flows if isinstance(flows, tuple) else None,
            temporal_valid=bool(batch.get("temporal_valid", False)) and request.temporal,
            timestamp=float(batch.get("timestamp") or 0.0),
            stream_id=str(batch.get("stream_id") or "train"),
        )
        detection_outputs = outputs["detections"]
        segmentation_outputs = outputs["segmentation"]
        features = outputs["fused"]
    else:
        detection_outputs = model(images)
        segmentation_outputs = None
        features = None
    availability = _batch_availability(batch, request)
    weights = _weights(stage)
    detection_targets = None
    model._assignment_reports = []  # type: ignore[attr-defined]
    if availability.detection:
        detection_targets = _detection_targets(model, batch)
    segmentation_target = _segmentation_target(batch, images) if availability.segmentation else None
    temporal_flows = batch.get("temporal_flows") if availability.temporal else None
    report = multitask_loss(
        availability=availability,
        weights=weights,
        detection_outputs=detection_outputs if availability.detection else None,
        detection_targets=detection_targets,
        detection_config=_config(model),
        segmentation_outputs=segmentation_outputs if isinstance(segmentation_outputs, dict) else None,
        segmentation_target=segmentation_target,
        current_features=list(features) if availability.temporal and isinstance(features, tuple) else None,
        previous_features=batch.get("previous_features") if availability.temporal else None,
        temporal_flows=list(temporal_flows) if isinstance(temporal_flows, (list, tuple)) else None,
        temporal_valid_mask=batch.get("temporal_valid_mask") if availability.temporal else None,
        temporal_confidence=batch.get("temporal_confidence") if availability.temporal else None,
    )
    total = report["total"]
    assert isinstance(total, torch.Tensor)
    parts = {
        key: float(value.detach()) if isinstance(value, torch.Tensor) else value
        for key, value in report.items()
        if key in {
            "classification",
            "classification_positive",
            "classification_negative",
            "localization",
            "distribution",
            "reference",
            "positives",
            "negatives",
            "positive_iou_sum",
            "quality_target_sum",
            "offset_abs_sum",
            "saturated_sides",
        }
        or key.startswith("positive_iou_class_")
    }
    if "reference" in parts:
        parts["auxiliary"] = parts["reference"]
    assignment_reports = getattr(model, "_assignment_reports", None)
    if isinstance(assignment_reports, list) and assignment_reports:
        parts["assignment_objects"] = sum(item.objects for item in assignment_reports)
        parts["assignment_placed"] = sum(item.placed for item in assignment_reports)
        parts["assignment_unmatched"] = sum(item.unmatched for item in assignment_reports)
        parts["assignment_fallback"] = sum(item.fallback_cells for item in assignment_reports)
        parts["assignment_collisions"] = sum(item.collisions for item in assignment_reports)
        width = max((len(item.positives_per_class) for item in assignment_reports), default=0)
        for class_index in range(width):
            parts[f"assignment_class_{class_index}"] = sum(
                item.positives_per_class[class_index] for item in assignment_reports if class_index < len(item.positives_per_class)
            )
        for level in range(4):
            parts[f"assignment_level_{level}"] = sum(
                item.positives_per_level[level] for item in assignment_reports if level < len(item.positives_per_level)
            )
    for key in ("zoom_attempts", "zoom_accepted", "aircraft_guard_refusals", "truncated_ignore"):
        value = batch.get(key)
        if isinstance(value, (int, float)):
            parts[key] = float(value)
    labels = batch.get("labels")
    if isinstance(labels, list):
        for class_index in range(18):
            parts[f"exposure_class_{class_index}"] = float(
                sum(1 for item in labels if isinstance(item, torch.Tensor) and bool((item.long() == class_index).any()))
            )
    model._loss_parts = parts  # type: ignore[attr-defined]
    return total


def _config(model: torch.nn.Module):
    if isinstance(model, MultiTaskModel):
        return model.detector.config
    return model.config


def _request(model: torch.nn.Module, stage: str) -> TaskRequest:
    if not isinstance(model, MultiTaskModel):
        return TaskRequest(detection=True)
    return TaskRequest(
        detection=stage in {"A", "C", "D", "F"},
        segmentation=stage in {"B", "C", "F"} and model.segmentation is not None,
        temporal=stage in {"E", "F"} and model.temporal is not None,
        spatial_evidence=stage in {"D", "F"} and model.adapter is not None,
    )


def _weights(stage: str) -> TaskWeights:
    if stage == "B":
        return TaskWeights(detection=0.0, segmentation=1.0, temporal=0.0, auxiliary=0.0)
    if stage == "E":
        return TaskWeights(detection=0.0, segmentation=0.0, temporal=1.0, auxiliary=0.0)
    if stage == "F":
        return TaskWeights(detection=1.0, segmentation=1.0, temporal=0.0, auxiliary=0.0)
    return TaskWeights(detection=1.0, segmentation=0.0, temporal=0.0, auxiliary=0.0)


def _batch_availability(batch: dict[str, object], request: TaskRequest) -> TaskAvailability:
    flags = batch.get("availability")
    detection = False
    segmentation = False
    temporal = False
    if isinstance(flags, list):
        detection = any(isinstance(flag, TaskAvailability) and flag.detection for flag in flags)
        segmentation = any(isinstance(flag, TaskAvailability) and flag.segmentation for flag in flags)
        temporal = any(isinstance(flag, TaskAvailability) and flag.temporal for flag in flags)
    return TaskAvailability(
        detection and request.detection,
        segmentation and request.segmentation,
        temporal and request.temporal and batch.get("temporal_flows") is not None,
    )


def _detection_targets(model: torch.nn.Module, batch: dict[str, object]) -> list:
    config = _config(model)
    images = batch["images"]
    assert isinstance(images, torch.Tensor)
    supervision = batch.get("class_supervision")
    targets = []
    boxes = batch["boxes"]
    labels = batch["labels"]
    ignores = batch.get("ignore_boxes")
    flags = batch["availability"]
    assert isinstance(boxes, list) and isinstance(labels, list) and isinstance(flags, list)
    for index, (box, label, flag) in enumerate(zip(boxes, labels, flags, strict=True)):
        assert isinstance(box, torch.Tensor) and isinstance(label, torch.Tensor)
        row = None
        if isinstance(supervision, torch.Tensor):
            row = supervision[index]
        elif isinstance(supervision, list):
            row = supervision[index]
        if not isinstance(flag, TaskAvailability) or not flag.detection:
            row = torch.zeros(config.num_classes, dtype=torch.bool, device=images.device)
        covered = coverage_for_model(row if isinstance(row, torch.Tensor) else None, config.num_classes)
        ignore = torch.zeros((0, 4), dtype=torch.float32, device=images.device)
        if isinstance(ignores, list) and isinstance(ignores[index], torch.Tensor):
            ignore = ignores[index]
        # Mode and transition come from the model config. Predictions are not
        # passed, so task-aligned matching stays on its geometric fallback.
        levels, report = assign_image(
            box,
            label,
            ignore,
            covered.to(device=images.device),
            (int(images.shape[-2]), int(images.shape[-1])),
            config,
        )
        reports = getattr(model, "_assignment_reports", None)
        if not isinstance(reports, list):
            reports = []
            model._assignment_reports = reports  # type: ignore[attr-defined]
        reports.append(report)
        targets.append(levels)
    return targets


def _segmentation_target(batch: dict[str, object], images: torch.Tensor) -> torch.Tensor:
    masks = batch.get("masks")
    flags = batch.get("availability")
    planes = []
    if not isinstance(masks, list) or not isinstance(flags, list):
        raise ValueError("Segmentation was requested without per-sample masks.")
    for mask, flag in zip(masks, flags, strict=True):
        if isinstance(flag, TaskAvailability) and flag.segmentation and isinstance(mask, torch.Tensor):
            planes.append(mask.long())
            continue
        planes.append(torch.full(images.shape[-2:], IGNORE_INDEX, dtype=torch.long, device=images.device))
    return torch.stack(planes)
