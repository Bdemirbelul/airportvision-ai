"""Non-training supervision and gradient diagnostics.

The functions below run forward and backward on tensors the caller supplies.
They do not construct an optimizer, do not step one, and do not read or write
a checkpoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.registry import toy_config


def _finite(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return True
        return bool(torch.isfinite(value.detach()).all())
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


def _norm(gradients: list[torch.Tensor | None]) -> float:
    squares = [item.detach().float().pow(2).sum() for item in gradients if item is not None]
    if not squares:
        return 0.0
    return float(torch.stack(squares).sum().sqrt())


def _grad_norm(term: torch.Tensor, parameters: list[torch.Tensor]) -> float:
    if term.grad_fn is None:
        return 0.0
    gradients = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
    return _norm(list(gradients))


def probe_supervision(
    model: AirportVisionNetV1,
    images: torch.Tensor,
    levels: list,
) -> dict[str, object]:
    """One synthetic or cached forward, then backward of the classification terms.

    ``model`` is left with its gradients populated by the final total backward.
    The caller owns the module and is expected to be outside any optimizer loop.
    """
    if any(parameter.grad is not None for parameter in model.parameters()):
        model.zero_grad(set_to_none=True)
    outputs = model(images)
    report = detection_loss(outputs, [levels], model.config, retain_classification=True)
    positive = report["classification_positive_live"]
    negative = report["classification_negative_live"]
    assert isinstance(positive, torch.Tensor)
    assert isinstance(negative, torch.Tensor)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    backbone = [parameter for name, parameter in model.named_parameters() if name.startswith("backbone.") and parameter.requires_grad]
    head = [parameter for name, parameter in model.named_parameters() if name.startswith("heads.cls.") and parameter.requires_grad]
    foreground_norm = _grad_norm(positive, parameters)
    background_norm = _grad_norm(negative, parameters)
    ratio = None if background_norm == 0.0 else foreground_norm / background_norm
    per_class: list[float] = []
    live_terms = report["per_class_negative_live"]
    assert isinstance(live_terms, list)
    for term in live_terms:
        assert isinstance(term, torch.Tensor)
        per_class.append(_grad_norm(term, head if head else parameters))
    level_norms: list[float] = []
    classification = positive + negative
    logits = outputs["cls_logits"]
    assert isinstance(logits, list)
    if classification.grad_fn is not None:
        level_grads = torch.autograd.grad(classification, logits, retain_graph=True, allow_unused=True)
        level_norms = [_norm([grad]) for grad in level_grads]
    else:
        level_norms = [0.0 for _ in logits]
    total = report["total"]
    assert isinstance(total, torch.Tensor)
    total.backward()
    shared_backbone = _norm([parameter.grad for parameter in backbone])
    shared_head = _norm([parameter.grad for parameter in head])
    nonfinite_grads = [
        name
        for name, parameter in model.named_parameters()
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all())
    ]
    quality = report["quality_target_values"]
    assert isinstance(quality, torch.Tensor)
    quality_summary: dict[str, float | int | None]
    if int(quality.numel()) == 0:
        quality_summary = {"count": 0, "min": None, "max": None, "mean": None}
    else:
        quality_summary = {
            "count": int(quality.numel()),
            "min": float(quality.min()),
            "max": float(quality.max()),
            "mean": float(quality.mean()),
        }
    positives = report["positives_per_class"]
    selected = report["selected_negatives_per_class"]
    assert isinstance(positives, list)
    assert isinstance(selected, list)
    return {
        "strategy": report["strategy"],
        "positives": int(report["positives"]),
        "negatives": int(report["negatives"]),
        "positives_per_class": [int(value) for value in positives],
        "selected_negatives_per_class": [int(value) for value in selected],
        "classification_positive": float(report["classification_positive"]),
        "classification_negative": float(report["classification_negative"]),
        "classification": float(report["classification"]),
        "ignored_locations": int(report["ignored_locations"]),
        "verified_background_locations": int(report["verified_background_locations"]),
        "positive_negative_overlap": int(report["positive_negative_overlap"]),
        "foreground_gradient_norm": foreground_norm,
        "background_gradient_norm": background_norm,
        "foreground_background_gradient_ratio": ratio,
        "per_class_negative_gradient_norms": per_class,
        "per_level_classification_gradient_norms": level_norms,
        "backbone_gradient_norm": shared_backbone,
        "classification_head_gradient_norm": shared_head,
        "quality_targets": quality_summary,
        "finite_loss": _finite(total),
        "nonfinite_parameters": nonfinite_grads,
        "invalid_overlap": int(report["positive_negative_overlap"]) != 0,
        "optimizer_step": False,
    }


def cached_ranking_excerpt(path: Path) -> dict[str, object]:
    """Read an existing ranking file. This does not run the detector."""
    if not path.is_file():
        return {"present": False, "path": str(path)}
    payload = json.loads(path.read_text(encoding="utf-8"))
    excerpt: dict[str, object] = {"present": True, "path": str(path), "campaigns": {}}
    campaigns = excerpt["campaigns"]
    assert isinstance(campaigns, dict)
    for name, block in payload.items():
        if not isinstance(block, dict):
            continue
        aircraft = block.get("classes", {}).get("aircraft", {})
        if not isinstance(aircraft, dict):
            continue
        false_positive = aircraft.get("false_positive_score_quantiles_best_iou_below_0.50", {})
        campaigns[name] = {
            "aircraft_false_positive_score_p50": false_positive.get("p50"),
            "aircraft_auprc": aircraft.get("auprc_score_versus_best_iou_0.50"),
            "aircraft_objects_with_box": aircraft.get("objects_with_a_same_class_box_at_iou_0.50"),
            "aircraft_objects": aircraft.get("objects"),
        }
    return excerpt


def _fixed_positive_levels(outputs: dict[str, list[torch.Tensor] | torch.Tensor]) -> list:
    """One positive cell on the finest map. The count does not grow with the canvas."""
    from app.research.airportvisionnet.v1.assignment import LevelTarget

    logits = outputs["cls_logits"]
    strides = outputs["strides"]
    assert isinstance(logits, list)
    levels = []
    for index, logit in enumerate(logits):
        _batch, classes, height, width = logit.shape
        stride = int(strides[index])
        positive = torch.zeros(height, width, dtype=torch.bool)
        label = torch.zeros(height, width, dtype=torch.long)
        box = torch.zeros(4, height, width)
        if index == 0:
            row = height // 2
            col = width // 2
            positive[row, col] = True
            box[:, row, col] = torch.tensor(
                [float(col * stride), float(row * stride), float((col + 1) * stride), float((row + 1) * stride)]
            )
        levels.append(
            LevelTarget(
                stride=stride,
                positive=positive,
                ignore=torch.zeros(height, width, dtype=torch.bool),
                label=label,
                box=box,
                distance=torch.ones(4, height, width),
                offset=torch.zeros(2, height, width),
                supervised=torch.ones(int(classes), dtype=torch.bool),
            )
        )
    return levels


_RESOLUTION_ROWS: list[dict[str, object]] | None = None


def resolution_rows(sizes: tuple[int, ...] = (640, 800, 960)) -> list[dict[str, object]]:
    """Same one-positive target at each canvas. The mined budget stays constant."""
    global _RESOLUTION_ROWS
    if _RESOLUTION_ROWS is not None and [int(row["canvas"]) for row in _RESOLUTION_ROWS] == list(sizes):
        return _RESOLUTION_ROWS
    from dataclasses import replace

    rows: list[dict[str, object]] = []
    for size in sizes:
        torch.manual_seed(4101)
        model = AirportVisionNetV1(
            toy_config(num_classes=1, background_strategy="positive_relative", hard_negative_ratio=3)
        )
        model.eval()
        image = torch.zeros(1, 3, size, size)
        with torch.no_grad():
            outputs = model(image)
        levels = _fixed_positive_levels(outputs)
        mined = detection_loss(outputs, [levels], model.config)
        focal = detection_loss(outputs, [levels], replace(model.config, background_strategy="quality_focal"))
        rows.append(
            {
                "canvas": int(size),
                "positives": int(mined["positives"]),
                "positive_relative_negatives": int(mined["negatives"]),
                "quality_focal_negatives": int(focal["negatives"]),
                "positive_relative_finite": bool(torch.isfinite(mined["total"]).all()),
                "quality_focal_finite": bool(torch.isfinite(focal["total"]).all()),
            }
        )
    _RESOLUTION_ROWS = rows
    return rows


def build_phase1_document(ranking_path: Path | None = None) -> dict[str, object]:
    """Machine-readable Phase 1 diagnostic. No optimizer and no checkpoint write."""
    if ranking_path is None:
        ranking_path = Path("docs/research/airportvisionnet-ranking-diagnostic.json")
    synthetic = synthetic_batch_report()
    return {
        "measurement_kind": "synthetic supervision probe plus previously saved ranking excerpt",
        "optimizer_updates": 0,
        "training_authorized": False,
        "ap50_measured_by_this_phase": None,
        "synthetic_positive_relative": synthetic,
        "resolution_positive_relative": resolution_rows(),
        "saved_ranking_excerpt": cached_ranking_excerpt(ranking_path),
    }


def synthetic_batch_report() -> dict[str, object]:
    """Controlled 64x64 batch. Two classes, one box, no optimizer."""
    torch.manual_seed(4101)
    model = AirportVisionNetV1(
        toy_config(num_classes=2, background_strategy="positive_relative", hard_negative_ratio=3)
    )
    model.train()
    image = torch.rand(1, 3, 64, 64)
    box = torch.tensor([[8.0, 8.0, 40.0, 40.0]])
    labels = torch.zeros(1, dtype=torch.long)
    supervised = torch.tensor([True, True])
    levels, _assignment = assign_image(
        box, labels, torch.zeros((0, 4)), supervised, (64, 64), model.config
    )
    return probe_supervision(model, image, levels)
