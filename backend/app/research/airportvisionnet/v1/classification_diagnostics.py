"""Classification-head diagnostics. No optimizer and no checkpoint write."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count


def _cosine(left: torch.Tensor | None, right: torch.Tensor | None) -> float | None:
    if left is None or right is None:
        return None
    flat_left = left.detach().float().reshape(-1)
    flat_right = right.detach().float().reshape(-1)
    denominator = float(flat_left.norm() * flat_right.norm())
    if denominator < 1.0e-8:
        return None
    return float(torch.dot(flat_left, flat_right) / denominator)


def component_parameter_counts(model: torch.nn.Module) -> dict[str, int]:
    """Parameter counts by the first two name segments. Used to document a redistribution."""
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        parts = name.split(".")
        key = ".".join(parts[:2]) if len(parts) > 1 else parts[0]
        counts[key] = counts.get(key, 0) + int(parameter.numel())
    counts["total"] = parameter_count(model)
    return counts


def shared_feature_alignment(
    model: AirportVisionNetV1,
    image: torch.Tensor,
    levels: list,
) -> dict[str, object]:
    """Cosine of classification and localization gradients on the fused pyramid.

    The two losses are the detector loss with the other task's weights set to
    zero. A value near zero is not evidence that interference caused the AP
    gap. ``optimizer_step`` is always false.
    """
    from dataclasses import replace

    model.zero_grad(set_to_none=True)
    fused = tuple(feature for feature in model.fuse_features(model.extract_features(image)))
    outputs = model.predict_detections(fused)
    classification_config = replace(model.config, loss_iou=0.0, loss_dfl=0.0, loss_aux=0.0)
    localization_config = replace(model.config, loss_cls=0.0)
    classification_loss = detection_loss(outputs, [levels], classification_config)["total"]
    localization_loss = detection_loss(outputs, [levels], localization_config)["total"]
    assert isinstance(classification_loss, torch.Tensor)
    assert isinstance(localization_loss, torch.Tensor)
    classification_grads = torch.autograd.grad(classification_loss, fused, retain_graph=True, allow_unused=True)
    localization_grads = torch.autograd.grad(localization_loss, fused, retain_graph=False, allow_unused=True)
    cosines = [_cosine(left, right) for left, right in zip(classification_grads, localization_grads, strict=True)]
    finite = [value for value in cosines if value is not None]
    logits = torch.cat([level.detach().float().reshape(-1) for level in outputs["cls_logits"]])
    probabilities = logits.sigmoid()
    quality_summary: dict[str, object] | None = None
    quality_levels = outputs.get("quality_logits")
    if isinstance(quality_levels, list):
        quality_logits = torch.cat([level.detach().float().reshape(-1) for level in quality_levels])
        quality_summary = {
            "logit_mean": float(quality_logits.mean()),
            "probability_mean": float(quality_logits.sigmoid().mean()),
            "saturated_fraction_abs_logit_above_8": float((quality_logits.abs() > 8).float().mean()),
        }
    bias = model.heads.cls.bias.detach().float()
    prior = float(model.config.foreground_prior)
    prior_logit = math.log(prior / (1.0 - prior))
    return {
        "score_mode": model.config.score_mode,
        "parameters": parameter_count(model),
        "per_level_gradient_cosine": cosines,
        "mean_gradient_cosine": None if not finite else float(sum(finite) / len(finite)),
        "levels_with_a_defined_cosine": len(finite),
        "classification_loss_finite": bool(torch.isfinite(classification_loss.detach()).all()),
        "localization_loss_finite": bool(torch.isfinite(localization_loss.detach()).all()),
        "class_logit_mean": float(logits.mean()),
        "class_probability_mean": float(probabilities.mean()),
        "class_probability_p50": float(probabilities.median()),
        "saturated_class_fraction_abs_logit_above_8": float((logits.abs() > 8).float().mean()),
        "class_bias_mean": float(bias.mean()),
        "foreground_prior": prior,
        "foreground_prior_logit": prior_logit,
        "class_bias_minus_prior_logit": float(bias.mean() - prior_logit),
        "quality": quality_summary,
        "optimizer_step": False,
        "interference_conclusion": "not established from this probe",
    }


def synthetic_alignment(score_mode: str = "joint") -> dict[str, object]:
    """One 64x64 random image through a toy network."""
    from app.research.airportvisionnet.v1.registry import toy_config

    torch.manual_seed(4101)
    model = AirportVisionNetV1(toy_config(num_classes=2, score_mode=score_mode, hard_negative_ratio=3))
    model.train()
    image = torch.rand(1, 3, 64, 64)
    levels, _report = assign_image(
        torch.tensor([[12.0, 12.0, 40.0, 40.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(2, dtype=torch.bool),
        (64, 64),
        model.config,
    )
    report = shared_feature_alignment(model, image, levels)
    report["source"] = "random toy initialization"
    report["canvas"] = 64
    return report


def checkpoint_alignment(path: Path, *, canvas: int = 64) -> dict[str, object]:
    """Gradients of a historical joint checkpoint on a synthetic canvas. The file is not written."""
    from app.research.airportvisionnet.v1.checkpoints import load_research_weights
    from app.research.airportvisionnet.v1.registry import v11_config

    payload = torch.load(path, map_location="cpu", weights_only=False)
    model = AirportVisionNetV1(v11_config("large"))
    load_research_weights(model, payload)
    model.train()
    generator = torch.Generator().manual_seed(4101)
    image = torch.rand(1, 3, canvas, canvas, generator=generator)
    levels, _report = assign_image(
        torch.tensor([[canvas * 0.2, canvas * 0.2, canvas * 0.6, canvas * 0.6]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(int(model.config.num_classes), dtype=torch.bool),
        (canvas, canvas),
        model.config,
    )
    report = shared_feature_alignment(model, image, levels)
    report["source"] = "historical joint checkpoint"
    report["checkpoint"] = str(path)
    report["canvas"] = canvas
    report["note"] = (
        "The image is synthetic and smaller than the training canvas. "
        "The cosine is a probe of these weights, not a cause of the measured AP50."
    )
    return report


def write_phase2_artifacts(repository: Path) -> None:
    """Write the Phase 2 JSON files from saved predictions and one checkpoint probe."""
    import json

    from app.research.airportvisionnet.v1.model import AirportVisionNetV1
    from app.research.airportvisionnet.v1.registry import v11_config
    from app.research.airportvisionnet.v1.score_audit import audit_file, stage_recall_excerpt

    runs = repository / "backend" / "runs" / "airportvisionnet-v1"
    ranking = {
        "measurement_kind": "offline audit of saved post-NMS predictions",
        "optimizer_updates": 0,
        "training_authorized": False,
        "ap50_from_this_phase_is_not_a_new_training_result": True,
        "candidate_pool_limit": (
            "The prediction files are the decoded boxes after per-class top-k and NMS. "
            "The oracle reorders those boxes. It cannot restore a box the decoder dropped."
        ),
        "campaigns": {
            "b1_source_space_640": audit_file(runs / "b1-source-space" / "predictions-0.pt"),
            "v11_large_8000_640": audit_file(runs / "v11-large-reference" / "predictions-8000.pt"),
            "v12_large_recovery_2000_640": audit_file(runs / "v12-large-b1-learning-recovery" / "predictions-2000.pt"),
        },
        "stage_recall_canvas_frame": {
            "b1": stage_recall_excerpt(runs / "b1-source-space" / "stage-recall.json"),
            "v11_large_8000": stage_recall_excerpt(runs / "v11-large-reference" / "stage-recall-8000.json"),
            "v12_large_recovery": stage_recall_excerpt(runs / "v12-large-b1-learning-recovery" / "stage-recall.json"),
        },
    }
    ranking_path = repository / "docs" / "research" / "airportvisionnet-v1.3-score-ranking-diagnostic.json"
    ranking_path.write_text(json.dumps(ranking, indent=2) + "\n", encoding="utf-8")
    from dataclasses import replace

    gradient = {
        "measurement_kind": "synthetic and checkpoint gradient probe",
        "optimizer_updates": 0,
        "training_authorized": False,
        "interference_is_not_established": True,
        "random_toy_joint": synthetic_alignment("joint"),
        "random_toy_factorized": synthetic_alignment("factorized"),
        "random_large_joint": None,
        "historical_large_checkpoint": checkpoint_alignment(runs / "v11-large-reference" / "update-8000.pt"),
    }
    random_large = AirportVisionNetV1(v11_config("large"))
    from app.research.airportvisionnet.v1.assignment import assign_image

    torch.manual_seed(4101)
    random_large.train()
    image = torch.rand(1, 3, 64, 64)
    levels, _assignment = assign_image(
        torch.tensor([[16.0, 16.0, 40.0, 40.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(int(random_large.config.num_classes), dtype=torch.bool),
        (64, 64),
        random_large.config,
    )
    large_report = shared_feature_alignment(random_large, image, levels)
    large_report["source"] = "random Large initialization"
    large_report["canvas"] = 64
    large_report["parameters"] = parameter_count(random_large)
    factorized_large = AirportVisionNetV1(replace(v11_config("large"), score_mode="factorized"))
    gradient["random_large_joint"] = large_report
    gradient["random_large_factorized_parameters"] = parameter_count(factorized_large)
    gradient_path = repository / "docs" / "research" / "airportvisionnet-v1.3-gradient-diagnostic.json"
    gradient_path.write_text(json.dumps(gradient, indent=2) + "\n", encoding="utf-8")
