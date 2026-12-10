"""Gradient attribution for the single-slot center-offset detector.

The scorer, the 0.05 threshold, NMS, and the stock training loss stay as they
are. Component tensors are a second view of the same forward so a measurement
can backward each term without taking the optimizer step. Stock runs still
call ``airportvision_loss`` for the update.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_diagnostics phase1
    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_diagnostics phase2
    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_diagnostics remedy-warmup
    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_diagnostics remedy-size-init
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.decode import _level_boxes, decode_detections
from app.research.airportvisionnet.evaluation_stability import (
    _cone_sample,
    _determinism,
    _device,
    _four_samples,
    _score,
)
from app.research.airportvisionnet.four_image_sanity import _NAMES, _coverage, _measure
from app.research.airportvisionnet.loss import airportvision_loss, focal_binary, giou_loss
from app.research.airportvisionnet.metrics import box_iou, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.targets import assign_level, center_match
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_RUNS = Path(__file__).resolve().parents[3] / "data" / "external" / "runs" / "sanity"
_STEPS = 160
_PRIOR = 10.0
_GROUPS = (
    "backbone",
    "fusion",
    "detection_stem",
    "objectness",
    "classification",
    "localization",
    "segmentation",
)
_SPLITS = (
    "objectness_positive",
    "objectness_negative",
    "classification_positive",
    "classification_negative",
    "center",
    "size",
    "giou",
)
_HEADLINE = ("objectness", "classification", "center", "size", "giou", "prior")
_CLASS_NAMES = [name for _index, name in DETECTION_CLASSES]


@dataclass
class DetectionTerms:
    """Unnormalized sums. The training reduction divides by the positive count."""

    classification_positive: torch.Tensor
    classification_negative: torch.Tensor
    objectness_positive: torch.Tensor
    objectness_negative: torch.Tensor
    center: torch.Tensor
    size: torch.Tensor
    giou: torch.Tensor
    prior: torch.Tensor
    positives: int
    negatives: int
    quarantined: int
    class_localization: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class Recipe:
    """One isolated change. The default recipe is the B.7 single-slot baseline."""

    name: str = "baseline"
    clip: float = 1.0
    box_l1: float = 0.0
    normalize: str = "positives"
    localization_scale: float = 1.0
    warmup_steps: int = 0
    localization_lr: float | None = None
    size_bias_by_stride: tuple[tuple[int, float, float], ...] = ()
    size_transform: str = "exp_clamp"
    balance_giou: bool = False
    stop_giou_trunk: bool = False
    task_grad: str = "none"

    def stock_loss(self) -> bool:
        return self.normalize == "positives" and self.localization_scale == 1.0 and not self.balance_giou


def group_of(name: str) -> str:
    """Map a parameter name onto the trunk, the pyramid, or one head."""
    if name.startswith("pyramid."):
        return "fusion"
    if name.startswith("detection_heads.") and ".stem." in name:
        return "detection_stem"
    if name.startswith("detection_heads.") and ".box." in name:
        return "localization"
    if "objectness" in name:
        return "objectness"
    if name.startswith("detection_heads.") and ".logits." in name:
        return "classification"
    if name.startswith("segmentation_head."):
        return "segmentation"
    if name.startswith("stride"):
        return "backbone"
    return "other"


def cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    """Cosine of two flat vectors. ``None`` when either vector is numerically zero."""
    left_norm = float(torch.linalg.vector_norm(left))
    right_norm = float(torch.linalg.vector_norm(right))
    if left_norm < 1e-12 or right_norm < 1e-12:
        return None
    return float(torch.dot(left, right) / (left_norm * right_norm))


def assemble_main(terms: DetectionTerms, normalize: str, localization_scale: float) -> torch.Tensor:
    """Apply the training reduction.

    ``positives`` divides every detection term by the positive-cell count, which
    is the stock loss. ``pos-neg`` divides positive terms by the positive count
    and negative objectness and classification by the negative-cell count.
    Localization stays on the positive count in both reductions.
    """
    if normalize not in {"positives", "pos-neg"}:
        raise ValueError(f"Unknown detection reduction {normalize}.")
    positives = max(terms.positives, 1)
    negatives = max(terms.negatives, 1)
    negative_divisor = positives if normalize == "positives" else negatives
    localization = localization_scale * (terms.giou + terms.center + terms.size)
    return (
        terms.classification_positive / positives
        + terms.classification_negative / negative_divisor
        + terms.objectness_positive / positives
        + terms.objectness_negative / negative_divisor
        + localization / positives
    )


def detection_terms(
    outputs: dict[str, object],
    samples: list[dict[str, torch.Tensor | bool]],
    *,
    box_l1: float = 0.0,
    ignore_objectness_prior: float = 0.0,
    center_assignment: str = "global",
    per_class: bool = False,
) -> DetectionTerms:
    """Split the stock detection objective into tensors that still share the forward."""
    detection = outputs["detection"]
    strides = outputs["strides"]
    if not isinstance(detection, list) or not isinstance(strides, tuple):
        raise ValueError("The detection output is missing.")
    if int(outputs.get("prediction_slots", 1)) != 1:
        raise ValueError("Gradient diagnostics keep the single-slot head.")
    if center_assignment not in {"global", "greedy"}:
        raise ValueError(f"Unknown center assignment {center_assignment}.")
    encoding = str(outputs.get("box_encoding", "ltrb"))
    zero = detection[0]["box"].sum() * 0.0
    classification_positive = zero
    classification_negative = zero
    objectness_positive = zero
    objectness_negative = zero
    center = zero
    size = zero
    giou = zero
    prior_terms: list[torch.Tensor] = []
    class_buckets: dict[int, list[torch.Tensor]] = {}
    positives = 0
    negatives = 0
    quarantined = 0
    shapes = tuple(
        (int(stride), int(level["box"].shape[-2]), int(level["box"].shape[-1]))
        for level, stride in zip(detection, strides, strict=True)
    )
    for batch_index, sample in enumerate(samples):
        if not sample.get("detection"):
            continue
        boxes = sample["boxes"]
        labels = sample["labels"]
        ignored = sample["ignore_boxes"]
        supervised = sample["supervised"]
        assert isinstance(boxes, torch.Tensor)
        assert isinstance(labels, torch.Tensor)
        assert isinstance(ignored, torch.Tensor)
        assert isinstance(supervised, torch.Tensor)
        match = None
        if encoding == "center" and center_assignment == "global" and boxes.numel():
            match = center_match(
                boxes,
                shapes,
                max_offset=float(outputs.get("center_offset_limit", 0.5)),
                slots=1,
            )
        claims = None if match is None else match.claims
        for level, stride in zip(detection, strides, strict=True):
            level_box = level["box"][batch_index]
            objectness_logits = level["objectness"][batch_index, 0]
            logits = level["logits"][batch_index].permute(1, 2, 0)
            head = level["objectness_head"][batch_index, 0] if "objectness_head" in level else objectness_logits
            _channels, height, width = level_box.shape
            level_claims = None if claims is None else claims.get(int(stride), ())
            target = assign_level(
                height,
                width,
                int(stride),
                boxes,
                labels,
                ignored,
                supervised,
                level_box.device,
                encoding,
                claims=level_claims,
            )
            positives += target.positives
            quarantine = target.objectness_weights == 0
            negative = (target.objectness_weights > 0) & (target.objectness == 0)
            positive = target.class_index >= 0
            negatives += int(negative.sum())
            quarantined += int(quarantine.sum())
            class_target = torch.zeros_like(logits)
            if bool(positive.any()):
                class_target[positive, target.class_index[positive]] = 1.0
            focal = focal_binary(logits, class_target)
            positive_class = target.class_weights & positive.unsqueeze(-1)
            negative_class = target.class_weights & ~positive.unsqueeze(-1)
            if bool(positive_class.any()):
                classification_positive = classification_positive + focal[positive_class].sum()
            if bool(negative_class.any()):
                classification_negative = classification_negative + focal[negative_class].sum()
            objectness_map = nn.functional.binary_cross_entropy_with_logits(
                objectness_logits, target.objectness, reduction="none"
            )
            if bool(positive.any()):
                objectness_positive = objectness_positive + objectness_map[positive].sum()
            if bool(negative.any()):
                objectness_negative = objectness_negative + objectness_map[negative].sum()
            if ignore_objectness_prior and bool(quarantine.any()):
                prior_terms.append(
                    nn.functional.mse_loss(
                        head[quarantine],
                        torch.full_like(head[quarantine], -4.0),
                        reduction="mean",
                    )
                )
            if target.positives:
                decoded = _level_boxes(level_box.unsqueeze(0), int(stride), encoding)[0].permute(1, 2, 0)
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=level_box.device) + 0.5) * int(stride),
                    (torch.arange(width, device=level_box.device) + 0.5) * int(stride),
                    indexing="ij",
                )
                if encoding == "center":
                    center_x = grid_x + target.box[..., 0] * int(stride)
                    center_y = grid_y + target.box[..., 1] * int(stride)
                    target_box = torch.stack(
                        (
                            center_x - target.box[..., 2] * int(stride) * 0.5,
                            center_y - target.box[..., 3] * int(stride) * 0.5,
                            center_x + target.box[..., 2] * int(stride) * 0.5,
                            center_y + target.box[..., 3] * int(stride) * 0.5,
                        ),
                        dim=-1,
                    )
                else:
                    target_box = torch.stack(
                        (
                            grid_x - target.box[..., 0] * int(stride),
                            grid_y - target.box[..., 1] * int(stride),
                            grid_x + target.box[..., 2] * int(stride),
                            grid_y + target.box[..., 3] * int(stride),
                        ),
                        dim=-1,
                    )
                giou_values = giou_loss(decoded[positive], target_box[positive])
                giou = giou + giou_values.sum()
                weight = max(box_l1, 1.0) if encoding == "center" else box_l1
                predicted = level_box.permute(1, 2, 0)[positive]
                if weight:
                    residual = nn.functional.smooth_l1_loss(predicted, target.box[positive], reduction="none")
                    center = center + weight * residual[:, :2].sum()
                    size = size + weight * residual[:, 2:].sum()
                else:
                    residual = None
                if per_class:
                    owners = target.class_index[positive]
                    for class_id in owners.unique().tolist():
                        selected = owners == int(class_id)
                        part = giou_values[selected].sum()
                        if residual is not None:
                            part = part + weight * residual[selected].sum()
                        class_buckets.setdefault(int(class_id), []).append(part)
    if prior_terms:
        prior = ignore_objectness_prior * torch.stack(prior_terms).mean()
    else:
        prior = zero
    class_localization = {class_id: torch.stack(parts).sum() for class_id, parts in class_buckets.items()}
    return DetectionTerms(
        classification_positive=classification_positive,
        classification_negative=classification_negative,
        objectness_positive=objectness_positive,
        objectness_negative=objectness_negative,
        center=center,
        size=size,
        giou=giou,
        prior=prior,
        positives=positives,
        negatives=negatives,
        quarantined=quarantined,
        class_localization=class_localization,
    )


def _model(device: torch.device, size_transform: str = "exp_clamp") -> AirportVisionNet:
    return AirportVisionNet(
        AirportVisionNetConfig(box_encoding="center", prediction_slots=1, size_transform=size_transform)
    ).to(device)


def _num(value: float | None) -> float | None:
    if value is None:
        return None
    if not math.isfinite(value):
        return None
    return float(f"{value:.6g}")


def _named(model: AirportVisionNet) -> list[tuple[str, torch.nn.Parameter]]:
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]


def _vectors(named: list[tuple[str, torch.nn.Parameter]], grads: tuple[torch.Tensor | None, ...]) -> dict[str, torch.Tensor]:
    buckets: dict[str, list[torch.Tensor]] = {group: [] for group in _GROUPS}
    buckets["all"] = []
    for (name, parameter), grad in zip(named, grads, strict=True):
        flat = torch.zeros(parameter.numel()) if grad is None else grad.detach().reshape(-1).float().cpu()
        group = group_of(name)
        if group not in buckets:
            buckets[group] = []
        buckets[group].append(flat)
        buckets["all"].append(flat)
    return {key: torch.cat(rows) if rows else torch.zeros(1) for key, rows in buckets.items()}


def _l2(vector: torch.Tensor) -> float:
    return _num(float(torch.linalg.vector_norm(vector))) or 0.0


def _add(left: tuple[torch.Tensor | None, ...], right: tuple[torch.Tensor | None, ...]) -> tuple[torch.Tensor | None, ...]:
    summed = []
    for first, second in zip(left, right, strict=True):
        if first is None:
            summed.append(second)
        elif second is None:
            summed.append(first)
        else:
            summed.append(first + second)
    return tuple(summed)


def _grad(tensor: torch.Tensor, parameters: list[torch.nn.Parameter]) -> tuple[torch.Tensor | None, ...]:
    return torch.autograd.grad(tensor, parameters, retain_graph=True, allow_unused=True)


def component_tensors(terms: DetectionTerms, recipe: Recipe) -> dict[str, torch.Tensor]:
    """Tensors whose sum, excluding the prior, is the reduced main loss."""
    positives = max(terms.positives, 1)
    negatives = max(terms.negatives, 1)
    negative_divisor = positives if recipe.normalize == "positives" else negatives
    scale = recipe.localization_scale
    return {
        "objectness_positive": terms.objectness_positive / positives,
        "objectness_negative": terms.objectness_negative / negative_divisor,
        "classification_positive": terms.classification_positive / positives,
        "classification_negative": terms.classification_negative / negative_divisor,
        "center": scale * terms.center / positives,
        "size": scale * terms.size / positives,
        "giou": scale * terms.giou / positives,
        "prior": terms.prior,
    }


def measure_components(
    model: AirportVisionNet,
    terms: DetectionTerms,
    main: torch.Tensor,
    recipe: Recipe,
) -> dict[str, object]:
    """Norms, cosines, and the clip-then-prior tilt. Does not write ``parameter.grad``."""
    named = _named(model)
    parameters = [parameter for _name, parameter in named]
    pieces = component_tensors(terms, recipe)
    raw = {name: _grad(tensor, parameters) for name, tensor in pieces.items()}
    raw["objectness"] = _add(raw["objectness_positive"], raw["objectness_negative"])
    raw["classification"] = _add(raw["classification_positive"], raw["classification_negative"])
    main_grad = _grad(main, parameters)
    reconstructed = raw["objectness_positive"]
    for name in (
        "objectness_negative",
        "classification_positive",
        "classification_negative",
        "center",
        "size",
        "giou",
    ):
        reconstructed = _add(reconstructed, raw[name])
    difference = 0.0
    main_norm = 0.0
    for parameter, left, right in zip(parameters, reconstructed, main_grad, strict=True):
        if left is None and right is None:
            continue
        left_value = torch.zeros_like(parameter) if left is None else left
        right_value = torch.zeros_like(parameter) if right is None else right
        difference = max(difference, float((left_value - right_value).abs().max()))
        if right is not None:
            main_norm = max(main_norm, float(right.detach().abs().max()))
    vectors = {name: _vectors(named, grads) for name, grads in raw.items()}
    domains = ("all", "backbone", "fusion", "detection_stem", "localization", "objectness")
    cosine_rows = {}
    names = list(_SPLITS) + ["prior"]
    for domain in domains:
        matrix = []
        for left_name in names:
            row = []
            for right_name in names:
                row.append(_num(cosine(vectors[left_name][domain], vectors[right_name][domain])))
            matrix.append(row)
        cosine_rows[domain] = matrix
    # The main vector is the sum of the detection terms. The prior stays outside the clip.
    main_vectors = _vectors(named, reconstructed)
    preclip = _l2(main_vectors["all"])
    scale = 1.0 if preclip <= recipe.clip else recipe.clip / preclip
    prior_vectors = vectors["prior"]
    tilted = scale * main_vectors["objectness"] + prior_vectors["objectness"]
    objectness_pre = _l2(main_vectors["objectness"])
    projections = {}
    for domain in ("all", "backbone", "fusion", "detection_stem"):
        total = main_vectors[domain]
        denominator = float(torch.dot(total, total))
        domain_row = {}
        for name in _SPLITS:
            if denominator < 1e-12:
                domain_row[name] = None
            else:
                domain_row[name] = _num(float(torch.dot(vectors[name][domain], total) / denominator))
        projections[domain] = domain_row
    competing = []
    for domain in ("backbone", "fusion", "detection_stem"):
        matrix = cosine_rows[domain]
        for left_index, left_name in enumerate(names):
            for right_index in range(left_index + 1, len(names)):
                value = matrix[left_index][right_index]
                if value is not None and value < 0.0:
                    competing.append({"domain": domain, "left": left_name, "right": names[right_index], "cosine": value})
    finite = True
    max_abs = 0.0
    for grads in raw.values():
        for grad in grads:
            if grad is None:
                continue
            if not bool(torch.isfinite(grad).all()):
                finite = False
            max_abs = max(max_abs, float(grad.detach().abs().max()))
    headline_l2 = {}
    for name in list(_SPLITS) + list(_HEADLINE):
        headline_l2[name] = {domain: _l2(vectors[name][domain]) for domain in ("all", *_GROUPS)}
    return {
        "scalars": {name: _num(float(tensor.detach())) for name, tensor in pieces.items()},
        "counts": {
            "positives": terms.positives,
            "negatives": terms.negatives,
            "quarantined": terms.quarantined,
            "negativePerPositive": _num(terms.negatives / max(terms.positives, 1)),
        },
        "l2": headline_l2,
        "cosineNames": names,
        "cosine": cosine_rows,
        "projection": projections,
        "competing": competing,
        "preclipL2": preclip,
        "clip": recipe.clip,
        "clipScale": _num(scale),
        "postclipL2": _num(preclip * scale),
        "objectnessHeadPreclipL2": objectness_pre,
        "objectnessHeadPostclipL2": _num(objectness_pre * scale),
        "priorObjectnessHeadL2": _l2(prior_vectors["objectness"]),
        "objectnessHeadAfterPriorL2": _l2(tilted),
        "priorCosineWithClippedMainOnObjectness": _num(cosine(scale * main_vectors["objectness"], prior_vectors["objectness"])),
        "reconstructionMaxAbs": _num(difference),
        "finite": finite,
        "maxAbsGrad": _num(max_abs),
        "mainPeakAbs": _num(main_norm),
    }


def _optimizer(model: AirportVisionNet, recipe: Recipe) -> torch.optim.AdamW:
    if recipe.localization_lr is None:
        return torch.optim.AdamW(model.parameters(), lr=1e-3)
    box = [parameter for name, parameter in model.named_parameters() if ".box." in name]
    rest = [parameter for name, parameter in model.named_parameters() if ".box." not in name]
    return torch.optim.AdamW(
        [{"params": rest, "lr": 1e-3}, {"params": box, "lr": recipe.localization_lr}],
        lr=1e-3,
    )


def _apply_size_bias(model: AirportVisionNet, recipe: Recipe) -> None:
    if not recipe.size_bias_by_stride:
        return
    biases = {stride: (log_width, log_height) for stride, log_width, log_height in recipe.size_bias_by_stride}
    with torch.no_grad():
        for head, stride in zip(model.detection_heads, (8, 16, 32), strict=True):
            if stride not in biases:
                continue
            log_width, log_height = biases[stride]
            head.box.bias[2] = log_width
            head.box.bias[3] = log_height


def size_bias_from_targets(targets: list[dict], assignment: str, image_size: int = 320) -> tuple[tuple[int, float, float], ...]:
    """Per-stride mean log width and log height of the boxes that stride supervises.

    The bias is a property of the training boxes, not of a seed. Values are kept
    inside (-3.5, 3.5) so the initial size is not already on the exp clamp.
    """
    from app.research.airportvisionnet.targets import _closest_stride

    buckets: dict[int, list[torch.Tensor]] = {8: [], 16: [], 32: []}
    shapes = tuple((stride, image_size // stride, image_size // stride) for stride in (8, 16, 32))
    for target in targets:
        boxes = target["boxes"]
        assert isinstance(boxes, torch.Tensor)
        if boxes.numel() == 0:
            continue
        if assignment == "greedy":
            for stride in (8, 16, 32):
                chosen = boxes[_closest_stride(boxes, stride)]
                buckets[stride].extend(chosen)
        elif assignment == "global":
            match = center_match(boxes, shapes, max_offset=0.5, slots=1)
            for stride, claims in match.claims.items():
                for box_index, _row, _column in claims:
                    buckets[int(stride)].append(boxes[int(box_index)])
        else:
            raise ValueError(f"Unknown center assignment {assignment}.")
    biases = []
    for stride, chosen in buckets.items():
        if not chosen:
            continue
        log_width = [math.log(max(float(box[2] - box[0]) / stride, 1e-6)) for box in chosen]
        log_height = [math.log(max(float(box[3] - box[1]) / stride, 1e-6)) for box in chosen]
        biases.append(
            (
                stride,
                min(3.5, max(-3.5, sum(log_width) / len(log_width))),
                min(3.5, max(-3.5, sum(log_height) / len(log_height))),
            )
        )
    return tuple(biases)


def _set_warmup(optimizer: torch.optim.Optimizer, step: int, recipe: Recipe) -> None:
    if recipe.warmup_steps <= 0:
        return
    scale = min(1.0, (step + 1) / recipe.warmup_steps)
    bases = [1e-3] if recipe.localization_lr is None else [1e-3, recipe.localization_lr]
    for group, base in zip(optimizer.param_groups, bases, strict=True):
        group["lr"] = base * scale


def _group_l2(model: AirportVisionNet) -> dict[str, float]:
    totals = {group: 0.0 for group in _GROUPS}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        group = group_of(name)
        if group not in totals:
            continue
        totals[group] += float(parameter.grad.detach().float().pow(2).sum())
    return {group: _num(math.sqrt(value)) or 0.0 for group, value in totals.items()}


def _forward_loss(
    model: AirportVisionNet,
    images: torch.Tensor,
    targets: list[dict],
    recipe: Recipe,
    assignment: str,
    *,
    measure: bool,
):
    outputs = model(images)
    stock = airportvision_loss(
        outputs,
        targets,
        objectness_tail=0.0,
        ignore_objectness_prior=_PRIOR,
        ignore_prior_form="logit",
        center_assignment=assignment,
        box_l1=recipe.box_l1,
        balance_giou=recipe.balance_giou,
        stop_giou_trunk=recipe.stop_giou_trunk,
    )
    terms = None
    if measure or recipe.task_grad != "none" or (not recipe.stock_loss() and not recipe.balance_giou):
        terms = detection_terms(
            outputs,
            targets,
            box_l1=recipe.box_l1,
            ignore_objectness_prior=_PRIOR,
            center_assignment=assignment,
        )
    if recipe.stock_loss() or recipe.balance_giou:
        assert stock.main is not None and stock.auxiliary is not None
        main = stock.main
        auxiliary = stock.auxiliary
        if measure and terms is not None and recipe.stock_loss():
            rebuilt = assemble_main(terms, "positives", 1.0)
            if not torch.allclose(rebuilt, main, rtol=1e-4, atol=1e-4):
                raise RuntimeError(
                    f"Component loss {float(rebuilt.detach())} does not match the stock loss {float(main.detach())}."
                )
    else:
        assert terms is not None
        main = assemble_main(terms, recipe.normalize, recipe.localization_scale)
        auxiliary = terms.prior
    measurement = measure_components(model, terms, main, recipe) if measure and terms is not None else None
    return stock, main, auxiliary, measurement, terms


def _train_step(
    model: AirportVisionNet,
    optimizer: torch.optim.Optimizer,
    images: torch.Tensor,
    targets: list[dict],
    recipe: Recipe,
    assignment: str,
    step: int,
    *,
    measure: bool,
) -> tuple[dict[str, object], dict[str, object] | None]:
    model.train()
    _set_warmup(optimizer, step, recipe)
    optimizer.zero_grad(set_to_none=True)
    stock, main, auxiliary, measurement, terms = _forward_loss(model, images, targets, recipe, assignment, measure=measure)
    main.backward(retain_graph=True)
    surgery = None
    if recipe.task_grad != "none":
        from app.research.airportvisionnet.trunk_gradients import rewrite_trunk_gradients

        assert terms is not None
        surgery = rewrite_trunk_gradients(model, terms, recipe.task_grad)
    pre = _group_l2(model)
    preclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip))
    post = _group_l2(model)
    auxiliary.backward()
    after_prior = _group_l2(model)
    finite = True
    max_abs = 0.0
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        if not bool(torch.isfinite(parameter.grad).all()):
            finite = False
        max_abs = max(max_abs, float(parameter.grad.detach().abs().max()))
    optimizer.step()
    row = {
        "step": step,
        "total": _num(float(stock.total.detach())),
        "classification": _num(float(stock.classification.detach())),
        "localization": _num(float(stock.localization.detach())),
        "objectness": _num(float(stock.objectness.detach())),
        "preclipNorm": _num(preclip),
        "clipScale": _num(1.0 if preclip <= recipe.clip else recipe.clip / preclip),
        "groupL2Preclip": pre,
        "groupL2Postclip": post,
        "groupL2AfterPrior": after_prior,
        "finite": finite,
        "maxAbsGrad": _num(max_abs),
        "learningRate": _num(float(optimizer.param_groups[0]["lr"])),
    }
    if surgery is not None:
        row["trunkSurgery"] = surgery
    return row, measurement


def _load(state: dict[str, torch.Tensor], device: torch.device, recipe: Recipe) -> AirportVisionNet:
    model = _model(device, recipe.size_transform)
    # These tensors are a shared initialization, not a trained detection head.
    # Both size transforms use them. A finished head goes through load_detection_state.
    model.load_state_dict({key: value.to(device) for key, value in state.items()})
    _apply_size_bias(model, recipe)
    return model


def _objects(model: AirportVisionNet, images: torch.Tensor, targets: list[dict], assignment: str) -> list[dict[str, object]]:
    """Per-ground-truth cell and decode state. Assignment is a function of the boxes only."""
    training = model.training
    model.eval()
    rows: list[dict[str, object]] = []
    with torch.no_grad():
        outputs = model(images)
        decoded_batch = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)
        limit = float(outputs["center_offset_limit"])
        for batch_index, target in enumerate(targets):
            boxes = target["boxes"]
            assert isinstance(boxes, torch.Tensor)
            decoded = decoded_batch[batch_index]
            class8 = decoded[decoded[:, 5] == 8][:, :4] if decoded.numel() else decoded.new_zeros((0, 4))
            overlap = box_iou(decoded[:, :4], boxes) if decoded.numel() and boxes.numel() else None
            class8_overlap = box_iou(class8, boxes) if class8.numel() and boxes.numel() else None
            claims = None
            if assignment == "global" and boxes.numel():
                shapes = tuple(
                    (int(stride), int(level["box"].shape[-2]), int(level["box"].shape[-1]))
                    for level, stride in zip(outputs["detection"], outputs["strides"], strict=True)
                )
                claims = center_match(boxes, shapes, max_offset=limit, slots=1).claims
            located: dict[int, dict[str, object]] = {}
            for level, stride in zip(outputs["detection"], outputs["strides"], strict=True):
                level_claims = None if claims is None else claims.get(int(stride), ())
                assigned = assign_level(
                    int(level["box"].shape[-2]),
                    int(level["box"].shape[-1]),
                    int(stride),
                    boxes,
                    target["labels"],
                    target["ignore_boxes"],
                    target["supervised"],
                    boxes.device,
                    "center",
                    claims=level_claims,
                )
                positive = assigned.class_index >= 0
                if not bool(positive.any()):
                    continue
                predicted = _level_boxes(level["box"][batch_index : batch_index + 1], int(stride), "center")[0].permute(1, 2, 0)
                height, width = positive.shape
                ys = (torch.arange(height, device=boxes.device) + 0.5) * int(stride)
                xs = (torch.arange(width, device=boxes.device) + 0.5) * int(stride)
                grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
                center_x = grid_x + assigned.box[..., 0] * int(stride)
                center_y = grid_y + assigned.box[..., 1] * int(stride)
                restored = torch.stack(
                    (
                        center_x - assigned.box[..., 2] * int(stride) * 0.5,
                        center_y - assigned.box[..., 3] * int(stride) * 0.5,
                        center_x + assigned.box[..., 2] * int(stride) * 0.5,
                        center_y + assigned.box[..., 3] * int(stride) * 0.5,
                    ),
                    dim=-1,
                )
                chosen = restored[positive]
                values = box_iou(predicted[positive], chosen).diag()
                owners = box_iou(chosen, boxes).argmax(dim=1)
                encoded_prediction = level["box"][batch_index].permute(1, 2, 0)[positive]
                encoded_target = assigned.box[positive]
                logit = level.get("box_logit")
                raw_pair = None
                if logit is not None and logit.ndim == 4 and logit.shape[1] == 4:
                    raw_pair = logit[batch_index].permute(1, 2, 0)[positive]
                objectness = level["objectness"][batch_index, 0].sigmoid()[positive]
                class_argmax = level["logits"][batch_index].argmax(dim=0)[positive]
                coordinates = positive.nonzero(as_tuple=False)
                for slot in range(values.shape[0]):
                    owner = int(owners[slot])
                    prediction = encoded_prediction[slot]
                    target_box = encoded_target[slot]
                    xyxy = predicted[positive][slot]
                    raw_size = None
                    if raw_pair is not None:
                        raw_size = [_num(float(raw_pair[slot, 2])), _num(float(raw_pair[slot, 3]))]
                    dx = float(prediction[0])
                    dy = float(prediction[1])
                    width = float(prediction[2])
                    height_value = float(prediction[3])
                    located[owner] = {
                        "stride": int(stride),
                        "row": int(coordinates[slot, 0]),
                        "column": int(coordinates[slot, 1]),
                        "target": [_num(float(value)) for value in target_box.detach()],
                        "predicted": [_num(dx), _num(dy), _num(width), _num(height_value)],
                        "rawSize": raw_size,
                        "box": [_num(float(value)) for value in xyxy.detach()],
                        "targetBox": [_num(float(value)) for value in chosen[slot].detach()],
                        "cellIou": _num(float(values[slot])),
                        "centerL1": _num(float(nn.functional.smooth_l1_loss(prediction[:2], target_box[:2], reduction="sum"))),
                        "sizeL1": _num(float(nn.functional.smooth_l1_loss(prediction[2:], target_box[2:], reduction="sum"))),
                        "giou": _num(float(giou_loss(xyxy.unsqueeze(0), chosen[slot].unsqueeze(0))[0])),
                        "offsetSaturated": abs(dx) > 0.45 or abs(dy) > 0.45,
                        "sizeSaturated": width < math.exp(-3.5) or width > math.exp(3.5) or height_value < math.exp(-3.5) or height_value > math.exp(3.5),
                        "objectness": _num(float(objectness[slot])),
                        "classArgmax": int(class_argmax[slot]),
                    }
            image_rows = []
            for index, box in enumerate(boxes.detach()):
                width = float(box[2] - box[0])
                height = float(box[3] - box[1])
                found = located.get(index, {})
                best_iou = 0.0 if overlap is None else float(overlap[:, index].max())
                best_class = None
                if overlap is not None:
                    best_class = int(decoded[int(overlap[:, index].argmax()), 5])
                class8_iou = 0.0 if class8_overlap is None else float(class8_overlap[:, index].max())
                image_rows.append(
                    {
                        "image": batch_index,
                        "index": index,
                        "label": int(target["labels"][index]),
                        "className": _CLASS_NAMES[int(target["labels"][index])],
                        "width": _num(width),
                        "height": _num(height),
                        "decodedIou": _num(best_iou),
                        "decodedClass": best_class,
                        "class8Iou": _num(class8_iou),
                        **found,
                    }
                )
            rows.extend(image_rows)
    if training:
        model.train()
    return rows


def _smallest_index(rows: list[dict[str, object]]) -> int:
    cones = [row for row in rows if row["className"] == "cone"] or rows
    return int(min(cones, key=lambda row: float(row["width"]) * float(row["height"]))["index"])


def _events(snapshots: list[dict[str, object]], object_index: int) -> dict[str, object]:
    series = []
    assignment = []
    for snapshot in snapshots:
        row = next(item for item in snapshot["objects"] if int(item["index"]) == object_index and int(item["image"]) == 0)
        series.append((int(snapshot["update"]), row.get("cellIou"), row.get("decodedIou"), row.get("class8Iou")))
        assignment.append((row.get("stride"), row.get("row"), row.get("column")))
    peak_value = -1.0
    peak_update = 0
    drop = 0.0
    drop_update = 0
    drop_from = 0
    rise = 0.0
    rise_update = 0
    previous = series[0][1]
    for update, cell, _decoded, _class8 in series:
        if cell is None:
            continue
        if previous is not None and cell - float(previous) > rise:
            rise = float(cell) - float(previous)
            rise_update = update
        if float(cell) >= peak_value:
            peak_value = float(cell)
            peak_update = update
        if peak_value - float(cell) > drop:
            drop = peak_value - float(cell)
            drop_update = update
            drop_from = peak_update
        previous = cell
    unique_cells = sorted({item for item in assignment})
    final = series[-1]
    return {
        "index": object_index,
        "assignment": [{"stride": item[0], "row": item[1], "column": item[2]} for item in unique_cells],
        "assignmentConstant": len(unique_cells) == 1,
        "peakCellIou": _num(peak_value),
        "peakUpdate": peak_update,
        "largestRise": _num(rise),
        "largestRiseUpdate": rise_update,
        "largestDropFromPeak": _num(drop),
        "dropFromUpdate": drop_from,
        "dropAtUpdate": drop_update,
        "finalCellIou": final[1],
        "finalDecodedIou": final[2],
        "finalClass8Iou": final[3],
        "cellDecodedGap": None if final[1] is None or final[3] is None else _num(float(final[1]) - float(final[3])),
    }


def _failure_kind(event: dict[str, object]) -> str:
    if not event["assignmentConstant"]:
        return "assignment"
    gap = event["cellDecodedGap"]
    cell = event["finalCellIou"]
    if gap is not None and cell is not None and float(gap) > 0.05 and float(cell) >= 0.5:
        return "decode"
    return "optimization"


def _prepare_run(device: torch.device, seed: int, deterministic: bool, state: dict[str, torch.Tensor], recipe: Recipe) -> tuple[AirportVisionNet, torch.optim.AdamW]:
    _determinism(deterministic)
    torch.manual_seed(seed)
    if device.type == "cuda" and deterministic:
        torch.cuda.manual_seed_all(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = _load(state, device, recipe)
    return model, _optimizer(model, recipe)


def train_cone(
    state: dict[str, torch.Tensor],
    image: torch.Tensor,
    target: dict,
    device: torch.device,
    recipe: Recipe,
    *,
    seed: int,
    deterministic: bool = True,
    steps: int = _STEPS,
    component_period: int = 20,
) -> dict[str, object]:
    model, optimizer = _prepare_run(device, seed, deterministic, state, recipe)
    images = image.unsqueeze(0)
    targets = [target]
    trace = []
    measurements = []
    initial_objects = _objects(model, images, targets, "greedy")
    snapshots = [{"update": 0, "objects": initial_objects}]
    smallest = _smallest_index(initial_objects)
    for step in range(steps):
        measure = component_period > 0 and (step % component_period == 0 or step == steps - 1)
        row, measurement = _train_step(model, optimizer, images, targets, recipe, "greedy", step, measure=measure)
        trace.append(row)
        if measurement is not None:
            measurement["step"] = step
            measurements.append(_slim_measurement(measurement, keep_matrix=step % 20 == 0 or step == steps - 1))
        snapshots.append({"update": step + 1, "objects": _objects(model, images, targets, "greedy")})
        if step % 40 == 0:
            print(json.dumps({"cone": recipe.name, "seed": seed, "step": step, "loss": row["total"]}), flush=True)
    event = _events(snapshots, smallest)
    from app.research.airportvisionnet.geometry_recovery import _measure as cone_measure

    measured = cone_measure(model, image, target, device)
    decoded = measured.pop("decoded")
    measured.pop("timingOrigin", None)
    scored = _score(decoded, target)
    path = _RUNS / f"gradient-diagnostics-cone-{recipe.name}-seed-{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state": model.state_dict(),
            "recipe": recipe.name,
            "seed": seed,
            "clip": recipe.clip,
            "boxL1": recipe.box_l1,
            "sizeTransform": recipe.size_transform,
        },
        path,
    )
    cell = measured["meanCellIou"]
    ap50 = scored["corrected"]["ap50"]
    passed = bool(
        measured["positiveCells"] == 4
        and measured["decodedClassIndexes"] in ([], [8])
        and measured["decodedBoxes"] <= 8
        and ap50 is not None
        and float(ap50) >= 0.75
        and cell is not None
        and float(cell) >= 0.75
    )
    return {
        "tag": recipe.name,
        "seed": seed,
        "deterministic": deterministic,
        "steps": steps,
        "clip": recipe.clip,
        "boxL1": recipe.box_l1,
        "normalize": recipe.normalize,
        "localizationScale": recipe.localization_scale,
        "warmupSteps": recipe.warmup_steps,
        "localizationLr": recipe.localization_lr,
        "sizeBiasByStride": list(recipe.size_bias_by_stride),
        "sizeTransform": recipe.size_transform,
        "smallestIndex": smallest,
        "event": event,
        "failureKind": _failure_kind(event),
        "coneGate": "PASS" if passed else "FAIL",
        "cellIou": cell,
        "positiveCells": measured["positiveCells"],
        "decodedBoxes": measured["decodedBoxes"],
        "decodedClassIndexes": measured["decodedClassIndexes"],
        "scores": scored,
        "initialLoss": trace[0]["total"],
        "finalLoss": trace[-1]["total"],
        "minPreclipNorm": min(float(row["preclipNorm"]) for row in trace),
        "maxPreclipNorm": max(float(row["preclipNorm"]) for row in trace),
        "nonfiniteSteps": sum(1 for row in trace if not row["finite"]),
        "trace": trace,
        "measurements": measurements,
        "snapshots": snapshots,
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "checkpoint": str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
    }


def train_four(
    state: dict[str, torch.Tensor],
    prepared: list[tuple[torch.Tensor, dict]],
    device: torch.device,
    recipe: Recipe,
    *,
    seed: int,
    steps: int = _STEPS,
    component_period: int = 20,
    snapshot_period: int = 20,
) -> dict[str, object]:
    model, optimizer = _prepare_run(device, seed, True, state, recipe)
    images = torch.stack([image for image, _target in prepared])
    targets = [target for _image, target in prepared]
    trace = []
    measurements = []
    snapshots = [{"update": 0, "objects": _objects(model, images, targets, "global")}]
    for step in range(steps):
        measure = component_period > 0 and (step % component_period == 0 or step == steps - 1)
        row, measurement = _train_step(model, optimizer, images, targets, recipe, "global", step, measure=measure)
        trace.append(row)
        if measurement is not None:
            measurement["step"] = step
            measurements.append(_slim_measurement(measurement, keep_matrix=step % 20 == 0 or step == steps - 1))
        if step % snapshot_period == snapshot_period - 1 or step == steps - 1:
            snapshots.append({"update": step + 1, "objects": _objects(model, images, targets, "global")})
        if step % 40 == 0:
            print(json.dumps({"four": recipe.name, "seed": seed, "step": step, "loss": row["total"]}), flush=True)
    measured = _measure(model, prepared, device, "global", 0.5, 1)
    coverage = []
    predictions = []
    truths = []
    for (image, target), image_row in zip(prepared, measured["perImage"], strict=True):
        decoded = image_row.pop("decoded")
        predictions.append(
            {
                "boxes": decoded[:, :4].detach().cpu() if decoded.numel() else torch.zeros((0, 4)),
                "scores": decoded[:, 4].detach().cpu() if decoded.numel() else torch.zeros(0),
                "labels": decoded[:, 5].detach().cpu().long() if decoded.numel() else torch.zeros(0, dtype=torch.long),
            }
        )
        truths.append(
            {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
                "ignore": target["ignore_boxes"].detach().cpu(),
            }
        )
        coverage.append(_coverage(target, device, "global", 0.5, 1))
    corrected = summarize_detections(predictions, truths, _NAMES)
    present = {
        name: values
        for name, values in corrected["perClass"].items()
        if isinstance(values, dict) and values.get("groundTruth")
    }
    path = _RUNS / f"gradient-diagnostics-four-{recipe.name}-seed-{seed}.pt"
    torch.save(
        {"state": model.state_dict(), "recipe": recipe.name, "seed": seed, "sizeTransform": recipe.size_transform},
        path,
    )
    ground_truth = int(corrected["groundTruth"])
    recall = corrected["recallAt50"]
    precision = corrected["precisionAt50"]
    true_positive = 0 if recall is None else int(round(float(recall) * ground_truth))
    if precision is None or float(precision) == 0.0:
        false_positive = 0
    else:
        false_positive = int(round(true_positive * (1.0 - float(precision)) / float(precision)))
    return {
        "tag": recipe.name,
        "seed": seed,
        "steps": steps,
        "clip": recipe.clip,
        "normalize": recipe.normalize,
        "localizationScale": recipe.localization_scale,
        "warmupSteps": recipe.warmup_steps,
        "localizationLr": recipe.localization_lr,
        "sizeTransform": recipe.size_transform,
        "assigned": sum(int(row["boxesSupervised"]) for row in coverage),
        "eligible": sum(int(row["boxes"]) for row in coverage),
        "unmatched": [row["unmatched"] for row in coverage],
        "cellIou": measured["meanCellIou"],
        "positiveCells": measured["positiveCells"],
        "classificationAccuracy": measured["classificationAccuracy"],
        "ignoredObjectnessMean": measured["ignoredObjectnessMean"],
        "ignoredObjectnessMax": measured["ignoredObjectnessMax"],
        "ignoredCellsAboveDecodeGate": measured["ignoredCellsAboveDecodeGate"],
        "ap50": corrected["ap50"],
        "precisionAt50": corrected["precisionAt50"],
        "recallAt50": corrected["recallAt50"],
        "groundTruth": ground_truth,
        "perClass": present,
        "counts": {
            "truePositives": true_positive,
            "falsePositives": false_positive,
            "falseNegatives": ground_truth - true_positive,
        },
        "initialLoss": trace[0]["total"],
        "finalLoss": trace[-1]["total"],
        "minPreclipNorm": min(float(row["preclipNorm"]) for row in trace),
        "maxPreclipNorm": max(float(row["preclipNorm"]) for row in trace),
        "nonfiniteSteps": sum(1 for row in trace if not row["finite"]),
        "trace": trace,
        "measurements": measurements,
        "snapshots": snapshots,
        "parameters": model.parameter_count(),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "checkpoint": str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
    }


def attribute_batch(
    state: dict[str, torch.Tensor],
    images: torch.Tensor,
    targets: list[dict],
    device: torch.device,
    assignment: str,
    recipe: Recipe,
    *,
    per_class: bool = False,
) -> dict[str, object]:
    model = _load(state, device, recipe)
    model.train()
    outputs = model(images)
    terms = detection_terms(
        outputs,
        targets,
        box_l1=recipe.box_l1,
        ignore_objectness_prior=_PRIOR,
        center_assignment=assignment,
        per_class=per_class,
    )
    main = assemble_main(terms, recipe.normalize, recipe.localization_scale)
    measured = measure_components(model, terms, main, recipe)
    class_rows = []
    if per_class and terms.class_localization:
        named = _named(model)
        parameters = [parameter for _name, parameter in named]
        divisor = max(terms.positives, 1)
        class_grads = {}
        for class_id, tensor in terms.class_localization.items():
            class_grads[class_id] = _vectors(named, _grad(tensor / divisor, parameters))
        for class_id, vectors in class_grads.items():
            class_rows.append(
                {
                    "className": _CLASS_NAMES[class_id],
                    "scalar": _num(float(terms.class_localization[class_id].detach()) / divisor),
                    "backboneL2": _l2(vectors["backbone"]),
                    "fusionL2": _l2(vectors["fusion"]),
                    "localizationL2": _l2(vectors["localization"]),
                }
            )
        aircraft = class_grads.get(0)
        others = [vectors for class_id, vectors in class_grads.items() if class_id != 0]
        if aircraft is not None and others:
            def _sum(domain: str) -> torch.Tensor:
                total = others[0][domain]
                for vectors in others[1:]:
                    total = total + vectors[domain]
                return total

            measured["aircraftVersusOtherLocalizationCosine"] = {
                "backbone": _num(cosine(aircraft["backbone"], _sum("backbone"))),
                "fusion": _num(cosine(aircraft["fusion"], _sum("fusion"))),
                "detectionStem": _num(cosine(aircraft["detection_stem"], _sum("detection_stem"))),
                "localizationHead": _num(cosine(aircraft["localization"], _sum("localization"))),
            }
        measured["classLocalization"] = class_rows
    measured["objects"] = _objects(model, images, targets, assignment)
    return measured


def _state_from_seed(device: torch.device, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    model = _model(device)
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _shared_cone_state(device: torch.device) -> tuple[dict[str, torch.Tensor], bool]:
    path = _RUNS / "evaluation-stability-cone-init.pt"
    fresh = _state_from_seed(device, 4101)
    if not path.is_file():
        return fresh, True
    saved = torch.load(path, map_location="cpu", weights_only=True)
    matches = all(torch.equal(saved[key], fresh[key]) for key in fresh)
    return ({key: value.detach().cpu().clone() for key, value in saved.items()}, matches)


def _parameter_delta(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> dict[str, float]:
    totals = {group: 0.0 for group in _GROUPS}
    peaks = {group: 0.0 for group in _GROUPS}
    for name, value in left.items():
        if not torch.is_floating_point(value):
            continue
        group = group_of(name)
        if group not in totals:
            continue
        delta = (value - right[name]).float()
        totals[group] += float(delta.pow(2).sum())
        peaks[group] = max(peaks[group], float(delta.abs().max()))
    return {
        "rms": {group: _num(math.sqrt(value)) or 0.0 for group, value in totals.items()},
        "maxAbs": {group: _num(value) or 0.0 for group, value in peaks.items()},
    }


def clip_invariance(
    state: dict[str, torch.Tensor],
    image: torch.Tensor,
    target: dict,
    device: torch.device,
    steps: int = 20,
) -> dict[str, object]:
    """Same initialization, two clip caps. Adam sees a global scale plus the unclipped prior."""
    first = train_cone(state, image, target, device, Recipe(name="clip-probe-1", clip=1.0), seed=4101, steps=steps, component_period=steps)
    second = train_cone(state, image, target, device, Recipe(name="clip-probe-10", clip=10.0), seed=4101, steps=steps, component_period=steps)
    left = torch.load(_RUNS / "gradient-diagnostics-cone-clip-probe-1-seed-4101.pt", map_location="cpu", weights_only=True)["state"]
    right = torch.load(_RUNS / "gradient-diagnostics-cone-clip-probe-10-seed-4101.pt", map_location="cpu", weights_only=True)["state"]
    return {
        "steps": steps,
        "parameterDelta": _parameter_delta(left, right),
        "clip1FinalCellIou": first["snapshots"][-1]["objects"],
        "clip10FinalCellIou": second["snapshots"][-1]["objects"],
        "clip1MinPreclip": first["minPreclipNorm"],
        "clip10MinPreclip": second["minPreclipNorm"],
        "clip1Loss": [first["initialLoss"], first["finalLoss"]],
        "clip10Loss": [second["initialLoss"], second["finalLoss"]],
    }


def _plot(runs: list[dict[str, object]]) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    baselines = [run for run in runs if run["tag"] == "baseline"]
    for axis, run in zip(axes, baselines, strict=False):
        for index in range(4):
            updates = []
            values = []
            for snapshot in run["snapshots"]:
                row = next(item for item in snapshot["objects"] if int(item["index"]) == index)
                if row.get("cellIou") is None:
                    continue
                updates.append(int(snapshot["update"]))
                values.append(float(row["cellIou"]))
            width = next(item["width"] for item in run["snapshots"][0]["objects"] if int(item["index"]) == index)
            height = next(item["height"] for item in run["snapshots"][0]["objects"] if int(item["index"]) == index)
            axis.plot(updates, values, label=f"{index}: {width:.2f}×{height:.2f}")
        axis.axhline(0.5, color="black", linewidth=0.6, linestyle=":")
        axis.set_title(f"seed {run['seed']} baseline")
        axis.set_xlabel("update")
        axis.set_ylim(0.0, 1.0)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("positive-cell IoU")
    figure.tight_layout()
    path = _DOCS / "gradient-diagnostics-cone-iou.png"
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")


def _public_measurement(measured: dict[str, object]) -> dict[str, object]:
    return measured


def _slim_measurement(measurement: dict[str, object], keep_matrix: bool) -> dict[str, object]:
    """Keep the norms and conflicts at every step. The full cosine matrix is sparse."""
    domains = ("backbone", "fusion", "detection_stem", "objectness", "classification", "localization")
    names = list(_SPLITS) + list(_HEADLINE)
    slim: dict[str, object] = {
        "step": measurement["step"],
        "scalars": measurement["scalars"],
        "counts": measurement["counts"],
        "l2": {name: {domain: measurement["l2"][name][domain] for domain in domains} for name in names},
        "projection": measurement["projection"],
        "competing": measurement["competing"],
        "preclipL2": measurement["preclipL2"],
        "clipScale": measurement["clipScale"],
        "postclipL2": measurement["postclipL2"],
        "priorObjectnessHeadL2": measurement["priorObjectnessHeadL2"],
        "objectnessHeadPreclipL2": measurement["objectnessHeadPreclipL2"],
        "objectnessHeadPostclipL2": measurement["objectnessHeadPostclipL2"],
        "objectnessHeadAfterPriorL2": measurement["objectnessHeadAfterPriorL2"],
        "priorCosineWithClippedMainOnObjectness": measurement["priorCosineWithClippedMainOnObjectness"],
        "finite": measurement["finite"],
        "maxAbsGrad": measurement["maxAbsGrad"],
        "reconstructionMaxAbs": measurement["reconstructionMaxAbs"],
    }
    if keep_matrix:
        slim["cosineNames"] = measurement["cosineNames"]
        slim["cosine"] = {domain: measurement["cosine"][domain] for domain in ("backbone", "fusion", "detection_stem")}
    return slim


def _write(record: dict[str, object]) -> Path:
    path = _DOCS / "gradient-diagnostics.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def _phase1(device: torch.device, image: torch.Tensor, target: dict, prepared: list, shared: dict, fresh: dict, matches: bool) -> dict[str, object]:
    recipe = Recipe()
    four_images = torch.stack([item[0] for item in prepared])
    four_targets = [item[1] for item in prepared]
    attribution = {
        "sharedInitMatchesFreshSeed4101": matches,
        "coneShared4101": _public_measurement(attribute_batch(shared, image.unsqueeze(0), [target], device, "greedy", recipe)),
        "coneFresh4102": _public_measurement(attribute_batch(fresh[4102], image.unsqueeze(0), [target], device, "greedy", recipe)),
        "fourFresh4101": _public_measurement(attribute_batch(fresh[4101], four_images, four_targets, device, "global", recipe, per_class=True)),
        "fourFresh4102": _public_measurement(attribute_batch(fresh[4102], four_images, four_targets, device, "global", recipe, per_class=True)),
    }
    probe = clip_invariance(shared, image, target, device, steps=20)
    return {
        "frozenTestUsed": False,
        "threshold": 0.05,
        "nmsIou": 0.5,
        "prior": _PRIOR,
        "slots": 1,
        "referenceFourImageAp50": 0.9112770642389316,
        "referenceFourImageAircraftAp50": 0.5563853211946582,
        "referenceConeCellIou": 0.7486306726932526,
        "attribution": attribution,
        "clipProbe": {
            "steps": probe["steps"],
            "parameterDelta": probe["parameterDelta"],
            "clip1MinPreclip": probe["clip1MinPreclip"],
            "clip10MinPreclip": probe["clip10MinPreclip"],
            "clip1Loss": probe["clip1Loss"],
            "clip10Loss": probe["clip10Loss"],
            "clip1CellIou": [row.get("cellIou") for row in probe["clip1FinalCellIou"]],
            "clip10CellIou": [row.get("cellIou") for row in probe["clip10FinalCellIou"]],
        },
    }


def main(phase: str = "all") -> None:
    device = _device()
    image, target = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    shared, matches = _shared_cone_state(device)
    fresh = {seed: _state_from_seed(device, seed) for seed in (4101, 4102)}
    if phase == "phase2":
        record = json.loads((_DOCS / "gradient-diagnostics.json").read_text(encoding="utf-8"))
    else:
        record = _phase1(device, image, target, prepared, shared, fresh, matches)
        if phase == "phase1":
            path = _write(record)
            _determinism(False)
            print(
                json.dumps(
                    {
                        "wrote": str(path),
                        "phase": "phase1",
                        "reconstruction": record["attribution"]["coneShared4101"]["reconstructionMaxAbs"],
                    }
                ),
                flush=True,
            )
            return
    cone_runs = [
        train_cone(shared, image, target, device, Recipe(name="baseline"), seed=4101, component_period=1),
        train_cone(fresh[4102], image, target, device, Recipe(name="baseline"), seed=4102, component_period=1),
        train_cone(fresh[4102], image, target, device, Recipe(name="l1-4", box_l1=4.0), seed=4102, component_period=1),
        train_cone(fresh[4102], image, target, device, Recipe(name="clip-10", clip=10.0), seed=4102, component_period=1),
    ]
    four = train_four(fresh[4101], prepared, device, Recipe(name="baseline"), seed=4101)
    record["coneRuns"] = cone_runs
    record["fourImageBaseline"] = four
    record["plot"] = _plot(cone_runs)
    path = _write(record)
    _determinism(False)
    print(
        json.dumps(
            {
                "wrote": str(path),
                "cone": [
                    {
                        "tag": run["tag"],
                        "seed": run["seed"],
                        "gate": run["coneGate"],
                        "iou": run["cellIou"],
                        "small": run["event"]["finalCellIou"],
                        "kind": run["failureKind"],
                        "drop": run["event"]["largestDropFromPeak"],
                    }
                    for run in cone_runs
                ],
                "fourAp": four["ap50"],
                "aircraft": four["perClass"].get("aircraft", {}).get("ap50"),
                "assigned": four["assigned"],
            }
        ),
        flush=True,
    )


def _floor_updates(run: dict[str, object]) -> list[int]:
    floor = math.exp(-4.0)
    counts = []
    for index in range(4):
        stuck = 0
        for snapshot in run["snapshots"]:
            row = next(item for item in snapshot["objects"] if int(item["index"]) == index and int(item["image"]) == 0)
            predicted = row.get("predicted")
            if isinstance(predicted, list) and (abs(float(predicted[2]) - floor) < 1e-4 or abs(float(predicted[3]) - floor) < 1e-4):
                stuck += 1
        counts.append(stuck)
    return counts


def _append_remedy(name: str, payload: dict[str, object]) -> Path:
    path = _DOCS / "gradient-diagnostics.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    remedies = dict(record.get("remedies", {}))
    remedies[name] = payload
    record["remedies"] = remedies
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path


def remedy_size_init() -> None:
    """One change: initialize each stride's width and height bias from its assigned boxes."""
    device = _device()
    image, target = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    shared, _matches = _shared_cone_state(device)
    cone_bias = size_bias_from_targets([target], "greedy", image_size=int(image.shape[-1]))
    four_bias = size_bias_from_targets([item[1] for item in prepared], "global", image_size=int(image.shape[-1]))
    cone_recipe = Recipe(name="size-init", size_bias_by_stride=cone_bias)
    four_recipe = Recipe(name="size-init", size_bias_by_stride=four_bias)
    cone_runs = []
    for seed in (4101, 4102, 4103):
        state = shared if seed == 4101 else _state_from_seed(device, seed)
        run = train_cone(state, image, target, device, cone_recipe, seed=seed, component_period=40)
        run["widthOrHeightFloorUpdates"] = _floor_updates(run)
        cone_runs.append(run)
    passed = [run for run in cone_runs if run["coneGate"] == "PASS"]
    stable = len(passed) >= 2 and any(int(run["seed"]) != 4101 for run in passed)
    four_runs = []
    if stable:
        for seed in (4101, 4102):
            four_runs.append(
                train_four(_state_from_seed(device, seed), prepared, device, four_recipe, seed=seed, component_period=40)
            )
    path = _append_remedy(
        "size-init",
        {
            "coneBias": [list(item) for item in cone_bias],
            "fourBias": [list(item) for item in four_bias],
            "why": "Every cone starts near one stride in both sides. The exp clamp then traps whichever side the early spike drives through the target.",
            "coneRuns": cone_runs,
            "stableAcrossSeeds": stable,
            "fourImageRuns": four_runs,
        },
    )
    _determinism(False)
    print(
        json.dumps(
            {
                "wrote": str(path),
                "stable": stable,
                "coneBias": [list(item) for item in cone_bias],
                "fourBias": [list(item) for item in four_bias],
                "cone": [
                    {
                        "seed": run["seed"],
                        "gate": run["coneGate"],
                        "iou": run["cellIou"],
                        "small": run["event"]["finalCellIou"],
                        "floor": run["widthOrHeightFloorUpdates"],
                        "ap": run["scores"]["corrected"]["ap50"],
                    }
                    for run in cone_runs
                ],
                "four": [
                    {
                        "seed": run["seed"],
                        "ap": run["ap50"],
                        "aircraft": run["perClass"].get("aircraft", {}).get("ap50"),
                        "assigned": run["assigned"],
                        "counts": run["counts"],
                    }
                    for run in four_runs
                ],
            }
        ),
        flush=True,
    )


def remedy_warmup() -> None:
    """One change: linear warmup for 40 steps, the shared early-loss spike."""
    device = _device()
    image, target = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    shared, _matches = _shared_cone_state(device)
    recipe = Recipe(name="warmup-40", warmup_steps=40)
    cone_runs = []
    for seed in (4101, 4102, 4103):
        state = shared if seed == 4101 else _state_from_seed(device, seed)
        run = train_cone(state, image, target, device, recipe, seed=seed, component_period=40)
        run["widthOrHeightFloorUpdates"] = _floor_updates(run)
        cone_runs.append(run)
    passed = [run for run in cone_runs if run["coneGate"] == "PASS"]
    stable = len(passed) >= 2 and any(int(run["seed"]) != 4101 for run in passed)
    four_runs = []
    if stable:
        for seed in (4101, 4102):
            four_runs.append(train_four(_state_from_seed(device, seed), prepared, device, recipe, seed=seed, component_period=40))
    path = _append_remedy(
        "warmup-40",
        {
            "warmupSteps": 40,
            "why": "Both cone seeds spike above loss 100 by step 40 and a box side reaches the exp(-4) floor.",
            "coneRuns": cone_runs,
            "stableAcrossSeeds": stable,
            "fourImageRuns": four_runs,
        },
    )
    _determinism(False)
    print(
        json.dumps(
            {
                "wrote": str(path),
                "stable": stable,
                "cone": [
                    {
                        "seed": run["seed"],
                        "gate": run["coneGate"],
                        "iou": run["cellIou"],
                        "small": run["event"]["finalCellIou"],
                        "floor": run["widthOrHeightFloorUpdates"],
                        "ap": run["scores"]["corrected"]["ap50"],
                    }
                    for run in cone_runs
                ],
                "four": [
                    {"seed": run["seed"], "ap": run["ap50"], "aircraft": run["perClass"].get("aircraft", {}).get("ap50"), "assigned": run["assigned"]}
                    for run in four_runs
                ],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command == "remedy-warmup":
        remedy_warmup()
    elif command == "remedy-size-init":
        remedy_size_init()
    else:
        main(command)
