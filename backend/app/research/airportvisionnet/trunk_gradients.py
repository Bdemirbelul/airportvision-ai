"""Shared-trunk gradient corrections. Both default off.

The trunk is the backbone, the feature pyramid, and the detection stem.
Those weights are read by every localization term. The box, objectness, and
class convolutions keep the raw gradient.

``normalize`` gives GIoU, center, and size equal L2 on the trunk and keeps
each direction. The reference norm is the mean of the nonzero task norms, so
a large task is shrunk and a small task is enlarged by the same rule.

``project`` is PCGrad on those three tasks. A task loses the part of its
trunk gradient that points against another task. A non-negative pair is
unchanged. The task order is fixed, so the projection does not draw a seed.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.gradient_diagnostics import component_tensors, group_of

TRUNK_GROUPS = ("backbone", "fusion", "detection_stem")
LOCALIZATION_TASKS = ("giou", "center", "size")


def equalize_norms(vectors: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the sum of vectors rescaled to their mean nonzero L2."""
    norms = [float(torch.linalg.vector_norm(vector)) for vector in vectors]
    active = [norm for norm in norms if norm > 1.0e-12]
    reference = sum(active) / len(active) if active else 0.0
    scaled = []
    scales = []
    for vector, norm in zip(vectors, norms, strict=True):
        scale = 1.0 if norm <= 1.0e-12 else reference / norm
        scales.append(scale)
        scaled.append(vector * scale)
    combined = scaled[0]
    for vector in scaled[1:]:
        combined = combined + vector
    return combined, {"reference": reference, "scales": scales, "norms": norms}


def project_conflicts(vectors: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float | int]]:
    """Drop the opposing part of each vector. The reference vectors stay original."""
    projected = []
    conflicts = 0
    pairs = 0
    for index, vector in enumerate(vectors):
        current = vector.clone()
        for other_index, other in enumerate(vectors):
            if other_index == index:
                continue
            pairs += 1
            denominator = torch.dot(other, other)
            if float(denominator) <= 1.0e-24:
                continue
            alignment = torch.dot(current, other)
            if float(alignment) < 0.0:
                current = current - (alignment / denominator) * other
                conflicts += 1
        projected.append(current)
    combined = projected[0]
    for vector in projected[1:]:
        combined = combined + vector
    return combined, {"conflicts": conflicts, "pairs": pairs}


def _trunk(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    return [
        parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and group_of(name) in TRUNK_GROUPS
    ]


def _flat(parameters: list[torch.nn.Parameter], grads: list[torch.Tensor | None]) -> torch.Tensor:
    parts = []
    for parameter, grad in zip(parameters, grads, strict=True):
        if grad is None:
            parts.append(torch.zeros(parameter.numel(), device=parameter.device, dtype=torch.float32))
        else:
            parts.append(grad.detach().reshape(-1).float())
    return torch.cat(parts) if parts else torch.zeros(1)


def _write(parameters: list[torch.nn.Parameter], flat: torch.Tensor) -> None:
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = flat[offset : offset + count].view_as(parameter).to(dtype=parameter.dtype)
        offset += count


def localization_vectors(terms: object, parameters: list[torch.nn.Parameter]) -> list[torch.Tensor]:
    """Trunk gradients of the reduced GIoU, center, and size terms, in that order."""
    pieces = component_tensors(terms, _stock_recipe())
    vectors = []
    for name in LOCALIZATION_TASKS:
        grads = torch.autograd.grad(pieces[name], parameters, retain_graph=True, allow_unused=True)
        vectors.append(_flat(parameters, list(grads)))
    return vectors


def _stock_recipe():
    from app.research.airportvisionnet.gradient_diagnostics import Recipe

    return Recipe()


def rewrite_trunk_gradients(model: torch.nn.Module, terms: object, mode: str) -> dict[str, object]:
    """Replace the trunk gradient and leave every head gradient in place.

    The difference between the balanced localization sum and the raw
    localization sum is added to the gradient already written by backward.
    Objectness, classification, and segmentation therefore stay on the trunk.
    """
    if mode not in {"normalize", "project"}:
        raise ValueError(f"Unknown trunk gradient mode {mode}.")
    parameters = _trunk(model)
    if not parameters:
        return {"mode": mode}
    vectors = localization_vectors(terms, parameters)
    raw_sum = vectors[0]
    for vector in vectors[1:]:
        raw_sum = raw_sum + vector
    if mode == "normalize":
        combined, detail = equalize_norms(vectors)
        detail = {
            "reference": detail["reference"],
            "scales": {name: detail["scales"][index] for index, name in enumerate(LOCALIZATION_TASKS)},
            "norms": {name: detail["norms"][index] for index, name in enumerate(LOCALIZATION_TASKS)},
        }
    else:
        combined, detail = project_conflicts(vectors)
    full = _flat(parameters, [parameter.grad for parameter in parameters])
    _write(parameters, full + (combined - raw_sum))
    detail["mode"] = mode
    return detail
