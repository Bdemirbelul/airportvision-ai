"""Training stages. Applying a stage changes ``requires_grad``. It does not optimize.

A. RGB detection.
B. Segmentation.
C. Shared multi-task learning.
D. Spatial evidence adapters.
E. Temporal feature learning.
F. End-to-end multi-task fine-tuning.
"""

from __future__ import annotations

from app.research.airportvisionnet.v1.model import parameter_count
from app.research.airportvisionnet.v1.multitask import MultiTaskModel

STAGE_MODULES: dict[str, tuple[str, ...]] = {
    "A": ("detector",),
    "B": ("segmentation",),
    "C": ("detector", "segmentation"),
    "D": ("adapter",),
    "E": ("temporal",),
    "F": ("detector", "segmentation", "adapter", "temporal"),
}
STAGE_OBJECTIVES = {
    "A": "detection",
    "B": "segmentation",
    "C": "multitask",
    "D": "detection",
    "E": "temporal",
    "F": "multitask",
}


def validate_stage(model: MultiTaskModel, stage: str) -> None:
    if stage not in STAGE_MODULES:
        raise ValueError(f"Unknown stage {stage!r}.")
    missing = [name for name in STAGE_MODULES[stage] if getattr(model, name) is None]
    if missing:
        raise ValueError(f"Stage {stage} needs {missing}, and those modules are not attached.")


def apply_stage(model: MultiTaskModel, stage: str) -> dict[str, object]:
    validate_stage(model, stage)
    trainable = set(STAGE_MODULES[stage])
    groups = []
    for name in ("detector", "segmentation", "adapter", "temporal"):
        module = getattr(model, name)
        if module is None:
            continue
        enabled = name in trainable
        for parameter in module.parameters():
            parameter.requires_grad = enabled
        groups.append({"name": name, "trainable": enabled, "parameters": parameter_count(module)})
    trainable_count = sum(int(group["parameters"]) for group in groups if group["trainable"])
    return {"stage": stage, "objective": STAGE_OBJECTIVES[stage], "groups": groups, "trainable_parameters": trainable_count}


def parameter_group_specs(model: MultiTaskModel, stage: str, base_lr: float, group_lrs: dict[str, float] | None = None) -> list[dict[str, object]]:
    """Name, learning rate, and the live parameters. This does not build an optimizer."""
    report = apply_stage(model, stage)
    rates = group_lrs or {}
    specs = []
    for group in report["groups"]:
        assert isinstance(group, dict)
        module = getattr(model, str(group["name"]))
        specs.append(
            {
                "name": group["name"],
                "lr": rates.get(str(group["name"]), base_lr if group["trainable"] else 0.0),
                "trainable": group["trainable"],
                "weight_decay": 0.05 if group["trainable"] else 0.0,
                "parameters": [parameter for parameter in module.parameters() if parameter.requires_grad],
            }
        )
    return specs
