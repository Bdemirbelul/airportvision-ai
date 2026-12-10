"""Versioned AirportVisionNet training recipe.

``airportvisionnet-v2-restart300-total550`` is 300 AdamW updates from a
random initialization, one fresh AdamW, then 250 updates that keep those
moments. The historical E0 fine-tune also re-seeded the torch generators at
the reset. That re-seed is recorded here as a separate historical boundary.
It is not an optimizer-state change.

The official score threshold stays 0.05. Gate 2 is the four-image rule written
in v0.2.2 and repeated through v0.2.8: macro AP50, precision, and recall each
at least 0.90 on every seed. A mean does not replace a seed.
"""

from __future__ import annotations

import torch

RECIPE_NAME = "airportvisionnet-v2-restart300-total550"
RESET_STEP = 300
TOTAL_STEPS = 550
EXTENSION_STEPS = (575, 600, 625, 650)
MILESTONES = (0, 100, 200, 300, 400, 450, 500, 550)
SEEDS = (4101, 4102, 4103)
SCORE_THRESHOLD = 0.05
NMS_IOU = 0.5
MAX_DETECTIONS = 100
GATE_AP50 = 0.90
GATE_PRECISION = 0.90
GATE_RECALL = 0.90
MATERIAL_AP_GAP = 0.02
COMMON_ENDPOINT = 1000
CONTINUATION_START = 600
CONTINUATION_MILESTONES = (650, 700, 750, 800, 850, 900, 950, 1000)
LATE_UPDATES = 200
LATE_ENDPOINT = 1200


def recipe_config() -> dict[str, object]:
    return {
        "name": RECIPE_NAME,
        "initialization": "random",
        "totalSteps": TOTAL_STEPS,
        "resetStep": RESET_STEP,
        "resets": 1,
        "milestones": list(MILESTONES),
        "extension": list(EXTENSION_STEPS),
        "optimizer": "AdamW",
        "lr": 1e-4,
        "betas": [0.9, 0.999],
        "eps": 1e-8,
        "weightDecay": 1e-4,
        "clip": 1.0,
        "scheduler": None,
        "sigma": 0.01,
        "attentionWeight": 1.0,
        "relativeCenterWeight": 0.0,
        "auxiliaryLogSizeWeight": 0.0,
        "backgroundNorm": "matched",
        "batchSize": 4,
        "augmentation": None,
        "scoreThreshold": SCORE_THRESHOLD,
        "nmsIou": NMS_IOU,
        "maxDetections": MAX_DETECTIONS,
        "historicalReseedAtReset": True,
        "selection": (
            "If step 550 meets AP50, precision, and recall of 0.90, the frozen budget is 550. "
            "Otherwise extend without another reset and take the earliest milestone in "
            "550, 575, 600, 625, 650 that meets all three. If none do, take the milestone "
            "with the largest minimum of those three metrics. Seeds 4102 and 4103 use that "
            "same budget and are scored at that step."
        ),
    }


def new_adamw(model: torch.nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-4)


def assert_resume(completed: int, resets_applied: int) -> None:
    if completed < RESET_STEP and resets_applied != 0:
        raise RuntimeError("A reset is recorded before step 300.")
    if completed == RESET_STEP and resets_applied not in (0, 1):
        raise RuntimeError("Step 300 must have either zero resets or one reset.")
    if completed > RESET_STEP and resets_applied != 1:
        raise RuntimeError("Resume after step 300 requires exactly one optimizer reset.")
    if resets_applied > 1:
        raise RuntimeError("The recipe allows one optimizer reset.")


def reset_optimizer(model: torch.nn.Module, completed: int, resets_applied: int) -> tuple[torch.optim.AdamW, int]:
    """Replace AdamW moments. Parameters and learning rate stay as they are."""
    if completed != RESET_STEP:
        raise RuntimeError("The optimizer reset is only legal at step 300.")
    if resets_applied != 0:
        raise RuntimeError("Optimizer reset already applied.")
    before = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer = new_adamw(model)
    after = model.state_dict()
    for key, value in before.items():
        if not torch.equal(value, after[key]):
            raise RuntimeError("Optimizer reset changed a model parameter.")
    if float(optimizer.param_groups[0]["lr"]) != 1e-4:
        raise RuntimeError("Optimizer reset changed the learning rate.")
    return optimizer, 1


def reseed_historical_boundary(seed: int) -> None:
    """Repeat the generator reset that the E0 fine-tune performed at its start."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def meets_gate(metrics: dict[str, object]) -> bool:
    return (
        float(metrics["ap50"]) >= GATE_AP50
        and float(metrics["precisionAt50"]) >= GATE_PRECISION
        and float(metrics["recallAt50"]) >= GATE_RECALL
    )


def choose_budget(milestones: dict[int, dict[str, object]]) -> int:
    order = (TOTAL_STEPS, *EXTENSION_STEPS)
    present = [step for step in order if step in milestones]
    if not present:
        raise RuntimeError("No milestone is available for checkpoint selection.")
    for step in present:
        if meets_gate(milestones[step]):
            return step

    def _floor(step: int) -> float:
        row = milestones[step]
        return min(float(row["ap50"]), float(row["precisionAt50"]), float(row["recallAt50"]))

    return max(present, key=_floor)


def continuation_config() -> dict[str, object]:
    """The v0.2.10 budget. Every seed is scored at step 1000."""
    config = recipe_config()
    config["name"] = "airportvisionnet-v2-restart300-endpoint1000"
    config["parent"] = RECIPE_NAME
    config["continuationStart"] = CONTINUATION_START
    config["commonEndpoint"] = COMMON_ENDPOINT
    config["additionalUpdates"] = COMMON_ENDPOINT - CONTINUATION_START
    config["resetsDuringContinuation"] = 0
    config["milestones"] = [CONTINUATION_START, *CONTINUATION_MILESTONES]
    config["selection"] = (
        "All three seeds continue from their step-600 full state and are scored at step 1000. "
        "Intermediate milestones are diagnostic. A seed does not keep its own best checkpoint."
    )
    return config


def assert_continuation(completed: int, resets_applied: int) -> None:
    """The longer budget keeps the one reset that already happened."""
    assert_resume(completed, resets_applied)
    if completed < CONTINUATION_START:
        raise RuntimeError("Continuation starts from the frozen step-600 checkpoint.")
    if resets_applied != 1:
        raise RuntimeError("Continuation requires the single existing reset and no new one.")


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    """Change the step size. AdamW moments stay where they are."""
    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def choose_late_lr(median_preclip: float, stalled: bool, oscillating: bool) -> float | None:
    """Return a lower learning rate only when late training is stalled or oscillating.

    A seed that is still moving under the original 1e-4 step does not qualify.
    The thresholds are fixed before the extended run is scored.
    """
    if not stalled and not oscillating:
        return None
    if median_preclip < 2:
        return None
    if median_preclip >= 10:
        return 1e-5
    return 2e-5


def aggregate_seeds(seeds: dict[str, dict[str, object]]) -> dict[str, object]:
    """Mean, both standard deviations, and the worst seed. A mean is not a pass."""
    if set(seeds) != {str(seed) for seed in SEEDS}:
        raise RuntimeError("Aggregation requires seeds 4101, 4102, and 4103.")

    def _column(key: str) -> list[float]:
        return [float(seeds[str(seed)][key]) for seed in SEEDS]

    def _stats(values: list[float]) -> dict[str, float]:
        mean = sum(values) / len(values)
        population = (sum((value - mean) ** 2 for value in values) / len(values)) ** 0.5
        sample = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
        return {"mean": mean, "populationStd": population, "sampleStd": sample, "min": min(values), "max": max(values)}

    floors = {
        str(seed): min(float(seeds[str(seed)]["ap50"]), float(seeds[str(seed)]["precisionAt50"]), float(seeds[str(seed)]["recallAt50"]))
        for seed in SEEDS
    }
    worst = min(floors, key=floors.get)
    return {
        "ap50": _stats(_column("ap50")),
        "precisionAt50": _stats(_column("precisionAt50")),
        "recallAt50": _stats(_column("recallAt50")),
        "worstSeed": worst,
        "gate2": qualify_seeds(seeds)["gate2"],
    }


def qualify_seeds(seeds: dict[str, dict[str, object]]) -> dict[str, object]:
    per_seed = {seed: meets_gate(metrics) for seed, metrics in seeds.items()}
    required = {str(seed) for seed in SEEDS}
    return {
        "perSeed": per_seed,
        "gate2": set(seeds) == required and all(per_seed.values()),
    }
