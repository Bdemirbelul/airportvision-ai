"""Configuration for a future trainer. No optimizer is constructed.

``accept_future_trainer`` calls the training lock before it reads the rest of
the config into the returned manifest. Unauthorized calls raise and allocate
no optimization state.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from app.research.airportvisionnet.v1.objectives import TaskWeights, detector_only_weights
from app.research.airportvisionnet.v1.safety import require_training_authorization

STAGES: tuple[str, ...] = ("detection", "segmentation", "multitask", "temporal")


@dataclass(frozen=True)
class FutureTrainerConfig:
    stage: str = "detection"
    weights: TaskWeights = detector_only_weights()
    amp: bool = True
    accumulation_steps: int = 1
    checkpoint_stages: bool = False
    optimizer: str = "adamw"
    learning_rate: float = 1.0e-4
    scheduler: str = "none"
    seed: int = 4101

    def __post_init__(self) -> None:
        if self.stage not in STAGES:
            raise ValueError(f"The future stage must be one of {STAGES}.")
        if self.accumulation_steps < 1:
            raise ValueError("Accumulation steps must be positive.")
        if self.optimizer != "adamw":
            raise ValueError("The prepared optimizer name is adamw. It is not constructed here.")


def accept_future_trainer(config: FutureTrainerConfig, authorized: bool = False) -> dict[str, object]:
    """Reject unauthorized execution before any optimizer object exists."""
    require_training_authorization(authorized)
    manifest = asdict(config)
    manifest["optimizer_constructed"] = False
    manifest["dataset_loaded"] = False
    manifest["update_steps"] = 0
    return manifest
