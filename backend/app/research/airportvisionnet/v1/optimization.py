"""Optimization control flow without an executed update.

``assemble_optimizer`` is the future AdamW constructor. It calls the training
lock before creating optimizer state. This package's tests and ``train.main``
do not call it. Scheduling, accumulation, and clipping are pure functions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.research.airportvisionnet.v1.safety import require_training_authorization


@dataclass
class OptimizerSpec:
    name: str = "adamw"
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.05
    warmup_steps: int = 100
    total_steps: int = 1000
    min_lr_ratio: float = 0.01
    accumulation_steps: int = 1
    clip_norm: float = 1.0
    betas: tuple[float, float] = (0.9, 0.999)


def scheduled_learning_rate(step: int, spec: OptimizerSpec) -> float:
    """Linear warmup, then cosine decay. ``step`` is the number of optimizer updates already finished."""
    if step < 0:
        raise ValueError("The scheduler step cannot be negative.")
    if spec.warmup_steps > 0 and step < spec.warmup_steps:
        return spec.learning_rate * float(step + 1) / float(spec.warmup_steps)
    span = max(spec.total_steps - spec.warmup_steps, 1)
    progress = min(max(step - spec.warmup_steps, 0) / span, 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return spec.learning_rate * (spec.min_lr_ratio + (1.0 - spec.min_lr_ratio) * cosine)


def clip_scale(norm: float, max_norm: float) -> float:
    """Multiply every gradient by this scale when ``norm`` exceeds ``max_norm``."""
    if max_norm <= 0:
        raise ValueError("The clip norm must be positive.")
    if not math.isfinite(norm) or norm <= max_norm:
        return 1.0
    return max_norm / norm


@dataclass
class UpdateController:
    accumulation_steps: int
    pending: int = 0
    updates: int = 0
    skipped: int = 0
    scheduler_steps: int = 0
    reasons: list[str] = field(default_factory=list)

    def observe(self, *, valid_samples: int, finite: bool) -> dict[str, object]:
        """Count a micro-batch.

        An invalid micro-batch discards the open window. ``commit`` is what
        records a successful optimizer update and advances the scheduler.
        """
        if self.accumulation_steps < 1:
            raise ValueError("Accumulation steps must be positive.")
        if valid_samples <= 0 or not finite:
            self.pending = 0
            self.skipped += 1
            reason = "no-valid-supervision" if valid_samples <= 0 else "nonfinite"
            self.reasons.append(reason)
            return {"update": False, "advance_scheduler": False, "discard_gradients": True, "reason": reason}
        self.pending += 1
        if self.pending < self.accumulation_steps:
            return {"update": False, "advance_scheduler": False, "discard_gradients": False, "reason": "accumulating"}
        self.pending = 0
        return {"update": True, "advance_scheduler": True, "discard_gradients": False, "reason": "boundary"}

    def commit(self) -> None:
        """Record one successful optimizer step. Overflow and skipped windows do not call this."""
        self.updates += 1
        self.scheduler_steps += 1

    def abort_update(self, reason: str) -> None:
        """The window was full but the optimizer did not apply it. The scheduler stays put."""
        self.skipped += 1
        self.reasons.append(reason)


def assemble_optimizer(parameters: list[object], spec: OptimizerSpec, authorized: bool = False) -> object:
    """Construct AdamW only after authorization. Not called by the current entry point."""
    require_training_authorization(authorized)
    import torch

    return torch.optim.AdamW(parameters, lr=spec.learning_rate, weight_decay=spec.weight_decay, betas=spec.betas)
