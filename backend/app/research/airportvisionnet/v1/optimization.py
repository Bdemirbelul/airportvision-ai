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


def grad_multiplier(accumulation_steps: int, completed: int) -> float:
    """Scale a window of ``completed`` micro-batches that were each divided by ``K``.

    A full window returns 1. A partial window of ``M`` returns ``K / M``, so the
    step equals the mean of the micro-batches that actually accumulated.
    """
    if accumulation_steps < 1 or completed < 1:
        raise ValueError("A gradient window needs at least one micro-batch.")
    if completed > accumulation_steps:
        raise ValueError("A window cannot contain more micro-batches than the accumulation setting.")
    return float(accumulation_steps) / float(completed)


@dataclass
class EarlyStop:
    """Stop after ``patience`` completed AP50 checks that do not improve the best.

    The check that sets the best does not consume patience. ``min_delta`` is the
    smallest increase that counts as an improvement. Higher AP50 is better.
    """

    patience: int = 5
    min_delta: float = 0.0
    best: float | None = None
    waits: int = 0
    stopped: bool = False
    best_update: int | None = None
    checks: int = 0

    def observe(self, value: float | None, update: int) -> bool:
        if self.patience < 1:
            raise ValueError("Early-stopping patience must be positive.")
        if self.stopped:
            return True
        if value is None:
            return False
        self.checks += 1
        if self.best is None or float(value) > float(self.best) + float(self.min_delta):
            self.best = float(value)
            self.best_update = int(update)
            self.waits = 0
            return False
        self.waits += 1
        if self.waits >= self.patience:
            self.stopped = True
            return True
        return False

    def state_dict(self) -> dict[str, object]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best": self.best,
            "waits": self.waits,
            "stopped": self.stopped,
            "best_update": self.best_update,
            "checks": self.checks,
            "metric": "ap50",
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        self.patience = int(state.get("patience", self.patience))
        self.min_delta = float(state.get("min_delta", self.min_delta))
        best = state.get("best")
        self.best = None if best is None else float(best)
        self.waits = int(state.get("waits") or 0)
        self.stopped = bool(state.get("stopped"))
        best_update = state.get("best_update")
        self.best_update = None if best_update is None else int(best_update)
        self.checks = int(state.get("checks") or 0)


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
        """Count one valid micro-batch.

        A micro-batch with no stage supervision is skipped and leaves the open
        window in place. A non-finite micro-batch still discards that window.
        ``commit`` records a successful optimizer update.
        """
        if self.accumulation_steps < 1:
            raise ValueError("Accumulation steps must be positive.")
        if valid_samples <= 0:
            return self.note_unsupervised()
        if not finite:
            self.pending = 0
            self.skipped += 1
            self.reasons.append("nonfinite")
            return {"update": False, "advance_scheduler": False, "discard_gradients": True, "reason": "nonfinite", "grad_multiplier": 1.0}
        self.pending += 1
        if self.pending < self.accumulation_steps:
            return {"update": False, "advance_scheduler": False, "discard_gradients": False, "reason": "accumulating", "grad_multiplier": 1.0}
        completed = self.pending
        self.pending = 0
        return {
            "update": True,
            "advance_scheduler": True,
            "discard_gradients": False,
            "reason": "boundary",
            "grad_multiplier": grad_multiplier(self.accumulation_steps, completed),
        }

    def note_unsupervised(self) -> dict[str, object]:
        """Skip a micro-batch that has no supervision for the active stage.

        Previously accumulated valid gradients stay. The skip does not fill an
        accumulation slot.
        """
        self.skipped += 1
        self.reasons.append("no-valid-supervision")
        return {"update": False, "advance_scheduler": False, "discard_gradients": False, "reason": "no-valid-supervision", "grad_multiplier": 1.0}

    def flush_partial(self) -> dict[str, object] | None:
        """Close a short window. The caller rescales gradients by ``K / M``."""
        if self.pending <= 0:
            return None
        completed = self.pending
        self.pending = 0
        return {
            "update": True,
            "advance_scheduler": True,
            "discard_gradients": False,
            "reason": "partial-window",
            "grad_multiplier": grad_multiplier(self.accumulation_steps, completed),
        }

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
