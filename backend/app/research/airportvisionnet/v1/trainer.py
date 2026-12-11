"""Executable training loop.

``execute_training`` is the real workflow: dataset, model, stage, optimizer,
forward, loss, backward, accumulation, clip, optimizer step, scheduler, log,
checkpoint, optional validation. The default factories build AirportVisionNet
and AdamW. This task's tests inject mocks and do not call the default
factories, so no AdamW step runs here.

Authorization is checked before the dataset factory, the model factory, and
the optimizer factory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn

from app.research.airportvisionnet.v1.batching import move_batch
from app.research.airportvisionnet.v1.execution import amp_plan
from app.research.airportvisionnet.v1.optimization import OptimizerSpec, UpdateController, scheduled_learning_rate
from app.research.airportvisionnet.v1.safety import require_training_authorization
from app.research.airportvisionnet.v1.stages import apply_stage


@dataclass
class TrainConfig:
    profile: str = "base"
    resolution: int = 640
    stage: str = "A"
    manifest: str | None = None
    batch_size: int = 2
    accumulation: int = 1
    epochs: int = 1
    max_updates: int = 1
    learning_rate: float = 1.0e-4
    weight_decay: float = 0.05
    seed: int = 4101
    device: str = "cpu"
    amp: str = "off"
    workers: int = 0
    output_dir: str = "runs/airportvisionnet-v1"
    init_checkpoint: str | None = None
    resume_checkpoint: str | None = None
    validate_every: int = 0
    log_every: int = 1
    checkpoint_every: int = 0


@dataclass
class TrainFactories:
    open_dataset: Callable[[TrainConfig], object]
    build_model: Callable[[TrainConfig], nn.Module]
    build_optimizer: Callable[[nn.Module, TrainConfig], object]
    build_loader: Callable[[object, TrainConfig], object]
    loss_fn: Callable[[nn.Module, dict], torch.Tensor]
    checkpoint_fn: Callable[[dict[str, object]], None] | None = None
    validate_fn: Callable[[nn.Module, dict], None] | None = None
    scaler: object | None = None


@dataclass
class LoopResult:
    updates: int
    skipped: int
    scheduler_steps: int
    epochs_started: int
    last_loss: float | None


def execute_training(config: TrainConfig, *, authorized: bool = False, factories: TrainFactories) -> LoopResult:
    """Run the loop. Callers that pass the default factories perform real optimization.

    Tests pass ``factories`` whose optimizer records a call and does not update weights.
    """
    require_training_authorization(authorized)
    if not config.manifest:
        raise RuntimeError("Training refuses to start without a manifest path. No dataset, model, or optimizer was constructed.")
    if config.amp not in {"off", "fp16", "bf16"}:
        raise ValueError("AMP precision must be off, fp16, or bf16.")
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested and is not available. No model was moved.")
    precision = amp_plan(config.amp, config.device)
    torch.manual_seed(config.seed)
    dataset = factories.open_dataset(config)
    loader = factories.build_loader(dataset, config)
    model = factories.build_model(config)
    if config.device != "cpu":
        model = model.to(config.device)
    apply_stage(model, config.stage)
    optimizer = factories.build_optimizer(model, config)
    _resume(model, optimizer, config)
    controller = UpdateController(config.accumulation)
    spec = OptimizerSpec(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=1,
        total_steps=max(config.max_updates, 1),
        accumulation_steps=config.accumulation,
    )
    scaler = _scaler(config, precision, factories)
    epochs_started = 0
    last_loss: float | None = None
    stop = False
    scale = 1.0 / float(config.accumulation)
    for _epoch in range(config.epochs):
        epochs_started += 1
        for batch in loader:
            if controller.updates >= config.max_updates:
                stop = True
                break
            batch = move_batch(batch, config.device, non_blocking=str(config.device).startswith("cuda"))
            valid_samples = _valid_samples(batch)
            loss = _forward_loss(factories, model, batch, precision)
            finite_loss = bool(torch.isfinite(loss.detach()).all()) and bool(batch.get("finite", True))
            if not finite_loss or valid_samples <= 0:
                controller.observe(valid_samples=valid_samples, finite=False)
                _zero(optimizer)
                continue
            _backward(loss * scale, scaler)
            if not _grads_finite(model):
                controller.observe(valid_samples=valid_samples, finite=False)
                _zero(optimizer)
                continue
            decision = controller.observe(valid_samples=valid_samples, finite=True)
            if decision["discard_gradients"]:
                _zero(optimizer)
                continue
            if not decision["update"]:
                continue
            applied = _apply_update(model, optimizer, scaler, spec.clip_norm)
            _zero(optimizer)
            if not applied:
                controller.abort_update("amp-overflow")
                continue
            controller.commit()
            _set_lr(optimizer, scheduled_learning_rate(controller.scheduler_steps - 1, spec))
            last_loss = float(loss.detach())
            if factories.checkpoint_fn is not None and config.checkpoint_every > 0 and controller.updates % config.checkpoint_every == 0:
                factories.checkpoint_fn(
                    {
                        "updates": controller.updates,
                        "epoch": epochs_started,
                        "stage": config.stage,
                        "model": model,
                        "optimizer": optimizer,
                        "scaler": scaler,
                        "readiness_request": "trained-unvalidated",
                    }
                )
            if factories.validate_fn is not None and config.validate_every > 0 and controller.updates % config.validate_every == 0:
                factories.validate_fn(model, {"updates": controller.updates})
        if stop:
            break
    return LoopResult(controller.updates, controller.skipped, controller.scheduler_steps, epochs_started, last_loss)


def default_optimizer(model: nn.Module, config: TrainConfig):
    """AdamW for an authorized run. Not used by the synthetic orchestration tests."""
    require_training_authorization(True)
    spec = OptimizerSpec(learning_rate=config.learning_rate, weight_decay=config.weight_decay)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return torch.optim.AdamW(parameters, lr=spec.learning_rate, weight_decay=spec.weight_decay, betas=spec.betas)


def _valid_samples(batch: dict) -> int:
    if "valid_samples" in batch:
        return int(batch["valid_samples"])
    flags = batch.get("availability")
    if isinstance(flags, list):
        return sum(1 for flag in flags if getattr(flag, "detection", False) or getattr(flag, "segmentation", False) or getattr(flag, "temporal", False))
    return 1


def _forward_loss(factories: TrainFactories, model: nn.Module, batch: dict, precision: dict[str, object]) -> torch.Tensor:
    if not precision["autocast"]:
        return factories.loss_fn(model, batch)
    dtype = precision["dtype"]
    assert isinstance(dtype, torch.dtype)
    with torch.autocast(device_type="cuda", dtype=dtype):
        return factories.loss_fn(model, batch)


def _scaler(config: TrainConfig, precision: dict[str, object], factories: TrainFactories):
    supplied = getattr(factories, "scaler", None)
    if supplied is not None and config.amp == "bf16":
        raise RuntimeError("BF16 does not use an FP16 gradient scaler.")
    if supplied is not None:
        return supplied
    if precision["scaler"]:
        return torch.amp.GradScaler("cuda")
    return None


def _backward(loss: torch.Tensor, scaler: object | None) -> None:
    if scaler is None:
        loss.backward()
        return
    scaler.scale(loss).backward()


def _apply_update(model: nn.Module, optimizer: object, scaler: object | None, max_norm: float) -> bool:
    """Unscale, clip, then step. A scaler that returns False did not update."""
    if scaler is not None:
        scaler.unscale_(optimizer)
    _clip(model, max_norm)
    if scaler is None:
        optimizer.step()
        return True
    outcome = scaler.step(optimizer)
    scaler.update()
    return outcome is not False


def _resume(model: nn.Module, optimizer: object, config: TrainConfig) -> None:
    path = config.resume_checkpoint or config.init_checkpoint
    if not path:
        return
    from app.research.airportvisionnet.v1.checkpoints import assert_state_shapes, load_research_checkpoint

    payload = load_research_checkpoint(path)
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("The checkpoint has no model state.")
    assert_state_shapes(state, model.state_dict())
    model.load_state_dict(state)
    if config.resume_checkpoint and isinstance(payload.get("optimizer_state"), dict):
        loader = getattr(optimizer, "load_state_dict", None)
        if loader is not None:
            loader(payload["optimizer_state"])


def _zero(optimizer: object) -> None:
    zero = getattr(optimizer, "zero_grad", None)
    if zero is not None:
        zero()


def _set_lr(optimizer: object, learning_rate: float) -> None:
    groups = getattr(optimizer, "param_groups", None)
    if isinstance(groups, list):
        for group in groups:
            group["lr"] = learning_rate
    setter = getattr(optimizer, "set_learning_rate", None)
    if setter is not None:
        setter(learning_rate)


def _clip(model: nn.Module, max_norm: float) -> None:
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    if not parameters:
        return
    torch.nn.utils.clip_grad_norm_(parameters, max_norm)


def _grads_finite(model: nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            return False
    return True
