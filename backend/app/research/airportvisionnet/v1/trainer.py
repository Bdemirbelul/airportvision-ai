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
from app.research.airportvisionnet.v1.optimization import EarlyStop, OptimizerSpec, UpdateController, scheduled_learning_rate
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
    warmup_steps: int = 100
    min_lr_ratio: float = 0.01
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
    recovery_every: int = 0
    early_stop_patience: int = 5
    early_stop_min_delta: float = 0.0
    log_metrics: bool = False
    background_strategy: str = "quality_focal"
    hard_negative_ratio: int = 3
    class_balance: str = "none"
    sampler_policy: str = "uniform"
    small_object_focus: float = 0.0
    allow_resolution_change: bool = False
    resolution_schedule: str | None = None
    decay_policy: str = "uniform"
    distance_frame: str = "stride"
    schedule_steps: int = 0
    nonfinite_limit: int = 0
    # ``historical`` builds the v1.1 reference model. ``v1.5`` builds the integrated candidate.
    learning_mode: str = "historical"
    # ``18`` is the frozen head. ``core3`` is the three-class head and does not change the default.
    variant: str = "18"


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
    stopped_early: bool = False


def execute_training(config: TrainConfig, *, authorized: bool = False, factories: TrainFactories) -> LoopResult:
    """Run the loop. Callers that pass the default factories perform real optimization.

    Tests pass ``factories`` whose optimizer records a call and does not update weights.
    """
    require_training_authorization(authorized)
    if not config.manifest:
        raise RuntimeError("Training refuses to start without a manifest path. No dataset, model, or optimizer was constructed.")
    if config.amp not in {"off", "fp16", "bf16"}:
        raise ValueError("AMP precision must be off, fp16, or bf16.")
    from app.research.airportvisionnet.v1.config import BACKGROUND_STRATEGIES

    if config.background_strategy not in BACKGROUND_STRATEGIES:
        raise ValueError(f"Background strategy must be one of {BACKGROUND_STRATEGIES}.")
    if config.class_balance not in {"none", "inverse_sqrt"}:
        raise ValueError("Class balance must be none or inverse_sqrt.")
    if config.sampler_policy not in {"uniform", "class_balanced", "sequence_capped", "source_balanced"}:
        raise ValueError("Sampler policy must be uniform, class_balanced, sequence_capped, or source_balanced.")
    if config.learning_mode not in {"historical", "v1.5"}:
        raise ValueError("Learning mode must be historical or v1.5.")
    if not 0.0 <= float(config.small_object_focus) <= 1.0 or int(config.hard_negative_ratio) < 1:
        raise ValueError("Small-object focus must lie in [0, 1] and the hard-negative ratio must be positive.")
    if not 0.0 < float(config.min_lr_ratio) <= 1.0:
        raise ValueError("The minimum learning-rate ratio must lie in (0, 1].")
    if int(config.recovery_every) < 0:
        raise ValueError("The recovery interval cannot be negative.")
    if config.resolution_schedule not in {None, "reference-cost"}:
        raise ValueError("The resolution schedule must be unset or 'reference-cost'.")
    if config.decay_policy not in {"uniform", "matrix"}:
        raise ValueError("Decay policy must be uniform or matrix.")
    if config.distance_frame not in {"stride", "reference"}:
        raise ValueError("Distance frame must be stride or reference.")
    if int(config.nonfinite_limit) < 0:
        raise ValueError("The non-finite limit cannot be negative.")
    resolved_schedule_steps(config)
    if config.resolution_schedule and int(config.workers) != 0:
        raise ValueError("The resolution schedule requires workers=0 so the next sample sees the new canvas.")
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
    scaler = _scaler(config, precision, factories)
    resumed = _resume(model, optimizer, scaler, config)
    if int(config.max_updates) == 0:
        return LoopResult(int(resumed["updates"]), 0, int(resumed["scheduler_steps"]), int(resumed["epochs_completed"]), None, False)
    controller = UpdateController(config.accumulation)
    controller.updates = resumed["updates"]
    controller.scheduler_steps = resumed["scheduler_steps"]
    spec = OptimizerSpec(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        warmup_steps=config.warmup_steps,
        total_steps=resolved_schedule_steps(config),
        min_lr_ratio=config.min_lr_ratio,
        accumulation_steps=config.accumulation,
        clip_norm=1.0,
    )
    epochs_started = int(resumed["epochs_completed"])
    last_loss: float | None = None
    stop = False
    scale = 1.0 / float(config.accumulation)
    early = EarlyStop(patience=config.early_stop_patience, min_delta=config.early_stop_min_delta)
    if isinstance(resumed.get("early_stop"), dict):
        early.load_state_dict(resumed["early_stop"])
    _load_early_sidecar(config, early, controller.updates)
    if early.stopped:
        return LoopResult(controller.updates, controller.skipped, controller.scheduler_steps, epochs_started, last_loss, True)
    samples_consumed = int(resumed["cursor"])
    window_losses: list[float] = []
    window_parts: list[dict[str, float]] = []
    started = __import__("time").perf_counter() - _resumed_elapsed(config)
    _write_run_header(config, dataset)
    images_seen, unsupervised_baseline = logged_exposure(
        str(__import__("pathlib").Path(config.output_dir) / "metrics.jsonl"),
        controller.updates,
    )
    consecutive_nonfinite = 0
    halted = False
    _apply_scheduled_canvas(dataset, config, controller.updates)
    if (
        factories.validate_fn is not None
        and config.validate_every > 0
        and controller.updates > 0
        and controller.updates % config.validate_every == 0
        and early.checks == 0
    ):
        outcome = factories.validate_fn(model, {"updates": controller.updates})
        early.observe(_validation_value(outcome), controller.updates)
        _persist_early(config, early, controller.updates)
        if early.stopped:
            return LoopResult(controller.updates, controller.skipped, controller.scheduler_steps, epochs_started, last_loss, True)
    for epoch_index in range(int(resumed["epochs_completed"]), config.epochs):
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch_index)
        if epoch_index == int(resumed["epochs_completed"]):
            samples_consumed = int(resumed["cursor"])
        else:
            samples_consumed = 0
        if hasattr(dataset, "set_cursor"):
            dataset.set_cursor(samples_consumed)
        epochs_started = epoch_index + 1
        _apply_scheduled_canvas(dataset, config, controller.updates)
        for batch in loader:
            if controller.updates >= config.max_updates:
                stop = True
                break
            batch = move_batch(batch, config.device, non_blocking=str(config.device).startswith("cuda"))
            count = _sample_count(batch)
            valid_samples = _valid_samples(batch, config.stage)
            if valid_samples <= 0:
                controller.note_unsupervised()
                samples_consumed += count
                images_seen += count
                continue
            loss = _forward_loss(factories, model, batch, precision)
            finite_loss = bool(torch.isfinite(loss.detach()).all()) and bool(batch.get("finite", True))
            if not finite_loss:
                controller.observe(valid_samples=valid_samples, finite=False)
                _zero(optimizer)
                window_losses.clear()
                window_parts.clear()
                samples_consumed += count
                images_seen += count
                consecutive_nonfinite += 1
                _apply_scheduled_canvas(dataset, config, controller.updates)
                if _nonfinite_stop(config, consecutive_nonfinite):
                    halted = True
                    stop = True
                    break
                continue
            _backward(loss * scale, scaler)
            if not _grads_finite(model):
                controller.observe(valid_samples=valid_samples, finite=False)
                _zero(optimizer)
                window_losses.clear()
                window_parts.clear()
                samples_consumed += count
                images_seen += count
                consecutive_nonfinite += 1
                _apply_scheduled_canvas(dataset, config, controller.updates)
                if _nonfinite_stop(config, consecutive_nonfinite):
                    halted = True
                    stop = True
                    break
                continue
            decision = controller.observe(valid_samples=valid_samples, finite=True)
            window_losses.append(float(loss.detach()))
            recorded = getattr(model, "_loss_parts", None)
            if isinstance(recorded, dict):
                window_parts.append({key: float(value) for key, value in recorded.items() if isinstance(value, (int, float))})
            samples_consumed += count
            images_seen += count
            if decision["discard_gradients"]:
                _zero(optimizer)
                window_losses.clear()
                window_parts.clear()
                _apply_scheduled_canvas(dataset, config, controller.updates)
                continue
            if not decision["update"]:
                continue
            if not _commit_window(
                factories,
                config,
                controller,
                spec,
                model,
                optimizer,
                scaler,
                decision,
                epoch_index,
                epochs_started,
                samples_consumed,
                early,
                dataset,
                window_losses,
                window_parts,
                started,
                images_seen=images_seen,
                unsupervised_baseline=unsupervised_baseline,
            ):
                last_loss = float(loss.detach())
                consecutive_nonfinite += 1
                if _nonfinite_stop(config, consecutive_nonfinite):
                    halted = True
                    stop = True
                    break
                continue
            consecutive_nonfinite = 0
            last_loss = float(loss.detach())
            _apply_scheduled_canvas(dataset, config, controller.updates)
            if early.stopped or controller.updates >= config.max_updates:
                stop = True
                break
        if stop:
            break
        if controller.updates < config.max_updates:
            decision = controller.flush_partial()
            if decision is not None:
                _commit_window(
                    factories,
                    config,
                    controller,
                    spec,
                    model,
                    optimizer,
                    scaler,
                    decision,
                    epoch_index,
                    epochs_started,
                    samples_consumed,
                    early,
                    dataset,
                    window_losses,
                    window_parts,
                    started,
                    images_seen=images_seen,
                    unsupervised_baseline=unsupervised_baseline,
                )
                _apply_scheduled_canvas(dataset, config, controller.updates)
                if early.stopped or controller.updates >= config.max_updates:
                    break
    return LoopResult(controller.updates, controller.skipped, controller.scheduler_steps, epochs_started, last_loss, early.stopped or halted)


def adamw_parameter_groups(model: nn.Module, weight_decay: float, decay_policy: str) -> list[dict[str, object]]:
    """``uniform`` decays every parameter, which is the historical B1 layout.

    ``matrix`` decays tensors of rank 2 and higher, except the per-level
    distance bias. Biases and norm scales stay at zero decay so the logit
    prior is not pulled toward zero.
    """
    if decay_policy not in {"uniform", "matrix"}:
        raise ValueError("Decay policy must be uniform or matrix.")
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if decay_policy == "uniform":
        return [{"params": [parameter for _name, parameter in trainable], "weight_decay": float(weight_decay)}]
    decay = []
    plain = []
    for name, parameter in trainable:
        if parameter.ndim >= 2 and not name.endswith("level_distance_bias"):
            decay.append(parameter)
        else:
            plain.append(parameter)
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if plain:
        groups.append({"params": plain, "weight_decay": 0.0})
    return groups


def default_optimizer(model: nn.Module, config: TrainConfig):
    """AdamW for an authorized run. Not used by the synthetic orchestration tests."""
    require_training_authorization(True)
    spec = OptimizerSpec(learning_rate=config.learning_rate, weight_decay=config.weight_decay)
    groups = adamw_parameter_groups(model, spec.weight_decay, config.decay_policy)
    return torch.optim.AdamW(groups, lr=spec.learning_rate, betas=spec.betas)


_STAGE_TASKS = {
    "A": ("detection",),
    "B": ("segmentation",),
    "C": ("detection", "segmentation"),
    "D": ("detection",),
    "E": ("temporal",),
    "F": ("detection", "segmentation"),
}


def _apply_scheduled_canvas(dataset: object, config: TrainConfig, update_index: int) -> None:
    """Set the canvas for the next sample. A fixed-resolution run leaves the dataset alone."""
    if not config.resolution_schedule:
        return
    from app.research.airportvisionnet.v1.schedule import canvas_for_update

    canvas = canvas_for_update(int(update_index), int(config.seed), config.resolution_schedule)
    setter = getattr(dataset, "set_resolution", None)
    if setter is None:
        raise RuntimeError("The resolution schedule needs a dataset with set_resolution.")
    setter(canvas)


def _head_grad_l1(model: nn.Module) -> dict[str, float]:
    """Classification and box tower gradient sizes. Empty when the module has no detection head."""
    heads = getattr(model, "heads", None)
    detector = getattr(model, "detector", None)
    if heads is None and detector is not None:
        heads = getattr(detector, "heads", None)
    if heads is None:
        return {}
    totals: dict[str, float] = {}
    for name in ("cls_tower", "box_tower"):
        module = getattr(heads, name, None)
        if module is None:
            continue
        total = 0.0
        for parameter in module.parameters():
            if parameter.grad is not None:
                total += float(parameter.grad.detach().abs().sum())
        totals[name] = total
    return totals


def _valid_samples(batch: dict, stage: str = "A") -> int:
    """Count samples that supervise the active stage.

    A segmentation-only sample is not a detection update. A micro-batch with
    none of the stage's tasks is skipped and leaves any open window in place.
    A non-finite loss still discards that window.
    """
    flags = batch.get("availability")
    if isinstance(flags, list) and flags and all(hasattr(flag, "detection") for flag in flags):
        tasks = _STAGE_TASKS.get(stage, ("detection",))
        if stage == "E" and not batch.get("temporal_flows"):
            return 0
        return sum(1 for flag in flags if any(getattr(flag, task, False) for task in tasks))
    if "valid_samples" in batch:
        return int(batch["valid_samples"])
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


def _commit_window(factories, config, controller, spec, model, optimizer, scaler, decision, epoch_index, epochs_started, samples_consumed, early, dataset, window_losses, window_parts, started, images_seen: int = 0, unsupervised_baseline: int = 0) -> bool:
    """Step one closed window. Overflow does not commit and does not move the scheduler."""
    applied, grad_norm = _apply_update(model, optimizer, scaler, spec.clip_norm, float(decision["grad_multiplier"]))
    tower_grads = _head_grad_l1(model)
    resolution = getattr(dataset, "resolution", config.resolution)
    _zero(optimizer)
    if not applied:
        controller.abort_update("amp-overflow")
        _log_update(
            config,
            controller,
            early,
            spec,
            window_losses,
            window_parts,
            grad_norm,
            started,
            applied=False,
            epoch=epoch_index + 1,
            images_seen=images_seen,
            resolution=resolution,
            tower_grads=tower_grads,
            eligible_images=_dataset_length(dataset),
            unsupervised_baseline=unsupervised_baseline,
        )
        window_losses.clear()
        window_parts.clear()
        return False
    controller.commit()
    _log_update(
        config,
        controller,
        early,
        spec,
        window_losses,
        window_parts,
        grad_norm,
        started,
        applied=True,
        epoch=epoch_index + 1,
        images_seen=images_seen,
        resolution=resolution,
        tower_grads=tower_grads,
        eligible_images=_dataset_length(dataset),
        unsupervised_baseline=unsupervised_baseline,
    )
    window_losses.clear()
    window_parts.clear()
    _set_lr(optimizer, scheduled_learning_rate(controller.scheduler_steps - 1, spec))
    position = _checkpoint_position(epoch_index, samples_consumed, dataset)
    if factories.checkpoint_fn is not None and config.checkpoint_every > 0 and controller.updates % config.checkpoint_every == 0:
        factories.checkpoint_fn(
            {
                "updates": controller.updates,
                "epoch": int(position["epoch"]),
                "epochs_completed": int(position["epochs_completed"]),
                "boundary": position["boundary"],
                "cursor": int(position["cursor"]),
                "early_stop": early.state_dict(),
                "stage": config.stage,
                "model": model,
                "optimizer": optimizer,
                "scaler": scaler,
                "readiness_request": "trained-unvalidated",
            }
        )
    if (
        factories.checkpoint_fn is not None
        and config.recovery_every > 0
        and controller.updates % config.recovery_every == 0
    ):
        factories.checkpoint_fn(
            {
                "updates": controller.updates,
                "epoch": int(position["epoch"]),
                "epochs_completed": int(position["epochs_completed"]),
                "boundary": position["boundary"],
                "cursor": int(position["cursor"]),
                "early_stop": early.state_dict(),
                "stage": config.stage,
                "model": model,
                "optimizer": optimizer,
                "scaler": scaler,
                "readiness_request": "trained-unvalidated",
                "recovery": True,
            }
        )
    if factories.validate_fn is not None and config.validate_every > 0 and controller.updates % config.validate_every == 0:
        outcome = factories.validate_fn(model, {"updates": controller.updates})
        value = _validation_value(outcome)
        early.observe(value, controller.updates)
        _persist_early(config, early, controller.updates)
    return True


def _validation_value(outcome: object) -> float | None:
    if isinstance(outcome, (int, float)) and not isinstance(outcome, bool):
        return float(outcome)
    if isinstance(outcome, dict) and isinstance(outcome.get("value"), (int, float)) and not isinstance(outcome.get("value"), bool):
        return float(outcome["value"])
    return None


def _checkpoint_position(epoch_index: int, samples_consumed: int, dataset: object) -> dict[str, int | str]:
    """A finished epoch resumes at the next epoch. A mid-epoch update resumes at the cursor."""
    length = _dataset_length(dataset)
    if length is not None and samples_consumed >= length:
        return {"epochs_completed": epoch_index + 1, "cursor": 0, "boundary": "epoch-start", "epoch": epoch_index + 1}
    return {"epochs_completed": epoch_index, "cursor": samples_consumed, "boundary": "update", "epoch": epoch_index + 1}


def _dataset_length(dataset: object) -> int | None:
    try:
        return len(dataset)  # type: ignore[arg-type]
    except TypeError:
        return None


def _sample_count(batch: dict) -> int:
    images = batch.get("images")
    if isinstance(images, torch.Tensor) and images.ndim >= 1:
        return int(images.shape[0])
    indices = batch.get("indices")
    if isinstance(indices, list):
        return len(indices)
    return 1


def _rescale_grads(model: nn.Module, multiplier: float) -> None:
    if multiplier == 1.0:
        return
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(multiplier)


def _apply_update(model: nn.Module, optimizer: object, scaler: object | None, max_norm: float, grad_multiplier: float = 1.0) -> tuple[bool, float | None]:
    """Unscale, clip, then step.

    ``GradScaler.step`` returns ``None`` both when AdamW runs and when the
    step is skipped for overflow. Success is a scale that does not decrease
    across ``update``. A scaler without ``get_scale`` still treats an explicit
    ``False`` return as a skipped step.
    """
    if scaler is None:
        _rescale_grads(model, grad_multiplier)
        grad_norm = _clip(model, max_norm)
        optimizer.step()
        return True, grad_norm
    scaler.unscale_(optimizer)
    _rescale_grads(model, grad_multiplier)
    grad_norm = _clip(model, max_norm)
    before = _scaler_scale(scaler)
    outcome = scaler.step(optimizer)
    scaler.update()
    after = _scaler_scale(scaler)
    if before is not None and after is not None:
        return after >= before, grad_norm
    return outcome is not False, grad_norm


def _scaler_scale(scaler: object) -> float | None:
    getter = getattr(scaler, "get_scale", None)
    if getter is None:
        return None
    return float(getter())


def _resume(model: nn.Module, optimizer: object, scaler: object | None, config: TrainConfig) -> dict[str, object]:
    """Load weights. A resume also restores counters, RNG, optimizer, scaler, and cursor.

    Checkpoints are written when a window closes, so the gradient buffer is
    empty. ``boundary`` ``epoch-start`` resumes at the next epoch with cursor 0.
    ``boundary`` ``update`` resumes inside that epoch at ``sampler_state["cursor"]``,
    which is a position in the deterministic shuffle. A missing cursor resumes
    at the start of the recorded epoch. This function does not rewrite the file.
    """
    blank = {"updates": 0, "scheduler_steps": 0, "epochs_completed": 0, "boundary": "epoch-start", "cursor": 0, "early_stop": None}
    path = config.resume_checkpoint or config.init_checkpoint
    if not path:
        return blank
    from app.research.airportvisionnet.v1.checkpoints import assert_state_shapes, load_research_checkpoint, restore_rng_state

    payload = load_research_checkpoint(path)
    _check_resume_config(model, payload, config)
    state = payload.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError("The checkpoint has no model state.")
    assert_state_shapes(state, model.state_dict())
    model.load_state_dict(state)
    if not config.resume_checkpoint:
        return blank
    if isinstance(payload.get("optimizer_state"), dict):
        loader = getattr(optimizer, "load_state_dict", None)
        if loader is not None:
            loader(payload["optimizer_state"])
    if scaler is not None and isinstance(payload.get("amp_state"), dict):
        scaler_loader = getattr(scaler, "load_state_dict", None)
        if scaler_loader is not None:
            scaler_loader(payload["amp_state"])
    rng = payload.get("rng_state")
    if isinstance(rng, dict):
        restore_rng_state(rng)
    updates = int(payload.get("updates") or 0)
    scheduler = payload.get("scheduler_state")
    scheduler_steps = int(scheduler["steps"]) if isinstance(scheduler, dict) and "steps" in scheduler else updates
    boundary = str(payload.get("boundary") or "update")
    sampler = payload.get("sampler_state")
    cursor = 0
    if boundary == "update" and isinstance(sampler, dict) and isinstance(sampler.get("cursor"), int):
        cursor = int(sampler["cursor"])
    early_stop = payload.get("early_stop")
    return {
        "updates": updates,
        "scheduler_steps": scheduler_steps,
        "epochs_completed": int(payload.get("epochs_completed") or 0),
        "boundary": boundary,
        "cursor": cursor,
        "early_stop": early_stop if isinstance(early_stop, dict) else None,
    }


def _iou_by_class(parts: dict[str, float]) -> list[dict[str, float]]:
    rows = []
    for index in range(18):
        total = parts.get(f"positive_iou_class_{index}")
        count = parts.get(f"assignment_class_{index}")
        if total is None or not count:
            continue
        rows.append({"class_index": index, "positives": float(count), "mean_iou": float(total) / float(count)})
    return rows


def resolved_schedule_steps(config: TrainConfig) -> int:
    """Cosine length. Zero means the trajectory spans ``max_updates``.

    A shorter trajectory is refused. The Base control sets this to 8000 while
    its update budget stays 2000, so its first 2000 steps match Large.
    """
    requested = int(config.schedule_steps)
    budget = int(config.max_updates)
    if requested < 0 or budget < 0:
        raise ValueError("The learning-rate length and the update budget cannot be negative.")
    if budget == 0:
        if requested != 0:
            raise ValueError("A zero update budget is a resume check. It cannot carry a positive cosine length.")
        return 0
    span = budget if requested == 0 else requested
    if span < budget:
        raise ValueError(
            f"Learning-rate trajectory length {span} is shorter than the update budget {budget}. "
            "The cosine is not compressed to the stop."
        )
    return span


def _nonfinite_stop(config: TrainConfig, consecutive: int) -> bool:
    """True when consecutive discarded windows reach the configured limit.

    A limit of zero keeps the historical behavior: the same update is retried
    without a stop.
    """
    limit = int(config.nonfinite_limit)
    return limit > 0 and int(consecutive) >= limit


def _check_resume_config(model: nn.Module, payload: dict[str, object], config: TrainConfig) -> None:
    model_name = getattr(getattr(model, "config", None), "name", None)
    profile = payload.get("profile")
    if model_name and profile not in {None, model_name}:
        raise ValueError(f"Checkpoint profile {profile!r} does not match the model {model_name!r}.")
    stored = payload.get("config")
    scheduler = payload.get("scheduler_state")
    if config.resume_checkpoint and isinstance(scheduler, dict) and scheduler.get("total_steps") is not None:
        recorded_steps = int(scheduler["total_steps"])
        expected_steps = resolved_schedule_steps(config)
        if recorded_steps != expected_steps:
            raise ValueError(
                f"Checkpoint learning-rate length {recorded_steps} does not match {expected_steps}. "
                "Exact resume keeps the cosine that wrote the checkpoint."
            )
    if config.resume_checkpoint and isinstance(scheduler, dict) and scheduler.get("min_lr_ratio") is not None:
        recorded_ratio = float(scheduler["min_lr_ratio"])
        if abs(recorded_ratio - float(config.min_lr_ratio)) > 1.0e-12:
            raise ValueError(
                f"Checkpoint minimum learning-rate ratio {recorded_ratio} does not match {config.min_lr_ratio}. "
                "Exact resume keeps the schedule that wrote the checkpoint."
            )
    if config.resume_checkpoint and isinstance(stored, dict):
        stored_schedule = stored.get("resolution_schedule")
        if (stored_schedule or None) != (config.resolution_schedule or None):
            raise ValueError(
                f"Checkpoint resolution schedule {stored_schedule!r} does not match {config.resolution_schedule!r}. "
                "Exact resume keeps the canvas sequence that wrote the checkpoint."
            )
        stored_decay = stored.get("decay_policy", "uniform")
        if str(stored_decay) != str(config.decay_policy):
            raise ValueError(
                f"Checkpoint decay policy {stored_decay!r} does not match {config.decay_policy!r}. "
                "AdamW group layout has to match the saved optimizer state."
            )
        if config.resolution_schedule:
            sampler = payload.get("sampler_state")
            if isinstance(sampler, dict) and sampler.get("seed") is not None and int(sampler["seed"]) != int(config.seed):
                raise ValueError(
                    f"Checkpoint schedule seed {sampler['seed']!r} does not match {config.seed}. "
                    "The canvas sequence is a function of that seed and the update index."
                )
        stored_frame = stored.get("distance_frame", "stride")
        if str(stored_frame) != str(config.distance_frame):
            raise ValueError(
                f"Checkpoint distance frame {stored_frame!r} does not match {config.distance_frame!r}. "
                "A stride-frame checkpoint is not a trained reference-frame model."
            )
    if isinstance(stored, dict) and "resolution" in stored and int(stored["resolution"]) != int(config.resolution):
        warm_start = not config.resume_checkpoint and config.allow_resolution_change
        if not warm_start:
            raise ValueError("Checkpoint resolution does not match the training configuration.")
    if payload.get("stage") not in {None, config.stage}:
        raise ValueError(f"Checkpoint stage {payload.get('stage')!r} does not match stage {config.stage!r}.")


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


def _clip(model: nn.Module, max_norm: float) -> float | None:
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    if not parameters:
        return None
    return float(torch.nn.utils.clip_grad_norm_(parameters, max_norm))


def _persist_early(config: TrainConfig, early: EarlyStop, update: int) -> None:
    if not config.log_metrics:
        return
    import json
    from pathlib import Path

    payload = early.state_dict()
    payload["update"] = int(update)
    path = Path(config.output_dir) / "early-stop.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _load_early_sidecar(config: TrainConfig, early: EarlyStop, updates: int) -> None:
    if not config.log_metrics:
        return
    import json
    from pathlib import Path

    path = Path(config.output_dir) / "early-stop.json"
    if not path.is_file():
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("update") or -1) != int(updates):
        return
    if int(payload.get("checks") or 0) <= early.checks:
        return
    early.load_state_dict(payload)


def _resumed_elapsed(config: TrainConfig) -> float:
    if not config.log_metrics or not config.resume_checkpoint:
        return 0.0
    import json
    from pathlib import Path

    path = Path(config.output_dir) / "metrics.jsonl"
    if not path.is_file():
        return 0.0
    last = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            last = line
    if not last:
        return 0.0
    try:
        return float(json.loads(last).get("elapsed_s") or 0.0)
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def _write_run_header(config: TrainConfig, dataset: object) -> None:
    if not config.log_metrics:
        return
    import json
    from pathlib import Path

    destination = Path(config.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    header = {
        "profile": config.profile,
        "stage": config.stage,
        "seed": config.seed,
        "resolution": config.resolution,
        "resolution_schedule": config.resolution_schedule,
        "decay_policy": config.decay_policy,
        "distance_frame": config.distance_frame,
        "schedule_steps": resolved_schedule_steps(config),
        "nonfinite_limit": config.nonfinite_limit,
        "batch_size": config.batch_size,
        "accumulation": config.accumulation,
        "epochs": config.epochs,
        "max_updates": config.max_updates,
        "learning_rate": config.learning_rate,
        "weight_decay": config.weight_decay,
        "warmup_steps": config.warmup_steps,
        "min_lr_ratio": config.min_lr_ratio,
        "floor_learning_rate": config.learning_rate * config.min_lr_ratio,
        "background_strategy": config.background_strategy,
        "hard_negative_ratio": config.hard_negative_ratio,
        "class_balance": config.class_balance,
        "sampler_policy": config.sampler_policy,
        "small_object_focus": config.small_object_focus,
        "recovery_every": config.recovery_every,
        "class_weight_note": (
            "Positive class weights divide the positive classification term. "
            "A micro-batch whose positive cells share one class cancels that weight."
        ),
        "amp": config.amp,
        "device": config.device,
        "early_stop_patience": config.early_stop_patience,
        "early_stop_min_delta": config.early_stop_min_delta,
        "validate_every": config.validate_every,
        "checkpoint_every": config.checkpoint_every,
        "manifest": config.manifest,
        "dataset_fingerprint": getattr(dataset, "fingerprint", None),
        "class_counts": getattr(dataset, "class_counts", None),
        "class_weights": getattr(dataset, "class_weights", None),
        "sample_repeat_histogram": _repeat_histogram(getattr(dataset, "sample_repeats", None)),
        "objectness_loss": None,
        "objectness_note": "Stage A has no objectness head. Logged terms are classification, localization (GIoU), and distribution (DFL).",
    }
    try:
        import subprocess

        header["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        header["git_commit"] = None
    header["pytorch"] = torch.__version__
    header["cuda"] = torch.version.cuda
    if torch.cuda.is_available():
        header["gpu"] = torch.cuda.get_device_name(0)
    (destination / "run_header.json").write_text(json.dumps(header, indent=2), encoding="utf-8")


def _repeat_histogram(repeats: object) -> dict[str, int] | None:
    if not isinstance(repeats, list):
        return None
    histogram: dict[str, int] = {}
    for repeat in repeats:
        key = str(int(repeat))
        histogram[key] = histogram.get(key, 0) + 1
    return histogram


def exposure_counts(images_seen: int, skipped: int, nonfinite: int, overflow: int) -> tuple[int, int]:
    """Split loader fetches into unsupervised skips and eligible window images.

    ``skipped`` counts unsupervised rows, non-finite micro-batches, and AMP
    aborts. Eligible exposure keeps the non-finite fetches, because those rows
    had detection supervision. ``images_seen`` keeps every fetch.
    """
    unsupervised = int(skipped) - int(nonfinite) - int(overflow)
    return unsupervised, int(images_seen) - unsupervised


def logged_exposure(path: str, update: int) -> tuple[int, int]:
    """Images seen and unsupervised rows at an applied optimizer update.

    Resume starts from these totals. A missing file, a fresh run, or a missing
    update returns zeros. The training schedule itself is not changed.
    """
    import json
    from pathlib import Path

    file = Path(path)
    if update <= 0 or not file.is_file():
        return 0, 0
    images = 0
    unsupervised = 0
    found = False
    with file.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                continue
            if int(row.get("update") or -1) != int(update) or row.get("applied") is not True:
                continue
            found = True
            images = int(row.get("images_seen") or 0)
            if "unsupervised_rows" in row:
                unsupervised = int(row["unsupervised_rows"])
            else:
                unsupervised, _eligible = exposure_counts(
                    images,
                    int(row.get("skipped") or 0),
                    int(row.get("nonfinite") or 0),
                    int(row.get("overflow") or 0),
                )
    if not found:
        return 0, 0
    return images, unsupervised


def _log_update(
    config,
    controller,
    early,
    spec,
    window_losses,
    window_parts,
    grad_norm,
    started,
    *,
    applied: bool,
    epoch: int | None = None,
    images_seen: int = 0,
    resolution: int | None = None,
    tower_grads: dict[str, float] | None = None,
    eligible_images: int | None = None,
    unsupervised_baseline: int = 0,
) -> None:
    if not config.log_metrics:
        return
    import json
    import time
    from pathlib import Path

    from app.research.airportvisionnet.v1.campaign_plan import ELIGIBLE_TRAIN_IMAGES

    elapsed = time.perf_counter() - started
    rate = controller.updates / elapsed if elapsed > 0 and controller.updates else 0.0
    remaining = None if rate <= 0 else (config.max_updates - controller.updates) / rate
    mean_loss = None if not window_losses else sum(window_losses) / len(window_losses)
    parts: dict[str, float] = {}
    if window_parts:
        keys = set().union(*(item.keys() for item in window_parts))
        for key in keys:
            values = [item[key] for item in window_parts if key in item]
            if not values:
                continue
            if key in {"positives", "negatives", "positive_iou_sum", "quality_target_sum", "offset_abs_sum", "saturated_sides"} or key.startswith(
                ("assignment_", "zoom_", "aircraft_", "truncated_", "exposure_", "positive_iou_class_")
            ):
                parts[key] = float(sum(values))
            else:
                parts[key] = sum(values) / len(values)
    groups = getattr(spec, "learning_rate", None)
    learning_rate = scheduled_learning_rate(max(controller.scheduler_steps - 1, 0), spec) if applied else None
    if not applied:
        learning_rate = groups
    allocated = reserved = None
    if torch.cuda.is_available() and str(config.device).startswith("cuda"):
        allocated = int(torch.cuda.memory_allocated())
        reserved = int(torch.cuda.memory_reserved())
    temperature = utilization = None
    if applied and controller.updates % 10 == 0:
        temperature, utilization = _gpu_telemetry()
    nonfinite = sum(1 for reason in controller.reasons if reason == "nonfinite")
    overflow = sum(1 for reason in controller.reasons if reason == "amp-overflow")
    unsupervised_rows, eligible_processed = exposure_counts(
        int(images_seen),
        int(unsupervised_baseline) + int(controller.skipped),
        nonfinite,
        overflow,
    )
    positives = parts.get("positives") or 0.0
    iou_sum = parts.get("positive_iou_sum")
    record = {
        "update": controller.updates,
        "epoch": epoch,
        "applied": applied,
        "loss": mean_loss,
        "classification": parts.get("classification"),
        "classification_positive": parts.get("classification_positive"),
        "classification_negative": parts.get("classification_negative"),
        "localization": parts.get("localization"),
        "distribution": parts.get("distribution"),
        "reference": parts.get("reference"),
        "auxiliary": parts.get("auxiliary", parts.get("reference")),
        "positives": parts.get("positives"),
        "hard_negatives": parts.get("negatives"),
        "objectness": None,
        "learning_rate": learning_rate,
        "grad_norm": grad_norm,
        "skipped": controller.skipped,
        "nonfinite": nonfinite,
        "overflow": overflow,
        "unsupervised_rows": unsupervised_rows,
        "eligible_images_processed": eligible_processed,
        "gpu_allocated_bytes": allocated,
        "gpu_reserved_bytes": reserved,
        "gpu_temperature_c": temperature,
        "gpu_utilization_percent": utilization,
        "elapsed_s": round(elapsed, 3),
        "updates_per_s": None if rate == 0 else round(rate, 4),
        "eta_s": None if remaining is None else round(remaining, 1),
        "early_stop_waits": early.waits,
        "early_stop_best": early.best,
        "assignment_positives_per_class": [
            parts[f"assignment_class_{index}"] for index in range(18) if f"assignment_class_{index}" in parts
        ],
        "assignment_positives_per_level": [
            parts[f"assignment_level_{index}"] for index in range(4) if f"assignment_level_{index}" in parts
        ],
        "class_exposure": [
            parts[f"exposure_class_{index}"] for index in range(18) if f"exposure_class_{index}" in parts
        ],
        "zoom_attempts": parts.get("zoom_attempts"),
        "zoom_accepted": parts.get("zoom_accepted"),
        "aircraft_guard_refusals": parts.get("aircraft_guard_refusals"),
        "truncated_ignore": parts.get("truncated_ignore"),
        "resolution": int(resolution if resolution is not None else config.resolution),
        "resolution_schedule": config.resolution_schedule,
        "images_seen": int(images_seen),
        "effective_epochs": None if not eligible_images else int(images_seen) / float(eligible_images),
        "effective_epochs_eligible": eligible_processed / float(ELIGIBLE_TRAIN_IMAGES),
        "mean_positive_iou": None if not positives or iou_sum is None else float(iou_sum) / float(positives),
        "mean_quality_target": None
        if not positives or parts.get("quality_target_sum") is None
        else float(parts["quality_target_sum"]) / float(positives),
        "mean_offset_l1": None
        if not positives or parts.get("offset_abs_sum") is None
        else float(parts["offset_abs_sum"]) / float(positives) / 2.0,
        "positives_per_object": None
        if not parts.get("assignment_objects")
        else float(positives) / float(parts["assignment_objects"]),
        "positive_iou_by_class": _iou_by_class(parts),
        "saturated_sides": parts.get("saturated_sides"),
        "cls_tower_grad_l1": None if not tower_grads else tower_grads.get("cls_tower"),
        "box_tower_grad_l1": None if not tower_grads else tower_grads.get("box_tower"),
        "decay_policy": config.decay_policy,
    }
    path = Path(config.output_dir) / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    if applied and (controller.updates % 10 == 0 or controller.updates <= 3):
        print(
            f"update {controller.updates} epoch {epoch} canvas {record['resolution']} loss {mean_loss} lr {learning_rate} grad {grad_norm} "
            f"images_seen {images_seen} eligible {eligible_processed} unsupervised {unsupervised_rows} "
            f"alloc {allocated} elapsed {round(elapsed, 1)}s eta {remaining} "
            f"zoom {parts.get('zoom_accepted')}/{parts.get('zoom_attempts')} "
            f"guard {parts.get('aircraft_guard_refusals')} truncated {parts.get('truncated_ignore')}",
            flush=True,
        )


def _gpu_telemetry() -> tuple[float | None, float | None]:
    import subprocess

    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, IndexError):
        return None, None
    temperature, utilization = [item.strip() for item in text.split(",")]
    try:
        return float(temperature), float(utilization)
    except ValueError:
        return None, None


def _grads_finite(model: nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.grad is not None and not bool(torch.isfinite(parameter.grad).all()):
            return False
    return True
