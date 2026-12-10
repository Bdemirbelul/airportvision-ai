"""Resumable research checkpoints for AirportVisionNet experiments.

These files are not library checkpoints. ``load_checkpoint`` still accepts only
version 0.2.1. A weights-only file is never reported as an exact resume.
"""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np
import torch

from app.research.airportvisionnet.v2.checkpoint import ARCHITECTURE, VERSION

SCHEMA = "research-train-1"
METRIC_KEYS = (
    "step",
    "loss",
    "attention",
    "ap50",
    "ap50To95",
    "precisionAt50",
    "recallAt50",
    "narrowRecall",
    "wideRecall",
    "coneAp50",
    "meanMatchedIou",
    "medianCenterPx",
    "gradNorm",
    "updateNorm",
    "learningRate",
)


def metric_row(**values: object) -> dict[str, object]:
    missing = [key for key in METRIC_KEYS if key not in values]
    if missing:
        raise KeyError(f"Metric row is missing {missing}.")
    return {key: values[key] for key in METRIC_KEYS}


def capture_rng() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    cuda_state = state.get("cuda") or []
    if cuda_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def git_provenance(root: Path) -> dict[str, object]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"commit": None, "dirty": None, "error": str(exc)}
    return {"commit": commit, "dirty": dirty}


def save_research_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    global_step: int,
    training: dict[str, object],
    model_config: dict[str, object],
    data_order: list[str],
    sample_position: int,
    best: dict[str, object],
    role: str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
    git: dict[str, object] | None = None,
    extra: dict[str, object] | None = None,
) -> None:
    if role not in {"boundary", "best", "final", "branch", "snapshot"}:
        raise ValueError(f"Unknown checkpoint role {role}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "schema": SCHEMA,
        "architecture": ARCHITECTURE,
        "libraryVersion": VERSION,
        "role": role,
        "globalStep": int(global_step),
        "samplePosition": int(sample_position),
        "dataOrder": list(data_order),
        "modelConfig": dict(model_config),
        "training": dict(training),
        "best": dict(best),
        "git": git if git is not None else {"commit": None, "dirty": None},
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "scaler": None if scaler is None else scaler.state_dict(),
        "rng": capture_rng(),
        "optimizer": None if optimizer is None else optimizer.state_dict(),
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_research_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    policy: str = "exact",
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.cuda.amp.GradScaler | None = None,
) -> dict[str, object]:
    """Load a research checkpoint.

    ``exact`` restores weights, optimizer, scheduler, scaler, and RNG, and
    refuses a file that cannot support that restore. ``weights-only`` restores
    the model and reports that the load is not an exact resume.
    """
    if policy not in {"exact", "weights-only"}:
        raise ValueError("Policy must be exact or weights-only.")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("A research checkpoint must be a mapping.")
    if payload.get("schema") != SCHEMA:
        raise ValueError(
            f"Research checkpoint schema is {payload.get('schema')}, expected {SCHEMA}. This is not an exact resume."
        )
    if payload.get("architecture") != ARCHITECTURE or payload.get("libraryVersion") != VERSION:
        raise ValueError(
            f"Research checkpoint library is {payload.get('architecture')} {payload.get('libraryVersion')}, expected {ARCHITECTURE} {VERSION}."
        )
    state = payload.get("state")
    if not isinstance(state, dict):
        raise ValueError("Research checkpoint has no model state.")
    if policy == "exact":
        if not isinstance(payload.get("optimizer"), dict) or optimizer is None:
            raise ValueError("Weights-only checkpoint. Refusing to describe this load as an exact resume.")
        if not isinstance(payload.get("rng"), dict):
            raise ValueError("Checkpoint has no RNG state. Refusing to describe this load as an exact resume.")
        if payload.get("scheduler") is not None and scheduler is None:
            raise ValueError("Checkpoint has a scheduler state and no scheduler was provided.")
        if payload.get("scaler") is not None and scaler is None:
            raise ValueError("Checkpoint has an AMP scaler state and no scaler was provided.")
    model.load_state_dict(state)
    resumed = policy == "exact"
    if resumed:
        assert optimizer is not None
        optimizer.load_state_dict(payload["optimizer"])
        if scheduler is not None and payload.get("scheduler") is not None:
            scheduler.load_state_dict(payload["scheduler"])
        if scaler is not None and payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        restore_rng(payload["rng"])
    payload["resumeClass"] = "exact" if resumed else "weights-only"
    return payload
