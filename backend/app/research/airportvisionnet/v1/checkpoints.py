"""Versioned research checkpoints.

A randomly initialized model can be stored as ``initialized``. It cannot be
stored as trained, evaluated, or research-approved. Production promotion is
refused. Existing files are not replaced unless the caller passes
``allow_existing``.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

SCHEMA = "airportvisionnet-v1-registry-1"
READINESS_STATES = ("architecture-only", "initialized", "trained-unvalidated", "evaluated", "research-approved")
TRAINED_STATES = frozenset({"trained-unvalidated", "evaluated", "research-approved"})


def save_research_checkpoint(
    path: str | Path,
    state_dict: dict[str, torch.Tensor] | None,
    *,
    readiness: str,
    profile: str,
    stage: str,
    config: dict[str, object],
    dataset_fingerprint: str,
    class_mapping_version: str,
    git_commit: str,
    epoch: int = 0,
    updates: int = 0,
    rng_state: list[int] | None = None,
    optimizer_state: dict[str, object] | None = None,
    scheduler_state: dict[str, object] | None = None,
    amp_state: dict[str, object] | None = None,
    task_configuration: dict[str, object] | None = None,
    allow_existing: bool = False,
    evidence: dict[str, object] | None = None,
    boundary: str = "update",
    epochs_completed: int = 0,
    sampler_state: dict[str, object] | None = None,
    early_stop: dict[str, object] | None = None,
) -> Path:
    if readiness not in READINESS_STATES:
        raise ValueError(f"Unknown readiness {readiness!r}.")
    if readiness in TRAINED_STATES and not readiness_allowed(readiness, evidence):
        raise ValueError("A checkpoint written by this package cannot be marked trained or validated. No training ran.")
    if readiness == "initialized" and not state_dict:
        raise ValueError("An initialized checkpoint needs a state dict.")
    destination = Path(path)
    if destination.exists() and not allow_existing:
        raise FileExistsError(f"{destination} already exists. Historical checkpoints are not overwritten.")
    payload = {
        "schema": SCHEMA,
        "readiness": readiness,
        "profile": profile,
        "stage": stage,
        "config": config,
        "task_configuration": task_configuration or {},
        "dataset_fingerprint": dataset_fingerprint,
        "class_mapping_version": class_mapping_version,
        "git_commit": git_commit,
        "epoch": epoch,
        "epochs_completed": epochs_completed,
        "updates": updates,
        "boundary": boundary,
        "sampler_state": sampler_state or {"policy": "epoch-seeded-shuffle", "cursor": None},
        "early_stop": early_stop,
        "rng_state": rng_state or {},
        "optimizer_state": optimizer_state,
        "scheduler_state": scheduler_state,
        "amp_state": amp_state,
        "state_dict": state_dict,
        "trained": readiness == "trained-unvalidated" or readiness in {"evaluated", "research-approved"},
        "validated": readiness == "research-approved",
        "production_approved": False,
        "evidence": None if evidence is None else {"authorized": bool(evidence.get("authorized")), "optimizer_updates": int(evidence.get("optimizer_updates") or 0)},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination


def load_research_checkpoint(path: str | Path, expected_profile: str | None = None) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError("This file is not an AirportVisionNet v1 registry checkpoint.")
    report = {
        "readiness": payload.get("readiness"),
        "trained": False,
        "validated": False,
        "production_approved": False,
        "profile_matches": expected_profile is None or payload.get("profile") == expected_profile,
        "profile": payload.get("profile"),
        "updates": payload.get("updates"),
    }
    if expected_profile is not None and payload.get("profile") != expected_profile:
        report["compatibility"] = "profile-mismatch"
    else:
        report["compatibility"] = "compatible"
    payload["load_report"] = report
    return payload


def partial_load_report(checkpoint_keys: list[str], model_keys: list[str]) -> dict[str, list[str]]:
    left = set(checkpoint_keys)
    right = set(model_keys)
    return {"missing": sorted(right - left), "unexpected": sorted(left - right)}


def readiness_allowed(readiness: str, evidence: dict[str, object] | None = None) -> bool:
    """A trained file needs recorded optimizer updates from an authorized run."""
    if readiness not in READINESS_STATES:
        raise ValueError(f"Unknown readiness {readiness!r}.")
    evidence = evidence or {}
    if readiness == "trained-unvalidated":
        return bool(evidence.get("authorized")) and int(evidence.get("optimizer_updates") or 0) > 0
    if readiness == "evaluated":
        return isinstance(evidence.get("evaluation_report"), dict)
    if readiness == "research-approved":
        return evidence.get("approval") == "owner"
    return True


def assert_state_shapes(checkpoint_state: dict[str, torch.Tensor], model_state: dict[str, torch.Tensor]) -> dict[str, list[str]]:
    missing = []
    mismatched = []
    unexpected = sorted(set(checkpoint_state) - set(model_state))
    for name, tensor in model_state.items():
        if name not in checkpoint_state:
            missing.append(name)
            continue
        if tuple(checkpoint_state[name].shape) != tuple(tensor.shape):
            mismatched.append(name)
    if mismatched:
        raise ValueError(f"Checkpoint tensors do not match the model: {mismatched}.")
    return {"missing": missing, "unexpected": unexpected, "mismatched": mismatched}


def capture_rng_state() -> dict[str, object]:
    """Full generator states. A version string alone cannot be restored."""
    import random

    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    numpy_state = None
    try:
        import numpy

        numpy_state = numpy.random.get_state()
    except ImportError:
        numpy_state = None
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
        "numpy": numpy_state,
    }


def restore_rng_state(state: dict[str, object] | None) -> list[str]:
    """Restore complete states. Partial legacy payloads are skipped and reported."""
    import random

    restored: list[str] = []
    if not isinstance(state, dict):
        return restored
    python_state = state.get("python")
    if isinstance(python_state, tuple) and len(python_state) >= 3:
        random.setstate(python_state)  # type: ignore[arg-type]
        restored.append("python")
    torch_state = state.get("torch")
    if torch.is_tensor(torch_state):
        torch.set_rng_state(torch_state.cpu())
        restored.append("torch")
    numpy_state = state.get("numpy")
    if isinstance(numpy_state, tuple):
        import numpy

        numpy.random.set_state(numpy_state)  # type: ignore[arg-type]
        restored.append("numpy")
    cuda_state = state.get("cuda")
    if isinstance(cuda_state, list) and cuda_state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)
        restored.append("cuda")
    return restored


def write_reference(directory: str | Path, kind: str, checkpoint: str | Path, readiness: str, evidence: dict[str, object] | None = None) -> Path:
    """Point ``last`` or ``best`` at a checkpoint. Trained readiness is refused without evidence."""
    if kind not in {"last", "best"}:
        raise ValueError("References are last or best.")
    if readiness in TRAINED_STATES and not readiness_allowed(readiness, evidence):
        raise ValueError("A reference cannot mark an uninitialized file as trained.")
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    pointer = destination / f"{kind}.json"
    pointer.write_text(
        '{"schema": "airportvisionnet-v1-reference-1", "kind": "%s", "checkpoint": "%s", "readiness": "%s", "trained": %s}\n'
        % (kind, Path(checkpoint).name, readiness, "true" if readiness in TRAINED_STATES else "false"),
        encoding="utf-8",
    )
    return pointer


def promote_to_production(_path: str | Path) -> None:
    raise RuntimeError("Production promotion is not implemented. A research checkpoint stays on the research branch.")
