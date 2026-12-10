"""Versioned checkpoints for AirportVisionNet v0.2.

A v0.1 detection head, a bare tensor dictionary, and a v0.2 checkpoint whose
query count or class count differs are refused.
"""

from __future__ import annotations

from pathlib import Path

import torch

from app.research.airportvisionnet.v2.model import AirportVisionNetV2

ARCHITECTURE = "airportvisionnet-0.2"
VERSION = "0.2.1"


def save_checkpoint(path: Path, model: AirportVisionNetV2, **extra: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "architecture": ARCHITECTURE,
        "version": VERSION,
        "queries": model.config.queries,
        "classes": model.config.classes,
        "decoderLayers": model.config.decoder_layers,
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: Path, model: AirportVisionNetV2) -> dict[str, object]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("A v0.2 checkpoint must be a mapping.")
    if payload and all(torch.is_tensor(value) for value in payload.values()):
        raise ValueError("Bare weight tensors have no architecture version. Refusing to load them.")
    if payload.get("architecture") != ARCHITECTURE or payload.get("version") != VERSION:
        raise ValueError(
            f"Checkpoint architecture is {payload.get('architecture')} {payload.get('version')}, model is {ARCHITECTURE} {VERSION}."
        )
    if int(payload.get("queries", -1)) != model.config.queries or int(payload.get("classes", -1)) != model.config.classes:
        raise ValueError("Checkpoint query count or class count does not match the model.")
    state = payload.get("state")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint has no state weights.")
    model.load_state_dict(state)
    return payload
