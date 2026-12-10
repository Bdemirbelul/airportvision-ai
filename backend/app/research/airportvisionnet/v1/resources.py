"""Analytical memory notes and loader settings. No GPU benchmark is run.

The estimate is a planning figure. It is not a measured allocation, latency,
throughput, or maximum batch size.
"""

from __future__ import annotations

import sys

import torch

PROFILE_PARAMETERS = {
    "base-rgb": 14_358_116,
    "large-rgb": 23_449_904,
    "xl-rgb": 40_880_624,
}
FUSED_CHANNELS = {"base": 160, "large": 192, "xl": 224}


def precision_capability() -> dict[str, object]:
    cuda = torch.cuda.is_available()
    bf16 = False
    if cuda:
        try:
            bf16 = bool(torch.cuda.is_bf16_supported())
        except (RuntimeError, AttributeError):
            bf16 = False
    return {"cuda": cuda, "fp16": cuda, "bf16": bf16, "measured": False}


def loader_settings(workers: int | None = None) -> dict[str, object]:
    if workers is None:
        workers = 0 if sys.platform == "win32" else 2
    if workers < 0:
        raise ValueError("Worker count cannot be negative.")
    return {
        "workers": workers,
        "pin_memory": False,
        "non_blocking": True,
        "start_method": "spawn" if sys.platform == "win32" else "fork",
        "processes_started": False,
    }


def estimate_training_memory(profile: str, batch: int, resolution: int, *, checkpoint_stages: bool = False, amp: bool = True) -> dict[str, object]:
    """Return bytes under stated assumptions.

    Assumptions, all explicit:

    * AdamW keeps fp32 parameters plus two fp32 moment buffers, 12 bytes per parameter.
    * Activations are approximated as ``12 × batch × fused_channels × (resolution / 32)²``.
    * AMP stores those activations in 2 bytes. FP32 stores them in 4 bytes.
    * Activation checkpointing halves the activation term.
    * The figure ignores allocator fragmentation, NMS workspace, and the data cache.
    """
    if profile not in FUSED_CHANNELS:
        raise ValueError(f"Unknown profile {profile!r}.")
    if batch < 1 or resolution < 32:
        raise ValueError("Batch and resolution must be positive, and resolution at least 32.")
    parameters = PROFILE_PARAMETERS[f"{profile}-rgb"]
    optimizer_bytes = parameters * 12
    cells = (resolution / 32) ** 2
    activation_bytes = 12 * batch * FUSED_CHANNELS[profile] * cells * (2 if amp else 4)
    if checkpoint_stages:
        activation_bytes *= 0.5
    return {
        "profile": profile,
        "batch": batch,
        "resolution": resolution,
        "optimizer_bytes": int(optimizer_bytes),
        "activation_bytes": int(activation_bytes),
        "total_bytes": int(optimizer_bytes + activation_bytes),
        "measured": False,
        "assumptions": "fp32 AdamW moments, 12 activation maps, optional AMP and checkpoint halving",
    }
