"""Non-training checks for a future authorized run.

Preflight reads the manifest the caller names. It does not build a profile
model, create an optimizer, or start the training loop. It is not training
authorization.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.research.airportvisionnet.v1.data_contract import from_unified_record, validate_groups
from app.research.airportvisionnet.v1.dataset import IMAGE_SUFFIXES
from app.research.airportvisionnet.v1.execution import amp_plan
from app.research.airportvisionnet.v1.stages import stage_support


def run_preflight(
    manifest: str | Path,
    stage: str,
    *,
    device: str = "cpu",
    amp: str = "off",
    output_dir: str = "runs/airportvisionnet-v1",
    profile: str = "base",
    open_images: int = 2,
) -> dict[str, object]:
    path = Path(manifest)
    if not path.is_file():
        raise FileNotFoundError(f"Preflight manifest is missing: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = list(payload["samples"])
    records = [from_unified_record(row) for row in rows]
    leaks = validate_groups(records)
    suffixes = sorted({Path(str(row["image"])).suffix.lower() for row in rows})
    unsupported = [suffix for suffix in suffixes if suffix not in IMAGE_SUFFIXES]
    opened = _open_some(path.parent, rows, open_images)
    try:
        precision = amp_plan(amp, device)
        precision_error = None
    except (RuntimeError, ValueError) as error:
        precision = {"autocast": False, "scaler": False, "dtype": None}
        precision_error = str(error)
    support = stage_support(records, stage)
    output = Path(output_dir)
    accepted = bool(leaks["accepted"]) and not unsupported and precision_error is None and bool(support["available"])
    return {
        "accepted": accepted,
        "training_authorized": False,
        "execute": False,
        "profile": profile,
        "stage": stage,
        "samples": len(rows),
        "image_suffixes": suffixes,
        "unsupported_suffixes": unsupported,
        "images_opened": opened,
        "split_isolation": leaks,
        "stage_support": support,
        "device": device,
        "amp": {"requested": amp, "error": precision_error, "scaler": precision["scaler"]},
        "output_dir": str(output),
        "output_parent_exists": output.parent.exists(),
        "reason": _reason(unsupported, leaks, precision_error, support),
    }


def _open_some(root: Path, rows: list[dict], limit: int) -> int:
    from app.research.airportvisionnet.v1.dataset import load_image

    opened = 0
    for row in rows:
        if opened >= limit:
            break
        image_path = Path(str(row["image"]))
        if not image_path.is_absolute():
            image_path = root / image_path
        if not image_path.is_file():
            continue
        image = load_image(image_path)
        if tuple(image.shape[-2:]) != (int(row["height"]), int(row["width"])):
            raise ValueError(f"{image_path.name} does not match its manifest dimensions after decoding.")
        opened += 1
    return opened


def _reason(unsupported: list[str], leaks: dict[str, object], precision_error: str | None, support: dict[str, object]) -> str:
    if unsupported:
        return f"Unsupported image suffixes: {unsupported}."
    if not leaks["accepted"]:
        return f"Split isolation failed: {leaks['leaks']}."
    if precision_error:
        return precision_error
    if not support["available"]:
        return str(support["reason"])
    return ""
