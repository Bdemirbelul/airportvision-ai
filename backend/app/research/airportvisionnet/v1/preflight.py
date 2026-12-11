"""Non-training checks for a future authorized run.

Preflight reads the manifest the caller names. It does not build a profile
model, create an optimizer, or start the training loop. A passing report does
not authorize training. The test split is not decoded.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.research.airportvisionnet.v1.data_contract import FROZEN_TEST_SPLIT, from_unified_record, validate_groups
from app.research.airportvisionnet.v1.dataset import IMAGE_SUFFIXES
from app.research.airportvisionnet.v1.execution import amp_plan
from app.research.airportvisionnet.v1.fingerprint import content_fingerprint
from app.research.airportvisionnet.v1.stages import stage_support
from app.research.unified import ONTOLOGY_VERSION


def run_preflight(
    manifest: str | Path,
    stage: str,
    *,
    split: str = "train",
    device: str = "cpu",
    amp: str = "off",
    output_dir: str = "runs/airportvisionnet-v1",
    profile: str = "base",
    open_images: int = 2,
    checkpoint: str | None = None,
) -> dict[str, object]:
    path = Path(manifest)
    if not path.is_file():
        raise FileNotFoundError(f"Preflight manifest is missing: {path}")
    if split == FROZEN_TEST_SPLIT:
        raise ValueError("Preflight does not open the test split.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = [row for row in payload["samples"] if str(row.get("split") or "") == split]
    records = [from_unified_record(row) for row in payload["samples"]]
    leaks = validate_groups(records)
    suffixes = sorted({Path(str(row.get("image") or "")).suffix.lower() for row in rows if row.get("image")})
    unsupported = [suffix for suffix in suffixes if suffix not in IMAGE_SUFFIXES]
    mapping_error = _mapping_error(payload)
    missing_files = _missing_files(path.parent, rows)
    opened, decode_error = _open_some(path.parent, rows, open_images)
    try:
        precision = amp_plan(amp, device)
        precision_error = None
    except (RuntimeError, ValueError) as error:
        precision = {"autocast": False, "scaler": False, "dtype": None}
        precision_error = str(error)
    support = stage_support([from_unified_record(row) for row in rows], stage)
    writable, write_error = _writable(Path(output_dir))
    checkpoint_error = _checkpoint_error(checkpoint, profile, stage) if checkpoint else None
    dataset_ok = bool(rows) and not unsupported and not missing_files and opened > 0 and decode_error is None and bool(leaks["accepted"]) and mapping_error is None
    stage_ok = bool(support["available"])
    hardware_ok = precision_error is None
    resources_ok = writable
    execution_ok = checkpoint_error is None
    accepted = dataset_ok and stage_ok and hardware_ok and resources_ok and execution_ok
    reasons = [
        reason
        for reason in (
            "The requested split has no samples." if not rows else "",
            f"Unsupported image suffixes: {unsupported}." if unsupported else "",
            f"Missing image files: {missing_files[:5]}." if missing_files else "",
            "No sample in the requested split could be decoded." if rows and opened == 0 and decode_error is None else "",
            decode_error or "",
            mapping_error or "",
            f"Split isolation failed: {leaks['leaks']}." if not leaks["accepted"] else "",
            str(support["reason"]) if not stage_ok else "",
            precision_error or "",
            write_error or "",
            checkpoint_error or "",
        )
        if reason
    ]
    return {
        "accepted": accepted,
        "training_authorized": False,
        "execute": False,
        "profile": profile,
        "stage": stage,
        "fingerprint": content_fingerprint(payload),
        "dataset": {
            "compatible": dataset_ok,
            "split": split,
            "samples": len(rows),
            "image_suffixes": suffixes,
            "unsupported_suffixes": unsupported,
            "missing_files": len(missing_files),
            "images_opened": opened,
            "split_isolation": leaks["accepted"],
            "class_mapping": ONTOLOGY_VERSION,
        },
        "stage_eligibility": support,
        "hardware": {"device": device, "compatible": hardware_ok, "amp": amp, "error": precision_error, "scaler": precision["scaler"]},
        "numerical": {"status": "not-executed-by-preflight"},
        "resources": {"output_dir": output_dir, "writable": writable},
        "execution": {"checkpoint_compatible": checkpoint_error is None, "error": checkpoint_error},
        "authorization": {"training_authorized": False, "execute": False},
        "reason": " ".join(reasons),
    }


def _mapping_error(payload: dict) -> str | None:
    declared = payload.get("ontology_version")
    if declared is not None and str(declared) != ONTOLOGY_VERSION:
        return f"Class mapping {declared} does not match {ONTOLOGY_VERSION}."
    return None


def _missing_files(root: Path, rows: list[dict]) -> list[str]:
    missing = []
    for row in rows:
        image = row.get("image")
        if not image:
            missing.append("<missing-path>")
            continue
        image_path = Path(str(image))
        if not image_path.is_absolute():
            image_path = root / image_path
        if not image_path.is_file():
            missing.append(str(image))
    return missing


def _open_some(root: Path, rows: list[dict], limit: int) -> tuple[int, str | None]:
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
        try:
            image = load_image(image_path)
        except (OSError, ValueError) as error:
            return opened, str(error)
        if tuple(image.shape[-2:]) != (int(row["height"]), int(row["width"])):
            return opened, f"{image_path.name} does not match its manifest dimensions after decoding."
        opened += 1
    return opened, None


def _writable(path: Path) -> tuple[bool, str | None]:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".preflight-write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except OSError as error:
        return False, f"Output directory is not writable: {error}"
    return True, None


def _checkpoint_error(checkpoint: str, profile: str, stage: str) -> str | None:
    from app.research.airportvisionnet.v1.checkpoints import load_research_checkpoint

    payload = load_research_checkpoint(checkpoint)
    if payload.get("profile") not in {None, profile}:
        return f"Checkpoint profile {payload.get('profile')!r} does not match {profile!r}."
    if payload.get("stage") not in {None, stage}:
        return f"Checkpoint stage {payload.get('stage')!r} does not match {stage!r}."
    return None
