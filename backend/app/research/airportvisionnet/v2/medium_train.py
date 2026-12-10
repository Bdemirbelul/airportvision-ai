"""AirportVisionNet Medium on the frozen 1,024-image manifest.

The run starts from random initialization. Nano weights are not loaded.
Horizontal flip probability is 0.5. One AdamW reset happens after 300 updates.
Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.medium_train
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.records import development_samples, load_manifest
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.convergence import _move_optimizer
from app.research.airportvisionnet.v2.coverage_scale import select_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.family import build, component_counts, mac_estimate, medium_config
from app.research.airportvisionnet.v2.flip import PROBABILITY
from app.research.airportvisionnet.v2.flip_train import _apply_flips, _probe
from app.research.airportvisionnet.v2.generalization import _profile
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw, reseed_historical_boundary, reset_optimizer
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.scale import _cache_training, _load_split, _move, score_samples
from app.research.airportvisionnet.v2.sixteen import _ROOT, _SIZE, _num

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "medium-training"
_MANIFEST = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "generalization-recovery" / "manifest.json"
_NANO = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "spatial-equivariance-augmentation"
_FINGERPRINT = "8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843"
_RULE = "v0.3.8-medium-v1"
_SEED = 4101
_RESET = 300
_EPOCHS = 30
_MILESTONES = (0, 5, 10, 20, 30)
_CLIP = 1.0
MEDIUM_PARAMETERS = 5_301_735
_RESUME = r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.medium_train"
TARGETS = {
    "meaningful": {"ap50": 0.04, "ap50To95": 0.01, "recallAt50": 0.15, "medianCenterPxMax": 65.0},
    "pilot": {"ap50": 0.10, "ap50To95": 0.05, "recallAt50": 0.20, "medianCenterPxMax": 50.0},
    "strong": {"ap50": 0.30, "ap50To95": 0.15, "recallAt50": 0.40, "medianCenterPxMax": 20.0},
    "precisionFloor": 0.062934,
    "aircraftDropLimit": 0.03,
    "nanoAircraftAp50": 0.19899,
    "minimumImprovedSequences": 5,
    "nanoBaseline": {
        "ap50": 0.0118219,
        "ap50To95": 0.00220839,
        "precisionAt50": 0.112934,
        "recallAt50": 0.118478,
        "medianCenterPx": 79.871,
    },
    "optimizationRule": (
        "If the median clip scale of logged primary updates is below 0.1, retrain Medium from "
        "random initialization with clip 10. Otherwise retrain from random initialization without "
        "the step-300 optimizer reset. Do not change both, and do not add warmup or loss reweighting."
    ),
}


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _guard_duplicate() -> None:
    path = _RUNS / "status.json"
    if not path.is_file():
        return
    status = json.loads(path.read_text(encoding="utf-8"))
    pid = int(status.get("pid") or 0)
    if pid != os.getpid() and status.get("phase") == "v0.3.8-medium" and _alive(pid):
        raise RuntimeError(f"Medium training is already running as pid {pid}.")


def _step(model, optimizer, images, targets, clip: float) -> dict[str, float | bool]:
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
    if not torch.isfinite(loss.total):
        raise RuntimeError("Medium training produced a non-finite loss.")
    loss.total.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
    optimizer.step()
    update = torch.sqrt(sum((parameter.detach() - saved).float().square().sum() for parameter, saved in zip(model.parameters(), before, strict=True)))
    weight = torch.sqrt(sum(parameter.detach().float().square().sum() for parameter in model.parameters()))
    scale = 1.0 if grad_norm <= clip else clip / grad_norm
    return {
        "total": float(loss.total.detach()),
        "classification": float(loss.classification.detach()),
        "boxL1": float(loss.box_l1.detach()),
        "giou": float(loss.giou.detach()),
        "attention": float(loss.attention.detach()),
        "gradNorm": grad_norm,
        "clipScale": scale,
        "clipped": grad_norm > clip,
        "updateNorm": float(update),
        "weightNorm": float(weight),
    }


def _save(path: Path, model, optimizer, step: int, resets: int, manifest: dict, generator: torch.Generator, counts: list[int], *, clip: float, reset_step: int | None, phase: str) -> None:
    config = medium_config()
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training={
            "name": _RULE,
            "seed": _SEED,
            "resetStep": reset_step,
            "epochs": _EPOCHS,
            "classWeights": None,
            "initialization": "random",
            "horizontalFlip": PROBABILITY,
            "clip": clip,
            "phase": phase,
        },
        model_config={
            "variant": "medium",
            "queries": config.queries,
            "parameters": MEDIUM_PARAMETERS,
            "sigma": 0.01,
            "stemChannels": config.stem_channels,
            "stageChannels": list(config.stage_channels),
            "fusedChannels": config.fused_channels,
            "decoderDim": config.decoder_dim,
            "decoderHeads": config.decoder_heads,
            "decoderLayers": config.decoder_layers,
            "decoderFfn": config.decoder_ffn,
        },
        data_order=[str(row["sha256"]) for row in manifest["images"]],
        sample_position=step % 256,
        best={"metric": "validationAp50To95"},
        role="snapshot",
        git=git_provenance(_ROOT),
        extra={
            "resets": resets,
            "rule": _RULE,
            "fingerprint": _FINGERPRINT,
            "flipProbability": PROBABILITY,
            "flipCounts": counts,
            "augmentationGenerator": generator.get_state(),
            "clip": clip,
            "phase": phase,
        },
    )


def _new_model(device: torch.device) -> AirportVisionNetV2:
    torch.manual_seed(_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(_SEED)
    model = build("medium").to(device)
    if model.parameter_count() != MEDIUM_PARAMETERS:
        raise RuntimeError(f"Medium parameter count is {model.parameter_count()}, expected {MEDIUM_PARAMETERS}.")
    return model


def _qualify(device: torch.device) -> dict[str, object]:
    """Throwaway profile and a two-step finite-loss check. The weights are not the training run."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    nano_model = build("nano").to(device)
    nano = _profile(nano_model, device)
    del nano_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    medium_model = build("medium").to(device)
    medium = _profile(medium_model, device)
    del medium_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = build("medium").to(device)
    optimizer = new_adamw(model)
    image = torch.rand(4, 3, _SIZE, _SIZE, device=device)
    supervised = torch.zeros(18, dtype=torch.bool, device=device)
    supervised[0] = True
    target = {
        "labels": torch.tensor([0], device=device),
        "boxes": torch.tensor([[80.0, 80.0, 400.0, 360.0]], device=device),
        "ignore_boxes": torch.zeros((0, 4), device=device),
        "supervised": supervised,
    }
    parts = [_step(model, optimizer, image, [target, target, target, target], _CLIP) for _ in range(2)]
    if not all(torch.isfinite(model(image[:1])["boxes"]).all() for _ in range(1)):
        raise RuntimeError("Medium inference produced a non-finite box.")
    path = _RUNS / "qualification.pt"
    generator = torch.Generator()
    generator.manual_seed(0)
    _save(path, model, optimizer, 2, 0, {"images": []}, generator, [], clip=_CLIP, reset_step=_RESET, phase="qualification")
    restored = build("medium").to(device)
    restored_optimizer = new_adamw(restored)
    load_research_checkpoint(path, restored, restored_optimizer, policy="exact")
    if restored.parameter_count() != MEDIUM_PARAMETERS:
        raise RuntimeError("The qualification checkpoint did not restore Medium.")
    path.unlink()
    del model, optimizer, restored, restored_optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    config = medium_config()
    return {
        "nano": nano,
        "medium": medium,
        "smokeSteps": 2,
        "smokeLoss": [_num(float(row["total"])) for row in parts],
        "smokeFinite": True,
        "channels": {
            "stem": config.stem_channels,
            "stages": list(config.stage_channels),
            "depth": config.residual_depth,
            "fused": config.fused_channels,
            "decoderDim": config.decoder_dim,
            "heads": config.decoder_heads,
            "layers": config.decoder_layers,
            "ffn": config.decoder_ffn,
            "queries": config.queries,
            "tokens": 8400,
            "input": _SIZE,
            "foregroundClasses": 18,
        },
        "components": component_counts(build("medium")),
        "mac": mac_estimate(config),
        "microbatch": 4,
        "effectiveBatch": 4,
    }


def _level(metrics: dict, name: str) -> dict[str, bool]:
    goal = TARGETS[name]
    aircraft = (metrics.get("perClass") or {}).get("aircraft", {}).get("ap50")
    return {
        "ap50": float(metrics["ap50"] or 0) >= float(goal["ap50"]),
        "ap50To95": float(metrics["ap50To95"] or 0) >= float(goal["ap50To95"]),
        "recall": float(metrics["recallAt50"] or 0) >= float(goal["recallAt50"]),
        "center": float(metrics["medianCenterPx"] or 1e9) <= float(goal["medianCenterPxMax"]),
        "precision": float(metrics["precisionAt50"] or 0) >= float(TARGETS["precisionFloor"]),
        "aircraft": aircraft is not None and float(aircraft) >= float(TARGETS["nanoAircraftAp50"]) - float(TARGETS["aircraftDropLimit"]),
    }


def _execute(device: torch.device, manifest: dict, training: list[dict], validation: list[dict], *, directory: Path, clip: float, reset_step: int | None, phase: str) -> dict[str, object]:
    images, targets = _cache_training(manifest, load_manifest())
    latest = directory / "seed-4101-latest.pt"
    counts = [0] * len(manifest["images"])
    generator = torch.Generator()
    if latest.is_file():
        model = build("medium").to(device)
        optimizer = new_adamw(model)
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resets"])
        counts = [int(value) for value in payload["extra"]["flipCounts"]]
        generator.set_state(payload["extra"]["augmentationGenerator"])
        if payload["extra"].get("fingerprint") != _FINGERPRINT or payload["modelConfig"].get("variant") != "medium":
            raise RuntimeError("Resume checkpoint is not the Medium experiment.")
        if float(payload["extra"].get("clip", -1)) != clip:
            raise RuntimeError("Resume checkpoint uses a different clip.")
    else:
        generator.manual_seed(_SEED)
        model = _new_model(device)
        optimizer = new_adamw(model)
        completed = 0
        resets = 0
    history_path = directory / "history.json"
    history_rows = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    updates_path = directory / "updates.json"
    updates = json.loads(updates_path.read_text(encoding="utf-8")) if updates_path.is_file() else []
    endpoint = _EPOCHS * 256
    groups = manifest["batchGroups"]
    probe = _probe(training, 32)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(json.dumps({"phase": phase, "event": "ready", "step": completed, "endpoint": endpoint}), flush=True)
    clipped = 0
    seen = 0

    def evaluate_epoch(step: int) -> None:
        if step % 256 != 0:
            return
        epoch = step // 256
        if epoch not in _MILESTONES or any(int(row["epoch"]) == epoch for row in history_rows):
            return
        metrics = score_samples(model, validation, device)
        train_probe = score_samples(model, probe, device)
        row = {
            "epoch": epoch,
            "step": step,
            "ap50": metrics["ap50"],
            "ap50To95": metrics["ap50To95"],
            "recallAt50": metrics["recallAt50"],
            "precisionAt50": metrics["precisionAt50"],
            "medianCenterPx": metrics["medianCenterPx"],
            "metrics": metrics,
            "trainProbe": {
                "ap50": train_probe["ap50"],
                "ap50To95": train_probe["ap50To95"],
                "recallAt50": train_probe["recallAt50"],
                "medianCenterPx": train_probe["medianCenterPx"],
                "images": len(probe),
            },
        }
        history_rows.append(row)
        _write(history_path, history_rows)
        _write(directory / f"epoch-{epoch}.json", row)
        _save(directory / f"seed-4101-epoch-{epoch}.pt", model, optimizer, step, resets, manifest, generator, counts, clip=clip, reset_step=reset_step, phase=phase)
        print(json.dumps({"phase": phase, "epoch": epoch, "ap50": metrics["ap50"], "ap50To95": metrics["ap50To95"], "recall": metrics["recallAt50"], "center": metrics["medianCenterPx"]}), flush=True)

    evaluate_epoch(completed)
    while completed < endpoint:
        group = [int(index) for index in groups[completed % len(groups)]]
        batch = images[group].to(device)
        moved = [_move(targets[index], device) for index in group]
        _apply_flips(batch, moved, group, generator, counts)
        parts = _step(model, optimizer, batch, moved, clip)
        completed += 1
        seen += 1
        clipped += int(bool(parts["clipped"]))
        if reset_step is not None and completed == reset_step and resets == 0:
            reseed_historical_boundary(_SEED)
            optimizer, resets = reset_optimizer(model, completed, resets)
        if completed % 100 == 0 or completed == 1:
            row = {key: _num(float(parts[key])) if key != "clipped" else bool(parts[key]) for key in parts}
            row["update"] = completed
            row["learningRate"] = float(optimizer.param_groups[0]["lr"])
            row["updateToWeight"] = _num(float(parts["updateNorm"]) / float(parts["weightNorm"])) if float(parts["weightNorm"]) else None
            row["images"] = completed * 4
            row["imagesPerSecond"] = _num((seen * 4) / max(time.perf_counter() - started, 1e-6))
            row["peakAllocated"] = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
            updates.append(row)
            _write(updates_path, updates)
            print(json.dumps({"phase": phase, "update": completed, "epoch": completed / 256, "loss": row["total"], "grad": row["gradNorm"], "clipScale": row["clipScale"], "updateNorm": row["updateNorm"]}), flush=True)
            _save(latest, model, optimizer, completed, resets, manifest, generator, counts, clip=clip, reset_step=reset_step, phase=phase)
        if completed % 256 == 0:
            _save(latest, model, optimizer, completed, resets, manifest, generator, counts, clip=clip, reset_step=reset_step, phase=phase)
            evaluate_epoch(completed)
        if completed % 100 == 0 or completed % 256 == 0:
            _write(
                directory / "status.json",
                {
                    "phase": phase,
                    "pid": os.getpid(),
                    "architecture": "medium",
                    "parameters": MEDIUM_PARAMETERS,
                    "fingerprint": _FINGERPRINT,
                    "globalStep": completed,
                    "epoch": completed / 256,
                    "endpoint": endpoint,
                    "resets": resets,
                    "clip": clip,
                    "flipProbability": PROBABILITY,
                    "flipExposures": sum(counts),
                    "clippedFraction": _num(clipped / seen) if seen else None,
                    "latest": str(latest),
                    "resume": _RESUME,
                    "elapsedSeconds": _num(time.perf_counter() - started),
                    "peakAllocated": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
                },
            )
    if seen:
        _write(
            directory / "status.json",
            {
                "phase": phase,
                "pid": os.getpid(),
                "architecture": "medium",
                "parameters": MEDIUM_PARAMETERS,
                "fingerprint": _FINGERPRINT,
                "globalStep": completed,
                "epoch": completed / 256,
                "endpoint": endpoint,
                "resets": resets,
                "clip": clip,
                "flipProbability": PROBABILITY,
                "flipExposures": sum(counts),
                "clippedFraction": _num(clipped / seen),
                "latest": str(latest),
                "resume": _RESUME,
                "elapsedSeconds": _num(time.perf_counter() - started),
                "peakAllocated": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
            },
        )
    best = select_checkpoint(history_rows)
    chosen = next(row for row in history_rows if int(row["step"]) == int(best["step"]))
    checkpoint = directory / f"seed-4101-epoch-{int(chosen['epoch'])}.pt"
    _write(
        directory / "selected.json",
        {"rule": "highest validation AP50-95, then AP50, then earlier step", "checkpoint": str(checkpoint), "selected": {key: chosen[key] for key in ("epoch", "step", "ap50", "ap50To95", "recallAt50", "precisionAt50", "medianCenterPx")}},
    )
    return {"completed": completed, "resets": resets, "checkpoint": str(checkpoint), "selected": chosen, "history": history_rows, "updates": updates, "counts": counts}


def _compare(selected: dict, history: list[dict]) -> dict[str, object]:
    nano_rows = []
    for epoch in _MILESTONES:
        path = _NANO / f"epoch-{epoch}.json"
        if path.is_file():
            nano_rows.append(json.loads(path.read_text(encoding="utf-8")))
    nano_selected = json.loads((_NANO / "selected.json").read_text(encoding="utf-8"))["selected"]
    nano_by_epoch = {int(row["epoch"]): row for row in nano_rows}

    def cell(medium_row: dict, nano_row: dict, key: str) -> dict[str, float | None]:
        medium_value = medium_row.get(key)
        nano_value = nano_row.get(key)
        if medium_value is None or nano_value is None:
            return {"nano": nano_value, "medium": medium_value, "absolute": None}
        return {"nano": nano_value, "medium": medium_value, "absolute": _num(float(medium_value) - float(nano_value))}

    matched = []
    for row in history:
        nano_row = nano_by_epoch.get(int(row["epoch"]))
        if nano_row is None:
            continue
        matched.append({"epoch": int(row["epoch"]), **{key: cell(row, nano_row, key) for key in ("ap50", "ap50To95", "precisionAt50", "recallAt50", "medianCenterPx")}})
    return {"matchedEpochs": matched, "nanoSelected": nano_selected, "mediumSelected": {key: selected[key] for key in ("epoch", "step", "ap50", "ap50To95", "recallAt50", "precisionAt50", "medianCenterPx")}}


def _sequences_improved(metrics: dict) -> int:
    nano = json.loads((_NANO / "epoch-20.json").read_text(encoding="utf-8"))
    nano_sequences = nano["metrics"]["perSequenceAp50"]
    improved = 0
    for name, value in metrics.get("perSequenceAp50", {}).items():
        baseline = nano_sequences.get(name)
        if value is not None and baseline is not None and float(value) > float(baseline):
            improved += 1
    return improved


def _post(device: torch.device, directory: Path, checkpoint: Path, training: list[dict], validation: list[dict], manifest: dict) -> None:
    if (directory / "training-score.json").is_file() and (directory / "representation.json").is_file():
        return
    model = build("medium").to(device)
    load_research_checkpoint(checkpoint, model, policy="weights-only")
    if not (directory / "training-score.json").is_file():
        _write(directory / "training-score.json", score_samples(model, training, device))
        print(json.dumps({"trainingScore": True}), flush=True)
    if not (directory / "representation.json").is_file():
        from app.research.airportvisionnet.v2.attention_audit import _feature_probes
        from app.research.airportvisionnet.v2.flip_train import measure_representation

        probe = _probe(validation, 32)
        record = {"attention": measure_representation(model, probe, device), "features": _feature_probes(model, manifest, training, validation, device)}
        _write(directory / "representation.json", record)
        overlay_dir = directory / "overlays"
        for sample in probe[:4]:
            from app.research.airportvisionnet.records import prepare_detection

            image, target = prepare_detection(sample, _SIZE, device)
            with torch.no_grad():
                outputs = model(image.unsqueeze(0))
            decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)[0]
            _overlay(image, target, decoded, overlay_dir / f"{str(sample['sha256'])[:8]}.jpg")
        print(json.dumps({"representation": True}), flush=True)


def main() -> None:
    _RUNS.mkdir(parents=True, exist_ok=True)
    _guard_duplicate()
    status_path = _RUNS / "status.json"
    current = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    current.update({"phase": "v0.3.8-medium", "pid": os.getpid(), "architecture": "medium", "fingerprint": _FINGERPRINT, "resume": _RESUME})
    current.setdefault("globalStep", 0)
    _write(status_path, current)
    if not (_RUNS / "config.json").is_file():
        _write(
            _RUNS / "config.json",
            {
                "rule": _RULE,
                "variant": "medium",
                "parameters": MEDIUM_PARAMETERS,
                "seed": _SEED,
                "epochs": _EPOCHS,
                "batchSize": 4,
                "clip": _CLIP,
                "resetStep": _RESET,
                "flipProbability": PROBABILITY,
                "sigma": 0.01,
                "milestones": list(_MILESTONES),
                "targets": TARGETS,
                "fingerprint": _FINGERPRINT,
                "initialization": "random",
                "selection": "highest validation AP50-95, then AP50, then earlier step",
            },
        )
    device = _device()
    if device.type != "cuda":
        raise RuntimeError("Medium training requires the CUDA device.")
    _guard_duplicate()
    if not (_RUNS / "hardware.json").is_file():
        _write(_RUNS / "hardware.json", _qualify(device))
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(json.dumps({"hardware": True}), flush=True)
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != _FINGERPRINT or int(manifest.get("selected") or 0) != 1024:
        raise RuntimeError("The frozen 1,024-image manifest does not match v0.3.5.")
    samples = load_manifest()
    training = _load_split([sample for sample in samples if sample.get("split") == "train"], {str(row["sha256"]) for row in manifest["images"]})
    validation = development_samples(samples, "val", representatives_only=False)
    if len(training) != 1024 or len(validation) != 1439:
        raise RuntimeError(f"Resolved {len(training)} training images and {len(validation)} validation images.")
    primary = _execute(device, manifest, training, validation, directory=_RUNS, clip=_CLIP, reset_step=_RESET, phase="v0.3.8-medium")
    if not (_RUNS / "comparison.json").is_file():
        _write(_RUNS / "comparison.json", _compare(primary["selected"], primary["history"]))
    _post(device, _RUNS, Path(str(primary["checkpoint"])), training, validation, manifest)
    metrics = json.loads((_RUNS / f"epoch-{int(primary['selected']['epoch'])}.json").read_text(encoding="utf-8"))["metrics"]
    improved = _sequences_improved(metrics)
    judgment = {
        "meaningful": _level(metrics, "meaningful"),
        "pilot": _level(metrics, "pilot"),
        "strong": _level(metrics, "strong"),
        "sequencesImproved": improved,
        "meaningfulMet": all(_level(metrics, "meaningful").values()) and improved >= int(TARGETS["minimumImprovedSequences"]),
        "pilotMet": all(_level(metrics, "pilot").values()) and improved >= int(TARGETS["minimumImprovedSequences"]),
    }
    _write(_RUNS / "targets.json", judgment)
    print(json.dumps({"medium": "complete", "step": primary["completed"], "epoch": primary["selected"]["epoch"], "ap50": primary["selected"]["ap50"], "meaningful": judgment["meaningfulMet"], "pilot": judgment["pilotMet"]}), flush=True)
    if judgment["meaningfulMet"]:
        _write(_RUNS / "optimization.json", {"ran": False, "reason": "Meaningful validation improvement was met. The optimization branch was not required."})
        return
    if (_RUNS / "optimization.json").is_file() and json.loads((_RUNS / "optimization.json").read_text(encoding="utf-8")).get("complete"):
        return
    updates = json.loads((_RUNS / "updates.json").read_text(encoding="utf-8"))
    scales = [float(row["clipScale"]) for row in updates if "clipScale" in row]
    median_scale = sorted(scales)[len(scales) // 2] if scales else 1.0
    if median_scale < 0.1:
        choice = {"name": "clip-10", "clip": 10.0, "resetStep": _RESET, "reason": f"Median clip scale {median_scale} is below 0.1."}
    else:
        choice = {"name": "no-reset", "clip": _CLIP, "resetStep": None, "reason": f"Median clip scale {median_scale} is at least 0.1, so the historical reset is the single change."}
    branch = _RUNS / choice["name"]
    _write(_RUNS / "optimization.json", {**choice, "complete": False})
    print(json.dumps({"optimization": choice["name"], "reason": choice["reason"]}), flush=True)
    secondary = _execute(
        device,
        manifest,
        training,
        validation,
        directory=branch,
        clip=float(choice["clip"]),
        reset_step=choice["resetStep"],
        phase=f"v0.3.8-{choice['name']}",
    )
    _post(device, branch, Path(str(secondary["checkpoint"])), training, validation, manifest)
    _write(_RUNS / "optimization.json", {**choice, "complete": True, "selected": secondary["selected"]})
    print(json.dumps({"optimization": "complete", "ap50": secondary["selected"]["ap50"]}), flush=True)


if __name__ == "__main__":
    main()
