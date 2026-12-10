"""Qualify the v0.4.0 spatial ablations, then train only a variant that beats Medium.

The one-image, four-image, and sixteen-image budgets are fixed before any
score is read. Clip stays at 1. The rejected clip-10 run is not repeated.
A 1,024-image run starts only when a variant memorizes at least as well as
the Medium control and localizes the sixteen-image set better.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.spatial_train
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import cv2
import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.coverage_scale import select_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.family import build
from app.research.airportvisionnet.v2.flip import PROBABILITY
from app.research.airportvisionnet.v2.flip_train import _apply_flips
from app.research.airportvisionnet.v2.generalization import _profile
from app.research.airportvisionnet.v2.recipe import new_adamw, reseed_historical_boundary, reset_optimizer
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.scale import _cache_training, _load_split, _move, score_samples
from app.research.airportvisionnet.v2.sixteen import _ROOT, _SIZE, _num
from app.research.airportvisionnet.v2.spatial import build_spatial, local_sample_count

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "spatial-redesign"
_MANIFEST = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "generalization-recovery" / "manifest.json"
_MEDIUM = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "medium-training" / "seed-4101-epoch-30.pt"
_FINGERPRINT = "8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843"
_SEED = 4101
_VARIANTS = ("control", "stride4", "queries", "reference", "spatial")
_BUDGETS = {1: 400, 4: 400, 16: 800}
_ACCEPT = {"ap50": 0.10, "ap50To95": 0.05, "recallAt50": 0.20, "medianCenterPxMax": 50.0}
_RESUME = r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.spatial_train"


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


def _build(name: str, device: torch.device):
    torch.manual_seed(_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(_SEED)
    model = build("medium") if name == "control" else build_spatial(name)
    return model.to(device)


def _step(model, optimizer, images, targets) -> dict[str, float | bool]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
    if not torch.isfinite(loss.total):
        raise RuntimeError("Spatial training produced a non-finite loss.")
    loss.total.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    return {
        "total": float(loss.total.detach()),
        "classification": float(loss.classification.detach()),
        "boxL1": float(loss.box_l1.detach()),
        "giou": float(loss.giou.detach()),
        "attention": float(loss.attention.detach()),
        "gradNorm": grad_norm,
        "clipScale": 1.0 if grad_norm <= 1.0 else 1.0 / grad_norm,
        "clipped": grad_norm > 1.0,
    }


def _prepare(samples: list[dict]) -> tuple[torch.Tensor, list[dict]]:
    images = []
    targets = []
    for sample in samples:
        image, target = prepare_detection(sample, _SIZE, torch.device("cpu"))
        images.append(image)
        targets.append(target)
    return torch.stack(images), targets


def _proposal(model, images: torch.Tensor, targets: list[dict], device: torch.device) -> dict[str, object]:
    model.eval()
    hits = {key: 0 for key in ("all", "small", "medium", "large")}
    total = {key: 0 for key in ("all", "small", "medium", "large")}
    separations = []
    with torch.no_grad():
        for start in range(0, images.shape[0], 4):
            batch = images[start : start + 4].to(device)
            outputs = model(batch)
            centers = outputs["boxes"][:, :, :2].float()
            for local in range(batch.shape[0]):
                distance = torch.cdist(centers[local], centers[local])
                distance.fill_diagonal_(1.0)
                separations.append(float(distance.min()))
                truth = targets[start + local]["boxes"].to(device)
                if truth.numel() == 0:
                    continue
                overlap = box_iou(cxcywh_to_xyxy(outputs["boxes"][local].float(), _SIZE, _SIZE), truth)
                best = overlap.max(dim=0).values
                for box, iou in zip(truth, best, strict=True):
                    area = float((box[2] - box[0]) * (box[3] - box[1]))
                    bucket = "small" if area < 32 * 32 else "medium" if area < 96 * 96 else "large"
                    total["all"] += 1
                    total[bucket] += 1
                    if float(iou) >= 0.5:
                        hits["all"] += 1
                        hits[bucket] += 1
    return {
        "recall": {key: _num(hits[key] / total[key]) if total[key] else None for key in hits},
        "counts": total,
        "minQuerySeparation": _num(min(separations) if separations else 0.0),
    }


def _overlay(model, samples: list[dict], device: torch.device, directory: Path) -> None:
    model.eval()
    directory.mkdir(parents=True, exist_ok=True)
    for sample in samples[:2]:
        image, target = prepare_detection(sample, _SIZE, device)
        with torch.no_grad():
            outputs = model(image.unsqueeze(0))
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)[0]
        canvas = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype("uint8").copy()
        canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        for box in target["boxes"].detach().cpu():
            x1, y1, x2, y2 = (int(value) for value in box)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 1)
        if decoded.numel():
            for box in decoded[:, :4].detach().cpu():
                x1, y1, x2, y2 = (int(value) for value in box)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 220), 1)
        references = outputs.get("references")
        if isinstance(references, torch.Tensor):
            for point in references[0].detach().cpu():
                cv2.circle(canvas, (int(float(point[0]) * _SIZE), int(float(point[1]) * _SIZE)), 3, (0, 180, 220), -1)
        weights = outputs["weights"][0].float().mean(0)
        coordinates = outputs["coordinates"]
        if coordinates.ndim == 4:
            points = coordinates[0, 0].detach().cpu()
            mass = weights[0].detach().cpu()
            order = torch.topk(mass, k=min(8, mass.numel())).indices
            for index in order.tolist():
                cv2.circle(canvas, (int(float(points[index, 0]) * _SIZE), int(float(points[index, 1]) * _SIZE)), 2, (220, 220, 0), -1)
        path = directory / f"{str(sample['sha256'])[:8]}.jpg"
        cv2.imencode(".jpg", canvas)[1].tofile(str(path))


def _run_budget(name: str, images: torch.Tensor, targets: list[dict], samples: list[dict], device: torch.device) -> dict[str, object]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    model = _build(name, device)
    optimizer = new_adamw(model)
    generator = torch.Generator()
    generator.manual_seed(_SEED)
    counts = [0] * images.shape[0]
    steps = _BUDGETS[images.shape[0]]
    batch = 1 if images.shape[0] == 1 else 4
    groups = [list(range(start, start + batch)) for start in range(0, images.shape[0], batch)]
    trace = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        group = groups[(step - 1) % len(groups)]
        batch_images = images[group].to(device).clone()
        moved = [_move({key: value.clone() if torch.is_tensor(value) else value for key, value in targets[index].items()}, device) for index in group]
        _apply_flips(batch_images, moved, group, generator, counts)
        parts = _step(model, optimizer, batch_images, moved)
        if step == 1 or step % 100 == 0 or step == steps:
            row = {key: _num(float(parts[key])) if key != "clipped" else bool(parts[key]) for key in parts}
            row["step"] = step
            trace.append(row)
            print(json.dumps({"variant": name, "images": images.shape[0], "step": step, "loss": row["total"], "clipScale": row["clipScale"]}), flush=True)
    scored = score_samples(model, samples, device)
    proposal = _proposal(model, images, targets, device)
    if images.shape[0] == 16:
        _overlay(model, samples, device, _RUNS / "overlays" / name)
        _save_short(_RUNS / f"sixteen-{name}.pt", model, optimizer, name, steps)
    result = {
        "steps": steps,
        "finite": True,
        "parameters": model.parameter_count(),
        "ap50": scored["ap50"],
        "ap50To95": scored["ap50To95"],
        "precisionAt50": scored["precisionAt50"],
        "recallAt50": scored["recallAt50"],
        "medianCenterPx": scored["medianCenterPx"],
        "centerP90Px": scored.get("centerP90Px"),
        "centerP95Px": scored.get("centerP95Px"),
        "smallAp50": scored.get("smallAp50"),
        "truePositive": scored.get("truePositive"),
        "falsePositive": scored.get("falsePositive"),
        "proposal": proposal,
        "trace": trace,
        "peakAllocated": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        "seconds": _num(time.perf_counter() - started),
        "reset": False,
        "clip": 1.0,
    }
    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _save_short(path: Path, model, optimizer, name: str, step: int) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training={"name": "v0.4.0-sixteen", "seed": _SEED, "resetStep": None, "epochs": None, "classWeights": None, "initialization": "random", "horizontalFlip": PROBABILITY, "clip": 1.0, "phase": name},
        model_config={"variant": name, "queries": 64, "parameters": model.parameter_count()},
        data_order=[],
        sample_position=0,
        best={"metric": "sixteen-image"},
        role="snapshot",
        git=git_provenance(_ROOT),
        extra={"variant": name, "fingerprint": _FINGERPRINT, "phase": "sixteen"},
    )


def _flat(model) -> torch.Tensor:
    pieces = []
    for parameter in model.parameters():
        pieces.append(torch.zeros(parameter.numel(), device=parameter.device) if parameter.grad is None else parameter.grad.detach().flatten())
    return torch.cat(pieces)


def _modules(model) -> dict[str, float]:
    buckets = {"encoder": 0.0, "decoder": 0.0, "other": 0.0}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        key = "encoder" if name.startswith("encoder") else "decoder" if name.startswith("decoder") else "other"
        buckets[key] += float(parameter.grad.detach().float().square().sum())
    return {key: _num(math.sqrt(value)) for key, value in buckets.items()}


def _gradients(device: torch.device, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model = build("medium").to(device)
    load_research_checkpoint(_MEDIUM, model, policy="weights-only")
    generator = torch.Generator()
    generator.manual_seed(_SEED)
    counts = [0] * images.shape[0]
    terms = ("classification", "boxL1", "giou", "attention", "total")
    stored = {term: [] for term in terms}
    flats = {term: [] for term in terms}
    for start in range(0, images.shape[0], 4):
        group = list(range(start, min(start + 4, images.shape[0])))
        batch = images[group].to(device).clone()
        moved = [_move({key: value.clone() if torch.is_tensor(value) else value for key, value in targets[index].items()}, device) for index in group]
        _apply_flips(batch, moved, group, generator, counts)
        model.train()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            outputs = model(batch)
        loss = set_criterion(outputs, moved, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
        pieces = {
            "classification": loss.classification,
            "boxL1": loss.box_l1 * 5.0,
            "giou": loss.giou * 2.0,
            "attention": loss.attention,
            "total": loss.total,
        }
        for term, value in pieces.items():
            model.zero_grad(set_to_none=True)
            value.backward(retain_graph=term != "total")
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf))
            stored[term].append({"norm": _num(norm), "modules": _modules(model), "value": _num(float(value.detach()))})
            flats[term].append(_flat(model).float().cpu())
    cosines = {}
    for left in terms:
        for right in terms:
            if left >= right:
                continue
            pairs = []
            for first, second in zip(flats[left], flats[right], strict=True):
                pairs.append(float(torch.nn.functional.cosine_similarity(first, second, dim=0)))
            cosines[f"{left}-{right}"] = _num(sum(pairs) / len(pairs))
    del model
    return {"batches": images.shape[0] // 4, "terms": stored, "cosine": cosines, "checkpoint": str(_MEDIUM), "clipRepeated": False}


def _qualify(progressive: dict[str, dict]) -> dict[str, object]:
    control_one = float(progressive["control"]["1"]["medianCenterPx"] or 1.0e9)
    control_sixteen = float(progressive["control"]["16"]["medianCenterPx"] or 1.0e9)
    control_ap = float(progressive["control"]["16"]["ap50"] or 0.0)
    decisions = {}
    for name in _VARIANTS:
        if name == "control":
            continue
        one = float(progressive[name]["1"]["medianCenterPx"] or 1.0e9)
        sixteen = float(progressive[name]["16"]["medianCenterPx"] or 1.0e9)
        ap50 = float(progressive[name]["16"]["ap50"] or 0.0)
        memory_ok = int(progressive[name]["16"]["peakAllocated"]) < 10 * 1024**3
        finite = bool(progressive[name]["1"]["finite"] and progressive[name]["16"]["finite"])
        memorized = one <= control_one + 2.0
        better = sixteen + 2.0 < control_sixteen or ap50 > control_ap + 0.05
        decisions[name] = {
            "qualified": bool(memory_ok and finite and memorized and better),
            "oneImageCenter": one,
            "sixteenCenter": sixteen,
            "sixteenAp50": ap50,
            "memorized": memorized,
            "betterThanControl": better,
            "memoryOk": memory_ok,
        }
    winners = [name for name, row in decisions.items() if row["qualified"]]
    winners.sort(key=lambda name: decisions[name]["sixteenCenter"])
    return {
        "rule": "Qualify when the one-image center is within 2 px of Medium, the run is finite, memory stays under 10 GB, and the sixteen-image center improves by more than 2 px or AP50 improves by more than 0.05.",
        "decisions": decisions,
        "selected": winners[0] if winners else None,
    }


def _profile_all(device: torch.device) -> dict[str, object]:
    rows = {}
    for name in (*_VARIANTS, "large"):
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = None
        try:
            model = _build(name, device)
            rows[name] = _profile(model, device)
            rows[name]["parameters"] = model.parameter_count()
        except RuntimeError as exc:
            rows[name] = {"error": str(exc), "finite": False}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(json.dumps({"profile": name, "ok": "error" not in rows[name]}), flush=True)
    rows["localSamples"] = local_sample_count()
    rows["stride4DenseTokens"] = 160 * 160
    return rows


def _full(name: str, device: torch.device, manifest: dict, training: list[dict], validation: list[dict]) -> dict[str, object]:
    directory = _RUNS / f"full-{name}"
    directory.mkdir(parents=True, exist_ok=True)
    images, targets = _cache_training(manifest, load_manifest())
    latest = directory / "seed-4101-latest.pt"
    generator = torch.Generator()
    counts = [0] * len(manifest["images"])
    if latest.is_file():
        model = _build(name, device)
        optimizer = new_adamw(model)
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact")
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resets"])
        counts = [int(value) for value in payload["extra"]["flipCounts"]]
        generator.set_state(payload["extra"]["augmentationGenerator"])
    else:
        generator.manual_seed(_SEED)
        model = _build(name, device)
        optimizer = new_adamw(model)
        completed = 0
        resets = 0
    history_path = directory / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    endpoint = 30 * 256
    groups = manifest["batchGroups"]

    def evaluate(step: int) -> None:
        epoch = step // 256
        if epoch not in (0, 5, 10, 20, 30) or any(int(row["epoch"]) == epoch for row in history):
            return
        metrics = score_samples(model, validation, device)
        row = {"epoch": epoch, "step": step, "ap50": metrics["ap50"], "ap50To95": metrics["ap50To95"], "recallAt50": metrics["recallAt50"], "precisionAt50": metrics["precisionAt50"], "medianCenterPx": metrics["medianCenterPx"], "metrics": metrics}
        history.append(row)
        _write(history_path, history)
        _write(directory / f"epoch-{epoch}.json", row)
        save_research_checkpoint(
            directory / f"seed-4101-epoch-{epoch}.pt",
            model,
            optimizer,
            global_step=step,
            training={"name": "v0.4.0-full", "seed": _SEED, "resetStep": 300, "epochs": 30, "classWeights": None, "initialization": "random", "horizontalFlip": PROBABILITY, "clip": 1.0, "phase": name},
            model_config={"variant": name, "queries": 64, "parameters": model.parameter_count()},
            data_order=[str(row["sha256"]) for row in manifest["images"]],
            sample_position=step % 256,
            best={"metric": "validationAp50To95"},
            role="snapshot",
            git=git_provenance(_ROOT),
            extra={"resets": resets, "flipCounts": counts, "augmentationGenerator": generator.get_state(), "fingerprint": _FINGERPRINT, "variant": name},
        )
        print(json.dumps({"full": name, "epoch": epoch, "ap50": metrics["ap50"], "ap50To95": metrics["ap50To95"], "center": metrics["medianCenterPx"]}), flush=True)

    evaluate(completed)
    while completed < endpoint:
        group = [int(index) for index in groups[completed % len(groups)]]
        batch = images[group].to(device)
        moved = [_move(targets[index], device) for index in group]
        _apply_flips(batch, moved, group, generator, counts)
        parts = _step(model, optimizer, batch, moved)
        completed += 1
        if completed == 300 and resets == 0:
            reseed_historical_boundary(_SEED)
            optimizer, resets = reset_optimizer(model, completed, resets)
        if completed % 100 == 0 or completed == 1:
            print(json.dumps({"full": name, "update": completed, "loss": _num(parts["total"]), "clipScale": _num(parts["clipScale"])}), flush=True)
            save_research_checkpoint(
                latest,
                model,
                optimizer,
                global_step=completed,
                training={"name": "v0.4.0-full", "seed": _SEED, "resetStep": 300, "epochs": 30, "classWeights": None, "initialization": "random", "horizontalFlip": PROBABILITY, "clip": 1.0, "phase": name},
                model_config={"variant": name, "queries": 64, "parameters": model.parameter_count()},
                data_order=[str(row["sha256"]) for row in manifest["images"]],
                sample_position=completed % 256,
                best={"metric": "validationAp50To95"},
                role="snapshot",
                git=git_provenance(_ROOT),
                extra={"resets": resets, "flipCounts": counts, "augmentationGenerator": generator.get_state(), "fingerprint": _FINGERPRINT, "variant": name},
            )
        if completed % 256 == 0:
            evaluate(completed)
    best = select_checkpoint(history)
    chosen = next(row for row in history if int(row["step"]) == int(best["step"]))
    _write(directory / "selected.json", {"checkpoint": str(directory / f"epoch-{int(chosen['epoch'])}.json"), "selected": {key: chosen[key] for key in ("epoch", "step", "ap50", "ap50To95", "recallAt50", "precisionAt50", "medianCenterPx")}})
    return {"variant": name, "selected": chosen}


def main() -> None:
    _RUNS.mkdir(parents=True, exist_ok=True)
    status_path = _RUNS / "status.json"
    if status_path.is_file():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if int(status.get("pid") or 0) != os.getpid() and _alive(int(status.get("pid") or 0)):
            raise RuntimeError(f"Spatial training is already running as pid {status.get('pid')}.")
    _write(status_path, {"phase": "v0.4.0", "pid": os.getpid(), "resume": _RESUME})
    if not (_RUNS / "config.json").is_file():
        _write(
            _RUNS / "config.json",
            {
                "variants": list(_VARIANTS),
                "budgets": {str(key): value for key, value in _BUDGETS.items()},
                "clip": 1.0,
                "rejected": "clip-10",
                "acceptance": _ACCEPT,
                "localSamples": local_sample_count(),
                "localSpacingPx": 16,
                "localRadius": 3,
                "decoderWidthUnchangedFromMedium": 256,
                "fingerprint": _FINGERPRINT,
                "seed": _SEED,
                "formula": {
                    "stride4": "Local center is the softmax expectation of 49 stride-4 samples on a 16 px lattice.",
                    "queries": "Reference = softmax(query-key + objectness) on stride 8. Query content adds the bilinear sample.",
                    "reference": "center = sigmoid(inverse_sigmoid(base) + residual). Width and height remain sigmoid outputs.",
                },
            },
        )
    device = _device()
    if device.type != "cuda":
        raise RuntimeError("Spatial training requires CUDA.")
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("fingerprint") != _FINGERPRINT:
        raise RuntimeError("The frozen manifest fingerprint changed.")
    if not (_RUNS / "hardware.json").is_file():
        _write(_RUNS / "hardware.json", _profile_all(device))
    samples = load_manifest()
    by_hash = {str(sample["sha256"]): sample for sample in samples if sample.get("split") == "train"}
    ordered = [by_hash[str(row["sha256"])] for row in manifest["images"][:16]]
    if len(ordered) != 16:
        raise RuntimeError("The frozen manifest did not resolve 16 training images.")
    images, targets = _prepare(ordered)
    if not (_RUNS / "gradients.json").is_file():
        _write(_RUNS / "gradients.json", _gradients(device, images, targets))
        print(json.dumps({"gradients": True}), flush=True)
    progressive_path = _RUNS / "progressive.json"
    progressive = json.loads(progressive_path.read_text(encoding="utf-8")) if progressive_path.is_file() else {}
    for name in _VARIANTS:
        progressive.setdefault(name, {})
        for count in (1, 4, 16):
            key = str(count)
            if key in progressive[name] and progressive[name][key].get("finite", False):
                continue
            try:
                progressive[name][key] = _run_budget(name, images[:count], targets[:count], ordered[:count], device)
            except RuntimeError as exc:
                progressive[name][key] = {"finite": False, "error": str(exc), "medianCenterPx": None, "ap50": None, "peakAllocated": 0}
                print(json.dumps({"variant": name, "images": count, "error": str(exc)}), flush=True)
            _write(progressive_path, progressive)
    qualification = _qualify(progressive)
    _write(_RUNS / "qualification.json", qualification)
    print(json.dumps({"qualified": qualification["selected"]}), flush=True)
    selected = qualification.get("selected")
    if not selected:
        _write(status_path, {"phase": "v0.4.0-unqualified", "pid": os.getpid(), "fullTraining": False, "resume": _RESUME})
        print(json.dumps({"full": False}), flush=True)
        return
    training = _load_split([sample for sample in samples if sample.get("split") == "train"], {str(row["sha256"]) for row in manifest["images"]})
    validation = development_samples(samples, "val", representatives_only=False)
    if not (_RUNS / f"full-{selected}" / "selected.json").is_file():
        _full(selected, device, manifest, training, validation)
    print(json.dumps({"spatial": "complete", "selected": selected}), flush=True)


if __name__ == "__main__":
    main()
