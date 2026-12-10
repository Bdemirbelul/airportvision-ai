"""Controlled memorization for AirportVisionNet v0.2.

One cone image and the existing four-image set, seeds 4101, 4102, and 4103.
Resolution stays 320 so the boxes match the frozen letterbox used by the
evaluator. A separate forward profiles 640 px. This does not train 16 images.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.memorize
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.v2.checkpoint import save_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2-runs.json"
_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2"
_NAMES = [name for _index, name in DETECTION_CLASSES]
_SEEDS = (4101, 4102, 4103)
_STEPS = 300
_LR = 1.0e-4
_FOCUS = ("aircraft", "tug", "worker", "safety-vest", "cone")


def _num(value: float | None) -> float | None:
    if value is None:
        return None
    return float(f"{float(value):.6g}")


def _build(seed: int, device: torch.device) -> AirportVisionNetV2:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return AirportVisionNetV2().to(device)


def _pack(decoded: torch.Tensor) -> dict[str, torch.Tensor]:
    if decoded.numel() == 0:
        return {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0), "labels": torch.zeros(0, dtype=torch.long)}
    return {
        "boxes": decoded[:, :4].detach().cpu(),
        "scores": decoded[:, 4].detach().cpu(),
        "labels": decoded[:, 5].detach().cpu().long(),
    }


def _truth(target: dict) -> dict[str, torch.Tensor]:
    return {
        "boxes": target["boxes"].detach().cpu(),
        "labels": target["labels"].detach().cpu(),
        "ignore": target["ignore_boxes"].detach().cpu(),
    }


def _score(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)
        covered = set_criterion(
            {"logits": outputs["logits"], "boxes": outputs["boxes"]},
            targets,
            (height, width),
        )
    scored = summarize_detections([_pack(rows) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    classes = sorted({int(label) for rows in decoded for label in rows[:, 5].tolist()}) if any(rows.numel() for rows in decoded) else []
    boxes = sum(int(rows.shape[0]) for rows in decoded)
    eligible = covered.eligible
    return {
        "ap50": _num(scored["ap50"]),
        "precisionAt50": _num(scored["precisionAt50"]),
        "recallAt50": _num(scored["recallAt50"]),
        "meanMatchedIou": _num(scored["meanMatchedIou"]),
        "smallAp50": _num(scored["smallAp50"]),
        "groundTruth": scored["groundTruth"],
        "perClass": {
            name: {
                "groundTruth": values["groundTruth"],
                "ap50": _num(values["ap50"]),
                "precisionAt50": _num(values["precisionAt50"]),
                "recallAt50": _num(values["recallAt50"]),
            }
            for name, values in scored["perClass"].items()
            if values["groundTruth"]
        },
        "decodedClassIndexes": classes,
        "decodedBoxes": boxes,
        "assignmentMatched": covered.matched,
        "assignmentEligible": eligible,
        "assignmentCoverage": 1.0 if eligible == 0 else covered.matched / eligible,
    }


def _train(name: str, seed: int, images: torch.Tensor, targets: list[dict], device: torch.device) -> dict[str, object]:
    model = _build(seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=_LR, weight_decay=1.0e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    trace = []
    nonfinite = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        loss = set_criterion(
            {"logits": outputs["logits"], "boxes": outputs["boxes"]},
            targets,
            (height, width),
        )
        if not torch.isfinite(loss.total):
            nonfinite += 1
            trace.append({"step": step, "finite": False})
            break
        loss.total.backward()
        finite = all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        if not finite:
            nonfinite += 1
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        row = {
            "step": step,
            "loss": _num(float(loss.total.detach())),
            "classification": _num(float(loss.classification.detach())),
            "boxL1": _num(float(loss.box_l1.detach())),
            "giou": _num(float(loss.giou.detach())),
            "matched": loss.matched,
            "eligible": loss.eligible,
            "finite": finite,
        }
        trace.append(row)
        if step % 40 == 0:
            print(json.dumps({"train": name, "seed": seed, "step": step, "loss": row["loss"]}), flush=True)
    scored = _score(model, images, targets)
    path = _RUNS / f"{name}-seed-{seed}.pt"
    save_checkpoint(path, model, seed=seed, split=name)
    return {
        "split": name,
        "seed": seed,
        "steps": len(trace),
        "nonfiniteSteps": nonfinite,
        "initialLoss": trace[0].get("loss"),
        "finalLoss": next((row.get("loss") for row in reversed(trace) if "loss" in row), None),
        "trace": trace[::40],
        "scores": scored,
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
        "parameters": model.parameter_count(),
    }


def _profile(device: torch.device) -> dict[str, object]:
    model = _build(4101, device)
    model.eval()
    rows = {}
    for size in (320, 640):
        images = torch.rand(1, 3, size, size, device=device)
        for _ in range(3):
            model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        repeats = 10
        with torch.no_grad():
            for _ in range(repeats):
                model(images)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / repeats
        rows[str(size)] = {
            "milliseconds": _num(elapsed * 1000.0),
            "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        }
    rows["parameters"] = model.parameter_count()
    return rows


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def main() -> None:
    device = _device()
    image, cone = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    record = _load()
    record["descriptions"] = descriptions
    record["learningRate"] = _LR
    record["steps"] = _STEPS
    record["imageSize"] = 320
    record["queries"] = 64
    one = list(record.get("oneImage") or [])
    done = {int(row["seed"]) for row in one}
    for seed in _SEEDS:
        if seed in done:
            continue
        print(json.dumps({"start": "one-image", "seed": seed}), flush=True)
        one.append(_train("one-image", seed, image.unsqueeze(0), [cone], device))
        record["oneImage"] = one
        _save(record)
        print(json.dumps({"done": "one-image", "seed": seed, "ap50": one[-1]["scores"]["ap50"]}), flush=True)
    four = list(record.get("fourImage") or [])
    done = {int(row["seed"]) for row in four}
    for seed in _SEEDS:
        if seed in done:
            continue
        print(json.dumps({"start": "four-image", "seed": seed}), flush=True)
        four.append(_train("four-image", seed, four_images, four_targets, device))
        record["fourImage"] = four
        _save(record)
        print(json.dumps({"done": "four-image", "seed": seed, "ap50": four[-1]["scores"]["ap50"]}), flush=True)
    if "profile" not in record:
        record["profile"] = _profile(device)
        _save(record)
        print(json.dumps({"profile": record["profile"]}), flush=True)


if __name__ == "__main__":
    main()
