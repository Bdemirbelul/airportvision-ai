"""Screen one-component geometry corrections against the 640 px sigma 0.01 control.

The control checkpoint is not retrained. Each run changes either the Gaussian
sigma, the relative-center weight, or the size objective, and nothing else.
Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.precision_train
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import summarize_detections
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _score, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.native_resolution import (
    _attach_baseline,
    _baseline_320,
    _cone,
    _latency,
    _load_split,
    _objects,
    _summarize,
    bandwidth,
)
from app.research.airportvisionnet.v2.recovery import _ordered, _visual
from app.research.airportvisionnet.v2.stability import _write_attention
from app.research.airportvisionnet.v2.subcell import global_token_count

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.6-precision.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "precision-geometry"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.6-overlays"
_STEPS = 300
_SIZE = 640
_CONTROL_AP = 0.605524
_PLAN = (
    ("sigma-0075", 0.0075, 0.0, "absolute", "A narrower Gaussian puts more target mass inside 8 px. The lattice bias stays under 1 px."),
    ("sigma-0050", 0.005, 0.0, "absolute", "A 3.2 px Gaussian approaches the 4 px token spacing. This measures the quantization risk."),
    ("relative-w1", 0.01, 1.0, "absolute", "Size-relative Huber center loss at weight 1, with a one-pixel floor and delta 1."),
    ("relative-w5", 0.01, 5.0, "absolute", "The same center loss at weight 5, large enough to sit beside GIoU rather than under the attention term."),
    ("log-size", 0.01, 0.0, "log", "Log width and height replace absolute size L1 so a fractional error has the same weight on a small box."),
)


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _train(
    name: str,
    sigma: float,
    relative_weight: float,
    size_objective: str,
    seed: int,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
) -> dict[str, object]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = AirportVisionNetV2().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    previous: list[list[int]] | None = None
    switches = 0
    trace = []
    finite_run = True
    started = time.perf_counter()
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        loss = set_criterion(
            outputs,
            targets,
            (height, width),
            background_norm="matched",
            attention_weight=1.0,
            attention_sigma=sigma,
            relative_center_weight=relative_weight,
            size_objective=size_objective,
        )
        if not torch.isfinite(loss.total):
            finite_run = False
            trace.append({"step": step, "finite": False})
            break
        loss.total.backward()
        finite = all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        finite_run = finite_run and finite
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        order = []
        for index, target in enumerate(targets):
            roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
            image_order = _ordered(roles, int(target["labels"].shape[0]))
            if previous is not None:
                switches += sum(int(left != right) for left, right in zip(image_order, previous[index], strict=False))
            order.append(image_order)
        previous = order
        if step % 40 == 0 or step == _STEPS - 1:
            row = {
                "step": step,
                "loss": _num(float(loss.total.detach())),
                "boxL1": _num(float(loss.box_l1.detach())),
                "giou": _num(float(loss.giou.detach())),
                "attention": _num(float(loss.attention.detach())),
                "relative": _num(float(loss.relative.detach())),
                "finite": finite,
            }
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, **row}), flush=True)
            if step == 0 and int(outputs["coordinates"].shape[0]) != global_token_count(height, width):
                raise RuntimeError("Token count does not match the input resolution.")
    seconds = time.perf_counter() - started
    scored = _score(model, images, targets)
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)
    summary = summarize_detections([_pack(rows.detach().cpu()) for rows in decoded], [_truth(target) for target in targets], _NAMES)
    scored["ap50To95"] = _num(float(summary["ap50To95"]))
    objects = _objects(model, images, targets, identities)
    visual = _visual(model, images[0], targets[0])
    for index, target in enumerate(targets):
        _overlay(images[index], target, decoded[index].detach().cpu(), _OVERLAYS / f"{name}-seed-{seed}-image{index}-boxes.jpg")
        _write_attention(
            _OVERLAYS / f"{name}-seed-{seed}-image{index}-attention.jpg",
            images[index],
            {**outputs, "logits": outputs["logits"][index : index + 1], "boxes": outputs["boxes"][index : index + 1], "weights": outputs["weights"][index : index + 1]},
            target,
        )
    path = _RUNS / f"{name}-seed-{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "airportvisionnet-0.2",
            "version": "0.2.6-screen",
            "name": name,
            "sigma": sigma,
            "relativeCenterWeight": relative_weight,
            "sizeObjective": size_objective,
            "input": height,
            "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
        path,
    )
    return {
        "name": name,
        "sigma": sigma,
        "bandwidth": bandwidth(height, sigma),
        "relativeCenterWeight": relative_weight,
        "sizeObjective": size_objective,
        "seed": seed,
        "input": height,
        "parameters": model.parameter_count(),
        "tokens": global_token_count(height, width),
        "steps": _STEPS,
        "seconds": _num(seconds),
        "stepsPerSecond": _num(_STEPS / max(seconds, 1e-6)),
        "latencyMs": _latency(model, images),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "finite": finite_run,
        "switches": switches,
        "trace": trace,
        "scores": scored,
        "counts": _counts(model, images, targets),
        "visual": {
            "blankPermutationL1": _num(float(visual["blankPermutationL1"])),
            "spatialMeanCenterPixels": _num(float(visual["spatialMeanCenterPixels"])),
            "flipCenterPixels": _num(float(visual["flipCenterPixels"])),
        },
        "objects": objects,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    record: dict[str, object] = {}
    if _RECORD.is_file():
        record = json.loads(_RECORD.read_text(encoding="utf-8"))
    record.setdefault("control", {"name": "four-image-sigma-001", "ap50": _CONTROL_AP, "checkpoint": "backend/data/external/runs/sanity/v2/native/four-image-sigma-001-seed-4101.pt"})
    record.setdefault("hypotheses", {name: text for name, _sigma, _weight, _size, text in _PLAN})
    record.setdefault("runs", {})
    if "baseline320" not in record:
        record["baseline320"] = _baseline_320(device)
        _save(record)
    runs = record["runs"]
    for name, sigma, weight, size_objective, _text in _PLAN:
        if name in runs:
            continue
        print(json.dumps({"start": name, "sigma": sigma, "relative": weight, "size": size_objective}), flush=True)
        result = _train(name, sigma, weight, size_objective, 4101, images, targets, identities, device)
        _attach_baseline(result["objects"], record["baseline320"])
        result["summary"] = _summarize(result["objects"])
        runs[name] = result
        record["runs"] = runs
        _save(record)
        print(json.dumps({"done": name, "ap50": result["scores"]["ap50"], "summary": result["summary"]}), flush=True)
    relative = runs.get("relative-w5")
    logged = runs.get("log-size")
    if (
        relative
        and logged
        and float(relative["scores"]["ap50"]) > _CONTROL_AP + 0.02
        and float(logged["scores"]["ap50"]) > _CONTROL_AP + 0.02
        and "relative-w5-log-size" not in runs
    ):
        print(json.dumps({"start": "relative-w5-log-size", "note": "Both components beat the control. One joint run."}), flush=True)
        result = _train("relative-w5-log-size", 0.01, 5.0, "log", 4101, images, targets, identities, device)
        _attach_baseline(result["objects"], record["baseline320"])
        result["summary"] = _summarize(result["objects"])
        runs["relative-w5-log-size"] = result
        record["runs"] = runs
        _save(record)
    promising = [row for row in runs.values() if row.get("seed") == 4101 and float(row["scores"]["ap50"]) >= 0.75]
    record["promising"] = [row["name"] for row in promising]
    if promising:
        chosen = max(promising, key=lambda row: float(row["scores"]["ap50"]))
        cone_image, cone_target = _cone(device, _SIZE)
        gate_name = f"one-image-{chosen['name']}"
        if gate_name not in runs:
            gate = _train(
                gate_name,
                float(chosen["sigma"]),
                float(chosen["relativeCenterWeight"]),
                str(chosen["sizeObjective"]),
                4101,
                cone_image.unsqueeze(0),
                [cone_target],
                [],
                device,
            )
            scores = gate["scores"]
            gate["gate1"] = (
                float(scores["ap50"]) == 1.0
                and float(scores["precisionAt50"]) == 1.0
                and float(scores["recallAt50"]) == 1.0
                and float(gate["visual"]["blankPermutationL1"]) >= 0.01
                and float(gate["visual"]["spatialMeanCenterPixels"]) >= 80.0
            )
            runs[gate_name] = gate
            record["runs"] = runs
            _save(record)
            print(json.dumps({"gate1": gate["gate1"], "ap50": scores["ap50"]}), flush=True)
        if runs[gate_name].get("gate1"):
            for seed in (4102, 4103):
                key = f"{chosen['name']}-seed-{seed}"
                if key in runs:
                    continue
                result = _train(
                    chosen["name"],
                    float(chosen["sigma"]),
                    float(chosen["relativeCenterWeight"]),
                    str(chosen["sizeObjective"]),
                    seed,
                    images,
                    targets,
                    identities,
                    device,
                )
                _attach_baseline(result["objects"], record["baseline320"])
                result["summary"] = _summarize(result["objects"])
                runs[key] = result
                record["runs"] = runs
                _save(record)
            record["decision"] = "Gate 1 passed for the best screen. Seeds 4102 and 4103 were trained. Sixteen-image training stays off until Gate 2 passes on every seed."
        else:
            record["decision"] = "The best screen missed Gate 1. Seeds 4102 and 4103 were not started."
    else:
        record["decision"] = "No screened correction reached AP50 0.75 on seed 4101. Seeds 4102 and 4103 and the sixteen-image gate were not started."
    _save(record)
    print(json.dumps({"wrote": str(_RECORD), "decision": record["decision"], "promising": record["promising"]}), flush=True)


if __name__ == "__main__":
    main()
