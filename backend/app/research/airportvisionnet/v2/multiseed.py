"""Continue the three step-600 checkpoints to a common step-1000 endpoint.

The objective, decoder, and the single AdamW reset stay as they were.
Every seed is scored at step 1000. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.multiseed
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import _class_pairs, _decisions, box_iou
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.convergence import (
    _data_order,
    _evaluate,
    _latency,
    _loss_only,
    _model_config,
    _moment_summary,
    _move_optimizer,
    _oracle,
    _profile,
)
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.native_resolution import _load_split
from app.research.airportvisionnet.v2.recipe import (
    COMMON_ENDPOINT,
    CONTINUATION_MILESTONES,
    CONTINUATION_START,
    LATE_ENDPOINT,
    LATE_UPDATES,
    SEEDS,
    aggregate_seeds,
    assert_continuation,
    choose_late_lr,
    continuation_config,
    meets_gate,
    new_adamw,
    qualify_seeds,
    set_learning_rate,
)
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.10-convergence.json"
_PRIOR = _DOCS / "airportvisionnet-v0.2.9-qualification.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "multiseed-convergence"
_SOURCE = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "gate2-qualification"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.10-overlays"
_SIZE = 640
_SIGMA = 0.01
_FOCUS = ((0, 5), (1, 1))
_COMPARE = (
    "ap50",
    "ap50To95",
    "precisionAt50",
    "recallAt50",
    "narrowRecall",
    "wideRecall",
    "coneAp50",
    "evaluatorTruePositives",
    "falsePositives",
    "falseNegatives",
    "hungarianHits",
)


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _expected() -> dict[str, dict[str, object]]:
    prior = json.loads(_PRIOR.read_text(encoding="utf-8"))
    return {seed: prior["official"][seed] for seed in ("4101", "4102", "4103")}


def _store(
    path: Path,
    model: AirportVisionNetV2,
    optimizer: torch.optim.Optimizer,
    step: int,
    seed: int,
    role: str,
    branch: str,
) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training=continuation_config(),
        model_config=_model_config(model),
        data_order=_data_order(),
        sample_position=0,
        best={"metric": "common-endpoint", "value": step, "step": step},
        role=role,
        git=git_provenance(_ROOT),
        extra={"resetsApplied": 1, "seed": seed, "branch": branch, "recipe": continuation_config()["name"]},
    )


def _step(model: AirportVisionNetV2, optimizer: torch.optim.Optimizer, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.train()
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=_SIGMA)
    if not torch.isfinite(loss.total):
        raise RuntimeError("The unchanged objective produced a non-finite loss.")
    loss.total.backward()
    preclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    postclip = torch.sqrt(
        sum(parameter.grad.detach().float().square().sum() for parameter in model.parameters() if parameter.grad is not None)
    )
    optimizer.step()
    groups: dict[str, float] = {}
    total = 0.0
    for name, parameter in model.named_parameters():
        delta = float((parameter.detach() - before[name]).float().square().sum())
        total += delta
        key = name.split(".", 1)[0]
        groups[key] = groups.get(key, 0.0) + delta
    return {
        "loss": _num(float(loss.total.detach())),
        "classification": _num(float(loss.classification.detach())),
        "boxL1": _num(float(loss.box_l1.detach())),
        "giou": _num(float(loss.giou.detach())),
        "attention": _num(float(loss.attention.detach())),
        "gradNorm": _num(preclip),
        "postClipNorm": _num(float(postclip)),
        "updateNorm": _num(total**0.5),
        "groupUpdate": {key: _num(value**0.5) for key, value in groups.items()},
        "clipped": preclip >= 0.999,
    }


def _open(seed: int, step: int, device: torch.device, branch: str) -> tuple[AirportVisionNetV2, torch.optim.AdamW, dict[str, object]]:
    path = _RUNS / branch / f"seed-{seed}-step-{step}.pt"
    if not path.is_file():
        path = _SOURCE / f"seed-{seed}-step-{step}-reset-1.pt"
    model = AirportVisionNetV2().to(device)
    optimizer = new_adamw(model)
    payload = load_research_checkpoint(path, model, optimizer, policy="exact")
    _move_optimizer(optimizer, device)
    resets = int(payload["extra"]["resetsApplied"])
    assert_continuation(int(payload["globalStep"]), resets)
    if abs(float(optimizer.param_groups[0]["lr"]) - 1e-4) > 1e-12 and branch == "primary":
        raise RuntimeError("The primary continuation changed the learning rate.")
    return model, optimizer, payload


def _matches(actual: dict[str, object], expected: dict[str, object]) -> dict[str, object]:
    gaps = {}
    ok = True
    for key in _COMPARE:
        left = actual[key]
        right = expected[key]
        if isinstance(left, int) or (isinstance(left, float) and float(left).is_integer() and isinstance(right, int)):
            same = int(left) == int(right)
            gaps[key] = {"actual": left, "expected": right, "match": same}
        else:
            gap = abs(float(left) - float(right))
            same = gap <= 1e-4
            gaps[key] = {"actual": left, "expected": right, "gap": _num(gap), "match": same}
        ok = ok and same
    return {"match": ok, "fields": gaps}


def _provenance(payload: dict[str, object], optimizer: torch.optim.Optimizer) -> dict[str, object]:
    moments = _moment_summary(optimizer)
    rng = payload.get("rng")
    return {
        "schema": payload["schema"],
        "resumeClass": payload["resumeClass"],
        "globalStep": payload["globalStep"],
        "resetsApplied": payload["extra"]["resetsApplied"],
        "seed": payload["extra"].get("seed"),
        "role": payload["role"],
        "learningRate": moments["learningRate"],
        "moments": moments,
        "hasRng": isinstance(rng, dict) and "torch" in rng and "cuda" in rng,
        "cudaGenerators": len(rng["cuda"]) if isinstance(rng, dict) else 0,
        "dataOrder": payload["dataOrder"],
        "dataOrderMatches": payload["dataOrder"] == _data_order(),
        "scheduler": payload["scheduler"] is not None,
        "scaler": payload["scaler"] is not None,
    }


def _focus(objects: list[dict[str, object]], class_name: str | None = None) -> list[dict[str, object]]:
    rows = []
    for image, index in _FOCUS:
        match = next((row for row in objects if row["image"] == image and row["targetIndex"] == index), None)
        if match is not None:
            rows.append(match)
    if class_name is not None:
        rows.extend(row for row in objects if row["className"] == class_name and float(row["iou"]) < 0.5 and (row["image"], row["targetIndex"]) not in _FOCUS)
    return rows


def _outside_mass(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], identities: list[dict]) -> list[dict[str, object]]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    coordinates = outputs["coordinates"].float()
    pixels = coordinates * _SIZE
    rows = []
    identity = {(row["image"], row["targetIndex"]): row for row in identities}
    for image_index, target in enumerate(targets):
        weights = outputs["weights"][image_index].float().mean(0)
        boxes = target["boxes"].detach().float()
        labels = target["labels"].detach().cpu()
        for target_index, label in enumerate(labels.tolist()):
            info = identity[(image_index, target_index)]
            if info["className"] not in {"cone", "aircraft"}:
                continue
            if info["className"] == "aircraft" and (image_index, target_index) not in _FOCUS:
                continue
            box = boxes[target_index]
            query_boxes = outputs["boxes"][image_index].float()
            center = torch.stack(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5))
            predicted = cxcywh_to_xyxy(query_boxes, _SIZE, _SIZE)
            overlap = box_iou(predicted, box.unsqueeze(0)).squeeze(1)
            query = int(overlap.argmax())
            chosen = weights[query]
            inside = (pixels[:, 0] > box[0]) & (pixels[:, 0] < box[2]) & (pixels[:, 1] > box[1]) & (pixels[:, 1] < box[3])
            rows.append(
                {
                    "image": image_index,
                    "targetIndex": target_index,
                    "className": info["className"],
                    "query": query,
                    "bestQueryIou": _num(float(overlap[query])),
                    "outsideMass": _num(float(1.0 - chosen[inside].sum())),
                    "peak": _num(float(chosen.max())),
                    "centerOfBox": [_num(float(center[0])), _num(float(center[1]))],
                }
            )
    return rows


def _false_positive_rows(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], prefix: str) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=0.05)
    found = []
    true_scores: list[float] = []
    _OVERLAYS.mkdir(parents=True, exist_ok=True)
    for image_index, rows in enumerate(decoded):
        prediction = _pack(rows.detach().cpu())
        truth = _truth(targets[image_index])
        image_false = []
        for name_index, class_name in enumerate(_NAMES):
            pairs, ground = _class_pairs(prediction, truth, name_index)
            for flag, score, box, _gt_index in _decisions(pairs, ground, 0.5, "match-then-suppress"):
                if flag:
                    true_scores.append(float(score))
                    continue
                image_false.append(
                    {
                        "image": image_index,
                        "className": class_name,
                        "score": _num(float(score)),
                        "box": [_num(float(value)) for value in box.tolist()],
                    }
                )
        found.extend(image_false)
        if image_false:
            tensor = torch.tensor([[*row["box"], row["score"], _NAMES.index(row["className"])] for row in image_false], dtype=torch.float32)
            _overlay(images[image_index], targets[image_index], tensor, _OVERLAYS / f"{prefix}-image{image_index}.jpg")
    return {
        "count": len(found),
        "predictions": found,
        "truePositiveMedian": _num(sorted(true_scores)[len(true_scores) // 2]) if true_scores else None,
        "falsePositiveMedian": _num(sorted(float(row["score"]) for row in found)[len(found) // 2]) if found else None,
    }


def _continue(
    seed: int,
    endpoint: int,
    branch: str,
    learning_rate: float | None,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
    record: dict[str, object],
) -> dict[str, object]:
    runs = record.setdefault(branch, {})
    run = runs.get(str(seed), {"completed": CONTINUATION_START if branch == "primary" else COMMON_ENDPOINT, "resetsApplied": 1, "evals": {}, "objects": {}, "trace": []})
    completed = int(run["completed"])
    assert_continuation(completed, int(run["resetsApplied"]))
    model, optimizer, payload = _open(seed, completed, device, branch if (_RUNS / branch / f"seed-{seed}-step-{completed}.pt").is_file() else "primary")
    if learning_rate is not None and completed == COMMON_ENDPOINT and branch != "primary":
        # A resumed late branch keeps the learning rate stored in its own checkpoint.
        if not (_RUNS / branch / f"seed-{seed}-step-{completed}.pt").is_file():
            set_learning_rate(optimizer, learning_rate)
    if branch == "primary" and str(CONTINUATION_START) not in run["evals"] and completed == CONTINUATION_START:
        loss_value, attention_value = _loss_only(model, images, targets)
        evaluated = _evaluate(model, optimizer, images, targets, identities, completed, loss_value, attention_value, 0.0, 0.0, False)
        comparison = _matches(evaluated["metrics"], _expected()[str(seed)])
        run["evals"][str(completed)] = evaluated["metrics"]
        run["objects"][str(completed)] = evaluated["objects"]
        record.setdefault("reproduction", {})[str(seed)] = {
            "match": comparison["match"],
            "fields": comparison["fields"],
            "provenance": _provenance(payload, optimizer),
        }
        _save(record)
        print(json.dumps({"seed": seed, "reproduce": completed, "match": comparison["match"], "ap50": evaluated["metrics"]["ap50"]}), flush=True)
        if not comparison["match"]:
            raise RuntimeError(f"Seed {seed} did not reproduce its step-600 checkpoint.")
    milestones = CONTINUATION_MILESTONES if branch == "primary" else (COMMON_ENDPOINT + 100, endpoint)
    while completed < endpoint:
        stats = _step(model, optimizer, images, targets)
        completed += 1
        run["completed"] = completed
        if completed % 25 == 0 or completed in milestones:
            moments = _moment_summary(optimizer)
            run["trace"].append({"step": completed, **stats, "moments": moments, "learningRate": moments["learningRate"]})
            role = "final" if completed == endpoint else "snapshot"
            _store(_RUNS / branch / f"seed-{seed}-step-{completed}.pt", model, optimizer, completed, seed, role, branch)
            print(json.dumps({"seed": seed, "branch": branch, "step": completed, "loss": stats["loss"]}), flush=True)
        if completed in milestones:
            evaluated = _evaluate(
                model,
                optimizer,
                images,
                targets,
                identities,
                completed,
                stats["loss"],
                stats["attention"],
                stats["gradNorm"],
                stats["updateNorm"],
                False,
            )
            run["evals"][str(completed)] = evaluated["metrics"]
            run["objects"][str(completed)] = evaluated["objects"]
            _store(_RUNS / branch / f"seed-{seed}-step-{completed}.pt", model, optimizer, completed, seed, "boundary" if completed != endpoint else "final", branch)
            print(
                json.dumps(
                    {
                        "seed": seed,
                        "branch": branch,
                        "eval": completed,
                        "ap50": evaluated["metrics"]["ap50"],
                        "precision": evaluated["metrics"]["precisionAt50"],
                        "recall": evaluated["metrics"]["recallAt50"],
                    }
                ),
                flush=True,
            )
        if completed % 25 == 0 or completed in milestones:
            runs[str(seed)] = run
            record[branch] = runs
            _save(record)
    runs[str(seed)] = run
    record[branch] = runs
    _save(record)
    return run


def _late_decision(record: dict[str, object]) -> dict[str, object]:
    """Apply the rule that was fixed before this run. Do not retune it from the outcome."""
    failing = []
    stalled = False
    oscillating = False
    for seed in SEEDS:
        evals = record["primary"][str(seed)]["evals"]
        if not meets_gate(evals[str(COMMON_ENDPOINT)]):
            failing.append(seed)
        objects = record["primary"][str(seed)]["objects"]
        late = [step for step in (800, 850, 900, 950, 1000) if str(step) in objects]
        keys = {(row["image"], row["targetIndex"]) for row in objects[str(late[0])]}
        regressions = 0
        for key in keys:
            series = []
            for step in late:
                match = next(row for row in objects[str(step)] if row["image"] == key[0] and row["targetIndex"] == key[1])
                series.append(float(match["iou"]) >= 0.5)
            if any(series[index] and not series[index + 1] for index in range(len(series) - 1)):
                regressions += 1
        if not meets_gate(evals[str(COMMON_ENDPOINT)]):
            if regressions >= 3:
                oscillating = True
            start = evals["800"]
            end = evals[str(COMMON_ENDPOINT)]
            start_floor = min(float(start["ap50"]), float(start["precisionAt50"]), float(start["recallAt50"]))
            end_floor = min(float(end["ap50"]), float(end["precisionAt50"]), float(end["recallAt50"]))
            if end_floor - start_floor < 0.02:
                stalled = True
    grads = [
        float(row["gradNorm"])
        for seed in SEEDS
        for row in record["primary"][str(seed)]["trace"]
        if int(row["step"]) >= 800
    ]
    clipped = [
        bool(row["clipped"])
        for seed in SEEDS
        for row in record["primary"][str(seed)]["trace"]
        if int(row["step"]) >= 800
    ]
    median = sorted(grads)[len(grads) // 2]
    learning_rate = None if not failing else choose_late_lr(median, stalled, oscillating)
    if clipped and sum(clipped) / len(clipped) < 0.9:
        learning_rate = None
    return {
        "failingSeeds": failing,
        "stalled": stalled and bool(failing),
        "oscillating": oscillating and bool(failing),
        "medianPreclip": _num(median),
        "clippedFraction": _num(sum(clipped) / max(len(clipped), 1)),
        "learningRate": learning_rate,
        "justified": learning_rate is not None,
        "endpoint": LATE_ENDPOINT,
        "updates": LATE_UPDATES,
    }


def _curves(record: dict[str, object]) -> None:
    width, height = 760, 280
    colors = {"4101": "#1f4e79", "4102": "#b85c38", "4103": "#2e7d32"}
    lines = []
    for seed, color in colors.items():
        points = []
        for step, row in sorted(record["primary"][seed]["evals"].items(), key=lambda item: int(item[0])):
            x = 40 + (int(step) - 600) / 400 * (width - 60)
            y = 20 + (1 - float(row["ap50"])) * (height - 50)
            points.append(f"{x:.1f},{y:.1f}")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>')
    labels = "".join(f'<text x="{500 + index * 70}" y="20" font-size="12" fill="{color}">{seed}</text>' for index, (seed, color) in enumerate(colors.items()))
    document = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
{''.join(lines)}
<text x="40" y="16" font-size="12">AP50 from the common step-600 state to step 1000. The official point is 1000.</text>
{labels}
</svg>
"""
    (_DOCS / "airportvisionnet-v0.2.10-trajectories.svg").write_text(document, encoding="utf-8")


def _regressions(objects: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    steps = sorted(int(step) for step in objects)
    found = []
    keys = {(row["image"], row["targetIndex"]) for row in objects[str(steps[0])]}
    for image, index in sorted(keys):
        series = []
        name = None
        for step in steps:
            match = next(row for row in objects[str(step)] if row["image"] == image and row["targetIndex"] == index)
            name = match["className"]
            series.append((step, float(match["iou"])))
        lost = [step for (prev, previous), (step, iou) in zip(series, series[1:]) if previous >= 0.5 and iou < 0.5]
        if lost:
            found.append({"image": image, "targetIndex": index, "className": name, "regressedAt": lost})
    return found


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    record: dict[str, object] = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.is_file() else {}
    record["recipe"] = continuation_config()
    record["endpoint"] = COMMON_ENDPOINT
    _save(record)
    if "profile" not in record:
        probe = AirportVisionNetV2().to(device)
        profile = _profile(probe, new_adamw(probe), images, targets, device)
        profile["parameters"] = probe.parameter_count()
        if device.type == "cuda":
            profile["peakAllocatedBytes"] = int(torch.cuda.max_memory_allocated(device))
            profile["peakReservedBytes"] = int(torch.cuda.max_memory_reserved(device))
            torch.cuda.reset_peak_memory_stats(device)
        record["profile"] = profile
        _save(record)
    started = time.perf_counter()
    for seed in SEEDS:
        completed = int(record.get("primary", {}).get(str(seed), {}).get("completed", CONTINUATION_START))
        if completed < COMMON_ENDPOINT or str(COMMON_ENDPOINT) not in record.get("primary", {}).get(str(seed), {}).get("evals", {}):
            _continue(seed, COMMON_ENDPOINT, "primary", None, images, targets, identities, device, record)
    record["seconds"] = _num(time.perf_counter() - started)
    official = {str(seed): record["primary"][str(seed)]["evals"][str(COMMON_ENDPOINT)] for seed in SEEDS}
    record["official"] = official
    record["summary"] = aggregate_seeds(official)
    record["qualification"] = qualify_seeds(official)
    record["step600"] = aggregate_seeds({str(seed): record["primary"][str(seed)]["evals"]["600"] for seed in SEEDS})
    record["variance"] = {
        "step600PopulationStd": record["step600"]["ap50"]["populationStd"],
        "step1000PopulationStd": record["summary"]["ap50"]["populationStd"],
        "change": record["summary"]["ap50"]["populationStd"] - record["step600"]["ap50"]["populationStd"],
    }
    record["focus"] = {
        str(seed): {
            str(step): _focus(record["primary"][str(seed)]["objects"][str(step)], "cone")
            for step in (600, *CONTINUATION_MILESTONES)
            if str(step) in record["primary"][str(seed)]["objects"]
        }
        for seed in SEEDS
    }
    record["regressions"] = {str(seed): _regressions(record["primary"][str(seed)]["objects"]) for seed in SEEDS}
    _curves(record)
    _save(record)
    if "oracle" not in record:
        record["oracle"] = {}
        record["failures"] = {}
        record["attentionMass"] = {}
        for seed in SEEDS:
            model, _optimizer, _payload = _open(seed, COMMON_ENDPOINT, device, "primary")
            record["oracle"][str(seed)] = _oracle(model, images, targets)
            record["failures"][str(seed)] = _false_positive_rows(model, images, targets, f"seed-{seed}-step-1000")
            record["attentionMass"][str(seed)] = _outside_mass(model, images, targets, identities)
            _save(record)
    decision = _late_decision(record)
    record["lateDecision"] = decision
    _save(record)
    print(json.dumps({"late": decision["justified"], "lr": decision["learningRate"], "gate2": record["qualification"]["gate2"]}), flush=True)
    if decision["justified"] and "candidate" not in record:
        for seed in SEEDS:
            for branch, rate in (("control", None), ("candidate", float(decision["learningRate"]))):
                completed = int(record.get(branch, {}).get(str(seed), {}).get("completed", COMMON_ENDPOINT))
                if completed < LATE_ENDPOINT:
                    _continue(seed, LATE_ENDPOINT, branch, rate, images, targets, identities, device, record)
        candidate = {str(seed): record["candidate"][str(seed)]["evals"][str(LATE_ENDPOINT)] for seed in SEEDS}
        record["candidateSummary"] = aggregate_seeds(candidate)
        record["candidateQualification"] = qualify_seeds(candidate)
        _save(record)
    if device.type == "cuda":
        model, _optimizer, _payload = _open(4101, COMMON_ENDPOINT, device, "primary")
        record["trainedLatencyMs"] = _latency(model, images)
        record["trainingPeak"] = {
            "allocatedBytes": int(torch.cuda.max_memory_allocated(device)),
            "reservedBytes": int(torch.cuda.max_memory_reserved(device)),
        }
    record["gate1"] = "not-run"
    record["sixteenImage"] = "not-run"
    _save(record)
    print(json.dumps({"endpoint": COMMON_ENDPOINT, "gate2": record["qualification"]["gate2"], "summary": record["summary"]["ap50"]}), flush=True)


if __name__ == "__main__":
    main()
