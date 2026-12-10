"""Gate 2 qualification for the restart-at-300 recipe.

D0 is reproduced first. Seed 4101 is then trained from scratch. An extension
runs only when step 550 misses AP50, precision, or recall of 0.90. The
checkpoint rule in ``recipe.py`` is applied before seeds 4102 and 4103 start.
Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.qualification
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import _class_pairs, _decisions, box_iou, summarize_detections
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.convergence import (
    _data_order,
    _evaluate,
    _latency,
    _loss_only,
    _model_config,
    _move_optimizer,
    _profile,
    _step,
)
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.memorize import _NAMES, _pack, _truth
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.native_resolution import _load_split, _selected
from app.research.airportvisionnet.v2.precision import attention_expectation, gaussian_target
from app.research.airportvisionnet.v2.recipe import (
    EXTENSION_STEPS,
    MATERIAL_AP_GAP,
    MILESTONES,
    RECIPE_NAME,
    RESET_STEP,
    SCORE_THRESHOLD,
    TOTAL_STEPS,
    assert_resume,
    choose_budget,
    meets_gate,
    new_adamw,
    qualify_seeds,
    recipe_config,
    reseed_historical_boundary,
    reset_optimizer,
)
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.9-qualification.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "gate2-qualification"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.9-overlays"
_D0 = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "convergence-recovery" / "D0-exact.pt"
_SIZE = 640
_SIGMA = 0.01
_HISTORY = {300: 0.605524, 400: 0.728771, 450: 0.875908, 550: 0.940792}
_SUBPIXEL = ((0, 5), (1, 1))


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _image_ids() -> list[str]:
    return [str(row["sample"]["sha256"]) for row in _selected()]


def _store(
    path: Path,
    model: AirportVisionNetV2,
    optimizer: torch.optim.Optimizer,
    step: int,
    resets: int,
    seed: int,
    role: str,
    best: dict[str, object],
) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training=recipe_config(),
        model_config=_model_config(model),
        data_order=_data_order(),
        sample_position=0,
        best=best,
        role=role,
        git=git_provenance(_ROOT),
        extra={"resetsApplied": resets, "seed": seed, "recipe": RECIPE_NAME},
    )


def _reproduce(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], identities: list[dict], device: torch.device) -> dict[str, object]:
    optimizer = new_adamw(model)
    payload = load_research_checkpoint(_D0, model, optimizer, policy="exact")
    _move_optimizer(optimizer, device)
    loss_value, attention_value = _loss_only(model, images, targets)
    evaluated = _evaluate(model, optimizer, images, targets, identities, 550, loss_value, attention_value, 0.0, 0.0, False)
    metrics = evaluated["metrics"]
    probe = AirportVisionNetV2()
    try:
        load_checkpoint(_D0, probe)
        official_loader = "accepted"
    except (TypeError, ValueError) as exc:
        official_loader = f"{type(exc).__name__}: {exc}"
    return {
        "resumeClass": payload["resumeClass"],
        "globalStep": payload["globalStep"],
        "schema": payload["schema"],
        "role": payload["role"],
        "libraryVersion": payload["libraryVersion"],
        "officialLoader": official_loader,
        "training": payload["training"],
        "extra": payload.get("extra"),
        "git": payload["git"],
        "dataOrder": payload["dataOrder"],
        "scheduler": payload["scheduler"] is not None,
        "scaler": payload["scaler"] is not None,
        "moments": {
            "learningRate": _num(float(optimizer.param_groups[0]["lr"])),
            "betas": list(optimizer.param_groups[0]["betas"]),
            "weightDecay": _num(float(optimizer.param_groups[0]["weight_decay"])),
        },
        "metrics": metrics,
        "objects": evaluated["objects"],
        "matches": abs(float(metrics["ap50"]) - 0.940792) < 1e-4,
        "counts": {
            "truePositives": metrics["evaluatorTruePositives"],
            "falsePositives": metrics["falsePositives"],
            "falseNegatives": metrics["falseNegatives"],
            "hungarianHits": metrics["hungarianHits"],
        },
    }


def _query_for(box: torch.Tensor, score: float, pixels: torch.Tensor, scores: torch.Tensor) -> int:
    distance = (pixels - box.to(pixels.device)).abs().sum(-1)
    near = (distance < 1.0).nonzero(as_tuple=False).flatten()
    if int(near.numel()) == 0:
        return int(distance.argmin())
    scored = near[torch.argmin((scores[near] - score).abs())]
    return int(scored)


def _false_positives(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], identities: list[dict]) -> dict[str, object]:
    model.eval()
    ids = _image_ids()
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=SCORE_THRESHOLD)
    coordinates = outputs["coordinates"].float()
    found = []
    true_scores: list[float] = []
    _OVERLAYS.mkdir(parents=True, exist_ok=True)
    for image_index, rows in enumerate(decoded):
        prediction = _pack(rows.detach().cpu())
        truth = _truth(targets[image_index])
        probability = torch.softmax(outputs["logits"][image_index].float(), dim=-1)
        query_boxes = cxcywh_to_xyxy(outputs["boxes"][image_index].float(), _SIZE, _SIZE)
        query_scores = probability[:, :-1].max(-1).values
        weights = outputs["weights"][image_index].float().mean(0)
        gt_boxes = truth["boxes"]
        for name_index, class_name in enumerate(_NAMES):
            pairs, ground_truth = _class_pairs(prediction, truth, name_index)
            for flag, score, box, gt_index in _decisions(pairs, ground_truth, 0.5, "match-then-suppress"):
                if flag:
                    true_scores.append(score)
                    continue
                query = _query_for(box, score, query_boxes, query_scores)
                distribution = weights[query]
                mode = coordinates[int(distribution.argmax())]
                expectation = attention_expectation(distribution.unsqueeze(0), coordinates)[0]
                entropy = float(-(distribution * distribution.clamp(min=1e-12).log()).sum())
                if gt_boxes.numel():
                    overlap = box_iou(box.unsqueeze(0), gt_boxes)[0]
                    nearest = int(overlap.argmax())
                    nearest_iou = float(overlap[nearest])
                    nearest_class = _NAMES[int(truth["labels"][nearest])]
                    center = box[:2] * 0 + torch.tensor([(float(box[0]) + float(box[2])) * 0.5, (float(box[1]) + float(box[3])) * 0.5])
                    gt_center = torch.stack(((gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5, (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5), dim=-1)
                    nearest_center = float((gt_center - center).norm(dim=-1).min())
                else:
                    nearest_iou = 0.0
                    nearest_class = None
                    nearest_center = None
                    nearest = -1
                same = [
                    float(box_iou(box.unsqueeze(0), ground.unsqueeze(0)))
                    for ground in ground_truth
                ]
                same_iou = max(same) if same else 0.0
                if same_iou >= 0.5:
                    kind = "duplicate"
                elif nearest_class not in (None, class_name) and nearest_iou >= 0.5:
                    kind = "incorrect-class"
                elif same_iou >= 0.1 or (nearest_center is not None and nearest_center <= 32):
                    kind = "poorly-localized"
                else:
                    kind = "unmatched-background"
                target_map = gaussian_target(coordinates, expectation.unsqueeze(0), _SIGMA)[0]
                found.append(
                    {
                        "image": image_index,
                        "imageId": ids[image_index],
                        "query": query,
                        "className": class_name,
                        "score": _num(score),
                        "noObject": _num(float(probability[query, -1])),
                        "box": [_num(float(value)) for value in box.tolist()],
                        "nearestClass": nearest_class,
                        "nearestIou": _num(nearest_iou),
                        "nearestCenterPx": None if nearest_center is None else _num(nearest_center),
                        "sameClassIou": _num(same_iou),
                        "entropy": _num(entropy),
                        "mode": [_num(float(mode[0]) * _SIZE), _num(float(mode[1]) * _SIZE)],
                        "expectation": [_num(float(expectation[0]) * _SIZE), _num(float(expectation[1]) * _SIZE)],
                        "modeExpectationPx": _num(float((mode - expectation).norm() * _SIZE)),
                        "attentionNllAtExpectation": _num(float(-(target_map * distribution.clamp(min=1e-12).log()).sum())),
                        "matched": False,
                        "category": kind,
                        "ignoredByEvaluator": False,
                    }
                )
        if found:
            fp_rows = [row for row in found if row["image"] == image_index]
            if fp_rows:
                tensor = torch.tensor([[*row["box"], row["score"], _NAMES.index(row["className"])] for row in fp_rows], dtype=torch.float32)
                _overlay(images[image_index], targets[image_index], tensor, _OVERLAYS / f"d0-false-positives-image{image_index}.jpg")
    false_scores = [float(row["score"]) for row in found]
    minimum_true = min(true_scores) if true_scores else None
    for row in found:
        row["belowEveryTruePositive"] = minimum_true is not None and float(row["score"]) < minimum_true
    return {
        "count": len(found),
        "predictions": found,
        "truePositiveScores": [_num(value) for value in sorted(true_scores)],
        "falsePositiveScores": [_num(value) for value in sorted(false_scores)],
        "truePositiveMedian": _num(sorted(true_scores)[len(true_scores) // 2]) if true_scores else None,
        "falsePositiveMedian": _num(sorted(false_scores)[len(false_scores) // 2]) if false_scores else None,
        "categories": {kind: sum(row["category"] == kind for row in found) for kind in ("duplicate", "incorrect-class", "poorly-localized", "unmatched-background")},
    }


def _operating_points(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], identities: list[dict]) -> list[dict[str, object]]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    points = []
    thresholds = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    identity = {(row["image"], row["targetIndex"]): row for row in identities}
    for threshold in thresholds:
        decoded = decode_queries(outputs, (_SIZE, _SIZE), score_threshold=threshold)
        packed = [_pack(rows.detach().cpu()) for rows in decoded]
        truths = [_truth(target) for target in targets]
        summary = summarize_detections(packed, truths, _NAMES)
        true_positives = 0
        false_positives = 0
        ground_truth = 0
        for name_index, _name in enumerate(_NAMES):
            for prediction, truth in zip(packed, truths, strict=True):
                pairs, boxes = _class_pairs(prediction, truth, name_index)
                kept = _decisions(pairs, boxes, 0.5, "match-then-suppress")
                ground_truth += len(boxes)
                true_positives += sum(1 for flag, _score, _box, _index in kept if flag)
                false_positives += sum(1 for flag, _score, _box, _index in kept if not flag)
        def _bin_recall(bin_name: str) -> float:
            hits = 0
            total = 0
            for image_index, target in enumerate(targets):
                truth = _truth(target)
                rows = decoded[image_index].detach().cpu()
                for target_index, label in enumerate(truth["labels"].tolist()):
                    info = identity[(image_index, target_index)]
                    if info["bin"] != bin_name:
                        continue
                    total += 1
                    same = rows[rows[:, 5].long() == int(label)] if rows.numel() else rows
                    if same.numel() and float(box_iou(same[:, :4], truth["boxes"][target_index : target_index + 1]).max()) >= 0.5:
                        hits += 1
            return hits / max(total, 1)

        points.append(
            {
                "threshold": threshold,
                "official": threshold == SCORE_THRESHOLD,
                "diagnosticOnly": threshold != SCORE_THRESHOLD,
                "ap50": _num(float(summary["ap50"])),
                "precisionAt50": _num(float(summary["precisionAt50"])),
                "recallAt50": _num(float(summary["recallAt50"])),
                "truePositives": true_positives,
                "falsePositives": false_positives,
                "falseNegatives": ground_truth - true_positives,
                "narrowRecall": _num(_bin_recall("narrow")),
                "wideRecall": _num(_bin_recall("wide")),
                "perClassRecall": {
                    name: _num(float(values["recallAt50"])) if values["recallAt50"] is not None else None
                    for name, values in summary["perClass"].items()
                    if values["groundTruth"]
                },
            }
        )
    return points


def _svg(points: list[dict[str, object]]) -> None:
    if len(points) < 2:
        return
    width, height = 640, 280
    coords = []
    for row in sorted(points, key=lambda item: float(item["recallAt50"])):
        x = 40 + float(row["recallAt50"]) * (width - 60)
        y = 20 + (1 - float(row["precisionAt50"])) * (height - 50)
        coords.append(f"{x:.1f},{y:.1f}")
    document = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">
<rect width="100%" height="100%" fill="white"/>
<polyline fill="none" stroke="#1f4e79" stroke-width="2" points="{' '.join(coords)}"/>
<text x="40" y="16" font-size="12">Diagnostic precision-recall at fixed NMS 0.5. The official point remains threshold 0.05.</text>
</svg>
"""
    (_DOCS / "airportvisionnet-v0.2.9-pr.svg").write_text(document, encoding="utf-8")


def _train_seed(
    seed: int,
    budget: int,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
    record: dict[str, object],
) -> dict[str, object]:
    runs = record.setdefault("runs", {})
    run = runs.get(str(seed), {"completed": 0, "resetsApplied": 0, "evals": {}, "objects": {}, "trace": []})
    completed = int(run["completed"])
    resets = int(run["resetsApplied"])
    assert_resume(completed, resets)
    reseed_historical_boundary(seed)
    model = AirportVisionNetV2().to(device)
    optimizer = new_adamw(model)
    snapshot = _RUNS / f"seed-{seed}-step-{completed}-reset-{resets}.pt"
    if snapshot.is_file() and not (completed == 0 and "0" not in run["evals"]):
        payload = load_research_checkpoint(snapshot, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        assert_resume(int(payload["globalStep"]), int(payload["extra"]["resetsApplied"]))
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resetsApplied"])
        run["completed"] = completed
        run["resetsApplied"] = resets
    best = {"metric": "min(ap,precision,recall)", "value": 0.0, "step": completed}
    if completed == 0 and "0" not in run["evals"]:
        loss_value, attention_value = _loss_only(model, images, targets)
        run["evals"]["0"] = {
            "step": 0,
            "loss": _num(loss_value),
            "attention": _num(attention_value),
            "ap50": None,
            "precisionAt50": None,
            "recallAt50": None,
            "note": "Random initialization. Official precision is undefined until a detection passes the 0.05 threshold.",
        }
        run["objects"]["0"] = []
        _store(_RUNS / f"seed-{seed}-step-0-reset-0.pt", model, optimizer, 0, 0, seed, "boundary", best)
        runs[str(seed)] = run
        _save(record)
    if str(completed) not in run["evals"] and (completed in MILESTONES or completed in EXTENSION_STEPS):
        loss_value, attention_value = _loss_only(model, images, targets)
        evaluated = _evaluate(model, optimizer, images, targets, identities, completed, loss_value, attention_value, 0.0, 0.0, False)
        run["evals"][str(completed)] = evaluated["metrics"]
        run["objects"][str(completed)] = evaluated["objects"]
        runs[str(seed)] = run
        _save(record)
    while completed < budget:
        if completed == RESET_STEP and resets == 0:
            _store(_RUNS / f"seed-{seed}-step-300-reset-0.pt", model, optimizer, completed, resets, seed, "boundary", best)
            reseed_historical_boundary(seed)
            optimizer, resets = reset_optimizer(model, completed, resets)
            run["resetsApplied"] = resets
            _store(_RUNS / f"seed-{seed}-step-300-reset-1.pt", model, optimizer, completed, resets, seed, "boundary", best)
            _save(record)
            print(json.dumps({"seed": seed, "reset": completed}), flush=True)
        loss_value, attention_value, grad_norm, update_norm = _step(model, optimizer, images, targets)
        completed += 1
        run["completed"] = completed
        clipped = grad_norm >= 0.999
        if completed % 25 == 0 or completed in MILESTONES or completed in EXTENSION_STEPS:
            run["trace"].append(
                {
                    "step": completed,
                    "loss": _num(loss_value),
                    "attention": _num(attention_value),
                    "gradNorm": _num(grad_norm),
                    "updateNorm": _num(update_norm),
                    "clipped": clipped,
                }
            )
            print(json.dumps({"seed": seed, "step": completed, "loss": _num(loss_value)}), flush=True)
            _store(_RUNS / f"seed-{seed}-step-{completed}-reset-{resets}.pt", model, optimizer, completed, resets, seed, "snapshot", best)
            runs[str(seed)] = run
            _save(record)
        if completed in MILESTONES or completed in EXTENSION_STEPS:
            evaluated = _evaluate(model, optimizer, images, targets, identities, completed, loss_value, attention_value, grad_norm, update_norm, False)
            run["evals"][str(completed)] = evaluated["metrics"]
            run["objects"][str(completed)] = evaluated["objects"]
            floor = min(float(evaluated["metrics"]["ap50"]), float(evaluated["metrics"]["precisionAt50"]), float(evaluated["metrics"]["recallAt50"]))
            if floor >= float(best["value"]):
                best = {"metric": "min(ap,precision,recall)", "value": floor, "step": completed}
            role = "final" if completed == budget else "boundary"
            _store(_RUNS / f"seed-{seed}-step-{completed}-reset-{resets}.pt", model, optimizer, completed, resets, seed, role, best)
            runs[str(seed)] = run
            _save(record)
            print(json.dumps({"seed": seed, "eval": completed, "ap50": evaluated["metrics"]["ap50"], "precision": evaluated["metrics"]["precisionAt50"], "recall": evaluated["metrics"]["recallAt50"]}), flush=True)
        elif completed % 25 == 0:
            runs[str(seed)] = run
            _save(record)
    runs[str(seed)] = run
    record["runs"] = runs
    _save(record)
    return run


def _history_gap(evals: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for step, target in _HISTORY.items():
        if str(step) not in evals:
            continue
        actual = float(evals[str(step)]["ap50"])
        rows.append({"step": step, "historical": target, "actual": _num(actual), "gap": _num(actual - target), "material": abs(actual - target) > MATERIAL_AP_GAP})
    return rows


def _subpixel_track(runs: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for seed, run in runs.items():
        for step, objects in run.get("objects", {}).items():
            for image, index in _SUBPIXEL:
                match = next((row for row in objects if row["image"] == image and row["targetIndex"] == index), None)
                if match is None:
                    continue
                rows.append({"seed": seed, "step": int(step), **{key: match[key] for key in ("iou", "centerPx", "widthRatio", "heightRatio", "confidence", "kind")}})
    return rows


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    record: dict[str, object] = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.is_file() else {}
    record.setdefault("recipe", recipe_config())
    record.setdefault("selectionRule", recipe_config()["selection"])
    _save(record)
    model = AirportVisionNetV2().to(device)
    if "d0" not in record:
        reproduced = _reproduce(model, images, targets, identities, device)
        record["d0"] = reproduced
        record["falsePositives"] = _false_positives(model, images, targets, identities)
        record["operatingPoints"] = _operating_points(model, images, targets, identities)
        _svg(record["operatingPoints"])
        _save(record)
        print(json.dumps({"d0": reproduced["metrics"]["ap50"], "matches": reproduced["matches"], "fp": record["falsePositives"]["count"]}), flush=True)
        if not reproduced["matches"]:
            raise RuntimeError("D0 did not reproduce AP50 0.940792.")
    if "profile" not in record:
        probe = AirportVisionNetV2().to(device)
        profile = _profile(probe, new_adamw(probe), images, targets, device)
        profile["parameters"] = probe.parameter_count()
        profile["evalLatencyMs"] = _latency(probe, images) if device.type == "cuda" else None
        if device.type == "cuda":
            profile["peakAllocatedBytes"] = int(torch.cuda.max_memory_allocated(device))
            profile["peakReservedBytes"] = int(torch.cuda.max_memory_reserved(device))
            torch.cuda.reset_peak_memory_stats(device)
        record["profile"] = profile
        _save(record)
    if "4101" not in record.get("runs", {}) or int(record["runs"]["4101"]["completed"]) < TOTAL_STEPS:
        _train_seed(4101, TOTAL_STEPS, images, targets, identities, device, record)
    seed_run = record["runs"]["4101"]
    record["reproductionGap"] = _history_gap(seed_run["evals"])
    _save(record)
    print(json.dumps({"gap": record["reproductionGap"]}), flush=True)
    if "budget" not in record:
        milestones = {int(step): row for step, row in seed_run["evals"].items() if int(step) >= TOTAL_STEPS}
        if not meets_gate(seed_run["evals"][str(TOTAL_STEPS)]):
            _train_seed(4101, EXTENSION_STEPS[-1], images, targets, identities, device, record)
            seed_run = record["runs"]["4101"]
            milestones = {int(step): row for step, row in seed_run["evals"].items() if int(step) in (TOTAL_STEPS, *EXTENSION_STEPS)}
        record["budget"] = choose_budget(milestones)
        record["budgetRuleApplied"] = True
        _save(record)
        print(json.dumps({"budget": record["budget"]}), flush=True)
    budget = int(record["budget"])
    for seed in (4102, 4103):
        completed = int(record.get("runs", {}).get(str(seed), {}).get("completed", 0))
        if completed < budget:
            _train_seed(seed, budget, images, targets, identities, device, record)
    official = {}
    for seed in (4101, 4102, 4103):
        official[str(seed)] = record["runs"][str(seed)]["evals"][str(budget)]
    decision = qualify_seeds(official)
    values = [float(row["ap50"]) for row in official.values()]
    record["official"] = official
    record["qualification"] = decision
    record["summary"] = {
        "budget": budget,
        "meanAp50": _num(float(torch.tensor(values).mean())),
        "stdAp50": _num(float(torch.tensor(values).std(unbiased=False))),
        "minAp50": _num(min(values)),
        "maxAp50": _num(max(values)),
        "worstSeed": min(official, key=lambda seed: float(official[seed]["ap50"])),
    }
    record["subpixel"] = _subpixel_track(record["runs"])
    record["gate1"] = "not-run"
    record["sixteenImage"] = "not-run"
    if device.type == "cuda":
        record["trainingPeak"] = {
            "allocatedBytes": int(torch.cuda.max_memory_allocated(device)),
            "reservedBytes": int(torch.cuda.max_memory_reserved(device)),
        }
    _save(record)
    print(json.dumps({"budget": budget, "gate2": decision["gate2"], "summary": record["summary"]}), flush=True)


if __name__ == "__main__":
    main()
