"""Experiment B.11: per-object trunk gradients, then at most two corrections.

The size map stays ``exp_upper``. The loss value is the B.9 loss. A correction
changes only the backbone, pyramid, and detection-stem gradient.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_interference attribute
    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_interference normalize
    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.gradient_interference project
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.decode import _level_boxes
from app.research.airportvisionnet.evaluation_stability import _cone_sample, _determinism, _device, _four_samples
from app.research.airportvisionnet.gradient_diagnostics import (
    Recipe,
    _PRIOR,
    _STEPS,
    _num,
    _objects,
    _prepare_run,
    _shared_cone_state,
    _state_from_seed,
    component_tensors,
    detection_terms,
    group_of,
    train_cone,
    train_four,
)
from app.research.airportvisionnet.loss import airportvision_loss, giou_loss
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.targets import assign_level
from app.research.airportvisionnet.trunk_gradients import _flat, _trunk

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_RECORD = _DOCS / "gradient-interference.json"
_TASKS = ("giou", "center", "size", "objectness")
_SEEDS = (4101, 4102, 4103)


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left_norm = float(torch.linalg.vector_norm(left))
    right_norm = float(torch.linalg.vector_norm(right))
    if left_norm < 1e-12 or right_norm < 1e-12:
        return None
    return _num(float(torch.dot(left, right) / (left_norm * right_norm)))


def _norm(vector: torch.Tensor) -> float:
    return _num(float(torch.linalg.vector_norm(vector))) or 0.0


def architecture(model: AirportVisionNet) -> dict[str, object]:
    counts: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        group = group_of(name)
        counts[group] = counts.get(group, 0) + int(parameter.numel())
    norms = [module for module in model.modules() if isinstance(module, nn.BatchNorm2d)]
    first = norms[0]
    return {
        "parameterCount": counts,
        "trunkGroups": ["backbone", "fusion", "detection_stem"],
        "batchNormLayers": len(norms),
        "batchNormMomentum": float(first.momentum) if first.momentum is not None else None,
        "batchNormEps": float(first.eps),
        "batchSize": 1,
        "centerAndSizeShareOneBoxConvolution": True,
        "fusedChannels": model.config.fused_channels,
        "residualDepth": model.config.residual_depth,
        "stageChannels": list(model.config.stage_channels),
        "stemChannels": model.config.stem_channels,
        "objectnessAndClassBias": -4.0,
        "boxBiasInit": 0.0,
        "optimizer": "AdamW",
        "learningRate": 0.001,
        "weightDecay": 0.01,
        "clip": 1.0,
    }


def _cells(outputs: dict[str, object], sample: dict) -> list[dict[str, object] | None]:
    """One train-mode cell per ground-truth box. Scalars stay on the graph."""
    boxes = sample["boxes"]
    assert isinstance(boxes, torch.Tensor)
    found: list[dict[str, object] | None] = [None] * int(boxes.shape[0])
    detection = outputs["detection"]
    strides = outputs["strides"]
    assert isinstance(detection, list) and isinstance(strides, tuple)
    for level, stride in zip(detection, strides, strict=True):
        level_box = level["box"][0]
        assigned = assign_level(
            int(level_box.shape[-2]),
            int(level_box.shape[-1]),
            int(stride),
            boxes,
            sample["labels"],
            sample["ignore_boxes"],
            sample["supervised"],
            boxes.device,
            "center",
        )
        positive = assigned.class_index >= 0
        if not bool(positive.any()):
            continue
        decoded = _level_boxes(level_box.unsqueeze(0), int(stride), "center")[0].permute(1, 2, 0)
        height, width = positive.shape
        ys = (torch.arange(height, device=boxes.device) + 0.5) * int(stride)
        xs = (torch.arange(width, device=boxes.device) + 0.5) * int(stride)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        center_x = grid_x + assigned.box[..., 0] * int(stride)
        center_y = grid_y + assigned.box[..., 1] * int(stride)
        restored = torch.stack(
            (
                center_x - assigned.box[..., 2] * int(stride) * 0.5,
                center_y - assigned.box[..., 3] * int(stride) * 0.5,
                center_x + assigned.box[..., 2] * int(stride) * 0.5,
                center_y + assigned.box[..., 3] * int(stride) * 0.5,
            ),
            dim=-1,
        )
        owners = box_iou(restored[positive].detach(), boxes).argmax(dim=1)
        coordinates = positive.nonzero(as_tuple=False)
        encoded = level_box.permute(1, 2, 0)
        objectness = level["objectness"][0, 0]
        logit = level.get("box_logit")
        for slot in range(int(owners.shape[0])):
            owner = int(owners[slot])
            row = int(coordinates[slot, 0])
            column = int(coordinates[slot, 1])
            prediction = encoded[row, column]
            target = assigned.box[row, column]
            raw = None
            if logit is not None and logit.ndim == 4:
                raw = [_num(float(value)) for value in logit[0, 2:4, row, column].detach()]
            overlap = box_iou(decoded[row, column].detach().unsqueeze(0), restored[row, column].detach().unsqueeze(0))[0, 0]
            found[owner] = {
                "index": owner,
                "stride": int(stride),
                "row": row,
                "column": column,
                "predicted": [_num(float(value)) for value in prediction.detach()],
                "rawSize": raw,
                "cellIou": _num(float(overlap)),
                "giou": giou_loss(decoded[row, column].unsqueeze(0), restored[row, column].unsqueeze(0))[0],
                "center": nn.functional.smooth_l1_loss(prediction[:2], target[:2], reduction="sum"),
                "size": nn.functional.smooth_l1_loss(prediction[2:], target[2:], reduction="sum"),
                "objectness": nn.functional.binary_cross_entropy_with_logits(
                    objectness[row, column], torch.ones((), device=boxes.device, dtype=objectness.dtype)
                ),
            }
    return found


def _grad(scalar: torch.Tensor, parameters: list[torch.nn.Parameter], scale: float) -> torch.Tensor:
    grads = torch.autograd.grad(scale * scalar, parameters, retain_graph=True, allow_unused=True)
    return _flat(parameters, list(grads))


def _pair_table(vectors: list[torch.Tensor]) -> list[list[float | None]]:
    return [[_cosine(left, right) for right in vectors] for left in vectors]


def _attribute_step(outputs: dict[str, object], sample: dict, parameters: list[torch.nn.Parameter]) -> dict[str, object]:
    cells = _cells(outputs, sample)
    positives = sum(cell is not None for cell in cells)
    scale = 1.0 / max(positives, 1)
    per_object = []
    object_vectors: dict[str, list[torch.Tensor]] = {name: [] for name in _TASKS}
    zero = torch.zeros(sum(parameter.numel() for parameter in parameters), device=parameters[0].device)
    for cell in cells:
        if cell is None:
            for name in _TASKS:
                object_vectors[name].append(zero)
            per_object.append(None)
            continue
        vectors = {name: _grad(cell[name], parameters, scale) for name in _TASKS}
        for name in _TASKS:
            object_vectors[name].append(vectors[name])
        localization = vectors["giou"] + vectors["center"] + vectors["size"]
        per_object.append(
            {
                "index": cell["index"],
                "stride": cell["stride"],
                "row": cell["row"],
                "column": cell["column"],
                "predicted": cell["predicted"],
                "rawSize": cell["rawSize"],
                "cellIou": cell["cellIou"],
                "norms": {name: _norm(vectors[name]) for name in _TASKS},
                "cosine": {
                    "giouCenter": _cosine(vectors["giou"], vectors["center"]),
                    "giouSize": _cosine(vectors["giou"], vectors["size"]),
                    "centerSize": _cosine(vectors["center"], vectors["size"]),
                    "giouObjectness": _cosine(vectors["giou"], vectors["objectness"]),
                },
                "localizationNorm": _norm(localization),
            }
        )
    terms = detection_terms(outputs, [sample], ignore_objectness_prior=_PRIOR, center_assignment="greedy")
    pieces = component_tensors(terms, Recipe())
    classification = _grad(pieces["classification_positive"] + pieces["classification_negative"], parameters, 1.0)
    negative = _grad(pieces["objectness_negative"], parameters, 1.0)
    task_vectors = []
    task_names = ["giou", "center", "size", "objectness", "classification"]
    summed = {
        "giou": object_vectors["giou"][0],
        "center": object_vectors["center"][0],
        "size": object_vectors["size"][0],
        "objectness": object_vectors["objectness"][0] + negative,
    }
    for index in range(1, len(cells)):
        for name in ("giou", "center", "size", "objectness"):
            summed[name] = summed[name] + object_vectors[name][index]
    for name in ("giou", "center", "size", "objectness"):
        task_vectors.append(summed[name])
    task_vectors.append(classification)
    localization = [vectors["giou"] + vectors["center"] + vectors["size"] for vectors in _rows(object_vectors)]
    giou_norms = [_norm(vector) for vector in object_vectors["giou"]]
    center_norm = _norm(summed["center"])
    giou_norm = _norm(summed["giou"])
    return {
        "objects": per_object,
        "taskNorms": {name: _norm(vector) for name, vector in zip(task_names, task_vectors, strict=True)},
        "taskCosine": _pair_table(task_vectors),
        "taskNames": task_names,
        "objectLocalizationCosine": _pair_table(localization),
        "objectGiouCosine": _pair_table(object_vectors["giou"]),
        "objectGiouOnCenter": [[_cosine(giou, center) for center in object_vectors["center"]] for giou in object_vectors["giou"]],
        "giouOverCenter": None if center_norm < 1e-12 else _num(giou_norm / center_norm),
        "perObjectGiouNorms": giou_norms,
    }


def _rows(object_vectors: dict[str, list[torch.Tensor]]) -> list[dict[str, torch.Tensor]]:
    count = len(object_vectors["giou"])
    return [{name: object_vectors[name][index] for name in _TASKS} for index in range(count)]


def _public_curve(objects: list[dict[str, object]]) -> list[dict[str, object]]:
    return [
        {
            "index": item["index"],
            "cellIou": item.get("cellIou"),
            "predicted": item.get("predicted"),
            "rawSize": item.get("rawSize"),
        }
        for item in objects
    ]


def _degrade(curves: list[dict[str, object]]) -> dict[str, object]:
    """Count steps where one cone's IoU rises and another cone's IoU falls."""
    series: dict[int, list[tuple[int, float | None]]] = {}
    for row in curves:
        for item in row["objects"]:
            series.setdefault(int(item["index"]), []).append((int(row["update"]), item.get("cellIou")))
    pairs = []
    for left in sorted(series):
        for right in sorted(series):
            if left == right:
                continue
            rises = 0
            for (update, before), (_, after) in zip(series[left], series[left][1:]):
                other_before = dict(series[right]).get(update)
                other_after = dict(series[right]).get(update + 1)
                if before is None or after is None or other_before is None or other_after is None:
                    continue
                if float(after) - float(before) > 0.05 and float(other_before) - float(other_after) > 0.05:
                    rises += 1
            pairs.append({"rises": left, "falls": right, "steps": rises})
    return {"pairs": pairs}


def attribute_seed(seed: int) -> dict[str, object]:
    device = _device()
    image, target = _cone_sample(device)
    shared, matches = _shared_cone_state(device)
    state = shared if seed == 4101 else _state_from_seed(device, seed)
    recipe = Recipe(name="interference-attribute", size_transform="exp_upper")
    model, optimizer = _prepare_run(device, seed, True, state, recipe)
    images = image.unsqueeze(0)
    targets = [target]
    parameters = _trunk(model)
    curves = []
    grads = []
    trace = []
    previous_iou: list[float | None] | None = None
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        stock = airportvision_loss(
            outputs,
            targets,
            objectness_tail=0.0,
            ignore_objectness_prior=_PRIOR,
            ignore_prior_form="logit",
            center_assignment="greedy",
            box_l1=0.0,
        )
        cells = _cells(outputs, target)
        current = [None if cell is None else cell["cellIou"] for cell in cells]
        dropped = previous_iou is not None and any(
            before is not None and after is not None and float(before) - float(after) > 0.15
            for before, after in zip(previous_iou, current, strict=True)
        )
        measure = step % 10 == 0 or step >= 110 or dropped
        if measure:
            row = _attribute_step(outputs, target, parameters)
            row["update"] = step + 1
            grads.append(row)
        assert stock.main is not None and stock.auxiliary is not None
        stock.main.backward()
        preclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip))
        stock.auxiliary.backward()
        finite = all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None)
        optimizer.step()
        previous_iou = current
        objects = _objects(model, images, targets, "greedy")
        curves.append({"update": step + 1, "objects": _public_curve(objects)})
        trace.append({"step": step, "total": _num(float(stock.total.detach())), "preclip": _num(preclip), "finite": finite})
        if step % 40 == 0:
            print(json.dumps({"attribute": seed, "step": step, "loss": trace[-1]["total"], "measure": measure}), flush=True)
    _determinism(False)
    below = 0
    for row in curves:
        for item in row["objects"]:
            raw = item.get("rawSize")
            if isinstance(raw, list) and any(value is not None and value < -4.0 for value in raw):
                below += 1
    return {
        "seed": seed,
        "sharedInitMatchesFresh": matches if seed == 4101 else None,
        "initialLoss": trace[0]["total"],
        "finalLoss": trace[-1]["total"],
        "maxPreclipNorm": max(float(row["preclip"]) for row in trace),
        "nonfiniteSteps": sum(1 for row in trace if not row["finite"]),
        "rawSizeBelowMinus4": below,
        "degrade": _degrade(curves),
        "curves": curves,
        "gradients": grads,
        "architecture": architecture(model),
    }


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def run_attribute() -> None:
    record = _load()
    done = {int(row["seed"]) for row in record.get("attribute", [])}
    rows = list(record.get("attribute", []))
    for seed in _SEEDS:
        if seed in done:
            continue
        print(json.dumps({"start": "attribute", "seed": seed}), flush=True)
        rows.append(attribute_seed(seed))
        record["attribute"] = rows
        _save(record)
        print(json.dumps({"done": "attribute", "seed": seed}), flush=True)
    _save(record)


def _compact(run: dict[str, object]) -> dict[str, object]:
    corrected = run["scores"]["corrected"]
    surgeries = [row.get("trunkSurgery") for row in run["trace"] if row.get("trunkSurgery")]
    scales = []
    conflicts = 0
    for item in surgeries:
        if "scales" in item:
            scales.append(item["scales"])
        conflicts += int(item.get("conflicts") or 0)
    return {
        "seed": run["seed"],
        "coneGate": run["coneGate"],
        "cellIou": run["cellIou"],
        "ap50": corrected["ap50"],
        "precisionAt50": corrected["precisionAt50"],
        "recallAt50": corrected["recallAt50"],
        "decodedClassIndexes": run["decodedClassIndexes"],
        "decodedBoxes": run["decodedBoxes"],
        "positiveCells": run["positiveCells"],
        "maxPreclipNorm": run["maxPreclipNorm"],
        "nonfiniteSteps": run["nonfiniteSteps"],
        "initialLoss": run["initialLoss"],
        "finalLoss": run["finalLoss"],
        "event": run["event"],
        "surgerySteps": len(surgeries),
        "conflictProjections": conflicts,
        "meanScales": _mean_scales(scales),
        "curves": [
            {"update": snapshot["update"], "objects": _public_curve(snapshot["objects"])} for snapshot in run["snapshots"]
        ],
    }


def _mean_scales(rows: list[dict[str, float]]) -> dict[str, float] | None:
    if not rows:
        return None
    names = rows[0].keys()
    return {name: _num(sum(float(row[name]) for row in rows) / len(rows)) or 0.0 for name in names}


def run_candidate(mode: str) -> None:
    device = _device()
    image, target = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    shared, _matches = _shared_cone_state(device)
    recipe = Recipe(name=f"task-{mode}", size_transform="exp_upper", task_grad=mode)
    record = _load()
    key = mode
    runs = list(record.get(key) or [])
    finished = {int(row["seed"]) for row in runs}
    for seed in _SEEDS:
        if seed in finished:
            continue
        state = shared if seed == 4101 else _state_from_seed(device, seed)
        print(json.dumps({"start": mode, "seed": seed}), flush=True)
        run = train_cone(state, image, target, device, recipe, seed=seed, component_period=0)
        compact = _compact(run)
        runs.append(compact)
        record[key] = runs
        _save(record)
        print(json.dumps({"done": mode, "seed": seed, "gate": run["coneGate"], "iou": run["cellIou"], "ap50": compact["ap50"]}), flush=True)
    passed = [row for row in runs if row["coneGate"] == "PASS" and row["decodedClassIndexes"] in ([], [8])]
    record[f"{key}Passed"] = len(passed) == 3 and len(runs) == 3
    if record[f"{key}Passed"]:
        four = list(record.get(f"{key}Four") or [])
        seen = {int(row["seed"]) for row in four}
        for seed in _SEEDS:
            if seed in seen:
                continue
            print(json.dumps({"start": f"{mode}-four", "seed": seed}), flush=True)
            trained = train_four(_state_from_seed(device, seed), prepared, device, recipe, seed=seed, component_period=0, snapshot_period=20)
            four.append(
                {
                    "seed": seed,
                    "ap50": trained["ap50"],
                    "precisionAt50": trained["precisionAt50"],
                    "recallAt50": trained["recallAt50"],
                    "cellIou": trained["cellIou"],
                    "perClass": trained["perClass"],
                    "counts": trained["counts"],
                    "assigned": trained["assigned"],
                    "eligible": trained["eligible"],
                    "groundTruth": trained["groundTruth"],
                    "nonfiniteSteps": trained["nonfiniteSteps"],
                    "maxPreclipNorm": trained["maxPreclipNorm"],
                    "ignoredObjectnessMax": trained["ignoredObjectnessMax"],
                    "ignoredCellsAboveDecodeGate": trained["ignoredCellsAboveDecodeGate"],
                }
            )
            record[f"{key}Four"] = four
            _save(record)
    _save(record)
    _determinism(False)


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "attribute"
    if command == "attribute":
        run_attribute()
        return
    if command in {"normalize", "project"}:
        run_candidate(command)
        return
    raise SystemExit(f"Unknown command {command}.")


if __name__ == "__main__":
    main()
