"""Experiment B.10: why the recovered cone's center offset jumps.

The size map stays ``exp_upper``. This file does not rewrite the B.9 record.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.center_stability probe
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.decode import _level_boxes
from app.research.airportvisionnet.evaluation_stability import _cone_sample, _determinism, _device

from app.research.airportvisionnet.gradient_diagnostics import (
    Recipe,
    _PRIOR,
    _group_l2,
    _num,
    _objects,
    _prepare_run,
    _shared_cone_state,
    _state_from_seed,
    assemble_main,
    detection_terms,
    measure_components,
    train_cone,
    train_four,
)
from app.research.airportvisionnet.loss import airportvision_loss, giou_loss

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_RECORD = _DOCS / "center-stability.json"
_WINDOW = range(110, 156)
_COMPARE = (132, 134, 141, 146)


def _saved_curve() -> dict[int, list[float]]:
    payload = json.loads((_DOCS / "size-recovery.json").read_text(encoding="utf-8"))
    run = next(row for row in payload["cone"] if row["sizeTransform"] == "exp_upper" and int(row["seed"]) == 4103)
    curve = {}
    for snapshot in run["curves"]:
        obj = next(item for item in snapshot["objects"] if int(item["index"]) == 3)
        predicted = obj.get("predicted")
        if isinstance(predicted, list):
            curve[int(snapshot["update"])] = [float(value) for value in predicted[:2]]
    return curve


def _representable(target: list[float]) -> dict[str, object]:
    dx, dy, width, height = (float(value) for value in target)
    return {
        "target": [dx, dy, width, height],
        "finite": all(math.isfinite(value) for value in (dx, dy, width, height)),
        "offsetInsideLimit": abs(dx) <= 0.5 + 1e-4 and abs(dy) <= 0.5 + 1e-4,
        "sizePositive": width > 0.0 and height > 0.0,
        "logSizeAtMost4": width > 0.0 and height > 0.0 and math.log(width) <= 4.0 and math.log(height) <= 4.0,
    }


def _cell_xyxy(encoded: torch.Tensor, row: int, col: int, stride: int = 8) -> torch.Tensor:
    dx, dy, width, height = (float(value) for value in encoded)
    center_x = (col + 0.5) * stride + dx * stride
    center_y = (row + 0.5) * stride + dy * stride
    return torch.tensor(
        (
            center_x - width * stride * 0.5,
            center_y - height * stride * 0.5,
            center_x + width * stride * 0.5,
            center_y + height * stride * 0.5,
        ),
        device=encoded.device,
        dtype=encoded.dtype,
    )


def _local_grads(box: torch.Tensor, logit: torch.Tensor, encoded: torch.Tensor, row: int, col: int) -> dict[str, object]:
    """Gradients of one cell's own center, size, and GIoU terms at its raw logit."""
    pred = box[0, :, row, col]
    center = nn.functional.smooth_l1_loss(pred[:2], encoded[:2], reduction="sum")
    size = nn.functional.smooth_l1_loss(pred[2:], encoded[2:], reduction="sum")
    xyxy = _level_boxes(box, 8, "center")[0, :, row, col]
    giou = giou_loss(xyxy.unsqueeze(0), _cell_xyxy(encoded, row, col).unsqueeze(0))[0]
    grads = {}
    for name, scalar in (("center", center), ("size", size), ("giou", giou)):
        grad = torch.autograd.grad(scalar, logit, retain_graph=True, allow_unused=True)[0]
        if grad is None:
            grads[name] = [0.0, 0.0, 0.0, 0.0]
        else:
            grads[name] = [_num(float(value)) for value in grad[0, :, row, col].detach()]
    return {
        "centerL1": _num(float(center.detach())),
        "sizeL1": _num(float(size.detach())),
        "giou": _num(float(giou.detach())),
        "gradRaw": grads,
    }


def _pair(measurement: dict[str, object], domain: str, left: str, right: str) -> float | None:
    names = list(measurement["cosineNames"])
    matrix = measurement["cosine"][domain]
    return matrix[names.index(left)][names.index(right)]


def _predict_adam_delta(parameter: torch.nn.Parameter, optimizer: torch.optim.AdamW) -> list[float] | None:
    grad = parameter.grad
    if grad is None or parameter not in optimizer.state:
        return None
    state = optimizer.state[parameter]
    exp_avg = state["exp_avg"]
    exp_avg_sq = state["exp_avg_sq"]
    step = int(state["step"]) + 1
    beta1, beta2 = optimizer.defaults["betas"]
    lr = float(optimizer.param_groups[0]["lr"])
    wd = float(optimizer.param_groups[0]["weight_decay"])
    updated_avg = beta1 * exp_avg + (1.0 - beta1) * grad
    updated_sq = beta2 * exp_avg_sq + (1.0 - beta2) * grad.square()
    corrected_avg = updated_avg / (1.0 - beta1**step)
    corrected_sq = updated_sq / (1.0 - beta2**step)
    direction = corrected_avg / (corrected_sq.sqrt() + optimizer.defaults["eps"])
    delta = -lr * wd * parameter.detach() - lr * direction
    return [_num(float(value)) for value in delta[:2].detach()]


def _momentum_cosine(parameter: torch.nn.Parameter, optimizer: torch.optim.AdamW) -> float | None:
    grad = parameter.grad
    if grad is None or parameter not in optimizer.state:
        return None
    exp_avg = optimizer.state[parameter]["exp_avg"][:2]
    current = grad[:2]
    return _num(_cosine(exp_avg, current))


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float | None:
    left_norm = float(torch.linalg.vector_norm(left))
    right_norm = float(torch.linalg.vector_norm(right))
    if left_norm < 1e-12 or right_norm < 1e-12:
        return None
    return float(torch.dot(left.reshape(-1), right.reshape(-1)) / (left_norm * right_norm))


def _logit_split(
    previous: dict[str, torch.Tensor] | None,
    hidden: torch.Tensor,
    logit: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    row: int,
    col: int,
) -> dict[str, list[float] | None]:
    if previous is None:
        return {"logitDelta": None, "fromWeights": None, "fromFeatures": None}
    weight_only = nn.functional.conv2d(previous["hidden"], weight, bias)
    feature_only = nn.functional.conv2d(hidden, previous["weight"], previous["bias"])
    logit_delta = logit - previous["logit"]
    return {
        "logitDelta": [_num(float(value)) for value in logit_delta[0, :, row, col].detach()],
        "fromWeights": [_num(float(value)) for value in (weight_only - previous["logit"])[0, :, row, col].detach()],
        "fromFeatures": [_num(float(value)) for value in (feature_only - previous["logit"])[0, :, row, col].detach()],
    }


def reproduce_4103() -> dict[str, object]:
    """Retrain the B.9 seed-4103 ``exp_upper`` cone and attribute the center jump."""
    device = _device()
    image, target = _cone_sample(device)
    recipe = Recipe(name="center-probe-4103", size_transform="exp_upper")
    model, optimizer = _prepare_run(device, 4103, True, _state_from_seed(device, 4103), recipe)
    images = image.unsqueeze(0)
    targets = [target]
    captured: dict[str, torch.Tensor] = {}

    def hook(_module, inputs, output) -> None:
        captured["hidden"] = inputs[0].detach()
        captured["logit"] = output.detach()

    handle = model.detection_heads[0].box.register_forward_hook(hook)
    initial = _objects(model, images, targets, "greedy")
    located = next(row for row in initial if int(row["index"]) == 3)
    row_index = int(located["row"])
    col_index = int(located["column"])
    encoded = torch.tensor(located["target"], device=device, dtype=image.dtype)
    representable = [_representable(item["target"]) for item in initial if isinstance(item.get("target"), list)]
    saved = _saved_curve()
    rows = []
    previous = None
    max_dx_gap = 0.0
    try:
        for step in range(160):
            measure = step in _WINDOW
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
            measurement = None
            local = None
            main_grad = None
            if measure:
                terms = detection_terms(
                    outputs,
                    targets,
                    box_l1=0.0,
                    ignore_objectness_prior=_PRIOR,
                    center_assignment="greedy",
                )
                rebuilt = assemble_main(terms, "positives", 1.0)
                if stock.main is None or not torch.allclose(rebuilt, stock.main, rtol=1e-4, atol=1e-4):
                    raise RuntimeError("Component loss does not match the stock loss.")
                measurement = measure_components(model, terms, stock.main, recipe)
                logit = outputs["detection"][0]["box_logit"]
                local = _local_grads(outputs["detection"][0]["box"], logit, encoded, row_index, col_index)
                full = torch.autograd.grad(stock.main, logit, retain_graph=True)[0]
                main_grad = [_num(float(value)) for value in full[0, :, row_index, col_index].detach()]
            assert stock.main is not None and stock.auxiliary is not None
            stock.main.backward()
            preclip = float(torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.clip))
            stock.auxiliary.backward()
            bias = model.detection_heads[0].box.bias
            weight = model.detection_heads[0].box.weight.detach()
            split = _logit_split(previous, captured["hidden"], captured["logit"], weight, bias.detach(), row_index, col_index)
            adam_delta = _predict_adam_delta(bias, optimizer) if measure else None
            momentum = _momentum_cosine(bias, optimizer) if measure else None
            finite = all(bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None)
            pre_box = outputs["detection"][0]["box"][0, :, row_index, col_index].detach()
            pre_step = [_num(float(value)) for value in pre_box]
            optimizer.step()
            previous = {
                "hidden": captured["hidden"].clone(),
                "logit": captured["logit"].clone(),
                "weight": weight.clone(),
                "bias": bias.detach().clone(),
            }
            objects = _objects(model, images, targets, "greedy")
            smallest = next(item for item in objects if int(item["index"]) == 3)
            predicted = smallest.get("predicted")
            if isinstance(predicted, list) and step + 1 in saved:
                max_dx_gap = max(max_dx_gap, abs(float(predicted[0]) - saved[step + 1][0]))
            if measure or step % 40 == 0 or step == 159:
                cosines = None
                scalars = None
                norms = None
                if measurement is not None:
                    cosines = {
                        "centerSizeBackbone": _pair(measurement, "backbone", "center", "size"),
                        "centerGiouBackbone": _pair(measurement, "backbone", "center", "giou"),
                        "sizeGiouBackbone": _pair(measurement, "backbone", "size", "giou"),
                        "centerSizeLocalization": _pair(measurement, "localization", "center", "size"),
                        "centerGiouLocalization": _pair(measurement, "localization", "center", "giou"),
                        "sizeGiouLocalization": _pair(measurement, "localization", "size", "giou"),
                        "giouObjectnessBackbone": _pair(measurement, "backbone", "giou", "objectness_positive"),
                        "centerObjectnessBackbone": _pair(measurement, "backbone", "center", "objectness_positive"),
                    }
                    scalars = measurement["scalars"]
                    norms = {
                        "centerBackbone": measurement["l2"]["center"]["backbone"],
                        "sizeBackbone": measurement["l2"]["size"]["backbone"],
                        "giouBackbone": measurement["l2"]["giou"]["backbone"],
                        "objectnessBackbone": measurement["l2"]["objectness"]["backbone"],
                        "classificationBackbone": measurement["l2"]["classification"]["backbone"],
                        "centerLocalization": measurement["l2"]["center"]["localization"],
                        "sizeLocalization": measurement["l2"]["size"]["localization"],
                        "giouLocalization": measurement["l2"]["giou"]["localization"],
                    }
                rows.append(
                    {
                        "update": step + 1,
                        "loss": _num(float(stock.total.detach())),
                        "preclip": _num(preclip),
                        "clipScale": _num(1.0 if preclip <= 1.0 else 1.0 / preclip),
                        "finite": finite,
                        "groupL2": _group_l2(model),
                        "predicted": predicted,
                        "rawSize": smallest.get("rawSize"),
                        "cellIou": smallest.get("cellIou"),
                        "preStep": pre_step,
                        "rawCenter": [
                            _num(float(captured["logit"][0, 0, row_index, col_index])),
                            _num(float(captured["logit"][0, 1, row_index, col_index])),
                        ],
                        "split": split,
                        "adamCenterBiasDelta": adam_delta,
                        "momentumCosine": momentum,
                        "local": local,
                        "mainGradRaw": main_grad,
                        "cosines": cosines,
                        "scalars": scalars,
                        "norms": norms,
                        "objects": [
                            {
                                "index": item["index"],
                                "predicted": item.get("predicted"),
                                "cellIou": item.get("cellIou"),
                                "rawSize": item.get("rawSize"),
                            }
                            for item in objects
                        ],
                    }
                )
            if step % 40 == 0:
                pred = predicted[0] if isinstance(predicted, list) else None
                print(json.dumps({"probe": step, "loss": _num(float(stock.total.detach())), "dx": pred}), flush=True)
    finally:
        handle.remove()
        _determinism(False)
    return {
        "seed": 4103,
        "sizeTransform": "exp_upper",
        "cell": {"stride": 8, "row": row_index, "column": col_index},
        "representable": representable,
        "allTargetsRepresentable": all(
            item["finite"] and item["offsetInsideLimit"] and item["sizePositive"] and item["logSizeAtMost4"]
            for item in representable
        ),
        "maxAbsDxGapVersusB9": max_dx_gap,
        "reproductionMatchesB9": max_dx_gap < 1e-4,
        "rows": rows,
    }


def _compact_cone(run: dict[str, object]) -> dict[str, object]:
    corrected = run["scores"]["corrected"]
    return {
        "seed": run["seed"],
        "sizeTransform": run["sizeTransform"],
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
        "curves": [
            {
                "update": snapshot["update"],
                "objects": [
                    {
                        "index": item["index"],
                        "cellIou": item.get("cellIou"),
                        "predicted": item.get("predicted"),
                        "rawSize": item.get("rawSize"),
                    }
                    for item in snapshot["objects"]
                ],
            }
            for snapshot in run["snapshots"]
        ],
    }


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    _RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def run_candidate(key: str, recipe: Recipe) -> None:
    """One isolated change on the three cone seeds. Four images run only if every seed passes."""
    device = _device()
    image, target = _cone_sample(device)
    from app.research.airportvisionnet.evaluation_stability import _four_samples

    prepared, _descriptions = _four_samples(device)
    shared, _matches = _shared_cone_state(device)
    record = _load()
    runs = list(record.get(key) or [])
    finished = {int(row["seed"]) for row in runs}
    for seed in (4101, 4102, 4103):
        if seed in finished:
            continue
        state = shared if seed == 4101 else _state_from_seed(device, seed)
        print(json.dumps({"start": key, "seed": seed}), flush=True)
        run = train_cone(state, image, target, device, recipe, seed=seed, component_period=40)
        compact = _compact_cone(run)
        runs.append(compact)
        record[key] = runs
        _save(record)
        print(
            json.dumps(
                {"done": key, "seed": seed, "gate": run["coneGate"], "iou": run["cellIou"], "ap50": compact["ap50"]}
            ),
            flush=True,
        )
    passed = [row for row in runs if row["coneGate"] == "PASS" and row["decodedClassIndexes"] in ([], [8])]
    record[f"{key}Passed"] = len(passed) == 3
    if len(passed) == 3:
        four = []
        for seed in (4101, 4102, 4103):
            print(json.dumps({"start": f"{key}-four", "seed": seed}), flush=True)
            run = train_four(
                _state_from_seed(device, seed),
                prepared,
                device,
                recipe,
                seed=seed,
                component_period=40,
                snapshot_period=20,
            )
            four.append(
                {
                    "seed": seed,
                    "ap50": run["ap50"],
                    "precisionAt50": run["precisionAt50"],
                    "recallAt50": run["recallAt50"],
                    "cellIou": run["cellIou"],
                    "perClass": run["perClass"],
                    "counts": run["counts"],
                    "assigned": run["assigned"],
                    "eligible": run["eligible"],
                    "groundTruth": run["groundTruth"],
                    "nonfiniteSteps": run["nonfiniteSteps"],
                    "maxPreclipNorm": run["maxPreclipNorm"],
                    "ignoredObjectnessMax": run["ignoredObjectnessMax"],
                    "ignoredCellsAboveDecodeGate": run["ignoredCellsAboveDecodeGate"],
                }
            )
            record[f"{key}Four"] = four
            _save(record)
            print(json.dumps({"done": f"{key}-four", "seed": seed, "ap50": run["ap50"]}), flush=True)
    _save(record)
    _determinism(False)


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else "probe"
    if command == "balance":
        run_candidate("balanceGiou", Recipe(name="giou-balance", size_transform="exp_upper", balance_giou=True))
        return
    if command == "stop-trunk":
        run_candidate("stopTrunk", Recipe(name="giou-stop-trunk", size_transform="exp_upper", stop_giou_trunk=True))
        return
    record = _load()
    record["probe"] = reproduce_4103()
    _save(record)
    probe = record["probe"]
    print(
        json.dumps(
            {
                "wrote": str(_RECORD),
                "matches": probe["reproductionMatchesB9"],
                "dxGap": probe["maxAbsDxGapVersusB9"],
                "representable": probe["allTargetsRepresentable"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
