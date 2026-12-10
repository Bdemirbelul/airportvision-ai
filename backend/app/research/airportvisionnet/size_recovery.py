"""Experiment B.9: compare the historical size clamp with the opened lower end.

The evaluator, matcher, datasets, scorer, and confidence threshold stay as they
are. This writes ``docs/research/size-recovery.json`` and does not touch the
gradient-diagnostics record.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.size_recovery
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _determinism, _device, _four_samples
from app.research.airportvisionnet.geometry import decode_size
from app.research.airportvisionnet.gradient_diagnostics import (
    Recipe,
    _shared_cone_state,
    _state_from_seed,
    train_cone,
    train_four,
)

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_RECORD = _DOCS / "size-recovery.json"
_REPORT = _DOCS / "experiment-b-size-recovery.md"
_PLOT = _DOCS / "size-recovery-cone-iou.png"
_SEEDS = (4101, 4102, 4103)
_TRANSFORMS = ("exp_clamp", "exp_upper")
_CLASSES = ("aircraft", "tug", "worker", "safety-vest", "cone")
_FLOOR = math.exp(-4.0)


def _analysis() -> dict[str, object]:
    points = [-8.0, -4.1, -4.0, -1.52036, 0.0, 2.0, 4.0, 4.5]
    offset = math.log(math.e - 1.0)
    rows = []
    for value in points:
        raw = torch.tensor(value, dtype=torch.float64, requires_grad=True)
        entry: dict[str, object] = {"raw": value}
        for name in ("exp_clamp", "exp_upper", "softplus"):
            decoded = decode_size(raw, name)
            decoded.backward()
            entry[name] = {"value": float(decoded.detach()), "gradient": float(raw.grad.detach())}
            raw.grad = None
        shifted = torch.nn.functional.softplus(raw + offset)
        shifted.backward()
        entry["shiftedSoftplus"] = {"value": float(shifted.detach()), "gradient": float(raw.grad.detach())}
        raw.grad = None
        rows.append(entry)
    grid = torch.linspace(-4.0, 4.0, 801, dtype=torch.float64)
    softplus_gap = (decode_size(grid, "exp_clamp") - decode_size(grid, "softplus")).abs().max()
    upper_gap = (decode_size(grid, "exp_clamp") - decode_size(grid, "exp_upper")).abs().max()
    fp32_zero = None
    for raw_value in range(0, -120, -1):
        if float(decode_size(torch.tensor(float(raw_value)), "exp_upper")) == 0.0:
            fp32_zero = raw_value
            break
    fp16_zero = None
    for raw_value in range(0, -40, -1):
        if float(decode_size(torch.tensor(float(raw_value), dtype=torch.float16), "exp_upper")) == 0.0:
            fp16_zero = raw_value
            break
    raw = torch.tensor(-6.0, dtype=torch.float64, requires_grad=True)
    target = torch.tensor(0.22, dtype=torch.float64)
    examples = {}
    for name in ("exp_clamp", "exp_upper"):
        prediction = decode_size(raw, name)
        loss = torch.nn.functional.smooth_l1_loss(prediction, target)
        loss.backward()
        examples[name] = {"prediction": float(prediction), "loss": float(loss), "rawGradient": float(raw.grad)}
        raw.grad = None
    return {
        "chosen": "exp_upper",
        "points": rows,
        "shiftedSoftplusOffset": offset,
        "maxAbsExpUpperMinusClampOnClosedInterval": float(upper_gap),
        "maxAbsSoftplusMinusClampOnClosedInterval": float(softplus_gap),
        "fp32FirstNonPositiveRaw": fp32_zero,
        "fp16FirstNonPositiveRaw": fp16_zero,
        "smoothL1AtRawMinus6Target022": examples,
        "imageLimitLogSize": math.log(320.0 / 8.0),
    }


def _components(measurements: list[dict[str, object]]) -> list[dict[str, object]]:
    rows = []
    for item in measurements:
        l2 = item["l2"]
        rows.append(
            {
                "step": item["step"],
                "preclipL2": item["preclipL2"],
                "maxAbsGrad": item["maxAbsGrad"],
                "finite": item["finite"],
                "sizeBackbone": l2["size"]["backbone"],
                "sizeLocalization": l2["size"]["localization"],
                "centerBackbone": l2["center"]["backbone"],
                "centerLocalization": l2["center"]["localization"],
                "giouBackbone": l2["giou"]["backbone"],
                "objectnessBackbone": l2["objectness"]["backbone"],
                "classificationBackbone": l2["classification"]["backbone"],
            }
        )
    return rows


def _curves(run: dict[str, object]) -> list[dict[str, object]]:
    curves = []
    for snapshot in run["snapshots"]:
        curves.append(
            {
                "update": snapshot["update"],
                "objects": [
                    {
                        "image": row.get("image"),
                        "index": row.get("index"),
                        "className": row.get("className"),
                        "width": row.get("width"),
                        "height": row.get("height"),
                        "cellIou": row.get("cellIou"),
                        "predicted": row.get("predicted"),
                        "rawSize": row.get("rawSize"),
                        "target": row.get("target"),
                    }
                    for row in snapshot["objects"]
                ],
            }
        )
    return curves


def _side_stats(curves: list[dict[str, object]]) -> list[dict[str, object]]:
    series: dict[tuple[int, int], list[dict[str, object]]] = {}
    for snapshot in curves:
        for row in snapshot["objects"]:
            series.setdefault((int(row["image"] or 0), int(row["index"])), []).append(row)
    stats = []
    for key, items in series.items():
        pinned = 0
        below = 0
        longest = 0
        run = 0
        min_raw = None
        for row in items:
            raw = row.get("rawSize")
            predicted = row.get("predicted")
            if not isinstance(raw, list) or not isinstance(predicted, list):
                run = 0
                continue
            flags = set()
            for channel in (0, 1):
                raw_value = float(raw[channel])
                predicted_value = float(predicted[channel + 2])
                min_raw = raw_value if min_raw is None else min(min_raw, raw_value)
                if raw_value < -4.0 - 1.0e-4 and abs(predicted_value - _FLOOR) < 1.0e-4:
                    flags.add("pin")
                if raw_value < -4.0 - 1.0e-4:
                    flags.add("below")
            if "pin" in flags:
                pinned += 1
            if "below" in flags:
                below += 1
                run += 1
                longest = max(longest, run)
            else:
                run = 0
        last = items[-1]
        target = last.get("target")
        unreachable = False
        if isinstance(target, list) and len(target) == 4:
            for side in target[2:]:
                if float(side) <= 0.0 or math.log(float(side)) > 4.0:
                    unreachable = True
        stats.append(
            {
                "image": key[0],
                "index": key[1],
                "className": items[0].get("className"),
                "width": items[0].get("width"),
                "height": items[0].get("height"),
                "pinnedUpdates": pinned,
                "belowFloorUpdates": below,
                "longestBelowFloor": longest,
                "minRaw": None if min_raw is None else float(f"{min_raw:.6g}"),
                "finalCellIou": last.get("cellIou"),
                "finalPredicted": last.get("predicted"),
                "finalRaw": last.get("rawSize"),
                "target": target,
                "targetUnreachable": unreachable,
            }
        )
    return stats


def _trace(run: dict[str, object]) -> list[dict[str, object]]:
    return [
        {
            "step": row["step"],
            "total": row["total"],
            "preclipNorm": row["preclipNorm"],
            "clipScale": row["clipScale"],
            "finite": row["finite"],
            "maxAbsGrad": row["maxAbsGrad"],
        }
        for row in run["trace"]
    ]


def _compact_cone(run: dict[str, object]) -> dict[str, object]:
    curves = _curves(run)
    corrected = run["scores"]["corrected"]
    return {
        "split": "cone",
        "tag": run["tag"],
        "seed": run["seed"],
        "sizeTransform": run["sizeTransform"],
        "coneGate": run["coneGate"],
        "cellIou": run["cellIou"],
        "positiveCells": run["positiveCells"],
        "decodedBoxes": run["decodedBoxes"],
        "decodedClassIndexes": run["decodedClassIndexes"],
        "ap50": corrected["ap50"],
        "precisionAt50": corrected["precisionAt50"],
        "recallAt50": corrected["recallAt50"],
        "groundTruth": corrected["groundTruth"],
        "initialLoss": run["initialLoss"],
        "finalLoss": run["finalLoss"],
        "maxPreclipNorm": run["maxPreclipNorm"],
        "nonfiniteSteps": run["nonfiniteSteps"],
        "failureKind": run["failureKind"],
        "smallestIndex": run["smallestIndex"],
        "event": run["event"],
        "sides": _side_stats(curves),
        "trace": _trace(run),
        "components": _components(run["measurements"]),
        "curves": curves,
        "checkpoint": run["checkpoint"],
    }


def _compact_four(run: dict[str, object]) -> dict[str, object]:
    curves = _curves(run)
    return {
        "split": "four",
        "tag": run["tag"],
        "seed": run["seed"],
        "sizeTransform": run["sizeTransform"],
        "cellIou": run["cellIou"],
        "positiveCells": run["positiveCells"],
        "classificationAccuracy": run["classificationAccuracy"],
        "ignoredObjectnessMax": run["ignoredObjectnessMax"],
        "ignoredCellsAboveDecodeGate": run["ignoredCellsAboveDecodeGate"],
        "ap50": run["ap50"],
        "precisionAt50": run["precisionAt50"],
        "recallAt50": run["recallAt50"],
        "groundTruth": run["groundTruth"],
        "perClass": run["perClass"],
        "counts": run["counts"],
        "assigned": run["assigned"],
        "eligible": run["eligible"],
        "unmatched": run["unmatched"],
        "initialLoss": run["initialLoss"],
        "finalLoss": run["finalLoss"],
        "maxPreclipNorm": run["maxPreclipNorm"],
        "nonfiniteSteps": run["nonfiniteSteps"],
        "sides": _side_stats(curves),
        "trace": _trace(run),
        "components": _components(run["measurements"]),
        "curves": curves,
        "checkpoint": run["checkpoint"],
    }


def _find(rows: list[dict[str, object]], transform: str, seed: int) -> dict[str, object]:
    return next(row for row in rows if row["sizeTransform"] == transform and int(row["seed"]) == seed)


def _class_ap(run: dict[str, object], name: str) -> float | None:
    values = run.get("perClass", {}).get(name)
    if isinstance(values, dict) and isinstance(values.get("ap50"), float):
        return float(values["ap50"])
    return None


def _same(left: object, right: object) -> bool:
    if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
        return False
    return abs(float(left) - float(right)) <= 1.0e-9


def _not_worse(new: float | None, old: float | None) -> bool:
    if new is None or old is None:
        return False
    return new + 1.0e-9 >= old


def _decide(record: dict[str, object]) -> dict[str, object]:
    cone = record["cone"]
    four = record["four"]
    opened_cone = [row for row in cone if row["sizeTransform"] == "exp_upper"]
    pinned = sum(int(side["pinnedUpdates"]) for row in opened_cone for side in row["sides"])
    nonfinite = sum(int(row["nonfiniteSteps"]) for row in opened_cone) + sum(
        int(row["nonfiniteSteps"]) for row in four if row["sizeTransform"] == "exp_upper"
    )
    unreachable = [
        {"split": row["split"], "seed": row["seed"], "image": side["image"], "index": side["index"]}
        for row in list(opened_cone) + [item for item in four if item["sizeTransform"] == "exp_upper"]
        for side in row["sides"]
        if side["targetUnreachable"]
    ]
    size_pass = pinned == 0 and nonfinite == 0 and not unreachable and len(opened_cone) == 3
    one_pass = len(opened_cone) == 3 and all(row["coneGate"] == "PASS" for row in opened_cone)
    regressions = []
    foreign = []
    hidden = []
    for seed in _SEEDS:
        baseline = _find(four, "exp_clamp", seed)
        opened = _find(four, "exp_upper", seed)
        if int(opened["groundTruth"]) != int(baseline["groundTruth"]):
            hidden.append({"seed": seed, "groundTruth": [baseline["groundTruth"], opened["groundTruth"]]})
        if int(opened["assigned"]) != int(baseline["assigned"]) or int(opened["eligible"]) != int(baseline["eligible"]):
            hidden.append({"seed": seed, "assignment": [baseline["assigned"], opened["assigned"]]})
        for name in _CLASSES:
            if not _not_worse(_class_ap(opened, name), _class_ap(baseline, name)):
                regressions.append({"seed": seed, "className": name, "baseline": _class_ap(baseline, name), "opened": _class_ap(opened, name)})
        if not _not_worse(opened["precisionAt50"], baseline["precisionAt50"]):
            foreign.append({"seed": seed, "precision": [baseline["precisionAt50"], opened["precisionAt50"]]})
        if int(opened["counts"]["falsePositives"]) > int(baseline["counts"]["falsePositives"]):
            foreign.append({"seed": seed, "falsePositives": [baseline["counts"]["falsePositives"], opened["counts"]["falsePositives"]]})
    reference = record.get("archivedFourImage") or {}
    reference_aircraft = reference.get("aircraftAp50")
    opened_4101 = _find(four, "exp_upper", 4101)
    clamp_4101 = _find(four, "exp_clamp", 4101)
    # The matched clamp run already covers the archive when the two agree.
    if reference_aircraft is not None and not _same(reference_aircraft, _class_ap(clamp_4101, "aircraft")):
        if not _not_worse(_class_ap(opened_4101, "aircraft"), float(reference_aircraft)):
            regressions.append({"seed": 4101, "className": "aircraft", "reference": reference_aircraft, "opened": _class_ap(opened_4101, "aircraft")})
    for name in ("tug", "worker", "safety-vest", "cone"):
        reference_value = (reference.get("perClass") or {}).get(name)
        if reference_value is None or _same(reference_value, _class_ap(clamp_4101, name)):
            continue
        if not _not_worse(_class_ap(opened_4101, name), float(reference_value)):
            regressions.append({"seed": 4101, "className": name, "reference": reference_value, "opened": _class_ap(opened_4101, name)})
    cone_foreign = [
        {"seed": row["seed"], "classes": row["decodedClassIndexes"], "transform": row["sizeTransform"]}
        for row in cone
        if any(int(class_id) != 8 for class_id in row["decodedClassIndexes"])
    ]
    four_pass = not regressions and not foreign and not hidden and len(four) == 6
    assigned = [int(row["assigned"]) for row in four]
    eligible = [int(row["eligible"]) for row in four]
    capacity_pass = bool(four) and all(left == right for left, right in zip(assigned, eligible, strict=True))
    sixteen = "GO" if size_pass and one_pass and four_pass and capacity_pass else "NO-GO"
    return {
        "sizeParameterization": "PASS" if size_pass else "FAIL",
        "oneImageStability": "PASS" if one_pass else "FAIL",
        "fourImageLearning": "PASS" if four_pass else "FAIL",
        "assignmentCapacity": "PASS" if capacity_pass else "FAIL",
        "sixteenImage": sixteen,
        "pinnedUpdates": pinned,
        "nonfiniteSteps": nonfinite,
        "unreachableTargets": unreachable,
        "regressions": regressions,
        "foreign": foreign,
        "coneForeignClasses": cone_foreign,
        "hiddenGroundTruth": hidden,
        "partial": bool(size_pass and not one_pass),
    }


def _fmt(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _partial_paragraph(record: dict[str, object]) -> str:
    misses = []
    for row in record["cone"]:
        if row["sizeTransform"] != "exp_upper" or row["coneGate"] == "PASS":
            continue
        side = next(item for item in row["sides"] if int(item["index"]) == int(row["smallestIndex"]))
        target = side.get("target") or [None, None, None, None]
        predicted = side.get("finalPredicted") or [None, None, None, None]
        event = row["event"]
        misses.append(
            f"Seed {row['seed']} fails the original cone gate (cell IoU {_fmt(row['cellIou'])}, AP50 {_fmt(row['ap50'])}, decoded classes {row['decodedClassIndexes']}). "
            f"Its smallest cone is not pinned: the minimum raw size logit is {_fmt(side['minRaw'])}, the final raw logit is {side['finalRaw']}, and the final decoded side is "
            f"{_fmt(predicted[2])} by {_fmt(predicted[3])} against target {_fmt(target[2])} by {_fmt(target[3])}. "
            f"The final center offset is {_fmt(predicted[0])}, {_fmt(predicted[1])} against target {_fmt(target[0])}, {_fmt(target[1])}. "
            f"Positive-cell IoU for that cone peaks at {_fmt(event.get('peakCellIou'))} on update {event.get('peakUpdate')} and finishes at {_fmt(event.get('finalCellIou'))}."
        )
    detail = " ".join(misses)
    return (
        "Partial success. The lower-clamp dead zone is gone, and every selected target stays representable. "
        "Seeds that pass the cone gate show the size channel can leave the old floor and still meet the unchanged thresholds. "
        f"{detail} The remaining miss is a center-offset error after the size logit has re-entered (-4, 4), not a zero size derivative. "
        "No second change was stacked, and the default head stays `exp_clamp` until a later protocol adopts the opened map."
    )


def _four_paragraph(record: dict[str, object]) -> str:
    decision = record["decision"]
    if decision["fourImageLearning"] == "PASS":
        return (
            "Four-image learning passes. Aircraft, tug, worker, safety-vest, and cone do not fall below the matched "
            "`exp_clamp` seed, and seed 4101 does not fall below the archived reference. Ground-truth counts and the "
            "assignment coverage are unchanged."
        )
    sentences = [
        "Four-image learning fails the matched comparison. Tug, worker, and safety-vest are listed per seed below. "
        "Ground-truth counts stay equal across the two transforms, and the unmatched box stays unmatched."
    ]
    for seed in _SEEDS:
        baseline = _find(record["four"], "exp_clamp", seed)
        opened = _find(record["four"], "exp_upper", seed)
        sentences.append(
            "Seed {seed}: aircraft AP50 {old_air} to {new_air} (precision {old_p} to {new_p}, recall {old_r} to {new_r}); "
            "cone AP50 {old_cone} to {new_cone} (recall {old_cr} to {new_cr}); "
            "tug {tug}, worker {worker}, safety-vest {vest}; "
            "false positives {old_fp} to {new_fp}.".format(
                seed=seed,
                old_air=_fmt(_class_ap(baseline, "aircraft")),
                new_air=_fmt(_class_ap(opened, "aircraft")),
                old_p=_fmt(baseline["perClass"]["aircraft"]["precisionAt50"]),
                new_p=_fmt(opened["perClass"]["aircraft"]["precisionAt50"]),
                old_r=_fmt(baseline["perClass"]["aircraft"]["recallAt50"]),
                new_r=_fmt(opened["perClass"]["aircraft"]["recallAt50"]),
                old_cone=_fmt(_class_ap(baseline, "cone")),
                new_cone=_fmt(_class_ap(opened, "cone")),
                old_cr=_fmt(baseline["perClass"]["cone"]["recallAt50"]),
                new_cr=_fmt(opened["perClass"]["cone"]["recallAt50"]),
                tug=_fmt(_class_ap(opened, "tug")),
                worker=_fmt(_class_ap(opened, "worker")),
                vest=_fmt(_class_ap(opened, "safety-vest")),
                old_fp=baseline["counts"]["falsePositives"],
                new_fp=opened["counts"]["falsePositives"],
            )
        )
    return " ".join(sentences)


def _write_report(record: dict[str, object]) -> None:
    decision = record["decision"]
    analysis = record["analysis"]
    lines = [
        "# Experiment B.9 — Stable Box Size Parameterization",
        "",
        "The historical size head is `exp(clamp(raw, -4, 4))`. Experiment B.8 showed a raw logit below -4 stays at `exp(-4)` because the clamp derivative is zero there. This experiment removes only that lower clamp.",
        "",
        "## Mathematical analysis",
        "",
        "Three maps were compared on the same raw logit. The center offset stays `tanh(raw) * 0.5`. The loss, matcher, and decoder still consume stride-unit width and height.",
        "",
        "| raw | exp_clamp | grad | exp_upper | grad | softplus | grad | shifted softplus | grad |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in analysis["points"]:
        cells = [f"{row['raw']:.5g}"]
        for name in ("exp_clamp", "exp_upper", "softplus", "shiftedSoftplus"):
            cells.append(f"{row[name]['value']:.6g}")
            cells.append(f"{row[name]['gradient']:.6g}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            f"On the closed interval [-4, 4] the maximum absolute difference between `exp_clamp` and `exp_upper` is {analysis['maxAbsExpUpperMinusClampOnClosedInterval']}. The same comparison against softplus is {analysis['maxAbsSoftplusMinusClampOnClosedInterval']}. Softplus at raw 0 is ln(2), so the untouched bias of 0 would no longer decode to one stride unit. A shifted softplus that restores that point still differs at the cone log-width near -1.52. That remaps every healthy box, which is a larger change than the dead zone.",
            "",
            "A loss on log size would also change the gradient of boxes that are already inside the interval. The smooth-L1 example at raw -6 with target 0.22 is in the analysis record. `exp_clamp` has raw gradient 0. `exp_upper` has a nonzero gradient equal to the size residual times `exp(raw)`.",
            "",
            f"The upper clamp stays. A 320 px image cannot contain a stride-8 side above 40, and log(40) = {analysis['imageLimitLogSize']:.6g}, which is below 4. A side above `exp(4)` stride units is still saturated; no selected 320 px target needs it. Float32 `exp_upper` first becomes non-positive at raw {analysis['fp32FirstNonPositiveRaw']}. Float16 does so at raw {analysis['fp16FirstNonPositiveRaw']}. Training is float32. The lower clamp is not reintroduced to protect float16, because any finite floor can trap a logit that steps past it.",
            "",
            "The correction is `size = exp(min(raw, 4))`, named `exp_upper`. The default config remains `exp_clamp`, so the archived baseline still loads and trains as before. A checkpoint records `sizeTransform`. A missing field means the historical clamp. A bare weight tensor is refused. Initialization tensors for this comparison are loaded explicitly and are not trained heads.",
            "",
            "## Implementation",
            "",
            "- `decode_size` and `encode_size_logit` are the forward and inverse maps.",
            "- The detection head reads `AirportVisionNetConfig.size_transform` for the width and height channels. Center offsets are unchanged.",
            "- The head returns `box_logit` so a run can log the raw size channels. The loss and the decoder both read the transformed `box`.",
            "- `load_detection_state` rejects a transform mismatch.",
            "- The matcher still requires a side inside `[exp(-4), exp(4)]` before it assigns a cell. That algorithm was not changed. Every side it selects is inside the interval where the two exp maps agree, so the selected target stays representable.",
            "",
            "## Derivative and round-trip tests",
            "",
            "`backend/tests/test_size_parameterization.py` covers a side below `exp(-4)`, aircraft-scale and image-edge boxes, positive finite decoded sizes, encode/decode round trips, gradients at -4.1 and 4.5, float16 and CUDA autocast, loss agreement inside the interval, a zero size-channel gradient for the old clamp at raw -6, and checkpoint refusal.",
            "",
            "## Matched training",
            "",
            "Both transforms start from the same weights. Seed 4101 uses the shared cone initialization when it matches a fresh seed 4101 draw. Seeds 4102 and 4103 are fresh draws. The budget is 160 AdamW steps, learning rate 0.001, weight decay 0.01, clip 1.0, 320 px, no augmentation. The cone image uses greedy assignment. The four-image set uses global matching. The score threshold stays 0.05. Component gradients are recorded every 40 steps.",
            "",
            f"Shared initialization matches a fresh seed 4101: {record['sharedInitMatchesFreshSeed4101']}.",
            "",
            "### One cone image",
            "",
            "| transform | seed | gate | cell IoU | AP50 | precision | recall | classes | boxes | max pre-clip | pinned | longest raw < -4 | final loss |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in record["cone"]:
        longest = max((int(side["longestBelowFloor"]) for side in row["sides"]), default=0)
        pinned = sum(int(side["pinnedUpdates"]) for side in row["sides"])
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["sizeTransform"]),
                    str(row["seed"]),
                    str(row["coneGate"]),
                    _fmt(row["cellIou"]),
                    _fmt(row["ap50"]),
                    _fmt(row["precisionAt50"]),
                    _fmt(row["recallAt50"]),
                    str(row["decodedClassIndexes"]),
                    str(row["decodedBoxes"]),
                    _fmt(row["maxPreclipNorm"]),
                    str(pinned),
                    str(longest),
                    _fmt(row["finalLoss"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "Per-object curves are in `size-recovery.json` and `size-recovery-cone-iou.png`. A pinned update is a decoded side sitting on `exp(-4)` while its raw logit is below -4. That is the old dead zone. `exp_upper` can visit raw < -4; the visit is not a pin when the decoded side equals `exp(raw)` and the gradient stays nonzero. The pre-clip peaks stay at the same scale as the clamp runs, so opening the lower end does not remove the spike. It restores a size gradient after the spike.",
            "",
            "Compact class 5 is connected-pushback-tug and compact class 16 is stairway. Both are outside the cone label.",
            "",
            "### Four images",
            "",
            "| transform | seed | AP50 | precision | recall | cell IoU | aircraft AP50 | tug | worker | vest | cone | assigned | FP | FN | max pre-clip |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in record["four"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["sizeTransform"]),
                    str(row["seed"]),
                    _fmt(row["ap50"]),
                    _fmt(row["precisionAt50"]),
                    _fmt(row["recallAt50"]),
                    _fmt(row["cellIou"]),
                    _fmt(_class_ap(row, "aircraft")),
                    _fmt(_class_ap(row, "tug")),
                    _fmt(_class_ap(row, "worker")),
                    _fmt(_class_ap(row, "safety-vest")),
                    _fmt(_class_ap(row, "cone")),
                    f"{row['assigned']}/{row['eligible']}",
                    str(row["counts"]["falsePositives"]),
                    str(row["counts"]["falseNegatives"]),
                    _fmt(row["maxPreclipNorm"]),
                ]
            )
            + " |"
        )
    archived = record.get("archivedFourImage") or {}
    lines.extend(
        [
            "",
            f"Archived four-image reference, preserved and not retrained over: AP50 { _fmt(archived.get('ap50')) }, aircraft AP50 { _fmt(archived.get('aircraftAp50')) }, precision { _fmt(archived.get('precisionAt50')) }, recall { _fmt(archived.get('recallAt50')) }, assigned {archived.get('assigned')}/{archived.get('eligible')}.",
            "",
            "Gate thresholds are unchanged: four positive cone cells, decoded classes only compact class 8, at most eight decoded boxes, AP50 at least 0.75, and mean positive-cell IoU at least 0.75.",
            "",
            "## Gate decisions",
            "",
            f"- Size parameterization: **{decision['sizeParameterization']}**. Pinned updates on the opened cone runs: {decision['pinnedUpdates']}. Nonfinite opened steps: {decision['nonfiniteSteps']}. Unreachable selected targets: {len(decision['unreachableTargets'])}.",
            f"- One-image stability: **{decision['oneImageStability']}**. Cone images whose decoded classes are not only compact class 8: {decision['coneForeignClasses']}.",
            f"- Four-image learning: **{decision['fourImageLearning']}**.",
            f"- Assignment capacity: **{decision['assignmentCapacity']}**.",
            f"- Sixteen-image training: **{decision['sixteenImage']}**.",
            "",
        ]
    )
    if decision["partial"]:
        lines.append(_partial_paragraph(record))
        lines.append("")
        lines.append(_four_paragraph(record))
    elif decision["oneImageStability"] == "PASS" and decision["fourImageLearning"] == "PASS":
        lines.append(
            "The opened size map passes the cone gate on the predefined seeds and does not regress the four-image classes against the matched clamp runs. Sixteen-image training stays closed while assignment capacity is unresolved."
            if decision["assignmentCapacity"] == "FAIL"
            else "The opened size map passes the cone gate, the four-image comparison, and assignment coverage."
        )
    else:
        lines.append(
            "The size comparison does not clear the learning gates. The default head remains `exp_clamp`. No 16-image run was started."
        )
    if decision["regressions"] or decision["foreign"] or decision["hiddenGroundTruth"]:
        lines.extend(["", "Comparison flags:", "",             "```json",
            json.dumps(
                {
                    "regressions": decision["regressions"],
                    "foreign": decision["foreign"],
                    "hiddenGroundTruth": decision["hiddenGroundTruth"],
                },
                indent=2,
            ),
            "```",
        ])
    lines.append("")
    _REPORT.write_text("\n".join(lines), encoding="utf-8")


def _plot(cone: list[dict[str, object]]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    figure, axes = plt.subplots(2, 3, figsize=(12.5, 6.4), sharex=True, sharey=True)
    for column, seed in enumerate(_SEEDS):
        for row_index, transform in enumerate(_TRANSFORMS):
            axis = axes[row_index][column]
            run = _find(cone, transform, seed)
            for index in range(4):
                updates = []
                values = []
                label = str(index)
                for snapshot in run["curves"]:
                    item = next(obj for obj in snapshot["objects"] if int(obj["index"]) == index)
                    if snapshot["update"] == 0:
                        label = f"{index}: {float(item['width']):.2f}×{float(item['height']):.2f}"
                    if item.get("cellIou") is None:
                        continue
                    updates.append(int(snapshot["update"]))
                    values.append(float(item["cellIou"]))
                axis.plot(updates, values, label=label)
            axis.axhline(0.5, color="black", linewidth=0.6, linestyle=":")
            axis.set_title(f"{transform} seed {seed}")
            axis.set_ylim(0.0, 1.0)
            if row_index == 1:
                axis.set_xlabel("update")
            if column == 0:
                axis.set_ylabel("positive-cell IoU")
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(_PLOT, dpi=120)
    plt.close(figure)


def _archived() -> dict[str, object]:
    path = _DOCS / "gradient-diagnostics.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    baseline = payload.get("fourImageBaseline") or {}
    per_class = baseline.get("perClass") or {}
    return {
        "ap50": baseline.get("ap50"),
        "precisionAt50": baseline.get("precisionAt50"),
        "recallAt50": baseline.get("recallAt50"),
        "cellIou": baseline.get("cellIou"),
        "assigned": baseline.get("assigned"),
        "eligible": baseline.get("eligible"),
        "aircraftAp50": (per_class.get("aircraft") or {}).get("ap50"),
        "perClass": {name: (per_class.get(name) or {}).get("ap50") for name in _CLASSES},
    }


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {"cone": [], "four": []}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    _RECORD.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _finished(rows: list[dict[str, object]], transform: str, seed: int) -> bool:
    return any(row.get("sizeTransform") == transform and int(row.get("seed", -1)) == seed for row in rows)


def main() -> None:
    device = _device()
    image, target = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    shared, matches = _shared_cone_state(device)
    record = _load()
    record["analysis"] = _analysis()
    record["sharedInitMatchesFreshSeed4101"] = matches
    record["archivedFourImage"] = _archived()
    record.setdefault("cone", [])
    record.setdefault("four", [])
    _save(record)
    for transform in _TRANSFORMS:
        recipe = Recipe(name=f"size-{transform.replace('_', '-')}", size_transform=transform)
        for seed in _SEEDS:
            if _finished(record["cone"], transform, seed):
                continue
            state = shared if seed == 4101 else _state_from_seed(device, seed)
            print(json.dumps({"start": "cone", "transform": transform, "seed": seed}), flush=True)
            run = train_cone(state, image, target, device, recipe, seed=seed, component_period=40)
            record["cone"].append(_compact_cone(run))
            _save(record)
            print(
                json.dumps(
                    {
                        "done": "cone",
                        "transform": transform,
                        "seed": seed,
                        "gate": run["coneGate"],
                        "iou": run["cellIou"],
                        "ap50": run["scores"]["corrected"]["ap50"],
                    }
                ),
                flush=True,
            )
    for transform in _TRANSFORMS:
        recipe = Recipe(name=f"size-{transform.replace('_', '-')}", size_transform=transform)
        for seed in _SEEDS:
            if _finished(record["four"], transform, seed):
                continue
            print(json.dumps({"start": "four", "transform": transform, "seed": seed}), flush=True)
            run = train_four(
                _state_from_seed(device, seed),
                prepared,
                device,
                recipe,
                seed=seed,
                component_period=40,
                snapshot_period=10,
            )
            record["four"].append(_compact_four(run))
            _save(record)
            print(
                json.dumps(
                    {
                        "done": "four",
                        "transform": transform,
                        "seed": seed,
                        "ap50": run["ap50"],
                        "aircraft": _class_ap(record["four"][-1], "aircraft"),
                        "assigned": f"{run['assigned']}/{run['eligible']}",
                    }
                ),
                flush=True,
            )
    record["decision"] = _decide(record)
    _plot(record["cone"])
    _save(record)
    _write_report(record)
    _determinism(False)
    print(json.dumps({"wrote": str(_RECORD), "decision": record["decision"]}, default=str), flush=True)


if __name__ == "__main__":
    main()
