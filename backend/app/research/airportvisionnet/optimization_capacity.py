"""Optimization trace and the extra-slot loss comparison.

The archived evaluation JSON is not rewritten. Single-slot training stays the
reference. An extra slot supervises only its positive cell unless
``extra_slot_negatives`` is set.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import _level_boxes, decode_detections
from app.research.airportvisionnet.evaluation_stability import _cone_sample, _determinism, _device, _four_samples, _score
from app.research.airportvisionnet.four_image_sanity import _NAMES, _coverage, _measure, _overlay, _paint
from app.research.airportvisionnet.geometry_recovery import _measure as cone_measure
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.targets import assign_level

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_RUNS = Path(__file__).resolve().parents[3] / "data" / "external" / "runs" / "sanity"
_STEPS = 160


def _model(device: torch.device, slots: int = 1) -> AirportVisionNet:
    return AirportVisionNet(
        AirportVisionNetConfig(box_encoding="center", prediction_slots=slots)
    ).to(device)


def _grad_groups(model: AirportVisionNet) -> dict[str, float]:
    groups = {"box": 0.0, "objectness": 0.0, "logits": 0.0, "backbone": 0.0}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = float(parameter.grad.detach().norm())
        if ".box." in name:
            groups["box"] += value
        elif "objectness" in name:
            groups["objectness"] += value
        elif "logits" in name:
            groups["logits"] += value
        else:
            groups["backbone"] += value
    return groups


def _cone_detail(model: AirportVisionNet, image: torch.Tensor, target: dict, device: torch.device) -> dict[str, object]:
    model.eval()
    boxes = target["boxes"].detach()
    count = int(boxes.shape[0])
    cell = [None] * count
    with torch.no_grad():
        outputs = model(image.unsqueeze(0))
        for level, stride in zip(outputs["detection"], outputs["strides"], strict=True):
            assigned = assign_level(
                int(level["box"].shape[-2]),
                int(level["box"].shape[-1]),
                int(stride),
                target["boxes"],
                target["labels"],
                target["ignore_boxes"],
                target["supervised"],
                device,
                "center",
                True,
            )
            positive = assigned.class_index >= 0
            if not bool(positive.any()):
                continue
            predicted = _level_boxes(level["box"], int(stride), "center")[0].permute(1, 2, 0)
            height, width = positive.shape
            ys = (torch.arange(height, device=device) + 0.5) * int(stride)
            xs = (torch.arange(width, device=device) + 0.5) * int(stride)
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
            chosen = restored[positive]
            values = box_iou(predicted[positive], chosen).diag()
            owners = box_iou(chosen, boxes).argmax(dim=1)
            for value, owner in zip(values, owners, strict=True):
                cell[int(owner)] = float(value)
        decoded = decode_detections(outputs, score_threshold=0.05, max_candidates=1000)[0].detach()
        decoded_iou = [0.0] * count
        if decoded.numel():
            overlap = box_iou(decoded[:, :4], boxes)
            for index in range(count):
                decoded_iou[index] = float(overlap[:, index].max())
    sizes = [
        [float(box[2] - box[0]), float(box[3] - box[1])]
        for box in boxes.detach().cpu()
    ]
    return {"cellIou": cell, "decodedIou": decoded_iou, "size": sizes}


def _train_cone(
    state: dict[str, torch.Tensor],
    image: torch.Tensor,
    target: dict,
    device: torch.device,
    tag: str,
    *,
    box_l1: float,
    clip: float,
    deterministic: bool,
    seed: int,
) -> dict[str, object]:
    _determinism(deterministic)
    torch.manual_seed(seed)
    if device.type == "cuda" and deterministic:
        torch.cuda.manual_seed_all(seed)
    model = _model(device)
    model.load_state_dict({key: value.to(device) for key, value in state.items()})
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trace = []
    objects = []
    fractions = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(
            model(image.unsqueeze(0)),
            [target],
            objectness_tail=0.0,
            ignore_objectness_prior=10.0,
            center_assignment="greedy",
            box_l1=box_l1,
        )
        assert loss.main is not None and loss.auxiliary is not None
        loss.main.backward(retain_graph=True)
        groups = _grad_groups(model)
        total = sum(groups.values()) or 1.0
        if step in {0, 40, 80, 120, 159}:
            fractions.append({"step": step, **groups, "shareBox": groups["box"] / total})
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
        loss.auxiliary.backward()
        optimizer.step()
        row = {
            "total": float(loss.total.detach()),
            "classification": float(loss.classification.detach()),
            "localization": float(loss.localization.detach()),
            "objectness": float(loss.objectness.detach()),
            "preclipNorm": norm,
        }
        trace.append(row)
        if step % 20 == 19 or step == 0:
            detail = _cone_detail(model, image, target, device)
            detail["step"] = step + 1
            objects.append(detail)
    measured = cone_measure(model, image, target, device)
    decoded = measured.pop("decoded")
    measured.pop("timingOrigin", None)
    scored = _score(decoded, target)
    overlay = _RUNS / f"optimization-capacity-cone-{tag}.jpg"
    _overlay(image, target, decoded, overlay)
    path = _RUNS / f"optimization-capacity-cone-{tag}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "boxL1": box_l1, "clip": clip, "seed": seed, "deterministic": deterministic}, path)
    cell = measured["meanCellIou"]
    ap50 = scored["corrected"]["ap50"]
    passed = bool(
        measured["positiveCells"] == 4
        and measured["decodedClassIndexes"] in ([], [8])
        and measured["decodedBoxes"] <= 8
        and ap50 is not None
        and float(ap50) >= 0.75
        and cell is not None
        and float(cell) >= 0.75
    )
    return {
        "tag": tag,
        "seed": seed,
        "deterministic": deterministic,
        "boxL1": box_l1,
        "clip": clip,
        "prior": 10.0,
        "cellIou": cell,
        "positiveCells": measured["positiveCells"],
        "decodedBoxes": measured["decodedBoxes"],
        "decodedClassIndexes": measured["decodedClassIndexes"],
        "scores": scored,
        "objects": objects,
        "gradShare": fractions,
        "initialLoss": trace[0]["total"],
        "finalLoss": trace[-1]["total"],
        "trace": trace,
        "coneGate": "PASS" if passed else "FAIL",
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "latencyMs": measured["latencyMs"],
        "overlay": str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
        "checkpoint": str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
    }


def _train_four(
    device: torch.device,
    prepared: list[tuple[torch.Tensor, dict]],
    descriptions: list[dict],
    tag: str,
    *,
    slots: int,
    box_l1: float,
    clip: float,
    extra_slot_negatives: bool,
    seed: int,
) -> dict[str, object]:
    _determinism(True)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    model = _model(device, slots)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    images = torch.stack([image for image, _target in prepared])
    targets = [target for _image, target in prepared]
    losses = []
    for _step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(
            model(images),
            targets,
            objectness_tail=0.0,
            ignore_objectness_prior=10.0,
            center_assignment="global",
            box_l1=box_l1,
            extra_slot_negatives=extra_slot_negatives,
        )
        assert loss.main is not None and loss.auxiliary is not None
        loss.main.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        loss.auxiliary.backward()
        optimizer.step()
        losses.append(float(loss.total.detach()))
    measured = _measure(model, prepared, device, "global", 0.5, slots)
    coverage = []
    predictions = []
    truths = []
    for description, (image, target), image_row in zip(descriptions, prepared, measured["perImage"], strict=True):
        decoded = image_row.pop("decoded")
        overlay = _RUNS / f"optimization-capacity-four-{tag}-{image_row['index']}.jpg"
        _overlay(image, target, decoded, overlay)
        marked = overlay.with_name(overlay.stem + "-assignment.jpg")
        _paint(image, target, decoded, marked, "global", 0.5, slots)
        image_row["overlay"] = str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")
        image_row["assignmentOverlay"] = str(marked.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")
        predictions.append(
            {
                "boxes": decoded[:, :4].detach().cpu() if decoded.numel() else torch.zeros((0, 4)),
                "scores": decoded[:, 4].detach().cpu() if decoded.numel() else torch.zeros(0),
                "labels": decoded[:, 5].detach().cpu().long() if decoded.numel() else torch.zeros(0, dtype=torch.long),
            }
        )
        truths.append(
            {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
                "ignore": target["ignore_boxes"].detach().cpu(),
            }
        )
        row = _coverage(target, device, "global", 0.5, slots)
        row["sha256"] = description["sha256"]
        coverage.append(row)
    from app.research.airportvisionnet.metrics import summarize_detections

    corrected = summarize_detections(predictions, truths, _NAMES)
    path = _RUNS / f"optimization-capacity-four-{tag}.pt"
    torch.save(
        {
            "state": model.state_dict(),
            "slots": slots,
            "boxL1": box_l1,
            "clip": clip,
            "extraSlotNegatives": extra_slot_negatives,
            "seed": seed,
        },
        path,
    )
    model.eval()
    with torch.no_grad():
        sample = prepared[0][0].unsqueeze(0)
        decode_detections(model(sample), score_threshold=0.05, max_candidates=1000)
        started = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        ended = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        if started is not None and ended is not None:
            started.record()
            for _ in range(20):
                decode_detections(model(sample), score_threshold=0.05, max_candidates=1000)
            ended.record()
            torch.cuda.synchronize()
            latency_ms = float(started.elapsed_time(ended) / 20.0)
        else:
            latency_ms = 0.0
    present = {
        name: values
        for name, values in corrected["perClass"].items()
        if isinstance(values, dict) and values.get("groundTruth")
    }
    return {
        "tag": tag,
        "seed": seed,
        "slots": slots,
        "boxL1": box_l1,
        "clip": clip,
        "extraSlotNegatives": extra_slot_negatives,
        "parameters": model.parameter_count(),
        "assigned": sum(int(row["boxesSupervised"]) for row in coverage),
        "eligible": sum(int(row["boxes"]) for row in coverage),
        "unmatched": [row["unmatched"] for row in coverage],
        "cellIou": measured["meanCellIou"],
        "positiveCells": measured["positiveCells"],
        "classificationAccuracy": measured["classificationAccuracy"],
        "ignoredObjectnessMean": measured["ignoredObjectnessMean"],
        "ignoredObjectnessMax": measured["ignoredObjectnessMax"],
        "ignoredCellsAboveDecodeGate": measured["ignoredCellsAboveDecodeGate"],
        "ap50": corrected["ap50"],
        "precisionAt50": corrected["precisionAt50"],
        "recallAt50": corrected["recallAt50"],
        "groundTruth": corrected["groundTruth"],
        "perClass": present,
        "initialLoss": losses[0],
        "finalLoss": losses[-1],
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "latencyMs": latency_ms,
        "coverage": coverage,
        "perImage": measured["perImage"],
        "checkpoint": str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
    }


def _counts(summary: dict[str, object]) -> dict[str, int]:
    ground_truth = int(summary["groundTruth"])
    recall = summary["recallAt50"]
    precision = summary["precisionAt50"]
    true_positive = 0 if recall is None else int(round(float(recall) * ground_truth))
    if precision is None or float(precision) == 0.0:
        false_positive = 0
    else:
        false_positive = int(round(true_positive * (1.0 - float(precision)) / float(precision)))
    return {
        "truePositives": true_positive,
        "falsePositives": false_positive,
        "falseNegatives": ground_truth - true_positive,
    }


def _plot(cone_runs: list[dict[str, object]]) -> str | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    figure, axis = plt.subplots(figsize=(7.2, 4.2))
    for run in cone_runs:
        steps = [int(row["step"]) for row in run["objects"]]
        mean_iou = []
        for row in run["objects"]:
            values = [float(value) for value in row["cellIou"] if value is not None]
            mean_iou.append(sum(values) / len(values) if values else 0.0)
        axis.plot(steps, mean_iou, label=str(run["tag"]))
    axis.axhline(0.75, color="black", linewidth=0.8, linestyle="--")
    axis.set_xlabel("step")
    axis.set_ylabel("mean positive-cell IoU")
    axis.set_ylim(0.0, 1.0)
    axis.legend()
    figure.tight_layout()
    path = _DOCS / "optimization-capacity-cone-iou.png"
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")


def main() -> None:
    device = _device()
    image, target = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    init_path = _RUNS / "evaluation-stability-cone-init.pt"
    holder = _model(device)
    if init_path.is_file():
        holder.load_state_dict(torch.load(init_path, map_location=device, weights_only=True))
    else:
        torch.manual_seed(4101)
        holder = _model(device)
    state = {key: value.detach().cpu().clone() for key, value in holder.state_dict().items()}
    cone_runs = [
        _train_cone(state, image, target, device, "baseline", box_l1=0.0, clip=1.0, deterministic=True, seed=4101),
        _train_cone(state, image, target, device, "l1-4", box_l1=4.0, clip=1.0, deterministic=True, seed=4101),
        _train_cone(state, image, target, device, "clip-10", box_l1=0.0, clip=10.0, deterministic=True, seed=4101),
    ]
    winners = [run for run in cone_runs if run["coneGate"] == "PASS"]
    winner = max(winners, key=lambda run: float(run["cellIou"] or 0.0)) if winners else None
    repeats: list[dict[str, object]] = []
    four_runs: list[dict[str, object]] = []
    if winner is not None and winner["tag"] != "baseline":
        repeats.append(
            _train_cone(
                state,
                image,
                target,
                device,
                f"{winner['tag']}-stochastic",
                box_l1=float(winner["boxL1"]),
                clip=float(winner["clip"]),
                deterministic=False,
                seed=4101,
            )
        )
        torch.manual_seed(4102)
        other = {key: value.detach().cpu().clone() for key, value in _model(device).state_dict().items()}
        repeats.append(
            _train_cone(
                other,
                image,
                target,
                device,
                f"{winner['tag']}-seed-4102",
                box_l1=float(winner["boxL1"]),
                clip=float(winner["clip"]),
                deterministic=True,
                seed=4102,
            )
        )
        four_runs.append(
            _train_four(
                device,
                prepared,
                descriptions,
                f"single-{winner['tag']}",
                slots=1,
                box_l1=float(winner["boxL1"]),
                clip=float(winner["clip"]),
                extra_slot_negatives=False,
                seed=4101,
            )
        )
    four_runs.append(
        _train_four(
            device,
            prepared,
            descriptions,
            "slots2-positive-only",
            slots=2,
            box_l1=0.0,
            clip=1.0,
            extra_slot_negatives=False,
            seed=4101,
        )
    )
    four_runs.append(
        _train_four(
            device,
            prepared,
            descriptions,
            "slots2-full-negatives",
            slots=2,
            box_l1=0.0,
            clip=1.0,
            extra_slot_negatives=True,
            seed=4101,
        )
    )
    for run in four_runs:
        run["counts"] = _counts(run)
    plot = _plot(cone_runs + repeats)
    _determinism(False)
    record = {
        "frozenTestUsed": False,
        "threshold": 0.05,
        "steps": _STEPS,
        "referenceFourImageAp50": 0.9112770642389316,
        "coneRuns": cone_runs,
        "coneRepeats": repeats,
        "fourImageRuns": four_runs,
        "plot": plot,
    }
    path = _DOCS / "optimization-capacity.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(path),
                "cone": [
                    {"tag": run["tag"], "gate": run["coneGate"], "ap": run["scores"]["corrected"]["ap50"], "iou": run["cellIou"]}
                    for run in cone_runs + repeats
                ],
                "four": [
                    {"tag": run["tag"], "assigned": run["assigned"], "ap": run["ap50"], "aircraft": run["perClass"].get("aircraft", {}).get("ap50")}
                    for run in four_runs
                ],
            }
        ),
        flush=True,
    )


def follow_clip() -> None:
    device = _device()
    image, target = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    torch.manual_seed(4102)
    other = {key: value.detach().cpu().clone() for key, value in _model(device).state_dict().items()}
    added = [
        _train_cone(other, image, target, device, "clip-10-seed-4102", box_l1=0.0, clip=10.0, deterministic=True, seed=4102),
    ]
    four = _train_four(
        device,
        prepared,
        descriptions,
        "single-clip-10",
        slots=1,
        box_l1=0.0,
        clip=10.0,
        extra_slot_negatives=False,
        seed=4101,
    )
    four["counts"] = _counts(four)
    path = _DOCS / "optimization-capacity.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["coneRepeats"] = list(record.get("coneRepeats", [])) + added
    record["fourImageRuns"] = list(record.get("fourImageRuns", [])) + [four]
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cone": added[0]["coneGate"], "ap": added[0]["scores"]["corrected"]["ap50"], "iou": added[0]["cellIou"], "fourAp": four["ap50"], "aircraft": four["perClass"].get("aircraft", {}).get("ap50"), "assigned": four["assigned"]}), flush=True)


if __name__ == "__main__":
    import sys

    if "clip-follow" in sys.argv:
        follow_clip()
    else:
        main()
