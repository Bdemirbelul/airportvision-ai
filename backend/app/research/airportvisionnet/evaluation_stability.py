"""Evaluation-order audit and matched one-image and four-image repetitions.

The archived geometry and assignment JSON files are not rewritten. Checkpoints
and overlays go under the gitignored sanity run directory. Inference does not
receive quarantine boxes.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.four_image_sanity import (
    _NAMES,
    _coverage,
    _measure,
    _overlay,
    _paint,
    select_images,
)
from app.research.airportvisionnet.geometry_recovery import _center_coverage
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.metrics import box_iou, center_inside, summarize_detections
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _images_with
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION

_DOCS = Path(__file__).resolve().parents[4] / "docs" / "research"
_RUNS = Path(__file__).resolve().parents[3] / "data" / "external" / "runs" / "sanity"
_CONE = CANONICAL_TO_DETECTION[25]
_STEPS = 160


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _determinism(enabled: bool) -> None:
    torch.use_deterministic_algorithms(enabled)
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled


def _fresh(device: torch.device) -> AirportVisionNet:
    torch.manual_seed(4101)
    return AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).to(device)


def _cone_sample(device: torch.device) -> tuple[torch.Tensor, dict]:
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    image, target = prepare_detection(_images_with(train, 25, 1)[0], 320, device)
    mask = torch.zeros_like(target["supervised"])
    mask[_CONE] = True
    target["supervised"] = mask
    return image, target


def _four_samples(device: torch.device) -> tuple[list[tuple[torch.Tensor, dict]], list[dict]]:
    selected = select_images(development_samples(load_manifest(), "train", representatives_only=True))
    prepared = [prepare_detection(row["sample"], 320, device) for row in selected]
    return prepared, [row["description"] for row in selected]


def _geometry(target: dict) -> dict[str, object]:
    boxes = target["boxes"].detach().cpu()
    ignore = target["ignore_boxes"].detach().cpu()
    inside = center_inside(boxes, ignore) if boxes.numel() else torch.zeros(0, dtype=torch.bool)
    best = []
    if boxes.numel() and ignore.numel():
        best = [float(value) for value in box_iou(boxes, ignore).max(dim=1).values]
    return {
        "groundTruth": int(boxes.shape[0]),
        "ignoreRegions": int(ignore.shape[0]),
        "groundTruthCentersInsideIgnore": int(inside.sum()),
        "maxIouWithIgnore": best,
    }


def _pack(decoded: torch.Tensor) -> dict[str, torch.Tensor]:
    if decoded.numel() == 0:
        return {
            "boxes": torch.zeros((0, 4)),
            "scores": torch.zeros(0),
            "labels": torch.zeros(0, dtype=torch.long),
        }
    return {
        "boxes": decoded[:, :4].detach().cpu(),
        "scores": decoded[:, 4].detach().cpu(),
        "labels": decoded[:, 5].detach().cpu().long(),
    }


def _truth(target: dict, ignore: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    return {
        "boxes": target["boxes"].detach().cpu(),
        "labels": target["labels"].detach().cpu(),
        "ignore": target["ignore_boxes"].detach().cpu() if ignore is None else ignore,
    }


def _score(decoded: torch.Tensor, target: dict) -> dict[str, object]:
    prediction = [_pack(decoded)]
    real = [_truth(target)]
    empty = [_truth(target, torch.zeros((0, 4)))]
    corrected = summarize_detections(prediction, real, _NAMES, ignore_policy="match-then-suppress")
    legacy = summarize_detections(prediction, real, _NAMES, ignore_policy="suppress-before-match")
    opened = summarize_detections(prediction, empty, _NAMES, ignore_policy="match-then-suppress")
    return {"corrected": _public(corrected), "legacySuppressBeforeMatch": _public(legacy), "emptyIgnore": _public(opened)}


def _public(summary: dict[str, object]) -> dict[str, object]:
    present = {
        name: values
        for name, values in summary["perClass"].items()
        if isinstance(values, dict) and values.get("groundTruth")
    }
    return {
        "ap50": summary["ap50"],
        "precisionAt50": summary["precisionAt50"],
        "recallAt50": summary["recallAt50"],
        "groundTruth": summary["groundTruth"],
        "meanMatchedIou": summary["meanMatchedIou"],
        "perClass": present,
    }


def _diagnose(decoded: torch.Tensor, target: dict) -> list[dict[str, object]]:
    if decoded.numel() == 0:
        return []
    boxes = decoded[:, :4].detach().cpu()
    ignore = target["ignore_boxes"].detach().cpu()
    ground_truth = target["boxes"].detach().cpu()
    labels = target["labels"].detach().cpu()
    inside = center_inside(boxes, ignore)
    rows = []
    for index in range(boxes.shape[0]):
        label = int(decoded[index, 5])
        same = ground_truth[labels == label]
        overlap = float(box_iou(boxes[index : index + 1], same).max()) if same.numel() else 0.0
        rows.append(
            {
                "score": float(decoded[index, 4]),
                "classIndex": label,
                "className": _NAMES[label],
                "centerInIgnore": bool(inside[index]),
                "bestSameClassIou": overlap,
            }
        )
    return rows


def _grad_groups(model: AirportVisionNet) -> dict[str, float]:
    groups = {"box": 0.0, "objectness": 0.0, "logits": 0.0, "backbone": 0.0}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        value = float(parameter.grad.detach().abs().sum())
        if ".box." in name:
            groups["box"] += value
        elif "objectness" in name:
            groups["objectness"] += value
        elif "logits" in name:
            groups["logits"] += value
        else:
            groups["backbone"] += value
    return groups


def _prior_probe(state: dict, image: torch.Tensor, target: dict, device: torch.device) -> dict[str, object]:
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).to(device)
    model.load_state_dict(state)
    model.train()
    loss = airportvision_loss(
        model(image.unsqueeze(0)),
        [target],
        objectness_tail=0.0,
        ignore_objectness_prior=10.0,
        center_assignment="greedy",
    )
    assert loss.main is not None and loss.auxiliary is not None
    loss.main.backward(retain_graph=True)
    after_main = _grad_groups(model)
    loss.auxiliary.backward()
    after_prior = _grad_groups(model)
    biases = {
        name: float(parameter.detach().mean())
        for name, parameter in model.named_parameters()
        if name.endswith("objectness.bias") or name.endswith("box.bias")
    }
    return {"afterMain": after_main, "afterPrior": after_prior, "biasMeanBeforeStep": biases}


def _train(
    state: dict,
    images: torch.Tensor,
    targets: list[dict],
    device: torch.device,
    prior: float,
    assignment: str,
    deterministic: bool,
) -> tuple[AirportVisionNet, list[dict[str, float]]]:
    _determinism(deterministic)
    torch.manual_seed(4101)
    if device.type == "cuda" and deterministic:
        torch.cuda.manual_seed_all(4101)
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).to(device)
    model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    trace = []
    for _step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = airportvision_loss(
            model(images),
            targets,
            objectness_tail=0.0,
            ignore_objectness_prior=prior,
            ignore_prior_form="logit",
            center_assignment=assignment,
        )
        assert loss.main is not None and loss.auxiliary is not None
        loss.main.backward(retain_graph=prior > 0)
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if prior > 0:
            loss.auxiliary.backward()
        optimizer.step()
        trace.append(
            {
                "total": float(loss.total.detach()),
                "classification": float(loss.classification.detach()),
                "localization": float(loss.localization.detach()),
                "objectness": float(loss.objectness.detach()),
                "auxiliary": float(loss.auxiliary.detach()),
                "preclipNorm": norm,
            }
        )
    return model, trace


def _save(model: AirportVisionNet, name: str) -> str:
    path = _RUNS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return str(path.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")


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


def _cone_run(state: dict, image: torch.Tensor, target: dict, device: torch.device, tag: str, prior: float, deterministic: bool) -> dict[str, object]:
    model, trace = _train(state, image.unsqueeze(0), [target], device, prior, "greedy", deterministic)
    from app.research.airportvisionnet.geometry_recovery import _measure as cone_measure

    measured = cone_measure(model, image, target, device)
    decoded = measured.pop("decoded")
    measured.pop("timingOrigin", None)
    scored = _score(decoded, target)
    overlay = _RUNS / f"evaluation-stability-cone-{tag}.jpg"
    _overlay(image, target, decoded, overlay)
    return {
        "tag": tag,
        "deterministic": deterministic,
        "prior": prior,
        "assignment": "greedy",
        "seed": 4101,
        "steps": _STEPS,
        "scoreThreshold": 0.05,
        "trace": trace,
        "cellIou": measured["meanCellIou"],
        "positiveCells": measured["positiveCells"],
        "decodedBoxes": measured["decodedBoxes"],
        "decodedClassIndexes": measured["decodedClassIndexes"],
        "decodedInsideIgnore": measured["decodedInsideIgnore"],
        "ignoredObjectnessMean": measured["ignoredObjectnessMean"],
        "ignoredObjectnessMax": measured["ignoredObjectnessMax"],
        "finalLoss": trace[-1]["total"],
        "initialLoss": trace[0]["total"],
        "scores": scored,
        "counts": _counts(scored["corrected"]),
        "predictions": _diagnose(decoded, target),
        "overlay": str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/"),
        "checkpoint": _save(model, f"evaluation-stability-cone-{tag}.pt"),
    }


def _four_run(state: dict, prepared: list[tuple[torch.Tensor, dict]], descriptions: list[dict], device: torch.device, tag: str, deterministic: bool) -> dict[str, object]:
    images = torch.stack([image for image, _target in prepared])
    targets = [target for _image, target in prepared]
    model, trace = _train(state, images, targets, device, 10.0, "global", deterministic)
    measured = _measure(model, prepared, device, "global", 0.5, 1)
    coverage = []
    predictions = []
    truths = []
    for description, (image, target), image_row in zip(descriptions, prepared, measured["perImage"], strict=True):
        decoded = image_row["decoded"]
        overlay = _RUNS / f"evaluation-stability-four-{tag}-{image_row['index']}.jpg"
        _overlay(image, target, decoded, overlay)
        marked = overlay.with_name(overlay.stem + "-assignment.jpg")
        _paint(image, target, decoded, marked, "global", 0.5, 1)
        image_row["overlay"] = str(overlay.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")
        image_row["assignmentOverlay"] = str(marked.relative_to(Path(__file__).resolve().parents[4])).replace("\\", "/")
        predictions.append(_pack(decoded))
        truths.append(_truth(target))
        row = _coverage(target, device, "global", 0.5, 1)
        row["sha256"] = description["sha256"]
        coverage.append(row)
    corrected = summarize_detections(predictions, truths, _NAMES, ignore_policy="match-then-suppress")
    legacy = summarize_detections(predictions, truths, _NAMES, ignore_policy="suppress-before-match")
    empty = [_truth(target, torch.zeros((0, 4))) for _image, target in prepared]
    opened = summarize_detections(predictions, empty, _NAMES, ignore_policy="match-then-suppress")
    for image_row in measured["perImage"]:
        image_row.pop("decoded", None)
    return {
        "tag": tag,
        "deterministic": deterministic,
        "prior": 10.0,
        "assignment": "global",
        "predictionSlots": 1,
        "centerOffsetLimit": 0.5,
        "seed": 4101,
        "steps": _STEPS,
        "scoreThreshold": 0.05,
        "trace": trace,
        "cellIou": measured["meanCellIou"],
        "positiveCells": measured["positiveCells"],
        "classificationAccuracy": measured["classificationAccuracy"],
        "ignoredObjectnessMean": measured["ignoredObjectnessMean"],
        "ignoredObjectnessMax": measured["ignoredObjectnessMax"],
        "ignoredCellsAboveDecodeGate": measured["ignoredCellsAboveDecodeGate"],
        "finalLoss": trace[-1]["total"],
        "initialLoss": trace[0]["total"],
        "coverage": coverage,
        "assigned": sum(int(row["boxesSupervised"]) for row in coverage),
        "eligible": sum(int(row["boxes"]) for row in coverage),
        "scores": {
            "corrected": _public(corrected),
            "legacySuppressBeforeMatch": _public(legacy),
            "emptyIgnore": _public(opened),
        },
        "counts": _counts(_public(corrected)),
        "perImage": measured["perImage"],
        "checkpoint": _save(model, f"evaluation-stability-four-{tag}.pt"),
    }


def _same_trace(left: list[dict[str, float]], right: list[dict[str, float]]) -> bool:
    return all(
        all(abs(step[key] - other[key]) <= 1e-6 for key in step)
        for step, other in zip(left, right, strict=True)
    )


def main() -> None:
    device = _device()
    image, target = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    cone_init = _fresh(device).state_dict()
    four_init = _fresh(device).state_dict()
    geometry = _geometry(target)
    coverage = _center_coverage(target, device, True)
    probe = _prior_probe(cone_init, image, target, device)
    cone_runs = [
        _cone_run(cone_init, image, target, device, "deterministic-a", 10.0, True),
        _cone_run(cone_init, image, target, device, "deterministic-b", 10.0, True),
        _cone_run(cone_init, image, target, device, "stochastic", 10.0, False),
        _cone_run(cone_init, image, target, device, "deterministic-prior-0", 0.0, True),
    ]
    four_runs = [
        _four_run(four_init, prepared, descriptions, device, "deterministic-a", True),
        _four_run(four_init, prepared, descriptions, device, "deterministic-b", True),
        _four_run(four_init, prepared, descriptions, device, "stochastic", False),
    ]
    _determinism(False)
    record = {
        "frozenTestUsed": False,
        "threshold": 0.05,
        "steps": _STEPS,
        "seed": 4101,
        "augmentation": False,
        "learningRateSchedule": "constant-0.001",
        "optimizer": "AdamW",
        "weightDecay": 0.01,
        "gradientClip": 1.0,
        "coneGeometry": geometry,
        "coneAssignment": coverage,
        "priorProbe": probe,
        "coneRuns": cone_runs,
        "fourImageRuns": four_runs,
        "coneDeterministicTracesMatch": _same_trace(cone_runs[0]["trace"], cone_runs[1]["trace"]),
        "fourDeterministicTracesMatch": _same_trace(four_runs[0]["trace"], four_runs[1]["trace"]),
    }
    init_model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center")).to(device)
    init_model.load_state_dict(cone_init)
    record["coneInitCheckpoint"] = _save(init_model, "evaluation-stability-cone-init.pt")
    init_model.load_state_dict(four_init)
    record["fourInitCheckpoint"] = _save(init_model, "evaluation-stability-four-init.pt")
    path = _DOCS / "evaluation-stability.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wrote": str(path),
                "coneMatch": record["coneDeterministicTracesMatch"],
                "fourMatch": record["fourDeterministicTracesMatch"],
                "coneAp": [run["scores"]["corrected"]["ap50"] for run in cone_runs],
                "coneIou": [run["cellIou"] for run in cone_runs],
                "fourAp": [run["scores"]["corrected"]["ap50"] for run in four_runs],
                "fourAssigned": [run["assigned"] for run in four_runs],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
