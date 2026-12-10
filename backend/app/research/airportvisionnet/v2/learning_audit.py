"""Supervision, matching, and feature audit for AirportVisionNet v0.2.

The baseline criterion is unchanged. Fixed assignments and a blind or frozen
encoder are diagnostic runs. They are not a new architecture.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.learning_audit
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.memorize import _NAMES, _build, _score
from app.research.airportvisionnet.v2.model import AirportVisionNetV2

_ROOT = Path(__file__).resolve().parents[5]
_RECORD = _ROOT / "docs" / "research" / "airportvisionnet-v0.2-learning-audit.json"
_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2"
_SEEDS = (4101, 4102, 4103)
_STEPS = 300
_LR = 1.0e-4


def _num(value: float | None) -> float | None:
    if value is None:
        return None
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _RECORD.parent.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _ordered_assignment(query_index: torch.Tensor, target_index: torch.Tensor, count: int) -> list[int]:
    ordered = [-1] * count
    for query, target in zip(query_index.tolist(), target_index.tolist(), strict=True):
        ordered[int(target)] = int(query)
    return ordered


def _pair_stats(roles: dict[str, torch.Tensor], target: dict[str, torch.Tensor], height: int, width: int) -> dict[str, float | int | None]:
    labels = target["labels"]
    assert isinstance(labels, torch.Tensor)
    if not roles["query_index"].numel():
        return {"classAccuracy": None, "meanTrainClassProb": None, "meanNoObject": None, "meanL1": None, "meanGiou": None, "meanIou": None}
    chosen = roles["query_index"]
    targets = roles["target_index"]
    probability = roles["log_probability"].detach().exp()
    chosen_labels = labels[targets]
    class_prob = probability[chosen, chosen_labels]
    predicted = probability[chosen, :-1].argmax(dim=-1)
    no_object = probability[chosen, -1]
    return {
        "classAccuracy": _num(float((predicted == chosen_labels).float().mean())),
        "meanTrainClassProb": _num(float(class_prob.mean())),
        "meanNoObject": _num(float(no_object.mean())),
        "matched": int(chosen.numel()),
    }


def _geometry(boxes: torch.Tensor, roles: dict[str, torch.Tensor], target: dict[str, torch.Tensor], height: int, width: int) -> dict[str, float | None]:
    if not roles["query_index"].numel():
        return {"meanL1": None, "meanGiou": None, "meanIou": None}
    chosen = boxes[roles["query_index"]]
    truth = roles["normalized"][roles["target_index"]]
    l1 = (chosen - truth).abs().sum(-1).mean()
    overlap = giou_loss(cxcywh_to_xyxy(chosen, 1, 1), cxcywh_to_xyxy(truth, 1, 1)).mean()
    pixels = cxcywh_to_xyxy(chosen, height, width)
    gt_pixels = target["boxes"][roles["target_index"]]
    assert isinstance(gt_pixels, torch.Tensor)
    iou = box_iou(pixels, gt_pixels).diag().mean()
    return {
        "meanL1": _num(float(l1.detach())),
        "meanGiouLoss": _num(float(overlap.detach())),
        "meanIou": _num(float(iou.detach())),
    }


def _inference_keep(logits: torch.Tensor) -> torch.Tensor:
    probability = torch.softmax(logits.float(), dim=-1)
    score, _class_index = probability[:, :-1].max(dim=-1)
    return (score >= 0.05) & (score >= probability[:, -1])


def _training_keep(log_probability: torch.Tensor) -> torch.Tensor:
    probability = log_probability.exp()
    score, _class_index = probability[:, :-1].max(dim=-1)
    return (score >= 0.05) & (score >= probability[:, -1])


def _audit_image(model: AirportVisionNetV2, image: torch.Tensor, target: dict[str, torch.Tensor]) -> dict[str, object]:
    model.train()
    images = image.unsqueeze(0) if image.ndim == 3 else image
    height, width = int(images.shape[-2]), int(images.shape[-1])
    outputs = model(images)
    logits = outputs["logits"][0].float()
    boxes = outputs["boxes"][0].float()
    roles = supervision_roles(logits, boxes, target, (height, width))
    labels = target["labels"]
    supervised = target["supervised"]
    assert isinstance(labels, torch.Tensor)
    assert isinstance(supervised, torch.Tensor)
    infer_keep = _inference_keep(logits)
    train_keep = _training_keep(roles["log_probability"])
    probability = torch.softmax(logits, dim=-1)
    train_probability = roles["log_probability"].exp()
    positive = roles["matched"]
    background = roles["background"]
    ignored = ~positive & roles["inside_ignore"]
    no_object = logits.shape[-1] - 1

    def _mean_prob(mask: torch.Tensor, table: torch.Tensor, column: int) -> float | None:
        if not bool(mask.any()):
            return None
        return _num(float(table[mask, column].detach().mean()))

    pos_nll = nn.functional.nll_loss(roles["log_probability"][roles["query_index"]], labels[roles["target_index"]], reduction="mean")
    if bool(background.any()):
        bg_nll = nn.functional.nll_loss(
            roles["log_probability"][background],
            torch.full((int(background.sum()),), no_object, dtype=torch.long, device=logits.device),
            reduction="mean",
        )
        bg_term = 0.1 * bg_nll
    else:
        bg_nll = logits.new_zeros(())
        bg_term = logits.new_zeros(())
    pos_grad = torch.autograd.grad(pos_nll, logits, retain_graph=True)[0]
    bg_grad = torch.autograd.grad(bg_term, logits, retain_graph=True)[0]
    pos_scale = float(pos_grad[positive].norm(dim=-1).mean()) if bool(positive.any()) else 0.0
    bg_scale = float(bg_grad[background].norm(dim=-1).mean()) if bool(background.any()) else 0.0
    bias = model.decoder.class_head.bias.detach()
    supervised_index = [index for index, flag in enumerate(supervised.tolist()) if flag]
    unsupervised_index = [index for index, flag in enumerate(supervised.tolist()) if not flag]
    geometry = _geometry(boxes, roles, target, height, width)
    classes = _pair_stats(roles, target, height, width)
    decoded = decode_queries({"logits": logits.unsqueeze(0), "boxes": boxes.unsqueeze(0)}, (height, width))[0]
    decoded_classes = sorted({int(row) for row in decoded[:, 5].tolist()}) if decoded.numel() else []
    unsupported = [index for index in decoded_classes if index not in supervised_index]
    return {
        "queries": int(logits.shape[0]),
        "eligible": int(labels.shape[0]),
        "positive": int(positive.sum()),
        "verifiedBackground": int(background.sum()),
        "ignoredRegion": int(ignored.sum()),
        "matchedAlsoBackground": int((positive & background).sum()),
        "positiveInsideIgnore": int((positive & roles["inside_ignore"]).sum()),
        "inferenceFiring": int(infer_keep.sum()),
        "trainingDistributionFiring": int(train_keep.sum()),
        "firingOutsideBackground": int((infer_keep & ~background).sum()),
        "backgroundFiringInference": int((infer_keep & background).sum()),
        "backgroundFiringTrainingDistribution": int((train_keep & background).sum()),
        "ignoredFiringInference": int((infer_keep & ignored).sum()),
        "decodedBoxes": int(decoded.shape[0]),
        "decodedClasses": decoded_classes,
        "unsupportedDecoded": unsupported,
        "meanInferenceNoObject": {
            "positive": _mean_prob(positive, probability, no_object),
            "background": _mean_prob(background, probability, no_object),
            "ignored": _mean_prob(ignored, probability, no_object),
        },
        "meanTrainingNoObject": {
            "positive": _mean_prob(positive, train_probability, no_object),
            "background": _mean_prob(background, train_probability, no_object),
            "ignored": _mean_prob(ignored, train_probability, no_object),
        },
        "classBias": {
            "supervisedMean": _num(float(bias[supervised_index].mean())) if supervised_index else None,
            "unsupervisedMean": _num(float(bias[unsupervised_index].mean())) if unsupervised_index else None,
            "noObject": _num(float(bias[-1])),
        },
        "logitGradientNorm": {
            "positiveMean": _num(pos_scale),
            "backgroundMean": _num(bg_scale),
            "positiveOverBackground": None if bg_scale == 0 else _num(pos_scale / bg_scale),
        },
        "positiveNll": _num(float(pos_nll.detach())),
        "backgroundNll": _num(float(bg_nll.detach())),
        "assignment": _ordered_assignment(roles["query_index"], roles["target_index"], int(labels.shape[0])),
        **classes,
        **geometry,
    }


def _load(name: str, seed: int, device: torch.device) -> AirportVisionNetV2:
    model = AirportVisionNetV2().to(device)
    load_checkpoint(_RUNS / f"{name}-seed-{seed}.pt", model)
    return model


def _silence_positions(model: AirportVisionNetV2):
    import app.research.airportvisionnet.v2.decoder as decoder_module

    original = decoder_module.sine_position
    weight = model.decoder.scale_embed.weight.data.clone()

    def zeros(height: int, width: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(1, dim, height, width, device=device, dtype=dtype)

    decoder_module.sine_position = zeros
    model.decoder.scale_embed.weight.data.zero_()

    def restore() -> None:
        decoder_module.sine_position = original
        model.decoder.scale_embed.weight.data.copy_(weight)

    return restore


def _box_delta(left: torch.Tensor, right: torch.Tensor) -> float:
    return _num(float((left - right).abs().mean())) or 0.0


def _flip_cx(boxes: torch.Tensor) -> torch.Tensor:
    flipped = boxes.clone()
    flipped[..., 0] = 1.0 - flipped[..., 0]
    return flipped


def _feature_probe(model: AirportVisionNetV2, image: torch.Tensor) -> dict[str, float]:
    model.eval()
    images = image.unsqueeze(0)
    with torch.no_grad():
        real = model(images)["boxes"]
        blank = model(torch.zeros_like(images))["boxes"]
        flipped = model(images.flip(-1))["boxes"]
        restore = _silence_positions(model)
        try:
            identity = model(torch.zeros_like(images))["boxes"]
        finally:
            restore()
    return {
        "blankVersusReal": _box_delta(blank, real),
        "flipRestoredVersusReal": _box_delta(_flip_cx(flipped), real),
        "flipRawVersusReal": _box_delta(flipped, real),
        "queryIdentityVersusReal": _box_delta(identity, real),
    }


def _train(
    name: str,
    seed: int,
    images: torch.Tensor,
    targets: list[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    assignment: str,
    parts: str,
    freeze_encoder: bool = False,
    blank_input: bool = False,
) -> dict[str, object]:
    model = _build(seed, device)
    if freeze_encoder:
        model.encoder.requires_grad_(False)
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=_LR, weight_decay=1.0e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    previous: list[list[int]] = []
    switches = 0
    observations = 0
    trace = []
    fixed = [torch.arange(int(target["labels"].shape[0]), device=device) for target in targets]
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        batch = torch.zeros_like(images) if blank_input else images
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(batch)
        loss, snapshot = _loss(outputs, targets, (height, width), assignment, parts, fixed)
        if not torch.isfinite(loss):
            trace.append({"step": step, "finite": False})
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if snapshot["ordered"]:
            observations += 1
            if previous:
                switches += sum(int(left != right) for left, right in zip(snapshot["ordered"][0], previous[0], strict=False))
            previous = snapshot["ordered"]
        if step % 40 == 0 or step == _STEPS - 1:
            row = {"step": step, "loss": _num(float(loss.detach())), "switches": switches, **snapshot["summary"]}
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, "step": step, "loss": row["loss"]}), flush=True)
    scored_images = images
    scores = _score(model, scored_images, targets)
    return {
        "name": name,
        "seed": seed,
        "assignment": assignment,
        "parts": parts,
        "freezeEncoder": freeze_encoder,
        "blankInput": blank_input,
        "finalLoss": trace[-1].get("loss") if trace else None,
        "switchCount": switches,
        "switchObservations": observations,
        "trace": trace,
        "scores": {key: scores[key] for key in ("ap50", "precisionAt50", "recallAt50", "meanMatchedIou", "smallAp50", "decodedBoxes", "decodedClassIndexes", "assignmentCoverage", "perClass")},
        "probe": _feature_probe(model, images[0]),
    }


def _loss(
    outputs: dict[str, torch.Tensor],
    targets: list[dict[str, torch.Tensor]],
    image_size: tuple[int, int],
    assignment: str,
    parts: str,
    fixed: list[torch.Tensor],
) -> tuple[torch.Tensor, dict[str, object]]:
    if assignment == "hungarian" and parts == "all":
        loss = set_criterion({"logits": outputs["logits"].float(), "boxes": outputs["boxes"].float()}, targets, image_size)
        roles = supervision_roles(outputs["logits"][0].float(), outputs["boxes"][0].float(), targets[0], image_size)
        labels = targets[0]["labels"]
        assert isinstance(labels, torch.Tensor)
        ordered = [_ordered_assignment(roles["query_index"], roles["target_index"], int(labels.shape[0]))]
        summary = _summary(outputs["logits"][0].float(), outputs["boxes"][0].float(), roles, targets[0], image_size)
        return loss.total, {"ordered": ordered, "summary": summary}
    total = outputs["boxes"].new_zeros(())
    summaries = []
    ordered = []
    for index, target in enumerate(targets):
        logits = outputs["logits"][index].float()
        boxes = outputs["boxes"][index].float()
        labels = target["labels"]
        assert isinstance(labels, torch.Tensor)
        if assignment == "fixed":
            query_index = fixed[index]
            target_index = torch.arange(int(labels.shape[0]), device=logits.device)
            matched = torch.zeros(logits.shape[0], dtype=torch.bool, device=logits.device)
            matched[query_index] = True
            roles = supervision_roles(logits, boxes, target, image_size)
            inside = roles["inside_ignore"]
            background = ~matched & ~inside
            log_probability = roles["log_probability"]
            normalized = roles["normalized"]
        else:
            roles = supervision_roles(logits, boxes, target, image_size)
            query_index = roles["query_index"]
            target_index = roles["target_index"]
            matched = roles["matched"]
            background = roles["background"]
            log_probability = roles["log_probability"]
            normalized = roles["normalized"]
        if "box" in parts and query_index.numel():
            chosen = boxes[query_index]
            truth = normalized[target_index]
            total = total + 5.0 * (chosen - truth).abs().sum(-1).mean()
            total = total + 2.0 * giou_loss(cxcywh_to_xyxy(chosen, 1, 1), cxcywh_to_xyxy(truth, 1, 1)).mean()
        if "class" in parts and query_index.numel():
            total = total + nn.functional.nll_loss(log_probability[query_index], labels[target_index], reduction="mean")
        if "background" in parts and bool(background.any()) and bool(target["supervised"].any()):
            no_object = logits.shape[-1] - 1
            destination = torch.full((int(background.sum()),), no_object, dtype=torch.long, device=logits.device)
            total = total + 0.1 * nn.functional.nll_loss(log_probability[background], destination, reduction="mean")
        ordered.append(_ordered_assignment(query_index, target_index, int(labels.shape[0])))
        summaries.append(_summary(logits, boxes, {**roles, "query_index": query_index, "target_index": target_index, "matched": matched, "background": background}, target, image_size))
    return total / max(len(targets), 1), {"ordered": ordered, "summary": summaries[0]}


def _summary(logits: torch.Tensor, boxes: torch.Tensor, roles: dict[str, torch.Tensor], target: dict[str, torch.Tensor], image_size: tuple[int, int]) -> dict[str, float | int | None]:
    height, width = image_size
    geometry = _geometry(boxes, roles, target, height, width)
    labels = target["labels"]
    assert isinstance(labels, torch.Tensor)
    if roles["query_index"].numel():
        probability = roles["log_probability"].detach().exp()
        chosen = probability[roles["query_index"], labels[roles["target_index"]]]
        no_object = probability[roles["query_index"], -1]
        class_prob = _num(float(chosen.mean()))
        no_object_prob = _num(float(no_object.mean()))
        accuracy = _num(float((probability[roles["query_index"], :-1].argmax(-1) == labels[roles["target_index"]]).float().mean()))
    else:
        class_prob = None
        no_object_prob = None
        accuracy = None
    return {
        "classAccuracy": accuracy,
        "meanTrainClassProb": class_prob,
        "meanNoObject": no_object_prob,
        "inferenceFiring": int(_inference_keep(logits).sum()),
        **geometry,
    }


def _counts(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict[str, torch.Tensor]]) -> dict[str, int]:
    from app.research.airportvisionnet.metrics import _class_pairs, _decisions

    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)
    true_positive = 0
    false_positive = 0
    for name_index, _name in enumerate(_NAMES):
        for rows, target in zip(decoded, targets, strict=True):
            prediction = {
                "boxes": rows[:, :4].detach().cpu() if rows.numel() else torch.zeros((0, 4)),
                "scores": rows[:, 4].detach().cpu() if rows.numel() else torch.zeros(0),
                "labels": rows[:, 5].detach().cpu().long() if rows.numel() else torch.zeros(0, dtype=torch.long),
            }
            truth = {
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
                "ignore": target["ignore_boxes"].detach().cpu(),
            }
            pairs, boxes = _class_pairs(prediction, truth, name_index)
            kept = _decisions(pairs, boxes, 0.5, "match-then-suppress")
            true_positive += sum(1 for flag, _score, _box, _index in kept if flag)
            false_positive += sum(1 for flag, _score, _box, _index in kept if not flag)
    ground_truth = sum(int(target["labels"].shape[0]) for target in targets)
    return {"tp": true_positive, "fp": false_positive, "fn": ground_truth - true_positive}


def correction() -> None:
    """One change: no-object loss is summed per matched object, not averaged over spare queries."""
    device = _device()
    image, cone = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    record = json.loads(_RECORD.read_text(encoding="utf-8")) if _RECORD.is_file() else {}
    runs = list(record.get("matchedBackground") or [])
    done = {(row["split"], int(row["seed"])) for row in runs}
    jobs = [("one-image", image.unsqueeze(0), [cone]), ("four-image", four_images, four_targets)]
    for split, images, targets in jobs:
        for seed in _SEEDS:
            if (split, seed) in done:
                continue
            print(json.dumps({"start": "matched-background", "split": split, "seed": seed}), flush=True)
            trained = _train_corrected(seed, images, targets, device)
            trained["split"] = split
            runs.append(trained)
            record["matchedBackground"] = runs
            _save(record)
            print(json.dumps({"done": split, "seed": seed, "ap50": trained["scores"]["ap50"], "boxes": trained["scores"]["decodedBoxes"]}), flush=True)
    record["matchedBackground"] = runs
    _save(record)


def _train_corrected(seed: int, images: torch.Tensor, targets: list[dict], device: torch.device) -> dict[str, object]:
    model = _build(seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=_LR, weight_decay=1.0e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    trace = []
    previous: list[int] | None = None
    switches = 0
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        loss = set_criterion(
            {"logits": outputs["logits"].float(), "boxes": outputs["boxes"].float()},
            targets,
            (height, width),
            background_norm="matched",
        )
        if not torch.isfinite(loss.total):
            trace.append({"step": step, "finite": False})
            break
        loss.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        roles = supervision_roles(outputs["logits"][0].float(), outputs["boxes"][0].float(), targets[0], (height, width))
        labels = targets[0]["labels"]
        assert isinstance(labels, torch.Tensor)
        ordered = _ordered_assignment(roles["query_index"], roles["target_index"], int(labels.shape[0]))
        if previous is not None:
            switches += sum(int(left != right) for left, right in zip(ordered, previous, strict=False))
        previous = ordered
        if step % 40 == 0 or step == _STEPS - 1:
            summary = _summary(outputs["logits"][0].float(), outputs["boxes"][0].float(), roles, targets[0], (height, width))
            trace.append({"step": step, "loss": _num(float(loss.total.detach())), "switches": switches, **summary})
            print(json.dumps({"train": "matched-background", "seed": seed, "step": step, "loss": trace[-1]["loss"]}), flush=True)
    scores = _score(model, images, targets)
    return {
        "seed": seed,
        "backgroundNorm": "matched",
        "finalLoss": trace[-1].get("loss") if trace else None,
        "switchCount": switches,
        "trace": trace,
        "scores": {key: scores[key] for key in ("ap50", "precisionAt50", "recallAt50", "meanMatchedIou", "smallAp50", "decodedBoxes", "decodedClassIndexes", "assignmentCoverage", "perClass", "groundTruth")},
        "counts": _counts(model, images, targets),
        "probe": _feature_probe(model, images[0]),
        "audit": _audit_image(model, images[0], targets[0]),
    }


def main() -> None:
    device = _device()
    image, cone = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    record: dict[str, object] = {"steps": _STEPS, "learningRate": _LR}
    print(json.dumps({"phase": "audit"}), flush=True)
    audits = []
    for seed in _SEEDS:
        model = _load("one-image", seed, device)
        row = _audit_image(model, image, cone)
        row["seed"] = seed
        row["split"] = "one-image"
        row["features"] = _feature_probe(model, image)
        audits.append(row)
        print(json.dumps({"audit": seed, "firing": row["inferenceFiring"], "trainFiring": row["trainingDistributionFiring"], "iou": row["meanIou"]}), flush=True)
    four_model = _load("four-image", 4101, device)
    four_rows = []
    for index, target in enumerate(four_targets):
        four_rows.append(_audit_image(four_model, four_images[index], target))
    record["checkpointAudit"] = audits
    record["fourImageSeed4101"] = four_rows
    _save(record)

    print(json.dumps({"phase": "trace"}), flush=True)
    traces = []
    for seed in _SEEDS:
        traces.append(_train(f"trace-{seed}", seed, image.unsqueeze(0), [cone], device, assignment="hungarian", parts="all"))
        record["traces"] = traces
        _save(record)
    print(json.dumps({"phase": "fixed"}), flush=True)
    fixed = []
    for parts, label in (("box", "fixed-box"), ("class-background", "fixed-class"), ("box-class-background", "fixed-joint")):
        fixed.append(_train(label, 4101, image.unsqueeze(0), [cone], device, assignment="fixed", parts=parts))
        record["fixed"] = fixed
        _save(record)
    print(json.dumps({"phase": "features"}), flush=True)
    record["frozenEncoder"] = _train("frozen-encoder", 4101, image.unsqueeze(0), [cone], device, assignment="hungarian", parts="all", freeze_encoder=True)
    _save(record)
    record["blankInput"] = _train("blank-input", 4101, image.unsqueeze(0), [cone], device, assignment="hungarian", parts="all", blank_input=True)
    _save(record)
    print(json.dumps({"phase": "done"}), flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "correction":
        correction()
    else:
        main()
