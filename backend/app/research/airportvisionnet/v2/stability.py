"""Detection-stability ablations for AirportVisionNet v0.2.1.

The box center stays the attention-weighted coordinate. This module adds one
training term: matched queries are asked to match a Gaussian attention target,
because the box loss only constrains the centroid. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.stability
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import torch
from torch.nn import functional as F

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.four_image_sanity import select_images
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.records import development_samples, load_manifest
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.checkpoint import save_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _score
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recovery import _build, _ordered, _visual
from app.research.airportvisionnet.v2.stability_probe import _duplicates, _pairwise, _query_table

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.2-stability.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "stability"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.2-overlays"
_SEEDS = (4101, 4102, 4103)
_STEPS = 300
_SIGMA = 0.02


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def _audit() -> dict[str, object]:
    """Label and supervision facts for the four development images."""
    selected = select_images(development_samples(load_manifest(), "train", representatives_only=True))
    rows = []
    for row in selected:
        sample = row["sample"]
        description = row["description"]
        quarantine = []
        for box in sample.get("quarantined_boxes") or []:
            quarantine.append(
                {
                    "className": box.get("className"),
                    "classId": box.get("classId"),
                    "verification": box.get("verification"),
                    "width": box.get("width"),
                    "height": box.get("height"),
                }
            )
        rows.append({"role": description["role"], "quarantine": quarantine, "supervisedCounts": description["counts"]})
    return {"images": rows, "queries": 64, "attentionSigma": _SIGMA}


def _component_grads(
    model: AirportVisionNetV2,
    images: torch.Tensor,
    targets: list[dict],
    *,
    attention_weight: float,
) -> dict[str, float]:
    model.zero_grad(set_to_none=True)
    outputs = model(images)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    loss = set_criterion(
        outputs,
        targets,
        (height, width),
        background_norm="matched",
        attention_weight=attention_weight,
        attention_sigma=_SIGMA,
    )
    classification = loss.classification
    localization = 5.0 * loss.box_l1 + 2.0 * loss.giou
    attention = loss.attention
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    pieces = []
    for term in (classification, localization, attention):
        grads = torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
        flat = []
        for parameter, grad in zip(parameters, grads, strict=True):
            flat.append(torch.zeros(parameter.numel()) if grad is None else grad.detach().float().reshape(-1).cpu())
        pieces.append(torch.cat(flat))
    model.zero_grad(set_to_none=True)

    def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
        if float(left.norm()) == 0.0 or float(right.norm()) == 0.0:
            return 0.0
        return _num(float(F.cosine_similarity(left, right, dim=0)))

    return {
        "classificationNorm": _num(float(pieces[0].norm())),
        "localizationNorm": _num(float(pieces[1].norm())),
        "attentionNorm": _num(float(pieces[2].norm())),
        "classificationLocalizationCosine": _cosine(pieces[0], pieces[1]),
        "attentionLocalizationCosine": _cosine(pieces[2], pieces[1]),
    }


def _assignment(outputs: dict[str, torch.Tensor], targets: list[dict], image_size: tuple[int, int]) -> list[dict[str, object]]:
    height, width = image_size
    rows = []
    weights = outputs["weights"].detach().float()
    entropy = -(weights * weights.clamp(min=1e-12).log()).sum(-1).mean(1)
    uniform = math.log(weights.shape[-1])
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, image_size)
        query_index = roles["query_index"]
        if query_index.numel():
            chosen = outputs["boxes"][index].float()[query_index]
            truth = roles["normalized"][roles["target_index"]]
            matched_iou = box_iou(cxcywh_to_xyxy(chosen, height, width), cxcywh_to_xyxy(truth, height, width)).diag().reshape(-1)
            center = torch.stack(((chosen[:, 0] - truth[:, 0]) * width, (chosen[:, 1] - truth[:, 1]) * height), -1).norm(dim=-1).reshape(-1)
            size_l1 = (chosen[:, 2:] - truth[:, 2:]).abs().mean(-1).reshape(-1)
            matched_entropy = float(entropy[index][query_index].mean() / uniform)
        else:
            matched_iou = outputs["boxes"].new_zeros(0)
            center = matched_iou
            size_l1 = matched_iou
            matched_entropy = 0.0
        decoded = decode_queries(outputs, image_size, score_threshold=0.05)[index].detach().cpu()
        truth_boxes = target["boxes"].detach().cpu()
        rows.append(
            {
                "matchedIou": [_num(float(value)) for value in matched_iou],
                "centerPixels": [_num(float(value)) for value in center],
                "sizeL1": [_num(float(value)) for value in size_l1],
                "assignmentRecall50": _num(float((matched_iou >= 0.5).float().mean())) if matched_iou.numel() else 0.0,
                "meanCenterPixels": _num(float(center.mean())) if center.numel() else None,
                "matchedAttentionEntropy": _num(matched_entropy),
                "decoded": int(decoded.shape[0]),
                "decodedPairwise": _pairwise(decoded[:, :4] if decoded.numel() else torch.zeros((0, 4))),
                "duplicatesAt50": _duplicates(decoded[:, :4] if decoded.numel() else torch.zeros((0, 4)), truth_boxes),
            }
        )
    return rows


def _write_attention(path: Path, image: torch.Tensor, outputs: dict[str, torch.Tensor], target: dict) -> None:
    features = outputs["features"]["stride8"]
    height, width = int(features.shape[-2]), int(features.shape[-1])
    count = height * width
    roles = supervision_roles(
        outputs["logits"][0].float(),
        outputs["boxes"][0].float(),
        target,
        (int(image.shape[-2]), int(image.shape[-1])),
    )
    distribution = outputs["weights"].detach().float()[0].mean(0)
    chosen = distribution[roles["query_index"], :count] if roles["query_index"].numel() else distribution[:1, :count]
    heatmap = chosen.mean(0).reshape(height, width).cpu().numpy()
    canvas = (image.detach().cpu().permute(1, 2, 0).numpy() * 255).astype("uint8")
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    heat = cv2.resize(heatmap, (canvas.shape[1], canvas.shape[0]), interpolation=cv2.INTER_LINEAR)
    peak = max(float(heat.max()), 1e-8)
    color = cv2.applyColorMap((heat / peak * 255).astype("uint8"), cv2.COLORMAP_INFERNO)
    blended = cv2.addWeighted(canvas, 0.45, color, 0.55, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", blended)[1].tofile(str(path))


def _train(
    name: str,
    seed: int,
    images: torch.Tensor,
    targets: list[dict],
    device: torch.device,
    *,
    attention_weight: float,
) -> dict[str, object]:
    model = _build(seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    previous: list[list[int]] | None = None
    switches = 0
    trace = []
    gradients = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step in range(_STEPS):
        model.train()
        if step == 0:
            gradients["step0"] = _component_grads(model, images, targets, attention_weight=attention_weight)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        loss = set_criterion(
            outputs,
            targets,
            (height, width),
            background_norm="matched",
            attention_weight=attention_weight,
            attention_sigma=_SIGMA,
        )
        if not torch.isfinite(loss.total):
            trace.append({"step": step, "finite": False})
            break
        loss.total.backward()
        finite = all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        order = []
        for index, target in enumerate(targets):
            image_roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
            image_order = _ordered(image_roles, int(target["labels"].shape[0]))
            if previous is not None:
                switches += sum(int(left != right) for left, right in zip(image_order, previous[index], strict=False))
            order.append(image_order)
        previous = order
        if step % 40 == 0 or step == _STEPS - 1:
            row = {
                "step": step,
                "loss": _num(float(loss.total.detach())),
                "classification": _num(float(loss.classification.detach())),
                "boxL1": _num(float(loss.box_l1.detach())),
                "giou": _num(float(loss.giou.detach())),
                "attention": _num(float(loss.attention.detach())),
                "switches": switches,
                "finite": finite,
            }
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, "attention": attention_weight, **row}), flush=True)
    gradients["final"] = _component_grads(model, images, targets, attention_weight=attention_weight)
    scored = _score(model, images, targets)
    counts = _counts(model, images, targets)
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    assignment = _assignment(outputs, targets, (height, width))
    classes = [_NAMES[index] for index in scored["decodedClassIndexes"]]
    allowed_mask = torch.zeros(targets[0]["supervised"].shape, dtype=torch.bool)
    for target in targets:
        allowed_mask = allowed_mask | target["supervised"].detach().cpu().bool()
    allowed = {name for index, name in enumerate(_NAMES) if bool(allowed_mask[index])}
    visual = _visual(model, images[0], targets[0])
    precision = float(scored["precisionAt50"])
    recall = float(scored["recallAt50"])
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    stem = f"{name}-seed-{seed}"
    for index, target in enumerate(targets):
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)[index].detach().cpu()
        _overlay(images[index], target, decoded, _OVERLAYS / f"{stem}-image{index}-boxes.jpg")
        _write_attention(_OVERLAYS / f"{stem}-image{index}-attention.jpg", images[index], {**outputs, "logits": outputs["logits"][index : index + 1], "boxes": outputs["boxes"][index : index + 1], "weights": outputs["weights"][index : index + 1]}, target)
    path = _RUNS / f"{stem}.pt"
    save_checkpoint(
        path,
        model,
        seed=seed,
        split=name,
        backgroundNorm="matched",
        attentionWeight=attention_weight,
        attentionSigma=_SIGMA,
    )
    minimum_iou = min((min(row["matchedIou"]) for row in assignment if row["matchedIou"]), default=0.0)
    return {
        "name": name,
        "seed": seed,
        "attentionWeight": attention_weight,
        "attentionSigma": _SIGMA,
        "parameters": model.parameter_count(),
        "steps": _STEPS,
        "seconds": _num(time.perf_counter() - started),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "switches": switches,
        "trace": trace,
        "gradients": gradients,
        "scores": scored,
        "f1": _num(f1),
        "counts": counts,
        "assignment": assignment,
        "minimumAssignmentIou": _num(minimum_iou),
        "decodedClasses": classes,
        "unsupervisedDecoded": sorted(set(classes) - allowed),
        "queryCosine": _query_table(model),
        "visual": visual,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def _gate1(result: dict[str, object]) -> bool:
    assignment = result["assignment"]
    assert isinstance(assignment, list)
    ious = assignment[0]["matchedIou"]
    counts = result["counts"]
    visual = result["visual"]
    assert isinstance(counts, dict)
    assert isinstance(visual, dict)
    assert isinstance(ious, list)
    return (
        len(ious) == 4
        and all(float(value) >= 0.5 for value in ious)
        and int(counts["tp"]) == 4
        and int(counts["fp"]) == 0
        and int(counts["fn"]) == 0
        and not result["unsupervisedDecoded"]
        and float(visual["blankPermutationL1"]) >= 0.01
        and float(visual["spatialMeanCenterPixels"]) >= 40.0
    )


def _run(record: dict[str, object], key: str, trainer) -> dict[str, object]:
    runs = dict(record.get("runs") or {})
    if key not in runs:
        print(json.dumps({"start": key}), flush=True)
        runs[key] = trainer()
        runs[key]["gate1"] = _gate1(runs[key]) if runs[key]["name"].startswith("one-image") else None
        record["runs"] = runs
        _save(record)
    return runs[key]


def main() -> None:
    device = _device()
    image, cone = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    record = _load()
    record["version"] = "0.2.1"
    record["recipe"] = "matched-background plus Gaussian attention target on matched queries"
    record["parameters"] = AirportVisionNetV2().parameter_count()
    record["audit"] = record.get("audit") or _audit()
    record["descriptions"] = descriptions
    _save(record)
    screens = []
    for weight in (1.0, 10.0):
        key = f"one-image-attention-{weight:g}-seed-4101"
        result = _run(
            record,
            key,
            lambda weight=weight: _train(f"one-image-attention-{weight:g}", 4101, image.unsqueeze(0), [cone], device, attention_weight=weight),
        )
        screens.append(result)
    passing = [row for row in screens if row.get("gate1")]
    if not passing:
        record["decision"] = "Gate 1 failed for attention weights 1 and 10 on seed 4101. No further seeds or images."
        _save(record)
        print(json.dumps({"decision": record["decision"]}), flush=True)
        return
    winner = max(passing, key=lambda row: float(row["minimumAssignmentIou"]))
    weight = float(winner["attentionWeight"])
    record["selectedAttentionWeight"] = weight
    _save(record)
    one_image = [winner]
    for seed in _SEEDS:
        if seed == 4101 and any(int(row["seed"]) == 4101 and float(row["attentionWeight"]) == weight for row in one_image):
            continue
        key = f"one-image-attention-{weight:g}-seed-{seed}"
        one_image.append(
            _run(
                record,
                key,
                lambda seed=seed, weight=weight: _train(
                    f"one-image-attention-{weight:g}",
                    seed,
                    image.unsqueeze(0),
                    [cone],
                    device,
                    attention_weight=weight,
                ),
            )
        )
    if not all(row.get("gate1") for row in one_image):
        record["decision"] = "Gate 1 did not pass on every seed. Four-image training was not started."
        _save(record)
        print(json.dumps({"decision": record["decision"], "gates": [row.get("gate1") for row in one_image]}), flush=True)
        return
    for seed in _SEEDS:
        key = f"four-image-attention-{weight:g}-seed-{seed}"
        _run(
            record,
            key,
            lambda seed=seed, weight=weight: _train(
                f"four-image-attention-{weight:g}",
                seed,
                four_images,
                four_targets,
                device,
                attention_weight=weight,
            ),
        )
    record["decision"] = "Gate 1 passed on three seeds. Four-image runs are recorded for Gate 2."
    _save(record)
    print(json.dumps({"decision": record["decision"], "wrote": str(_RECORD)}), flush=True)


if __name__ == "__main__":
    main()
