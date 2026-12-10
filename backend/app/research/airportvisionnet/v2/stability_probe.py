"""Instrument the saved v0.2.1 checkpoints. Does not train.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.stability_probe
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.nn import functional as F

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_ROOT = Path(__file__).resolve().parents[5]
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "recovery"
_DOCS = _ROOT / "docs" / "research"
_NAMES = [name for _index, name in DETECTION_CLASSES]


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _pairwise(boxes: torch.Tensor) -> dict[str, float]:
    if boxes.shape[0] < 2:
        return {"pairs": 0, "meanIou": 0.0, "over50": 0}
    overlap = box_iou(boxes, boxes)
    mask = torch.triu(torch.ones_like(overlap, dtype=torch.bool), diagonal=1)
    values = overlap[mask]
    return {"pairs": int(values.numel()), "meanIou": _num(float(values.mean())), "over50": int((values >= 0.5).sum())}


def _duplicates(predictions: torch.Tensor, truth: torch.Tensor) -> dict[str, object]:
    if predictions.numel() == 0 or truth.numel() == 0:
        return {"perTruth": [], "maxPerTruth": 0}
    overlap = box_iou(predictions, truth)
    assigned = (overlap >= 0.5).sum(dim=0)
    return {"perTruth": [int(value) for value in assigned], "maxPerTruth": int(assigned.max())}


def _attention(model: AirportVisionNetV2, images: torch.Tensor) -> dict[str, float]:
    decoder = model.decoder
    features = model.encoder(images)
    keys, values, _coordinates = decoder._banks(features)
    queries = decoder.query_embed.weight.unsqueeze(0).expand(keys.shape[0], -1, -1).contiguous()
    identity = F.layer_norm(decoder.query_embed.weight, (decoder.dim,)).unsqueeze(0)
    weights = None
    for layer in decoder.layers:
        queries, weights = layer(queries, keys, values, identity)
    assert weights is not None
    distribution = weights.detach().float()
    entropy = -(distribution * distribution.clamp(min=1e-12).log()).sum(-1)
    uniform = torch.log(torch.tensor(float(distribution.shape[-1])))
    maps = distribution[0].mean(0)
    normal = maps / maps.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cosine = normal @ normal.transpose(0, 1)
    eye = ~torch.eye(cosine.shape[0], dtype=torch.bool)
    hidden = decoder.final_norm(queries).detach().float()[0]
    hidden_n = hidden / hidden.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    hidden_cosine = hidden_n @ hidden_n.transpose(0, 1)
    return {
        "entropyFraction": _num(float(entropy.mean() / uniform)),
        "maxWeight": _num(float(distribution.max(-1).values.mean())),
        "attentionCosine": _num(float(cosine[eye].mean())),
        "hiddenCosine": _num(float(hidden_cosine[eye].mean())),
    }


def _query_table(model: AirportVisionNetV2) -> float:
    weight = model.decoder.query_embed.weight.detach().float()
    normal = weight / weight.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cosine = normal @ normal.transpose(0, 1)
    eye = ~torch.eye(cosine.shape[0], dtype=torch.bool)
    return _num(float(cosine[eye].mean()))


def _grad_conflict(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, float]:
    model.zero_grad(set_to_none=True)
    outputs = model(images)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    loss = set_criterion({"logits": outputs["logits"], "boxes": outputs["boxes"]}, targets, (height, width), background_norm="matched")
    classification = loss.classification
    localization = 5.0 * loss.box_l1 + 2.0 * loss.giou
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    class_grads = torch.autograd.grad(classification, parameters, retain_graph=True, allow_unused=True)
    local_grads = torch.autograd.grad(localization, parameters, allow_unused=True)

    def _flat(grads: tuple[torch.Tensor | None, ...]) -> torch.Tensor:
        pieces = []
        for parameter, grad in zip(parameters, grads, strict=True):
            pieces.append(torch.zeros(parameter.numel()) if grad is None else grad.detach().float().reshape(-1).cpu())
        return torch.cat(pieces)

    class_vector = _flat(class_grads)
    local_vector = _flat(local_grads)
    shared = model.decoder.layers[0].cross_attn.out.weight
    shared_index = next(index for index, parameter in enumerate(parameters) if parameter is shared)
    class_shared = class_grads[shared_index]
    local_shared = local_grads[shared_index]
    shared_cosine = 0.0
    if class_shared is not None and local_shared is not None:
        shared_cosine = _num(float(F.cosine_similarity(class_shared.detach().float().reshape(-1), local_shared.detach().float().reshape(-1), dim=0)))
    model.zero_grad(set_to_none=True)
    return {
        "classificationNorm": _num(float(class_vector.norm())),
        "localizationNorm": _num(float(local_vector.norm())),
        "cosine": _num(float(F.cosine_similarity(class_vector, local_vector, dim=0))),
        "crossAttentionOutCosine": shared_cosine,
    }


def _image_report(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        outputs = model(images)
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)
    rows = []
    firing = 0
    for index, target in enumerate(targets):
        logits = outputs["logits"][index].float()
        boxes = outputs["boxes"][index].float()
        roles = supervision_roles(logits, boxes, target, (height, width))
        probability = torch.softmax(logits, dim=-1)
        foreground = probability[:, :-1].max(-1).values
        no_object = probability[:, -1]
        matched = roles["matched"]
        pixels = cxcywh_to_xyxy(boxes, height, width)
        truth = target["boxes"]
        overlap = box_iou(pixels, truth) if truth.numel() else pixels.new_zeros((pixels.shape[0], 0))
        unmatched_on_object = int(((~matched) & (overlap.max(-1).values >= 0.5)).sum()) if truth.numel() else 0
        decoded_rows = decoded[index]
        decoded_boxes = decoded_rows[:, :4] if decoded_rows.numel() else torch.zeros((0, 4))
        decoded_labels = [ _NAMES[int(label)] for label in decoded_rows[:, 5].tolist() ] if decoded_rows.numel() else []
        per_class: dict[str, int] = {}
        for name in decoded_labels:
            per_class[name] = per_class.get(name, 0) + 1
        gt_names = [_NAMES[int(label)] for label in target["labels"].tolist()]
        gt_count: dict[str, int] = {}
        for name in gt_names:
            gt_count[name] = gt_count.get(name, 0) + 1
        if roles["query_index"].numel():
            chosen = boxes[roles["query_index"]]
            truth_n = roles["normalized"][roles["target_index"]]
            chosen_xy = cxcywh_to_xyxy(chosen, height, width)
            truth_xy = cxcywh_to_xyxy(truth_n, height, width)
            matched_iou = box_iou(chosen_xy, truth_xy).diag().reshape(-1)
            center = torch.stack(((chosen[:, 0] - truth_n[:, 0]) * width, (chosen[:, 1] - truth_n[:, 1]) * height), -1).norm(dim=-1).reshape(-1)
            size_l1 = (chosen[:, 2:] - truth_n[:, 2:]).abs().mean(-1).reshape(-1)
        else:
            matched_iou = boxes.new_zeros(0)
            center = boxes.new_zeros(0)
            size_l1 = boxes.new_zeros(0)
        firing += int(((foreground >= 0.05) & (foreground >= no_object)).sum())
        supervised = target["supervised"]
        assert isinstance(supervised, torch.Tensor)
        rows.append(
            {
                "groundTruth": int(target["labels"].shape[0]),
                "groundTruthByClass": gt_count,
                "matchedQueries": int(matched.sum()),
                "backgroundQueries": int(roles["background"].sum()),
                "ignoredQueries": int((~matched & roles["inside_ignore"]).sum()),
                "firingQueries": int(((foreground >= 0.05) & (foreground >= no_object)).sum()),
                "matchedForegroundProb": _num(float(foreground[matched].mean())) if bool(matched.any()) else None,
                "backgroundForegroundProb": _num(float(foreground[roles["background"]].mean())) if bool(roles["background"].any()) else None,
                "matchedNoObjectProb": _num(float(no_object[matched].mean())) if bool(matched.any()) else None,
                "backgroundNoObjectProb": _num(float(no_object[roles["background"]].mean())) if bool(roles["background"].any()) else None,
                "matchedIou": [_num(float(value)) for value in matched_iou],
                "centerPixels": [_num(float(value)) for value in center],
                "sizeL1": [_num(float(value)) for value in size_l1],
                "predictedSize": [_num(float(value)) for value in chosen[:, 2:].flatten()] if roles["query_index"].numel() else [],
                "truthSize": [_num(float(value)) for value in truth_n[:, 2:].flatten()] if roles["query_index"].numel() else [],
                "decoded": len(decoded_labels),
                "decodedByClass": per_class,
                "decodedPairwise": _pairwise(decoded_boxes),
                "duplicatesAt50": _duplicates(decoded_boxes, truth),
                "unmatchedOverlappingTruth": unmatched_on_object,
                "supervisedClasses": [name for name_index, name in enumerate(_NAMES) if bool(supervised[name_index])],
            }
        )
    return {"images": rows, "firing": firing, "attention": _attention(model, images), "queryCosine": _query_table(model)}


def main() -> None:
    device = _device()
    image, cone = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    max_objects = max(int(target["labels"].shape[0]) for _sample, target in prepared)
    report: dict[str, object] = {
        "queries": 64,
        "maxVerifiedObjectsInFour": max_objects,
        "queryBudgetSufficient": max_objects <= 64,
        "descriptions": descriptions,
        "oneImage": {},
        "fourImage": {},
    }
    for seed in (4101, 4102, 4103):
        model = AirportVisionNetV2().to(device)
        path = _RUNS / f"phase6-one-image-matched-seed-{seed}.pt" if seed == 4101 else _RUNS / f"one-image-matched-seed-{seed}.pt"
        load_checkpoint(path, model)
        report["oneImage"][str(seed)] = _image_report(model, image.unsqueeze(0), [cone])
        report["oneImage"][str(seed)]["gradients"] = _grad_conflict(model, image.unsqueeze(0), [cone])
        model = AirportVisionNetV2().to(device)
        load_checkpoint(_RUNS / f"four-image-matched-seed-{seed}.pt", model)
        report["fourImage"][str(seed)] = _image_report(model, four_images, four_targets)
        if seed == 4101:
            report["fourImage"][str(seed)]["gradients"] = _grad_conflict(model, four_images, four_targets)
        print(json.dumps({"seed": seed, "oneDecoded": report["oneImage"][str(seed)]["images"][0]["decoded"], "oneIou": report["oneImage"][str(seed)]["images"][0]["matchedIou"]}), flush=True)
    path = _DOCS / "airportvisionnet-v0.2.2-stability-probe.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"wrote": str(path), "maxObjects": max_objects}), flush=True)


if __name__ == "__main__":
    main()
