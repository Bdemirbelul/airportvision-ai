"""Localization and learning gates for the v0.2.1 visual readout.

Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.recovery
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.v2.checkpoint import save_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _profile, _score
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.visual_path import (
    _attention_summary,
    _box_loss,
    _flip_target,
    _localization,
    _move_target,
    _paired_l1,
    _translate,
)
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2-visual-path-recovery.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "recovery"
_NAMES = [name for _index, name in DETECTION_CLASSES]
_SEEDS = (4101, 4102, 4103)
_STEPS = 300
_SHIFTS = ((0, 24), (0, -16), (16, 0), (-16, 0), (12, 24), (-12, -16), (24, 16), (-20, 12))
_HELD_OUT = ((8, 36), (-8, 28), (18, -12))


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _build(seed: int, device: torch.device) -> AirportVisionNetV2:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return AirportVisionNetV2().to(device)


def _mean_features(features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: value.mean(dim=(-2, -1), keepdim=True).expand_as(value) for name, value in features.items()}


def _decode(model: AirportVisionNetV2, images: torch.Tensor, *, spatial_mean: bool) -> dict[str, torch.Tensor]:
    features = model.encoder(images)
    if spatial_mean:
        features = _mean_features(features)
    detected = model.decoder(features)
    return {"logits": detected["logits"], "boxes": detected["boxes"], "features": features}


def _views(image: torch.Tensor, target: dict, specs: tuple[tuple[int, int], ...]) -> list[dict[str, object]]:
    images = image.unsqueeze(0)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    rows = [{"name": "original", "images": images, "target": target}]
    rows.append({"name": "flip", "images": images.flip(-1), "target": _flip_target(target, width)})
    for dy, dx in specs:
        moved = _move_target(target, dy, dx, height, width)
        if moved is None:
            continue
        rows.append(
            {
                "name": f"shift-{dy:+d}-{dx:+d}",
                "images": _translate(images, dy, dx),
                "target": moved,
            }
        )
    return rows


def _attention_mass(model: AirportVisionNetV2, images: torch.Tensor, target: dict) -> dict[str, float]:
    decoder = model.decoder
    features = model.encoder(images)
    keys, values, _coordinates = decoder._banks(features)
    queries = decoder.query_embed.weight.unsqueeze(0).expand(keys.shape[0], -1, -1).contiguous()
    identity = torch.nn.functional.layer_norm(decoder.query_embed.weight, (decoder.dim,)).unsqueeze(0)
    weights = None
    for layer in decoder.layers:
        queries, weights = layer(queries, keys, values, identity)
    assert weights is not None
    summary = _attention_summary(weights, weights.shape[-1])
    stride = features["stride8"]
    height, width = int(stride.shape[-2]), int(stride.shape[-1])
    truth = target["boxes"]
    attention = weights.detach().float()[0].mean(dim=0)
    masses = []
    for box in truth:
        cx = float((box[0] + box[2]) * 0.5) / float(images.shape[-1])
        cy = float((box[1] + box[3]) * 0.5) / float(images.shape[-2])
        x = min(width - 1, max(0, int(cx * width)))
        y = min(height - 1, max(0, int(cy * height)))
        cells = []
        for yy in range(max(0, y - 1), min(height, y + 2)):
            for xx in range(max(0, x - 1), min(width, x + 2)):
                cells.append(yy * width + xx)
        masses.append(float(attention[:, cells].sum(dim=-1).max()))
    summary["coneNeighborhoodMass"] = _num(sum(masses) / max(len(masses), 1))
    return summary


def _visual(model: AirportVisionNetV2, image: torch.Tensor, target: dict) -> dict[str, object]:
    model.eval()
    images = image.unsqueeze(0)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        real = model(images)["boxes"][0]
        blank = model(torch.zeros_like(images))["boxes"][0]
        flipped = model(images.flip(-1))["boxes"][0]
        held = _views(image, target, _HELD_OUT)
        held_rows = []
        for view in held:
            if view["name"] == "original" or view["name"] == "flip":
                continue
            predicted = model(view["images"])["boxes"]
            held_rows.append({"name": view["name"], **_localization(predicted, view["target"], height, width)})
        pooled = _decode(model, images, spatial_mean=True)["boxes"][0]
        original = _localization(real.unsqueeze(0), target, height, width)
        attention = _attention_mass(model, images, target)
    return {
        "original": original,
        "blankPermutationL1": _paired_l1(real, blank),
        "flipCenterPixels": _localization(flipped.unsqueeze(0), _flip_target(target, width), height, width)["centerPixels"],
        "spatialMeanCenterPixels": _localization(pooled.unsqueeze(0), target, height, width)["centerPixels"],
        "spatialMeanPermutationL1": _paired_l1(real, pooled),
        "heldOut": held_rows,
        "attention": attention,
    }


def _train_boxes(
    name: str,
    seed: int,
    views: list[dict[str, object]],
    device: torch.device,
    *,
    spatial_mean: bool,
) -> dict[str, object]:
    model = _build(seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    height = int(views[0]["images"].shape[-2])
    width = int(views[0]["images"].shape[-1])
    trace = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step in range(_STEPS):
        view = views[step % len(views)]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        boxes = _decode(model, view["images"], spatial_mean=spatial_mean)["boxes"]
        loss = _box_loss(boxes, view["target"], height, width)
        if not torch.isfinite(loss):
            trace.append({"step": step, "finite": False})
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 40 == 0 or step == _STEPS - 1:
            model.eval()
            with torch.no_grad():
                original = _localization(
                    _decode(model, views[0]["images"], spatial_mean=spatial_mean)["boxes"],
                    views[0]["target"],
                    height,
                    width,
                )
            row = {"step": step, "trainView": view["name"], **original}
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, **row}), flush=True)
    model.eval()
    evaluations = []
    with torch.no_grad():
        for view in views:
            predicted = _decode(model, view["images"], spatial_mean=spatial_mean)["boxes"]
            evaluations.append({"name": view["name"], **_localization(predicted, view["target"], height, width)})
    image = views[0]["images"][0]
    visual = None if spatial_mean else _visual(model, image, views[0]["target"])
    return {
        "name": name,
        "seed": seed,
        "spatialMean": spatial_mean,
        "steps": _STEPS,
        "seconds": _num(time.perf_counter() - started),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "trace": trace,
        "views": evaluations,
        "visual": visual,
    }


def _ordered(roles: dict[str, torch.Tensor], count: int) -> list[int]:
    order = [-1] * count
    for query, target in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True):
        order[int(target)] = int(query)
    return order


def _loss_audit(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], background_norm: str) -> dict[str, object]:
    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    outputs = model(images)
    loss = set_criterion(
        {"logits": outputs["logits"], "boxes": outputs["boxes"]},
        targets,
        (height, width),
        background_norm=background_norm,
    )
    matched_nlls = []
    background_nlls = []
    background_queries = 0
    supervised = torch.zeros(targets[0]["supervised"].shape, dtype=torch.bool)
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
        labels = target["labels"]
        assert isinstance(labels, torch.Tensor)
        supervised = supervised | target["supervised"].detach().cpu().bool()
        background_queries += int(roles["background"].sum())
        if int(roles["query_index"].numel()):
            matched_nlls.append(float(torch.nn.functional.nll_loss(roles["log_probability"][roles["query_index"]], labels[roles["target_index"]], reduction="mean").detach()))
        if bool(roles["background"].any()):
            destination = torch.full((int(roles["background"].sum()),), outputs["logits"].shape[-1] - 1, dtype=torch.long, device=images.device)
            background_nlls.append(float(torch.nn.functional.nll_loss(roles["log_probability"][roles["background"]], destination, reduction="mean").detach()))
    bias = model.decoder.class_head.bias.detach().float()
    unsupervised = ~supervised
    matched_nll = None if not matched_nlls else sum(matched_nlls) / len(matched_nlls)
    background_nll = None if not background_nlls else sum(background_nlls) / len(background_nlls)
    return {
        "classification": _num(float(loss.classification.detach())),
        "boxL1": _num(float(loss.box_l1.detach())),
        "giou": _num(float(loss.giou.detach())),
        "matched": loss.matched,
        "eligible": loss.eligible,
        "ignoredQueries": loss.ignored_queries,
        "backgroundQueries": background_queries,
        "matchedNll": None if matched_nll is None else _num(matched_nll),
        "backgroundNll": None if background_nll is None else _num(background_nll),
        "coneBias": _num(float(bias[_NAMES.index("cone")])),
        "noObjectBias": _num(float(bias[-1])),
        "unsupervisedBiasMean": _num(float(bias[:-1][unsupervised.to(bias.device)].mean())) if bool(unsupervised.any()) else None,
        "supervisedBiasMean": _num(float(bias[:-1][supervised.to(bias.device)].mean())) if bool(supervised.any()) else None,
    }


def _train_full(
    name: str,
    seed: int,
    images: torch.Tensor,
    targets: list[dict],
    device: torch.device,
    *,
    background_norm: str,
) -> dict[str, object]:
    model = _build(seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=1.0e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    previous: list[list[int]] | None = None
    switches = 0
    trace = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        loss = set_criterion(
            {"logits": outputs["logits"], "boxes": outputs["boxes"]},
            targets,
            (height, width),
            background_norm=background_norm,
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
                "switches": switches,
                "finite": finite,
            }
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, "norm": background_norm, **row}), flush=True)
    scored = _score(model, images, targets)
    counts = _counts(model, images, targets)
    classes = [_NAMES[index] for index in scored["decodedClassIndexes"]]
    allowed_mask = torch.zeros(targets[0]["supervised"].shape, dtype=torch.bool)
    for target in targets:
        allowed_mask = allowed_mask | target["supervised"].detach().cpu().bool()
    allowed = {name for index, name in enumerate(_NAMES) if bool(allowed_mask[index])}
    with torch.no_grad():
        real_boxes = model(images)["boxes"]
        blank_boxes = model(torch.zeros_like(images))["boxes"]
    blank_l1 = [_paired_l1(real_boxes[index], blank_boxes[index]) for index in range(real_boxes.shape[0])]
    visual = _visual(model, images[0], targets[0])
    visual["blankPermutationL1ByImage"] = blank_l1
    path = _RUNS / f"{name}-{background_norm}-seed-{seed}.pt"
    save_checkpoint(path, model, seed=seed, split=name, backgroundNorm=background_norm)
    return {
        "name": name,
        "seed": seed,
        "backgroundNorm": background_norm,
        "steps": len(trace) and trace[-1].get("step", 0) + 1,
        "seconds": _num(time.perf_counter() - started),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "switches": switches,
        "trace": trace,
        "scores": scored,
        "counts": counts,
        "decodedClasses": classes,
        "unsupervisedDecoded": sorted(set(classes) - allowed),
        "lossAudit": _loss_audit(model, images, targets, background_norm),
        "visual": visual,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _load() -> dict[str, object]:
    if not _RECORD.is_file():
        return {}
    return json.loads(_RECORD.read_text(encoding="utf-8"))


def main() -> None:
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    device = _device()
    image, cone = _cone_sample(device)
    prepared, descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    train_views = _views(image, cone, _SHIFTS)
    record = _load()
    record["version"] = "0.2.1"
    record["descriptions"] = descriptions
    record["parameters"] = AirportVisionNetV2().parameter_count()
    record["trainViews"] = [str(view["name"]) for view in train_views]
    if stage in {"all", "phase5"}:
        phase5 = dict(record.get("phase5") or {})
        for spatial_mean, label in ((False, "visual"), (True, "query-only")):
            for curriculum, views in (("fixed", train_views[:1]), ("shifted", train_views)):
                key = f"{label}-{curriculum}"
                if key in phase5:
                    continue
                print(json.dumps({"start": key}), flush=True)
                phase5[key] = _train_boxes(key, 4101, views, device, spatial_mean=spatial_mean)
                record["phase5"] = phase5
                _save(record)
    if stage in {"all", "phase6", "phase7"}:
        phase6 = dict(record.get("phase6") or {})
        for norm in ("mean", "matched"):
            if norm in phase6:
                continue
            print(json.dumps({"start": "phase6", "norm": norm}), flush=True)
            phase6[norm] = _train_full("phase6-one-image", 4101, image.unsqueeze(0), [cone], device, background_norm=norm)
            record["phase6"] = phase6
            _save(record)
    if stage in {"all", "phase7"}:
        phase6 = dict(record.get("phase6") or {})
        phase7 = dict(record.get("phase7") or {})
        for norm in ("mean", "matched"):
            bucket = dict(phase7.get(norm) or {})
            one = list(bucket.get("oneImage") or [])
            done = {int(row["seed"]) for row in one}
            for seed in _SEEDS:
                if seed in done:
                    continue
                if seed == 4101 and norm in phase6:
                    one.append(phase6[norm])
                    bucket["oneImage"] = one
                    phase7[norm] = bucket
                    record["phase7"] = phase7
                    _save(record)
                    continue
                print(json.dumps({"start": "one-image", "norm": norm, "seed": seed}), flush=True)
                one.append(_train_full("one-image", seed, image.unsqueeze(0), [cone], device, background_norm=norm))
                bucket["oneImage"] = one
                phase7[norm] = bucket
                record["phase7"] = phase7
                _save(record)
            four = list(bucket.get("fourImage") or [])
            done = {int(row["seed"]) for row in four}
            for seed in _SEEDS:
                if seed in done:
                    continue
                print(json.dumps({"start": "four-image", "norm": norm, "seed": seed}), flush=True)
                four.append(_train_full("four-image", seed, four_images, four_targets, device, background_norm=norm))
                bucket["fourImage"] = four
                phase7[norm] = bucket
                record["phase7"] = phase7
                _save(record)
    if stage == "all" and "profile" not in record:
        record["profile"] = _profile(device)
        _save(record)
    print(json.dumps({"wrote": str(_RECORD), "parameters": record["parameters"]}), flush=True)


if __name__ == "__main__":
    main()
