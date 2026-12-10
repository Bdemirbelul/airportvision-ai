"""Controlled horizontal-flip run against the frozen 1,024-image baseline.

A0 is the completed v0.3.5 Nano run. A1 starts from random initialization with
flip probability 0.5 and the same recipe. The budget is 30 epochs. Run from
``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.flip_train
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from app.research.airportvisionnet.v2.convergence import _move_optimizer
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decoder import token_coordinates
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.flip import (
    PROBABILITY,
    directional_class_names,
    draw_flip,
    flip_attention,
    flip_cxcywh,
    flip_image,
    flip_target,
    flip_xyxy,
    horizontal_token_permutation,
    permutation_correspondence,
    query_correspondence,
)
from app.research.airportvisionnet.v2.generalization import _percentile, _profile
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recipe import new_adamw, reseed_historical_boundary, reset_optimizer
from app.research.airportvisionnet.v2.research_checkpoint import git_provenance, load_research_checkpoint, save_research_checkpoint
from app.research.airportvisionnet.v2.scale import _load_split, _move, score_samples
from app.research.airportvisionnet.v2.sixteen import _ROOT, _SIZE, _num, _oracle
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

_RUNS = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "spatial-equivariance-augmentation"
_A0 = Path(__file__).resolve().parents[4] / "data" / "external" / "runs" / "sanity" / "v2" / "generalization-recovery"
_FINGERPRINT = "8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843"
_RULE = "v0.3.6-horizontal-flip-v1"
_SEED = 4101
_RESET = 300
_EPOCHS = 30
_MILESTONES = (0, 5, 10, 20, 30)
_SCREENING = {
    "ap50To95Gain": 0.005,
    "ap50Gain": 0.01,
    "centerErrorReduction": 0.15,
    "recallDropLimit": 0.02,
    "precisionDropLimit": 0.02,
    "baselineEpoch": 10,
    "baselineAp50": 0.00969557,
    "baselineAp50To95": 0.00204011,
    "baselineRecall": 0.103281,
    "baselinePrecision": 0.135593,
    "baselineCenterPx": 83.2677,
}


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return _num(sum(values) / len(values))


def _probe(samples: list[dict], count: int) -> list[dict]:
    return sorted(samples, key=lambda sample: str(sample["sha256"]))[:count]


def _step_parts(model, optimizer, images, targets) -> dict[str, float | bool]:
    model.train()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.device.type == "cuda"):
        outputs = model(images)
    loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
    if not torch.isfinite(loss.total):
        raise RuntimeError("The flip run produced a non-finite loss.")
    loss.total.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    update = torch.sqrt(sum((parameter.detach() - saved).float().square().sum() for parameter, saved in zip(model.parameters(), before, strict=True)))
    return {
        "total": float(loss.total.detach()),
        "classification": float(loss.classification.detach()),
        "boxL1": float(loss.box_l1.detach()),
        "giou": float(loss.giou.detach()),
        "attention": float(loss.attention.detach()),
        "gradNorm": grad_norm,
        "clipped": grad_norm > 1.0,
        "updateNorm": float(update),
    }


def _apply_flips(batch: torch.Tensor, targets: list[dict], indexes: list[int], generator: torch.Generator, counts: list[int]) -> int:
    flips = 0
    for row, index in enumerate(indexes):
        if not draw_flip(generator, PROBABILITY):
            continue
        batch[row] = flip_image(batch[row])
        targets[row] = flip_target(targets[row], _SIZE)
        counts[index] += 1
        flips += 1
    return flips


def _greedy_detection(left: torch.Tensor, right: torch.Tensor) -> dict[str, float | None]:
    if left.numel() == 0 or right.numel() == 0:
        return {"matched": 0, "left": int(left.shape[0]), "right": int(right.shape[0]), "iou": None, "classAgree": None}
    overlap = box_iou(left[:, :4], right[:, :4])
    used: set[int] = set()
    ious = []
    agree = []
    for row in range(overlap.shape[0]):
        order = torch.argsort(overlap[row], descending=True)
        for column in order.tolist():
            if column in used:
                continue
            value = float(overlap[row, column])
            if value < 0.5:
                break
            used.add(column)
            ious.append(value)
            agree.append(int(int(left[row, 5]) == int(right[column, 5])))
            break
    return {
        "matched": len(ious),
        "left": int(left.shape[0]),
        "right": int(right.shape[0]),
        "iou": _mean(ious),
        "classAgree": _mean([float(item) for item in agree]),
    }


def measure_equivariance(model, samples: list[dict], device: torch.device, label: str) -> dict[str, object]:
    """Query-index and Hungarian correspondence of D(T(I)) and T(D(I))."""
    model.eval()
    permutation = horizontal_token_permutation().to(device)
    names = [name for _class_id, name in DETECTION_CLASSES]
    buckets = {key: [] for key in ("center", "width", "height", "iou", "miss", "class", "confidence", "attention", "successCenter", "failureCenter", "matchedCenter", "matchedIou", "matchedClass", "matchedMiss")}
    detection = {key: [] for key in ("matched", "left", "right")}
    detection_iou = []
    detection_class = []
    model.eval()
    overlay_budget = 4
    for sample in samples:
        image, target = prepare_detection(sample, _SIZE, device)
        flipped_image = flip_image(image)
        with torch.no_grad():
            original = model(image.unsqueeze(0))
            flipped = model(flipped_image.unsqueeze(0))
        boxes = original["boxes"][0].float()
        other = flipped["boxes"][0].float()
        query = query_correspondence(boxes, other, _SIZE)
        matched = permutation_correspondence(boxes.cpu(), other.cpu(), _SIZE)
        buckets["center"].append(query["centerPx"])
        buckets["width"].append(query["widthPx"])
        buckets["height"].append(query["heightPx"])
        buckets["iou"].append(query["iou"])
        buckets["miss"].append(query["belowHalfIou"])
        buckets["matchedCenter"].append(float(matched["centerPx"]))
        buckets["matchedIou"].append(float(matched["iou"]))
        buckets["matchedMiss"].append(float(matched["belowHalfIou"]))
        probability = torch.softmax(original["logits"][0].float(), dim=-1)
        other_probability = torch.softmax(flipped["logits"][0].float(), dim=-1)
        classes = probability[:, :-1].argmax(-1)
        other_classes = other_probability[:, :-1].argmax(-1)
        buckets["class"].append(float((classes == other_classes).float().mean()))
        buckets["confidence"].append(float((probability[:, :-1].amax(-1) - other_probability[:, :-1].amax(-1)).abs().mean()))
        left = matched["left"]
        right = matched["right"]
        if left.numel():
            buckets["matchedClass"].append(float((classes[left.to(classes.device)] == other_classes[right.to(other_classes.device)]).float().mean()))
        attention = original["weights"][0].float().mean(0)
        other_attention = flipped["weights"][0].float().mean(0)
        expected = flip_attention(attention, permutation)
        buckets["attention"].append(float(0.5 * (expected - other_attention).abs().sum(-1).mean()))
        if target["boxes"].numel():
            overlap = box_iou(cxcywh_to_xyxy(boxes, _SIZE, _SIZE), target["boxes"])
            success = overlap.max(dim=1).values >= 0.5
            transformed = flip_cxcywh(boxes)
            delta = ((transformed[:, :2] - other[:, :2]) * _SIZE).norm(dim=-1)
            if bool(success.any()):
                buckets["successCenter"].append(float(delta[success].mean()))
            if bool((~success).any()):
                buckets["failureCenter"].append(float(delta[~success].mean()))
        decoded_original = decode_queries(original, (_SIZE, _SIZE), score_threshold=0.05)[0]
        decoded_flipped = decode_queries(flipped, (_SIZE, _SIZE), score_threshold=0.05)[0]
        moved = decoded_original.clone()
        if moved.numel():
            moved[:, :4] = flip_xyxy(moved[:, :4], _SIZE)
        detection_row = _greedy_detection(moved, decoded_flipped)
        detection["matched"].append(float(detection_row["matched"]))
        detection["left"].append(float(detection_row["left"]))
        detection["right"].append(float(detection_row["right"]))
        if detection_row["iou"] is not None:
            detection_iou.append(float(detection_row["iou"]))
        if detection_row["classAgree"] is not None:
            detection_class.append(float(detection_row["classAgree"]))
        if overlay_budget > 0:
            path = _RUNS / "overlays" / f"{label}-{sample['sha256'][:8]}.jpg"
            _overlay(image, target, decoded_original, path)
            overlay_budget -= 1
    return {
        "label": label,
        "images": len(samples),
        "selection": "smallest SHA-256 in the split. Not chosen by model score.",
        "directionalClasses": directional_class_names(),
        "queryIndex": {key: _mean(values) for key, values in buckets.items() if key not in {"matchedCenter", "matchedIou", "matchedMiss", "matchedClass"}},
        "permutation": {
            "centerPx": _mean(buckets["matchedCenter"]),
            "iou": _mean(buckets["matchedIou"]),
            "belowHalfIou": _mean(buckets["matchedMiss"]),
            "classAgree": _mean(buckets["matchedClass"]),
        },
        "decoded": {
            "meanCountOriginal": _mean(detection["left"]),
            "meanCountFlipped": _mean(detection["right"]),
            "meanMatched": _mean(detection["matched"]),
            "matchedIou": _mean(detection_iou),
            "classAgree": _mean(detection_class),
        },
        "names": names,
    }


def measure_representation(model, samples: list[dict], device: torch.device) -> dict[str, object]:
    """Attention, encoder features, and small-object flags on one probe. Diagnostic only."""
    model.eval()
    by_class: dict[str, list[torch.Tensor]] = {}
    flip_cosine = []
    flags = {name: 0 for name in ("objects", "small", "encoderWeak", "attentionMiss", "centerWrong", "sizeWrong", "classWrong", "scoreRejected", "detected")}
    rows = []
    for sample in samples:
        image, target = prepare_detection(sample, _SIZE, device)
        with torch.no_grad():
            outputs = model(image.unsqueeze(0))
            features = model.encoder(image.unsqueeze(0))["stride8"]
            flipped_features = model.encoder(flip_image(image).unsqueeze(0))["stride8"]
        aligned = features.flip(-1).flatten(1)
        flip_cosine.append(float(torch.nn.functional.cosine_similarity(flipped_features.flatten(1), aligned, dim=1).mean()))
        level = features[0]
        _channels, cells_y, cells_x = level.shape
        roles = supervision_roles(outputs["logits"][0].float(), outputs["boxes"][0].float(), target, (_SIZE, _SIZE))
        probability = torch.softmax(outputs["logits"][0].float(), dim=-1)
        winner = probability[:, :-1].argmax(-1)
        score = probability[:, :-1].amax(-1)
        attention = outputs["weights"][0].float().mean(0)
        coordinates = outputs["coordinates"].float()
        assigned = {int(target_index): int(query) for query, target_index in zip(roles["query_index"].tolist(), roles["target_index"].tolist(), strict=True)}
        labels = target["labels"]
        boxes = target["boxes"]
        for target_index in range(int(boxes.shape[0])):
            box = boxes[target_index]
            normalized = xyxy_to_cxcywh(box.unsqueeze(0), _SIZE, _SIZE)[0]
            area = float(box[2] - box[0]) * float(box[3] - box[1])
            short = min(float(box[2] - box[0]), float(box[3] - box[1]))
            flags["objects"] += 1
            small = area < 32 * 32
            if small:
                flags["small"] += 1
            cell_x = min(cells_x - 1, max(0, int(float(normalized[0]) * cells_x)))
            cell_y = min(cells_y - 1, max(0, int(float(normalized[1]) * cells_y)))
            vector = level[:, cell_y, cell_x].detach().cpu()
            name = DETECTION_CLASSES[int(labels[target_index])][1]
            by_class.setdefault(name, []).append(vector)
            x1 = float(normalized[0] - normalized[2] * 0.5)
            x2 = float(normalized[0] + normalized[2] * 0.5)
            y1 = float(normalized[1] - normalized[3] * 0.5)
            y2 = float(normalized[1] + normalized[3] * 0.5)
            inside = (coordinates[:, 0] >= x1) & (coordinates[:, 0] <= x2) & (coordinates[:, 1] >= y1) & (coordinates[:, 1] <= y2)
            cells = token_coordinates(cells_y, cells_x, level.device, level.dtype)
            cell_inside = (cells[:, 0] >= x1) & (cells[:, 0] <= x2) & (cells[:, 1] >= y1) & (cells[:, 1] <= y2)
            flat = level.flatten(1)
            inside_norm = float(flat[:, cell_inside].norm(dim=0).mean()) if bool(cell_inside.any()) else 0.0
            outside_norm = float(flat[:, ~cell_inside].norm(dim=0).mean()) if bool((~cell_inside).any()) else 0.0
            if small and outside_norm > 0 and inside_norm < 1.05 * outside_norm:
                flags["encoderWeak"] += 1
            query = assigned.get(target_index)
            if query is None:
                rows.append({"class": name, "area": _num(area), "small": small, "assigned": False})
                continue
            mass = float(attention[query, inside].sum()) if bool(inside.any()) else 0.0
            if mass < 0.05:
                flags["attentionMiss"] += 1
            chosen = outputs["boxes"][0, query].float()
            center = float(((chosen[:2] - normalized[:2]) * _SIZE).norm())
            if center > max(8.0, 0.5 * short):
                flags["centerWrong"] += 1
            width_ratio = float(chosen[2] / normalized[2].clamp(min=1e-6))
            if center <= max(8.0, 0.5 * short) and (width_ratio > 2 or width_ratio < 0.5):
                flags["sizeWrong"] += 1
            class_wrong = int(winner[query]) != int(labels[target_index])
            pixels = cxcywh_to_xyxy(torch.stack((chosen, normalized)), _SIZE, _SIZE)
            iou = float(box_iou(pixels[:1], pixels[1:2])[0, 0])
            if iou >= 0.5 and class_wrong:
                flags["classWrong"] += 1
            if iou >= 0.5 and not class_wrong and float(score[query]) < 0.05:
                flags["scoreRejected"] += 1
            if iou >= 0.5 and not class_wrong and float(score[query]) >= 0.05:
                flags["detected"] += 1
            rows.append({"class": name, "area": _num(area), "small": small, "iou": _num(iou), "centerPx": _num(center), "attentionMass": _num(mass), "score": _num(float(score[query]))})
    within = []
    means = []
    for vectors in by_class.values():
        if len(vectors) < 2:
            continue
        stacked = torch.nn.functional.normalize(torch.stack(vectors[:64]).float(), dim=-1)
        similarity = stacked @ stacked.T
        within.extend(float(similarity[i, j]) for i in range(stacked.shape[0]) for j in range(i + 1, stacked.shape[0]))
        means.append(stacked.mean(0))
    between = []
    if len(means) >= 2:
        stacked_means = torch.nn.functional.normalize(torch.stack(means), dim=-1)
        similarity = stacked_means @ stacked_means.T
        between.extend(float(similarity[i, j]) for i in range(len(means)) for j in range(i + 1, len(means)))
    images = []
    targets = []
    for sample in samples[:16]:
        image, target = prepare_detection(sample, _SIZE, device)
        images.append(image)
        targets.append(target)
    oracle = _oracle(model, torch.stack(images), targets) if images else {}
    oracle_summary = {
        mode: {"ap50": _num(oracle[mode]["ap50"]), "recallAt50": _num(oracle[mode].get("recallAt50"))}
        for mode in ("groundTruthClass", "groundTruthCenter", "groundTruthSize", "groundTruthGeometry", "rankMatchedFirst")
        if mode in oracle
    }
    return {
        "images": len(samples),
        "flipFeatureCosine": _mean(flip_cosine),
        "withinClassCosine": _mean(within),
        "betweenClassCosine": _mean(between),
        "flags": flags,
        "oracleProbe": oracle_summary,
        "oracleReplacements": {
            "groundTruthClass": "Matched-query logits are replaced. Boxes stay predicted.",
            "groundTruthCenter": "Matched-query center is replaced. Width, height, and class stay predicted.",
            "groundTruthSize": "Matched-query width and height are replaced. Center and class stay predicted.",
            "groundTruthGeometry": "Matched-query box is replaced. Class and score stay predicted.",
            "rankMatchedFirst": "Decoded scores are reordered so the matched box ranks first. Boxes and classes stay predicted.",
        },
        "examples": rows[:40],
    }


def _save(path: Path, model, optimizer, step: int, resets: int, manifest: dict, generator: torch.Generator, counts: list[int]) -> None:
    save_research_checkpoint(
        path,
        model,
        optimizer,
        global_step=step,
        training={"name": _RULE, "seed": _SEED, "resetStep": _RESET, "epochs": _EPOCHS, "classWeights": None, "initialization": "random", "horizontalFlip": PROBABILITY},
        model_config={"queries": 64, "parameters": 822_407, "sigma": 0.01},
        data_order=[str(row["sha256"]) for row in manifest["images"]],
        sample_position=step % 256,
        best={"metric": "validationAp50To95"},
        role="snapshot",
        git=git_provenance(_ROOT),
        extra={
            "resets": resets,
            "rule": _RULE,
            "fingerprint": _FINGERPRINT,
            "flipProbability": PROBABILITY,
            "flipCounts": counts,
            "augmentationGenerator": generator.get_state(),
        },
    )


def _compatibility(manifest: dict) -> dict[str, object]:
    if manifest.get("fingerprint") != _FINGERPRINT or manifest.get("selected") != 1024:
        raise RuntimeError("The frozen 1,024-image manifest does not match v0.3.5.")
    selected = json.loads((_A0 / "selected.json").read_text(encoding="utf-8"))
    if int(selected["selected"]["epoch"]) != 10:
        raise RuntimeError("The A0 selected checkpoint is not epoch 10.")
    payload = torch.load(_A0 / "seed-4101-epoch-10.pt", map_location="cpu", weights_only=False)
    if int(payload["globalStep"]) != 2560:
        raise RuntimeError("The epoch-10 file is not step 2560.")
    if payload["extra"].get("fingerprint") != _FINGERPRINT:
        raise RuntimeError("The epoch-10 checkpoint belongs to a different manifest.")
    record = {
        "a0Reuse": True,
        "reason": "Same manifest, seed 4101, random initialization, AdamW, one reset at step 300, original losses, and no augmentation.",
        "selectedEpoch": 10,
        "selectedStep": 2560,
        "fingerprint": _FINGERPRINT,
        "directionalClasses": directional_class_names(),
    }
    _write(_RUNS / "baseline-compatibility.json", record)
    return record


def main() -> None:
    started = time.perf_counter()
    _RUNS.mkdir(parents=True, exist_ok=True)
    if not (_RUNS / "config.json").is_file():
        _write(_RUNS / "config.json", {"rule": _RULE, "flipProbability": PROBABILITY, "epochs": _EPOCHS, "milestones": list(_MILESTONES), "screening": _SCREENING, "augmentation": "horizontal flip of the letterboxed network input"})
    device = _device()
    manifest = json.loads((_A0 / "manifest.json").read_text(encoding="utf-8"))
    _compatibility(manifest)
    samples = load_manifest()
    training = _load_split([sample for sample in samples if sample.get("split") == "train"], {str(row["sha256"]) for row in manifest["images"]})
    validation = development_samples(samples, "val", representatives_only=False)
    if len(training) != 1024:
        raise RuntimeError(f"The manifest resolved to {len(training)} training images.")
    if not (_RUNS / "equivariance-a0.json").is_file():
        model = AirportVisionNetV2().to(device)
        load_research_checkpoint(_A0 / "seed-4101-epoch-10.pt", model, policy="weights-only")
        record = {
            "train": measure_equivariance(model, _probe(training, 32), device, "a0-train"),
            "validation": measure_equivariance(model, _probe(validation, 32), device, "a0-val"),
            "representation": measure_representation(model, _probe(validation, 32), device),
        }
        _write(_RUNS / "equivariance-a0.json", record)
        print(json.dumps({"equivariance": "a0", "validationCenterPx": record["validation"]["queryIndex"]["center"]}), flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if not (_RUNS / "profile.json").is_file():
        _write(_RUNS / "profile.json", _profile(AirportVisionNetV2().to(device), device))
    from app.research.airportvisionnet.v2.scale import _cache_training

    images, targets = _cache_training(manifest, samples)
    latest = _RUNS / "seed-4101-latest.pt"
    counts = [0] * len(manifest["images"])
    generator = torch.Generator()
    if latest.is_file():
        model = AirportVisionNetV2().to(device)
        optimizer = new_adamw(model)
        payload = load_research_checkpoint(latest, model, optimizer, policy="exact")
        _move_optimizer(optimizer, device)
        completed = int(payload["globalStep"])
        resets = int(payload["extra"]["resets"])
        counts = [int(value) for value in payload["extra"]["flipCounts"]]
        generator.set_state(payload["extra"]["augmentationGenerator"])
        if payload["extra"].get("fingerprint") != _FINGERPRINT or float(payload["extra"].get("flipProbability", -1)) != PROBABILITY:
            raise RuntimeError("Resume checkpoint is not the horizontal-flip experiment.")
    else:
        torch.manual_seed(_SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(_SEED)
        generator.manual_seed(_SEED)
        model = AirportVisionNetV2().to(device)
        if model.parameter_count() != 822_407:
            raise RuntimeError("The flip experiment is the Nano detector.")
        optimizer = new_adamw(model)
        completed = 0
        resets = 0
    history_path = _RUNS / "history.json"
    history_rows = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    endpoint = _EPOCHS * 256
    groups = manifest["batchGroups"]
    clipped = 0
    steps_seen = 0

    def evaluate_epoch(step: int) -> None:
        if step % 256 != 0:
            return
        epoch = step // 256
        if epoch not in _MILESTONES or any(int(row["epoch"]) == epoch for row in history_rows):
            return
        metrics = score_samples(model, validation, device)
        row = {"epoch": epoch, "step": step, "ap50": metrics["ap50"], "ap50To95": metrics["ap50To95"], "recallAt50": metrics["recallAt50"], "precisionAt50": metrics["precisionAt50"], "medianCenterPx": metrics["medianCenterPx"], "metrics": metrics}
        history_rows.append(row)
        _write(history_path, history_rows)
        _write(_RUNS / f"epoch-{epoch}.json", row)
        _save(_RUNS / f"seed-4101-epoch-{epoch}.pt", model, optimizer, step, resets, manifest, generator, counts)
        print(json.dumps({"epoch": epoch, "ap50": metrics["ap50"], "ap50To95": metrics["ap50To95"], "recall": metrics["recallAt50"], "center": metrics["medianCenterPx"]}), flush=True)

    evaluate_epoch(completed)
    while completed < endpoint:
        group = [int(index) for index in groups[completed % len(groups)]]
        batch = images[group].to(device)
        moved = [_move(targets[index], device) for index in group]
        _apply_flips(batch, moved, group, generator, counts)
        parts = _step_parts(model, optimizer, batch, moved)
        completed += 1
        steps_seen += 1
        clipped += int(bool(parts["clipped"]))
        if completed == _RESET and resets == 0:
            reseed_historical_boundary(_SEED)
            optimizer, resets = reset_optimizer(model, completed, resets)
        if completed % 100 == 0:
            print(json.dumps({"update": completed, "epoch": completed / 256, "loss": _num(float(parts["total"])), "classification": _num(float(parts["classification"])), "box": _num(float(parts["boxL1"])), "giou": _num(float(parts["giou"])), "attention": _num(float(parts["attention"])), "grad": _num(float(parts["gradNorm"])), "updateNorm": _num(float(parts["updateNorm"]))}), flush=True)
            _save(latest, model, optimizer, completed, resets, manifest, generator, counts)
            _write(
                _RUNS / "status.json",
                {
                    "phase": "v0.3.6-horizontal-flip",
                    "pid": os.getpid(),
                    "globalStep": completed,
                    "epoch": completed / 256,
                    "endpoint": endpoint,
                    "resets": resets,
                    "loss": _num(float(parts["total"])),
                    "fingerprint": _FINGERPRINT,
                    "flipProbability": PROBABILITY,
                    "flipImages": sum(1 for value in counts if value),
                    "flipExposures": sum(counts),
                    "clippedFraction": _num(clipped / steps_seen) if steps_seen else None,
                    "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.flip_train",
                    "elapsedSeconds": _num(time.perf_counter() - started),
                },
            )
        if completed % 256 == 0:
            _save(latest, model, optimizer, completed, resets, manifest, generator, counts)
            evaluate_epoch(completed)
            _write(
                _RUNS / "status.json",
                {
                    "phase": "v0.3.6-horizontal-flip",
                    "pid": os.getpid(),
                    "globalStep": completed,
                    "epoch": completed // 256,
                    "endpoint": endpoint,
                    "resets": resets,
                    "fingerprint": _FINGERPRINT,
                    "flipProbability": PROBABILITY,
                    "flipImages": sum(1 for value in counts if value),
                    "flipExposures": sum(counts),
                    "clippedFraction": _num(clipped / steps_seen) if steps_seen else None,
                    "resume": r".\.venv\Scripts\python -m app.research.airportvisionnet.v2.flip_train",
                    "elapsedSeconds": _num(time.perf_counter() - started),
                },
            )
    if history_rows:
        from app.research.airportvisionnet.v2.coverage_scale import select_checkpoint

        best = select_checkpoint(history_rows)
        chosen = next(row for row in history_rows if int(row["step"]) == int(best["step"]))
        checkpoint = _RUNS / f"seed-4101-epoch-{int(chosen['epoch'])}.pt"
        _write(_RUNS / "selected.json", {"rule": "highest validation AP50-95, then AP50, then earlier step", "checkpoint": str(checkpoint), "selected": {key: chosen[key] for key in ("epoch", "step", "ap50", "ap50To95", "recallAt50", "precisionAt50", "medianCenterPx")}})
        if not (_RUNS / "equivariance-a1.json").is_file():
            chosen_model = AirportVisionNetV2().to(device)
            load_research_checkpoint(checkpoint, chosen_model, policy="weights-only")
            _write(
                _RUNS / "equivariance-a1.json",
                {
                    "train": measure_equivariance(chosen_model, _probe(training, 32), device, "a1-train"),
                    "validation": measure_equivariance(chosen_model, _probe(validation, 32), device, "a1-val"),
                    "representation": measure_representation(chosen_model, _probe(validation, 32), device),
                },
            )
            _write(_RUNS / "training-score.json", score_samples(chosen_model, training, device))
            print(json.dumps({"equivariance": "a1", "epoch": int(chosen["epoch"])}), flush=True)
    print(json.dumps({"flip": "complete", "step": completed, "flips": sum(counts)}), flush=True)


if __name__ == "__main__":
    main()
