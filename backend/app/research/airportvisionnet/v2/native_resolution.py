"""Native 640 px runs of the unchanged AirportVisionNet v0.2.1 decoder.

The four development images are 640 px. This loads those files at 640. It does
not resize a 320 tensor back up. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.native_resolution
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.evaluation_stability import _device
from app.research.airportvisionnet.four_image_sanity import select_images
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.sanity import _images_with, _overlay
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.geometry_audit import _attention_geometry
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _score
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.recovery import _ordered, _visual
from app.research.airportvisionnet.v2.stability import _assignment, _write_attention
from app.research.airportvisionnet.v2.stability_probe import _duplicates
from app.research.airportvisionnet.v2.subcell import SubcellExperiment, global_token_count
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.5-native.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "native"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.5-overlays"
_BASELINE_320 = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "stability" / "four-image-attention-1-seed-4101.pt"
_STEPS = 300
_NARROW_SOURCE_PX = 16.0
_SIZE = 640


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def bandwidth(size: int, sigma: float) -> dict[str, float]:
    """Gaussian width in pixels and in stride-8 cells. Sigma is a fraction of the input."""
    if size <= 0 or sigma <= 0:
        raise ValueError("Bandwidth needs a positive input size and sigma.")
    pixels = sigma * size
    return {"sigma": sigma, "pixels": _num(pixels), "stride8Cells": _num(pixels / 8.0)}


def _selected() -> list[dict]:
    return select_images(development_samples(load_manifest(), "train", representatives_only=True))


def _load_split(size: int, device: torch.device) -> tuple[torch.Tensor, list[dict], list[dict]]:
    selected = _selected()
    prepared = []
    identities = []
    for image_index, row in enumerate(selected):
        sample = row["sample"]
        frame = letterbox_params(int(sample["width"]), int(sample["height"]), size)
        if size == _SIZE and (frame.pad_x or frame.pad_y or frame.resized_width != int(sample["width"])):
            raise RuntimeError(f"{row['description']['role']} is not a 1:1 640 load. Refusing to upscale.")
        image, target = prepare_detection(sample, size, device)
        prepared.append((image, target))
        scale = frame.resized_width / int(sample["width"])
        box_index = 0
        for box in sample["detection_boxes"]:
            compact = CANONICAL_TO_DETECTION.get(int(box["classId"]))
            if compact is None:
                continue
            source_w = float(box["width"]) * int(sample["width"])
            source_h = float(box["height"]) * int(sample["height"])
            identities.append(
                {
                    "image": image_index,
                    "targetIndex": box_index,
                    "role": row["description"]["role"],
                    "className": _NAMES[compact],
                    "sourceWh": [_num(source_w), _num(source_h)],
                    "bin": "narrow" if source_w < _NARROW_SOURCE_PX else "wide",
                    "scale": _num(scale),
                }
            )
            box_index += 1
    images = torch.stack([sample for sample, _target in prepared])
    targets = [target for _sample, target in prepared]
    return images, targets, identities


def _cone(device: torch.device, size: int) -> tuple[torch.Tensor, dict]:
    train = development_samples(load_manifest(), "train", representatives_only=True)
    train.sort(key=lambda sample: str(sample["sha256"]))
    image, target = prepare_detection(_images_with(train, 25, 1)[0], size, device)
    mask = torch.zeros_like(target["supervised"])
    mask[CANONICAL_TO_DETECTION[25]] = True
    target["supervised"] = mask
    return image, target


def _profile(device: torch.device, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    if device.type != "cuda":
        return {"device": "cpu"}
    properties = torch.cuda.get_device_properties(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = AirportVisionNetV2().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        outputs = model(images)
    loss = set_criterion(outputs, targets, (int(images.shape[-2]), int(images.shape[-1])), background_norm="matched", attention_weight=1.0, attention_sigma=0.01)
    loss.total.backward()
    peak = int(torch.cuda.max_memory_allocated(device))
    tokens = int(outputs["coordinates"].shape[0])
    del loss, outputs, optimizer, model
    torch.cuda.empty_cache()
    return {
        "name": properties.name,
        "totalBytes": int(properties.total_memory),
        "peakTrainStepBytes": peak,
        "tokens": tokens,
        "batch": int(images.shape[0]),
        "input": int(images.shape[-1]),
        "fits12Gb": peak < 11 * 1024 ** 3,
    }


def _latency(model: torch.nn.Module, images: torch.Tensor) -> float:
    device = images.device
    model.eval()
    with torch.no_grad():
        for _repeat in range(5):
            model(images[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _repeat in range(20):
            model(images[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
    return _num((time.perf_counter() - started) / 20 * 1000)


def _objects(model: torch.nn.Module, images: torch.Tensor, targets: list[dict], identities: list[dict]) -> list[dict]:
    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        outputs = model(images)
    if not identities:
        return []
    rows = []
    by_key = {(row["image"], row["targetIndex"]): row for row in identities}
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
        query_index = roles["query_index"]
        target_index = roles["target_index"]
        chosen = outputs["boxes"][index].float()[query_index]
        truth = roles["normalized"][target_index]
        paired = box_iou(cxcywh_to_xyxy(chosen, height, width), cxcywh_to_xyxy(truth, height, width)).diag()
        attention = _attention_geometry(outputs["weights"][index], outputs["coordinates"], query_index, truth, height, width)
        labels = target["labels"]
        probability = torch.softmax(outputs["logits"][index].float(), dim=-1)
        predicted = probability[:, :-1].argmax(-1)
        for row in range(int(query_index.shape[0])):
            identity = by_key[(index, int(target_index[row]))]
            scale = float(identity["scale"])
            center_network = float(torch.stack(((chosen[row, 0] - truth[row, 0]) * width, (chosen[row, 1] - truth[row, 1]) * height)).norm())
            source_w, source_h = identity["sourceWh"]
            short_side = max(min(float(source_w), float(source_h)), 1e-3)
            pred_w = float(chosen[row, 2]) * width / scale
            pred_h = float(chosen[row, 3]) * height / scale
            rows.append(
                {
                    **identity,
                    "iou": _num(float(paired[row])),
                    "sourceCenterPx": _num(center_network / scale),
                    "centerOverShortSide": _num((center_network / scale) / short_side),
                    "widthRatio": _num(pred_w / max(float(source_w), 1e-3)),
                    "heightRatio": _num(pred_h / max(float(source_h), 1e-3)),
                    "predictedClass": _NAMES[int(predicted[query_index[row]])],
                    "entropyFraction": _num(float(attention["entropyFraction"][row])),
                    "massInside": _num(float(attention["massInside"][row])),
                }
            )
    rows.sort(key=lambda row: (int(row["image"]), int(row["targetIndex"])))
    return rows


def _summarize(rows: list[dict]) -> dict[str, object]:
    def _pack(chosen: list[dict]) -> dict[str, object]:
        if not chosen:
            return {"count": 0}
        ordered_center = sorted(float(row["sourceCenterPx"]) for row in chosen)
        ordered_ratio = sorted(float(row["widthRatio"]) for row in chosen)
        ordered_iou = sorted(float(row["iou"]) for row in chosen)
        return {
            "count": len(chosen),
            "recall50": _num(sum(float(row["iou"]) >= 0.5 for row in chosen) / len(chosen)),
            "medianIou": _num(ordered_iou[len(ordered_iou) // 2]),
            "medianSourceCenterPx": _num(ordered_center[len(ordered_center) // 2]),
            "medianCenterOverShortSide": _num(sorted(float(row["centerOverShortSide"]) for row in chosen)[len(chosen) // 2]),
            "medianWidthRatio": _num(ordered_ratio[len(ordered_ratio) // 2]),
            "medianHeightRatio": _num(sorted(float(row["heightRatio"]) for row in chosen)[len(chosen) // 2]),
            "medianMassInside": _num(sorted(float(row["massInside"]) for row in chosen)[len(chosen) // 2]),
        }

    return {
        "objects": len(rows),
        "narrow": _pack([row for row in rows if row["bin"] == "narrow"]),
        "wide": _pack([row for row in rows if row["bin"] == "wide"]),
        "recoveredFrom320Miss": sum(float(row.get("baseline320Iou", 1.0)) < 0.5 <= float(row["iou"]) for row in rows),
        "stillMissed": sum(float(row["iou"]) < 0.5 for row in rows),
    }


def _attach_baseline(rows: list[dict], baseline: list[dict]) -> None:
    lookup = {(row["image"], row["targetIndex"]): row for row in baseline}
    for row in rows:
        previous = lookup[(row["image"], row["targetIndex"])]
        row["baseline320Iou"] = previous["iou"]
        row["baseline320SourceCenterPx"] = previous["sourceCenterPx"]
        row["baseline320WidthRatio"] = previous["widthRatio"]


def _train_model(kind: str, window: float, seed: int, device: torch.device) -> torch.nn.Module:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    if kind == "baseline":
        return AirportVisionNetV2().to(device)
    return SubcellExperiment("local", window=window).to(device)


def _train(
    name: str,
    kind: str,
    sigma: float,
    window: float,
    seed: int,
    images: torch.Tensor,
    targets: list[dict],
    identities: list[dict],
    device: torch.device,
) -> dict[str, object]:
    model = _train_model(kind, window, seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    previous: list[list[int]] | None = None
    switches = 0
    trace = []
    finite_run = True
    started = time.perf_counter()
    for step in range(_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            outputs = model(images)
        loss = set_criterion(
            outputs,
            targets,
            (height, width),
            background_norm="matched",
            attention_weight=1.0,
            attention_sigma=sigma,
        )
        if not torch.isfinite(loss.total):
            finite_run = False
            trace.append({"step": step, "finite": False})
            break
        loss.total.backward()
        finite = all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        finite_run = finite_run and finite
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        order = []
        for index, target in enumerate(targets):
            roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
            image_order = _ordered(roles, int(target["labels"].shape[0]))
            if previous is not None:
                switches += sum(int(left != right) for left, right in zip(image_order, previous[index], strict=False))
            order.append(image_order)
        previous = order
        if step % 40 == 0 or step == _STEPS - 1:
            row = {
                "step": step,
                "loss": _num(float(loss.total.detach())),
                "boxL1": _num(float(loss.box_l1.detach())),
                "giou": _num(float(loss.giou.detach())),
                "attention": _num(float(loss.attention.detach())),
                "finite": finite,
            }
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, **row}), flush=True)
            if step == 0 and int(outputs["coordinates"].shape[0]) != global_token_count(height, width):
                raise RuntimeError("Token count does not match the input resolution.")
    seconds = time.perf_counter() - started
    scored = _score(model, images, targets)
    counts = _counts(model, images, targets)
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    decoded_names = [_NAMES[index] for index in scored["decodedClassIndexes"]]
    allowed = torch.zeros(targets[0]["supervised"].shape, dtype=torch.bool)
    for target in targets:
        allowed = allowed | target["supervised"].detach().cpu().bool()
    unsupervised = sorted(set(decoded_names) - {name for index, name in enumerate(_NAMES) if bool(allowed[index])})
    visual = _visual(model, images[0], targets[0])
    objects = _objects(model, images, targets, identities)
    duplicates = []
    for index, target in enumerate(targets):
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)[index].detach().cpu()
        boxes = decoded[:, :4] if decoded.numel() else torch.zeros((0, 4))
        duplicates.append(_duplicates(boxes, target["boxes"].detach().cpu()))
        _overlay(images[index], target, decoded, _OVERLAYS / f"{name}-seed-{seed}-image{index}-boxes.jpg")
        _write_attention(
            _OVERLAYS / f"{name}-seed-{seed}-image{index}-attention.jpg",
            images[index],
            {**outputs, "logits": outputs["logits"][index : index + 1], "boxes": outputs["boxes"][index : index + 1], "weights": outputs["weights"][index : index + 1]},
            target,
        )
    path = _RUNS / f"{name}-seed-{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "airportvisionnet-0.2",
            "version": f"0.2.5-{kind}",
            "kind": kind,
            "sigma": sigma,
            "window": window,
            "input": height,
            "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
        path,
    )
    return {
        "name": name,
        "kind": kind,
        "sigma": sigma,
        "bandwidth": bandwidth(height, sigma),
        "window": window,
        "seed": seed,
        "input": height,
        "parameters": model.parameter_count() if kind == "baseline" else model.parameter_count(),
        "tokens": global_token_count(height, width),
        "steps": _STEPS,
        "seconds": _num(seconds),
        "stepsPerSecond": _num(_STEPS / max(seconds, 1e-6)),
        "latencyMs": _latency(model, images),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "finite": finite_run,
        "switches": switches,
        "trace": trace,
        "scores": scored,
        "counts": counts,
        "assignment": _assignment(outputs, targets, (height, width)),
        "duplicates": duplicates,
        "decodedClasses": decoded_names,
        "unsupervisedDecoded": unsupervised,
        "visual": visual,
        "objects": objects,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def _baseline_320(device: torch.device) -> list[dict]:
    images, targets, identities = _load_split(320, device)
    model = AirportVisionNetV2().to(device).eval()
    load_checkpoint(_BASELINE_320, model)
    return _objects(model, images, targets, identities)


def main() -> None:
    device = _device()
    images, targets, identities = _load_split(_SIZE, device)
    if sum(row["bin"] == "narrow" for row in identities) != 36 or len(identities) != 51:
        raise RuntimeError(f"Size bins drifted: {len(identities)} objects.")
    record: dict[str, object] = {}
    if _RECORD.is_file():
        record = json.loads(_RECORD.read_text(encoding="utf-8"))
    record.setdefault("input", _SIZE)
    record.setdefault("identities", identities)
    record.setdefault("bandwidth", {"relative": bandwidth(_SIZE, 0.02), "absolute": bandwidth(_SIZE, 0.01), "at320": bandwidth(320, 0.02)})
    record.setdefault("runs", {})
    if "profile" not in record:
        print(json.dumps({"stage": "profile"}), flush=True)
        record["profile"] = _profile(device, images, targets)
        record["profile"]["parameters"] = AirportVisionNetV2().parameter_count()
        record["profile"]["tokensAt640"] = global_token_count(640, 640)
        record["profile"]["tokensAt320"] = global_token_count(320, 320)
        _save(record)
        print(json.dumps({"profile": record["profile"]}), flush=True)
    if device.type == "cuda" and not record["profile"].get("fits12Gb", False):
        record["decision"] = "The 640 px training step does not fit in 12 GB. No training was started."
        _save(record)
        return
    if "baseline320" not in record:
        record["baseline320"] = _baseline_320(device)
        _save(record)
    runs = record["runs"]
    plan = [
        ("four-image-sigma-002", "baseline", 0.02, 32.0),
        ("four-image-sigma-001", "baseline", 0.01, 32.0),
    ]
    for name, kind, sigma, window in plan:
        if name in runs:
            continue
        print(json.dumps({"start": name, "sigma": sigma}), flush=True)
        result = _train(name, kind, sigma, window, 4101, images, targets, identities, device)
        _attach_baseline(result["objects"], record["baseline320"])
        result["summary"] = _summarize(result["objects"])
        runs[name] = result
        record["runs"] = runs
        _save(record)
        print(json.dumps({"done": name, "ap50": result["scores"]["ap50"], "summary": result["summary"]}), flush=True)
    finished = [runs[name] for name, *_rest in plan if name in runs]
    if len(finished) < 2:
        return
    best = max(finished, key=lambda row: float(row["scores"]["ap50"]))
    record["selectedSigma"] = best["sigma"]
    if "localProfile" not in record and device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        local = SubcellExperiment("local", window=64.0).to(device).train()
        optimizer = torch.optim.AdamW(local.parameters(), lr=1e-4)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = local(images)
        loss = set_criterion(outputs, targets, (_SIZE, _SIZE), background_norm="matched", attention_weight=1.0, attention_sigma=float(best["sigma"]))
        loss.total.backward()
        record["localProfile"] = {"peakTrainStepBytes": int(torch.cuda.max_memory_allocated(device)), "parameters": local.parameter_count(), "tokens": int(outputs["coordinates"].shape[0])}
        del loss, outputs, optimizer, local
        torch.cuda.empty_cache()
        _save(record)
        print(json.dumps({"localProfile": record["localProfile"]}), flush=True)
    if device.type == "cuda" and int(record.get("localProfile", {}).get("peakTrainStepBytes", 0)) >= 11 * 1024 ** 3:
        record["decision"] = "The 640 px local refinement step does not fit in 12 GB."
        _save(record)
        print(json.dumps({"decision": record["decision"]}), flush=True)
        return
    for window in (32.0, 64.0):
        name = f"four-image-local-w{int(window)}"
        if name in runs:
            continue
        print(json.dumps({"start": name, "sigma": best["sigma"], "window": window}), flush=True)
        result = _train(name, "local", float(best["sigma"]), window, 4101, images, targets, identities, device)
        _attach_baseline(result["objects"], record["baseline320"])
        result["summary"] = _summarize(result["objects"])
        runs[name] = result
        record["runs"] = runs
        _save(record)
        print(json.dumps({"done": name, "ap50": result["scores"]["ap50"], "summary": result["summary"]}), flush=True)
    promising = [row for row in runs.values() if row.get("input") == _SIZE and float(row["scores"]["ap50"]) >= 0.75 and str(row["name"]).startswith("four-image")]
    record["promising"] = [row["name"] for row in promising]
    if promising:
        chosen = max(promising, key=lambda row: float(row["scores"]["ap50"]))
        cone_image, cone_target = _cone(device, _SIZE)
        gate_name = f"one-image-{chosen['kind']}-w{int(float(chosen['window']))}"
        if gate_name not in runs:
            gate = _train(gate_name, str(chosen["kind"]), float(chosen["sigma"]), float(chosen["window"]), 4101, cone_image.unsqueeze(0), [cone_target], [], device)
            assignment = gate["assignment"][0]["matchedIou"]
            counts = gate["counts"]
            gate["gate1"] = (
                len(assignment) == 4
                and all(float(value) >= 0.5 for value in assignment)
                and int(counts["tp"]) == 4
                and int(counts["fp"]) == 0
                and not gate["unsupervisedDecoded"]
                and float(gate["visual"]["blankPermutationL1"]) >= 0.01
                and float(gate["visual"]["spatialMeanCenterPixels"]) >= 80.0
            )
            runs[gate_name] = gate
            record["runs"] = runs
            _save(record)
            print(json.dumps({"gate1": gate["gate1"], "ap50": gate["scores"]["ap50"]}), flush=True)
        if runs[gate_name].get("gate1"):
            for seed in (4102, 4103):
                key = f"{chosen['name']}-seed-{seed}"
                if key in runs:
                    continue
                result = _train(str(chosen["name"]), str(chosen["kind"]), float(chosen["sigma"]), float(chosen["window"]), seed, images, targets, identities, device)
                _attach_baseline(result["objects"], record["baseline320"])
                result["summary"] = _summarize(result["objects"])
                runs[key] = result
                record["runs"] = runs
                _save(record)
        else:
            record["decision"] = "The best 640 px run missed Gate 1. Seeds 4102 and 4103 were not started."
    else:
        record["decision"] = "No 640 px configuration reached AP50 0.75 on seed 4101. Other seeds and the sixteen-image gate were not started."
    _save(record)
    print(json.dumps({"wrote": str(_RECORD), "decision": record.get("decision"), "promising": record.get("promising")}), flush=True)


if __name__ == "__main__":
    main()
