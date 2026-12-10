"""Seed-4101 screen for the two sub-cell candidates.

The default AirportVisionNet forward is not changed. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.subcell_train
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from torch import nn

from app.research.airportvisionnet.evaluation_stability import _cone_sample, _device, _four_samples
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.sanity import _overlay
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy
from app.research.airportvisionnet.v2.criterion import set_criterion, supervision_roles
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.learning_audit import _counts
from app.research.airportvisionnet.v2.memorize import _NAMES, _score
from app.research.airportvisionnet.v2.recovery import _build, _ordered
from app.research.airportvisionnet.v2.stability import _SIGMA, _assignment, _gate1, _write_attention
from app.research.airportvisionnet.v2.subcell import SubcellExperiment, global_token_count
from app.research.airportvisionnet.v2.visual_path import _localization

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_RECORD = _DOCS / "airportvisionnet-v0.2.4-screen.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "subcell"
_OVERLAYS = _DOCS / "airportvisionnet-v0.2.4-overlays"
_STEPS = 300


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _macs(model: nn.Module, images: torch.Tensor) -> int:
    total = 0

    def _hook(module: nn.Module, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total
        if isinstance(module, nn.Conv2d):
            spatial = output.shape[-2] * output.shape[-1]
            total += int(output.shape[0] * spatial * module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1] / module.groups)
        elif isinstance(module, nn.Linear):
            rows = inputs[0].numel() // inputs[0].shape[-1]
            total += int(rows * module.in_features * module.out_features)

    hooks = [module.register_forward_hook(_hook) for module in model.modules() if isinstance(module, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(images[:1])
    for hook in hooks:
        hook.remove()
    return total


def _narrow(model: nn.Module, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.eval()
    height, width = int(images.shape[-2]), int(images.shape[-1])
    with torch.no_grad():
        outputs = model(images)
    narrow_iou = []
    wide_iou = []
    narrow_center = []
    narrow_ratio = []
    wide_ratio = []
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
        if roles["query_index"].numel() == 0:
            continue
        chosen = outputs["boxes"][index].float()[roles["query_index"]]
        truth = roles["normalized"][roles["target_index"]]
        paired = box_iou(cxcywh_to_xyxy(chosen, height, width), cxcywh_to_xyxy(truth, height, width)).diag()
        gt_w = truth[:, 2] * width
        center = torch.stack(((chosen[:, 0] - truth[:, 0]) * width, (chosen[:, 1] - truth[:, 1]) * height), dim=-1).norm(dim=-1)
        ratio = chosen[:, 2] * width / gt_w.clamp(min=1e-3)
        for row in range(chosen.shape[0]):
            sink_iou = narrow_iou if float(gt_w[row]) < 8 else wide_iou
            sink_ratio = narrow_ratio if float(gt_w[row]) < 8 else wide_ratio
            sink_iou.append(float(paired[row]))
            sink_ratio.append(float(ratio[row]))
            if float(gt_w[row]) < 8:
                narrow_center.append(float(center[row]))
    def _pack(values: list[float], ratios: list[float], centers: list[float] | None = None) -> dict[str, object]:
        ordered = sorted(ratios)
        median_ratio = ordered[len(ordered) // 2] if ordered else None
        ordered_center = sorted(centers) if centers is not None else []
        return {
            "count": len(values),
            "recall50": _num(sum(value >= 0.5 for value in values) / max(len(values), 1)),
            "medianIou": _num(sorted(values)[len(values) // 2]) if values else None,
            "medianWidthRatio": _num(median_ratio) if median_ratio is not None else None,
            "medianCenterPx": _num(ordered_center[len(ordered_center) // 2]) if ordered_center else None,
        }

    return {"narrow": _pack(narrow_iou, narrow_ratio, narrow_center), "wide": _pack(wide_iou, wide_ratio)}


def _train(kind: str, name: str, seed: int, images: torch.Tensor, targets: list[dict], device: torch.device) -> dict[str, object]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = SubcellExperiment(kind).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    height, width = int(images.shape[-2]), int(images.shape[-1])
    use_amp = device.type == "cuda"
    previous: list[list[int]] | None = None
    switches = 0
    trace = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    finite_run = True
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
            attention_sigma=_SIGMA,
        )
        if not torch.isfinite(loss.total):
            finite_run = False
            trace.append({"step": step, "finite": False})
            break
        loss.total.backward()
        finite = all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
        if not finite:
            finite_run = False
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
                "boxL1": _num(float(loss.box_l1.detach())),
                "giou": _num(float(loss.giou.detach())),
                "attention": _num(float(loss.attention.detach())),
                "switches": switches,
                "finite": finite,
            }
            trace.append(row)
            print(json.dumps({"train": name, "seed": seed, "kind": kind, **row}), flush=True)
    from app.research.airportvisionnet.v2.recovery import _visual

    scored = _score(model, images, targets)
    counts = _counts(model, images, targets)
    decoded_names = [_NAMES[index] for index in scored["decodedClassIndexes"]]
    allowed_mask = torch.zeros(targets[0]["supervised"].shape, dtype=torch.bool)
    for target in targets:
        allowed_mask = allowed_mask | target["supervised"].detach().cpu().bool()
    allowed = {name for index, name in enumerate(_NAMES) if bool(allowed_mask[index])}
    unsupervised = sorted(set(decoded_names) - allowed)
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        pooled = model(images[:1], pool=True)
    assignment = _assignment(outputs, targets, (height, width))
    visual = _visual(model, images[0], targets[0])
    pooled_center = _localization(pooled["boxes"], targets[0], height, width)["centerPixels"]
    minimum_iou = min((min(row["matchedIou"]) for row in assignment if row["matchedIou"]), default=0.0)
    stem = f"{name}-seed-{seed}"
    for index, target in enumerate(targets):
        decoded = decode_queries(outputs, (height, width), score_threshold=0.05)[index].detach().cpu()
        _overlay(images[index], target, decoded, _OVERLAYS / f"{stem}-image{index}-boxes.jpg")
        _write_attention(
            _OVERLAYS / f"{stem}-image{index}-attention.jpg",
            images[index],
            {**outputs, "logits": outputs["logits"][index : index + 1], "boxes": outputs["boxes"][index : index + 1], "weights": outputs["weights"][index : index + 1]},
            target,
        )
    path = _RUNS / f"{stem}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"architecture": "airportvisionnet-0.2", "version": f"0.2.4-{kind}", "kind": kind, "state": {key: value.detach().cpu() for key, value in model.state_dict().items()}}, path)
    return {
        "name": name,
        "kind": kind,
        "seed": seed,
        "parameters": model.parameter_count(),
        "tokens": global_token_count(height, width),
        "steps": _STEPS,
        "seconds": _num(time.perf_counter() - started),
        "peakGpuBytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
        "finite": finite_run,
        "switches": switches,
        "trace": trace,
        "scores": scored,
        "counts": counts,
        "assignment": assignment,
        "minimumAssignmentIou": _num(minimum_iou),
        "decodedClasses": decoded_names,
        "unsupervisedDecoded": unsupervised,
        "size": _narrow(model, images, targets),
        "visual": visual,
        "fullPathSpatialMeanCenterPixels": pooled_center,
        "checkpoint": str(path.relative_to(_ROOT)).replace("\\", "/"),
    }


def _save(record: dict[str, object]) -> None:
    _DOCS.mkdir(parents=True, exist_ok=True)
    temporary = _RECORD.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(_RECORD)


def main() -> None:
    device = _device()
    baseline = _build(4101, device).eval()
    image, _target = _cone_sample(device)
    macs = {
        "baseline": _macs(baseline, image.unsqueeze(0)),
        "phase": _macs(SubcellExperiment("phase").to(device).eval(), image.unsqueeze(0)),
        "local": _macs(SubcellExperiment("local").to(device).eval(), image.unsqueeze(0)),
    }
    record: dict[str, object] = {
        "version": "0.2.4-screen",
        "seed": 4101,
        "tokens": global_token_count(320, 320),
        "macs": macs,
        "parameters": {
            "baseline": baseline.parameter_count(),
            "phase": SubcellExperiment("phase").parameter_count(),
            "local": SubcellExperiment("local").parameter_count(),
        },
        "runs": {},
        "note": "Screen on seed 4101 only. Other seeds run only if this seed keeps Gate 1 and improves the four-image narrow boxes.",
    }
    cone_image, cone_target = _cone_sample(device)
    prepared, _descriptions = _four_samples(device)
    four_images = torch.stack([sample for sample, _target in prepared])
    four_targets = [target for _sample, target in prepared]
    for kind in ("phase", "local"):
        one = _train(kind, f"one-image-{kind}", 4101, cone_image.unsqueeze(0), [cone_target], device)
        one["gate1"] = bool(_gate1(one)) and bool(one["finite"]) and float(one["fullPathSpatialMeanCenterPixels"]) >= 40.0
        record["runs"][f"one-image-{kind}"] = one
        _save(record)
        print(json.dumps({"kind": kind, "gate1": one["gate1"], "ap50": one["scores"]["ap50"], "minIou": one["minimumAssignmentIou"]}), flush=True)
        if not one["gate1"]:
            continue
        four = _train(kind, f"four-image-{kind}", 4101, four_images, four_targets, device)
        scores = four["scores"]
        four["gate2"] = (
            float(scores["ap50"]) >= 0.90
            and float(scores["precisionAt50"]) >= 0.90
            and float(scores["recallAt50"]) >= 0.90
            and not four["unsupervisedDecoded"]
            and float(four["visual"]["blankPermutationL1"]) >= 0.01
            and float(four["fullPathSpatialMeanCenterPixels"]) >= 40.0
        )
        record["runs"][f"four-image-{kind}"] = four
        _save(record)
        print(json.dumps({"kind": kind, "gate2": four["gate2"], "ap50": scores["ap50"], "narrow": four["size"]["narrow"], "wide": four["size"]["wide"]}), flush=True)
    _save(record)
    print(json.dumps({"wrote": str(_RECORD)}), flush=True)


if __name__ == "__main__":
    main()
