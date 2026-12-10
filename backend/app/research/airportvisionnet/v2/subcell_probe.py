"""Frozen-feature and local-crop probes for sub-cell geometry.

The four development images and the v0.2.2 checkpoints stay fixed. Probes
train on synthetic rectangles or on leave-one-image shifts. They do not update
the detector. Run from ``backend``:

    .\\.venv\\Scripts\\python -m app.research.airportvisionnet.v2.subcell_probe
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.evaluation_stability import _device, _four_samples
from app.research.airportvisionnet.four_image_sanity import select_images
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.metrics import box_iou
from app.research.airportvisionnet.records import development_samples, load_manifest, prepare_detection
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.criterion import supervision_roles
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.subcell import LocalRefiner, global_token_count, local_sample, space_to_depth

_ROOT = Path(__file__).resolve().parents[5]
_DOCS = _ROOT / "docs" / "research"
_AUDIT = _DOCS / "airportvisionnet-v0.2.3-geometry-audit.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "stability"
_RECORD = _DOCS / "airportvisionnet-v0.2.4-subcell-probe.json"
_TRAIN_WIDTHS = (2.0, 4.0, 8.0, 12.0)
_TEST_WIDTHS = (1.0, 3.0, 5.0, 6.0, 7.0)


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return _num(ordered[index])


def _median(values: list[float]) -> float | None:
    return _percentile(values, 0.5)


def _reconcile() -> dict[str, object]:
    audit = json.loads(_AUDIT.read_text(encoding="utf-8"))
    seeds = {}
    for seed, payload in audit["seeds"].items():
        rows = payload["objects"]
        groups: dict[str, list[dict]] = {}
        for row in rows:
            width, height = float(row["gtWhPx"][0]), float(row["gtWhPx"][1])
            narrow = width < 8.0
            failed = float(row["iou"]) < 0.5
            key = f"{row['className']}|{'narrow' if narrow else 'wide'}|{'miss' if failed else 'hit'}"
            groups.setdefault(key, []).append(row)
        summary = []
        for key, bucket in sorted(groups.items()):
            name, span, outcome = key.split("|")
            summary.append(
                {
                    "className": name,
                    "span": span,
                    "outcome": outcome,
                    "count": len(bucket),
                    "medianCenterPx": _median([float(row["centerPx"]) for row in bucket]),
                    "medianIou": _median([float(row["iou"]) for row in bucket]),
                    "medianWidthRatio": _median([float(row["widthRatio"]) for row in bucket]),
                    "medianHeightRatio": _median([float(row["heightRatio"]) for row in bucket]),
                    "medianWidthPx": _median([float(row["gtWhPx"][0]) for row in bucket]),
                    "medianArea": _median([float(row["area"]) for row in bucket]),
                }
            )
        def _band(predicate) -> dict[str, object]:
            chosen = [row for row in rows if predicate(row)]
            centers = [float(row["centerPx"]) for row in chosen]
            return {
                "count": len(chosen),
                "medianCenterPx": _median(centers),
                "centerP90": _percentile(centers, 0.9),
                "maxCenterPx": _num(max(centers)) if centers else None,
                "below1px": sum(center < 1 for center in centers),
                "below5px": sum(center < 5 for center in centers),
                "below8px": sum(center < 8 for center in centers),
                "below16px": sum(center < 16 for center in centers),
                "below32px": sum(center < 32 for center in centers),
                "atLeast32px": sum(center >= 32 for center in centers),
            }

        narrow_rows = [row for row in rows if float(row["gtWhPx"][0]) < 8.0]
        seeds[seed] = {
            "objects": len(rows),
            "narrowWidth": len(narrow_rows),
            "narrowAndCorrect": sum(float(row["iou"]) >= 0.5 for row in narrow_rows),
            "narrowAndMiss": sum(float(row["iou"]) < 0.5 for row in narrow_rows),
            "wideAndCorrect": sum(float(row["gtWhPx"][0]) >= 8.0 and float(row["iou"]) >= 0.5 for row in rows),
            "wideAndMiss": sum(float(row["gtWhPx"][0]) >= 8.0 and float(row["iou"]) < 0.5 for row in rows),
            "shorterThan8AndMiss": sum(float(row["gtWhPx"][1]) < 8.0 and float(row["iou"]) < 0.5 for row in rows),
            "widthBelow1": sum(float(row["gtWhPx"][0]) < 1.0 for row in rows),
            "kinds": payload["summary"]["kinds"],
            "classMismatch": payload["summary"]["classMismatch"],
            "detectionAp50": payload["baselineDetection"]["ap50"],
            "matchedMeanIou": payload["summary"]["meanIou"],
            "decodedMeanMatchedIou": payload["baselineDetection"]["meanMatchedIou"],
            "oracleAp50": {mode: payload["oracleDetection"][mode]["ap50"] for mode in payload["oracleDetection"]},
            "bands": {
                "narrowHit": _band(lambda row: float(row["gtWhPx"][0]) < 8 and float(row["iou"]) >= 0.5),
                "narrowMiss": _band(lambda row: float(row["gtWhPx"][0]) < 8 and float(row["iou"]) < 0.5),
                "wideHit": _band(lambda row: float(row["gtWhPx"][0]) >= 8 and float(row["iou"]) >= 0.5),
                "wideMiss": _band(lambda row: float(row["gtWhPx"][0]) >= 8 and float(row["iou"]) < 0.5),
            },
            "byClass": summary,
        }
    return {
        "protocol": (
            "Baseline and oracle AP50 both call summarize_detections at threshold 0.05 "
            "with match-then-suppress. Macro AP50 is the unweighted mean of per-class AP50. "
            "matchedMeanIou is the Hungarian paired IoU. decodedMeanMatchedIou counts a miss as 0 "
            "after same-class decoded matching. Those two means are not interchangeable."
        ),
        "tokenCountAt320": global_token_count(320, 320),
        "seeds": seeds,
    }


def _letterbox() -> dict[str, object]:
    selected = select_images(development_samples(load_manifest(), "train", representatives_only=True))
    images = []
    destroyed = 0
    subpixel = 0
    total = 0
    for row in selected:
        sample = row["sample"]
        frame = letterbox_params(int(sample["width"]), int(sample["height"]), 320)
        _image, target = prepare_detection(sample, 320, torch.device("cpu"))
        boxes = target["boxes"]
        source_rows = []
        network_index = 0
        for box in sample["detection_boxes"]:
            if CANONICAL_TO_DETECTION.get(int(box["classId"])) is None:
                continue
            source_w = float(box["width"]) * int(sample["width"])
            source_h = float(box["height"]) * int(sample["height"])
            network_w = float(boxes[network_index, 2] - boxes[network_index, 0])
            network_h = float(boxes[network_index, 3] - boxes[network_index, 1])
            network_index += 1
            total += 1
            subpixel += int(network_w < 1.0 or network_h < 1.0)
            destroyed += int(min(source_w, source_h) >= 2.0 and min(network_w, network_h) < 1.0)
            source_rows.append(
                {
                    "classId": int(box["classId"]),
                    "sourcePx": [_num(source_w), _num(source_h)],
                    "networkPx": [_num(network_w), _num(network_h)],
                }
            )
        images.append(
            {
                "role": row["description"]["role"],
                "source": [int(sample["width"]), int(sample["height"])],
                "resized": [frame.resized_width, frame.resized_height],
                "pad": [frame.pad_x, frame.pad_y],
                "scale": [_num(frame.resized_width / int(sample["width"])), _num(frame.resized_height / int(sample["height"]))],
                "boxes": source_rows,
            }
        )
    return {"images": images, "objects": total, "networkMinSideBelow1px": subpixel, "sourceAtLeast2pxAndNetworkBelow1px": destroyed}


def _raw_maps(model: AirportVisionNetV2, images: torch.Tensor) -> dict[str, torch.Tensor]:
    encoder = model.encoder
    stride2 = encoder.stride2(images)
    raw4 = encoder.stride4(stride2)
    raw8 = encoder.stride8(raw4)
    raw16 = encoder.stride16(raw8)
    raw32 = encoder.stride32(raw16)
    fused4, fused8, fused16, fused32 = encoder.pyramid((raw4, raw8, raw16, raw32))
    return {
        "stride2": stride2,
        "raw4": raw4,
        "fused4": fused4,
        "fused8": fused8,
        "projected8": model.decoder.project[0](fused8),
    }


def _alignment(model: AirportVisionNetV2, device: torch.device) -> dict[str, object]:
    rows = []
    biases: dict[str, list[int]] = {}
    for pixel in (16, 40, 80, 120, 160, 200, 240, 280):
        image = torch.zeros(1, 3, 320, 320, device=device)
        image[:, :, pixel : pixel + 2, pixel : pixel + 2] = 1
        with torch.no_grad():
            maps = _raw_maps(model, image)
        for name, feature in maps.items():
            energy = feature[0].detach().float().pow(2).sum(0)
            flat = int(energy.argmax())
            width = int(energy.shape[-1])
            fy, fx = divmod(flat, width)
            stride = 320 // width
            expected = pixel // stride
            delta = fx - expected
            biases.setdefault(name, []).append(delta)
            rows.append({"map": name, "pixel": pixel, "argmax": [fx, fy], "expected": expected, "deltaX": delta, "deltaY": fy - expected})
    constant = {}
    for name, deltas in biases.items():
        constant[name] = deltas[0] if min(deltas) == max(deltas) else None
    return {"impulses": rows, "constantBiasX": constant}


def _paint(background: torch.Tensor, generator: torch.Generator, widths: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one soft rectangle. Returns the image and ``(cx, cy, w, h)`` in edge pixels."""
    image = background.clone()
    _channels, height, width = image.shape
    cx = 24 + torch.rand((), generator=generator).item() * (width - 48)
    cy = 24 + torch.rand((), generator=generator).item() * (height - 48)
    box_w = float(widths[int(torch.randint(0, len(widths), (), generator=generator))])
    box_h = float(widths[int(torch.randint(0, len(widths), (), generator=generator))])
    color = torch.rand(3, generator=generator, dtype=image.dtype).to(image.device)
    ys = torch.arange(height, device=image.device, dtype=image.dtype) + 0.5
    xs = torch.arange(width, device=image.device, dtype=image.dtype) + 0.5
    cover_x = (0.5 + box_w * 0.5 - (xs - cx).abs()).clamp(0, 1)
    cover_y = (0.5 + box_h * 0.5 - (ys - cy).abs()).clamp(0, 1)
    alpha = cover_y[:, None] * cover_x[None, :]
    painted = image * (1.0 - alpha) + color[:, None, None] * alpha
    return painted, torch.tensor([cx, cy, box_w, box_h], dtype=image.dtype, device=image.device)


def _objects_from(images: torch.Tensor, generator: torch.Generator, widths: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    painted = []
    boxes = []
    for image in images:
        canvas, box = _paint(image, generator, widths)
        painted.append(canvas)
        boxes.append(box)
    return torch.stack(painted), torch.stack(boxes)


def _take(feature: torch.Tensor, cells_x: torch.Tensor, cells_y: torch.Tensor, block: int) -> torch.Tensor:
    """Exact block at each cell. One box per image, no interpolation."""
    unfolded = F.unfold(feature, kernel_size=block, stride=block)
    width_cells = feature.shape[-1] // block
    index = cells_y * width_cells + cells_x
    batch = torch.arange(feature.shape[0], device=feature.device)
    return unfolded[batch, :, index]


def _context(feature: torch.Tensor, cells_x: torch.Tensor, cells_y: torch.Tensor) -> torch.Tensor:
    padded = F.pad(feature, (1, 1, 1, 1))
    batch = torch.arange(feature.shape[0], device=feature.device)
    parts = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            parts.append(padded[batch, :, cells_y + 1 + dy, cells_x + 1 + dx])
    return torch.cat(parts, dim=-1)


def _feature_table(
    model: AirportVisionNetV2,
    images: torch.Tensor,
    boxes: torch.Tensor,
    bias: dict[str, int | None],
) -> dict[str, torch.Tensor]:
    """Features for one box per image. ``bias`` is recorded and not applied.

    A constant grid bias would be a coordinate convention. The alignment probe
    reports it. Indexing stays ``floor(center / 8)`` so every level shares one grid.
    """
    del bias
    with torch.no_grad():
        maps = _raw_maps(model, images)
        packed4 = space_to_depth(maps["raw4"], 2)
        packed_fused4 = space_to_depth(maps["fused4"], 2)
    cells = torch.floor(boxes[:, :2] / 8.0).long().clamp(0, 39)
    cells_x = cells[:, 0]
    cells_y = cells[:, 1]
    batch = torch.arange(images.shape[0], device=images.device)
    rgb = F.unfold(images, kernel_size=8, stride=8)
    table = {
        "rgb8": rgb[batch, :, cells_y * 40 + cells_x],
        "stride2": _take(maps["stride2"], cells_x, cells_y, 4),
        "raw4Packed": _take(packed4, cells_x, cells_y, 1),
        "fused4Packed": _take(packed_fused4, cells_x, cells_y, 1),
        "fused8": maps["fused8"][batch, :, cells_y, cells_x],
        "fused8Context": _context(maps["fused8"], cells_x, cells_y),
        "projected8": maps["projected8"][batch, :, cells_y, cells_x],
    }
    return {name: value.detach().float() for name, value in table.items()}


def _feature_rows(model: AirportVisionNetV2, image: torch.Tensor, boxes: torch.Tensor, bias: dict[str, int | None]) -> dict[str, torch.Tensor]:
    """Encode one image and read every box."""
    del bias
    with torch.no_grad():
        maps = _raw_maps(model, image.unsqueeze(0))
        packed4 = space_to_depth(maps["raw4"], 2)
        packed_fused4 = space_to_depth(maps["fused4"], 2)
    cells = torch.floor(boxes[:, :2] / 8.0).long().clamp(0, 39)
    cells_x, cells_y = cells[:, 0], cells[:, 1]

    def _one(feature: torch.Tensor, block: int) -> torch.Tensor:
        unfolded = F.unfold(feature, kernel_size=block, stride=block)
        index = cells_y * (feature.shape[-1] // block) + cells_x
        return unfolded[0, :, index].transpose(0, 1)

    rgb = F.unfold(image.unsqueeze(0), kernel_size=8, stride=8)
    table = {
        "rgb8": rgb[0, :, cells_y * 40 + cells_x].transpose(0, 1),
        "raw4Packed": _one(packed4, 1),
        "fused4Packed": _one(packed_fused4, 1),
        "fused8": maps["fused8"][0, :, cells_y, cells_x].transpose(0, 1),
        "projected8": maps["projected8"][0, :, cells_y, cells_x].transpose(0, 1),
    }
    return {name: value.detach().float() for name, value in table.items()}


class _Probe(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 64), nn.SiLU(), nn.Linear(64, 4))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def _fit_probe(train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor, test_y: torch.Tensor) -> dict[str, float]:
    mean = train_x.mean(0)
    scale = train_x.std(0).clamp(min=1e-4)
    probe = _Probe(train_x.shape[1]).to(train_x.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = 300
    for step in range(steps):
        choice = torch.randint(0, train_x.shape[0], (64,), device=train_x.device)
        prediction = probe((train_x[choice] - mean) / scale)
        loss = F.smooth_l1_loss(prediction, train_y[choice])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predicted = probe((test_x - mean) / scale)
    offset = (predicted[:, :2] - test_y[:, :2]).abs().mean()
    width_ratio = (predicted[:, 2].exp() / test_y[:, 2].exp().clamp(min=1e-3)).median()
    height_ratio = (predicted[:, 3].exp() / test_y[:, 3].exp().clamp(min=1e-3)).median()
    chance = test_y[:, :2].abs().mean()
    within = float(((predicted[:, :2] - test_y[:, :2]).norm(dim=-1) < 1.0).float().mean())
    return {
        "offsetMaePx": _num(float(offset)),
        "chanceOffsetMaePx": _num(float(chance)),
        "within1px": _num(within),
        "medianWidthRatio": _num(float(width_ratio)),
        "medianHeightRatio": _num(float(height_ratio)),
        "finite": bool(torch.isfinite(predicted).all()),
    }


def _targets(boxes: torch.Tensor) -> torch.Tensor:
    cell = torch.floor(boxes[:, :2] / 8.0)
    center = (cell + 0.5) * 8.0
    offset = boxes[:, :2] - center
    return torch.cat((offset, boxes[:, 2:].clamp(min=0.25).log()), dim=-1)


def _feature_table_chunked(
    model: AirportVisionNetV2,
    images: torch.Tensor,
    boxes: torch.Tensor,
    bias: dict[str, int | None],
    chunk: int = 16,
) -> dict[str, torch.Tensor]:
    parts = [
        _feature_table(model, images[start : start + chunk], boxes[start : start + chunk], bias)
        for start in range(0, images.shape[0], chunk)
    ]
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def _synthetic_probes(model: AirportVisionNetV2, backgrounds: torch.Tensor, bias: dict[str, int | None], seed: int) -> dict[str, object]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    train_bg = backgrounds[torch.randint(0, backgrounds.shape[0], (256,), generator=generator)]
    test_bg = backgrounds[torch.randint(0, backgrounds.shape[0], (128,), generator=generator)]
    train_images, train_boxes = _objects_from(train_bg, generator, _TRAIN_WIDTHS)
    test_images, test_boxes = _objects_from(test_bg, generator, _TEST_WIDTHS)
    train_features = _feature_table_chunked(model, train_images, train_boxes, bias)
    test_features = _feature_table_chunked(model, test_images, test_boxes, bias)
    train_y = _targets(train_boxes)
    test_y = _targets(test_boxes)
    report = {name: _fit_probe(train_features[name], train_y, test_features[name], test_y) for name in train_features}
    shifted_images = torch.zeros_like(test_images)
    shifted_images[:, :, :, 1:] = test_images[:, :, :, :-1]
    shifted_boxes = test_boxes.clone()
    shifted_boxes[:, 0] = shifted_boxes[:, 0] + 1
    keep = shifted_boxes[:, 0] < 312
    shifted_features = _feature_table_chunked(model, shifted_images[keep], shifted_boxes[keep], bias)
    base = _feature_table_chunked(model, test_images[keep], test_boxes[keep], bias)
    translation = {}
    for name in ("rgb8", "raw4Packed", "fused8"):
        probe_report = report[name]
        # Re-fit is unnecessary: measure feature sensitivity by a fresh probe on the unshifted test, then the shift.
        fresh = _fit_probe(train_features[name], train_y, base[name], _targets(test_boxes[keep]))
        moved = _fit_probe(train_features[name], train_y, shifted_features[name], _targets(shifted_boxes[keep]))
        translation[name] = {"unshifted": fresh, "shifted1px": moved, "recorded": probe_report["offsetMaePx"]}
    resized = test_boxes.clone()
    resized[:, 2] = resized[:, 2] * 2
    redraw = []
    for image, box in zip(test_bg, test_boxes, strict=True):
        canvas = image.clone()
        cx, cy, box_w, box_h = (float(value) for value in box)
        color = torch.tensor([0.9, 0.2, 0.2], device=image.device, dtype=image.dtype)
        ys = torch.arange(image.shape[-2], device=image.device) + 0.5
        xs = torch.arange(image.shape[-1], device=image.device) + 0.5
        alpha = ((0.5 + box_h * 0.5 - (ys - cy).abs()).clamp(0, 1)[:, None]) * ((0.5 + (box_w * 2) * 0.5 - (xs - cx).abs()).clamp(0, 1)[None, :])
        redraw.append(canvas * (1 - alpha) + color[:, None, None] * alpha)
    redraw_images = torch.stack(redraw)
    resize_features = _feature_table_chunked(model, redraw_images, resized, bias)
    resize_report = {}
    for name in ("rgb8", "raw4Packed", "fused8"):
        metrics = _fit_probe(train_features[name], train_y, resize_features[name], _targets(resized))
        resize_report[name] = metrics
    return {"levels": report, "translationRefitMae": translation, "doubledWidth": resize_report}


def _shift(image: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    moved = torch.zeros_like(image)
    height, width = image.shape[-2:]
    src_y0, src_y1 = max(0, -dy), min(height, height - dy)
    src_x0, src_x1 = max(0, -dx), min(width, width - dx)
    dst_y0, dst_y1 = max(0, dy), min(height, height + dy)
    dst_x0, dst_x1 = max(0, dx), min(width, width + dx)
    moved[:, dst_y0:dst_y1, dst_x0:dst_x1] = image[:, src_y0:src_y1, src_x0:src_x1]
    return moved


def _real_shift_probe(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], bias: dict[str, int | None]) -> dict[str, object]:
    shifts = (-3, -1, 1, 3)
    folds = []
    level_names = ("rgb8", "raw4Packed", "fused4Packed", "fused8", "projected8")
    for held in range(images.shape[0]):
        train_x: dict[str, list[torch.Tensor]] = {name: [] for name in level_names}
        train_y: list[torch.Tensor] = []
        test_x: dict[str, list[torch.Tensor]] = {name: [] for name in level_names}
        test_y: list[torch.Tensor] = []
        for image_index in range(images.shape[0]):
            for dy in shifts:
                for dx in shifts:
                    moved = _shift(images[image_index], dx, dy)
                    boxes = targets[image_index]["boxes"].float().clone()
                    boxes[:, [0, 2]] += dx
                    boxes[:, [1, 3]] += dy
                    keep = (boxes[:, 0] > 8) & (boxes[:, 1] > 8) & (boxes[:, 2] < 312) & (boxes[:, 3] < 312)
                    boxes = boxes[keep]
                    if boxes.numel() == 0:
                        continue
                    cxcywh = torch.stack(
                        (
                            (boxes[:, 0] + boxes[:, 2]) * 0.5,
                            (boxes[:, 1] + boxes[:, 3]) * 0.5,
                            (boxes[:, 2] - boxes[:, 0]).clamp(min=0.25),
                            (boxes[:, 3] - boxes[:, 1]).clamp(min=0.25),
                        ),
                        dim=-1,
                    )
                    table = _feature_rows(model, moved, cxcywh, bias)
                    destination = test_x if image_index == held else train_x
                    labels = test_y if image_index == held else train_y
                    for name in level_names:
                        destination[name].append(table[name])
                    labels.append(_targets(cxcywh))
        fold: dict[str, object] = {"heldOutImage": held}
        levels = {}
        for name in level_names:
            levels[name] = _fit_probe(torch.cat(train_x[name]), torch.cat(train_y), torch.cat(test_x[name]), torch.cat(test_y))
        fold["levels"] = levels
        folds.append(fold)
    return {"folds": folds, "note": "The probe does not train on the held-out image. The encoder was trained on all four images."}


def _cover_radius(center: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    """Half-side of the square around ``center`` that contains the box."""
    dx = torch.maximum((center[:, 0] - box[:, 0]).abs(), (center[:, 0] - box[:, 2]).abs())
    dy = torch.maximum((center[:, 1] - box[:, 1]).abs(), (center[:, 1] - box[:, 3]).abs())
    return torch.maximum(dx, dy)


def _inside(center: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    return (center[:, 0] >= box[:, 0]) & (center[:, 0] <= box[:, 2]) & (center[:, 1] >= box[:, 1]) & (center[:, 1] <= box[:, 3])


def _capture(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, object]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    rows = []
    height, width = int(images.shape[-2]), int(images.shape[-1])
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
        truth = target["boxes"].float()[roles["target_index"]]
        chosen = outputs["boxes"][index].float()[roles["query_index"]]
        center = torch.stack((chosen[:, 0] * width, chosen[:, 1] * height), dim=-1)
        radius = _cover_radius(center, truth)
        gt_center = torch.stack(((truth[:, 0] + truth[:, 2]) * 0.5, (truth[:, 1] + truth[:, 3]) * 0.5), dim=-1)
        error = (center - gt_center).norm(dim=-1)
        gt_w = truth[:, 2] - truth[:, 0]
        inside = _inside(center, truth)
        pred_xy = torch.stack(
            (
                (chosen[:, 0] - chosen[:, 2] * 0.5) * width,
                (chosen[:, 1] - chosen[:, 3] * 0.5) * height,
                (chosen[:, 0] + chosen[:, 2] * 0.5) * width,
                (chosen[:, 1] + chosen[:, 3] * 0.5) * height,
            ),
            dim=-1,
        )
        paired = _iou_pairs(pred_xy, truth)
        for row in range(truth.shape[0]):
            rows.append(
                {
                    "image": index,
                    "widthPx": _num(float(gt_w[row])),
                    "narrow": bool(float(gt_w[row]) < 8.0),
                    "iou": _num(float(paired[row])),
                    "centerPx": _num(float(error[row])),
                    "coverRadiusPx": _num(float(radius[row])),
                    "centerInsideGt": bool(inside[row]),
                }
            )
    narrow = [row for row in rows if row["narrow"]]
    wide = [row for row in rows if not row["narrow"]]
    return {
        "objects": rows,
        "narrow": _radius_summary(narrow),
        "narrowMiss": _radius_summary([row for row in narrow if float(row["iou"]) < 0.5]),
        "wide": _radius_summary(wide),
        "wideMiss": _radius_summary([row for row in wide if float(row["iou"]) < 0.5]),
        "note": "coverRadiusPx is the half-side of the square, centered on the matched prediction, that contains the ground-truth box. centerInsideGt is a separate test.",
    }


def _radius_summary(rows: list[dict]) -> dict[str, object]:
    radii = [float(row["coverRadiusPx"]) for row in rows]
    centers = [float(row["centerPx"]) for row in rows]
    return {
        "count": len(rows),
        "medianCenterPx": _median(centers),
        "medianCoverRadius": _median(radii),
        "coverP90": _percentile(radii, 0.9),
        "maxCoverRadius": _num(max(radii)) if radii else None,
        "centerInsideBox": sum(1 for row in rows if row["centerInsideGt"]),
        "coverWithin8": sum(radius <= 8 for radius in radii),
        "coverWithin16": sum(radius <= 16 for radius in radii),
        "coverWithin32": sum(radius <= 32 for radius in radii),
        "coverWithin48": sum(radius <= 48 for radius in radii),
        "coverBeyond48": sum(radius > 48 for radius in radii),
    }


def _iou_pairs(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.numel() == 0:
        return left.new_zeros(0)
    return box_iou(left, right).diag()


def _train_local(channels: int, crops: torch.Tensor, targets: torch.Tensor, device: torch.device) -> LocalRefiner:
    refiner = LocalRefiner(channels).to(device)
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=1e-3, weight_decay=1e-4)
    for _step in range(250):
        choice = torch.randint(0, crops.shape[0], (32,), device=device)
        prediction = refiner(crops[choice])
        loss = F.smooth_l1_loss(prediction, targets[choice])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return refiner


def _local_batch(images: torch.Tensor, centers: torch.Tensor, window: float, generator: torch.Generator, widths: tuple[float, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    painted, boxes = _objects_from(images, generator, widths)
    noise = (torch.rand(boxes.shape[0], 2, device=boxes.device) - 0.5) * min(window * 0.5, 24)
    crop_center = boxes[:, :2] + noise
    crops = local_sample(painted, crop_center.view(-1, 1, 2), window, 32)[:, 0]
    dx = (boxes[:, 0] - crop_center[:, 0]) / window
    dy = (boxes[:, 1] - crop_center[:, 1]) / window
    target = torch.stack((dx, dy, boxes[:, 2].clamp(min=0.25).log(), boxes[:, 3].clamp(min=0.25).log()), dim=-1)
    return crops.detach(), target.detach()


def _score_local(refiner: LocalRefiner, images: torch.Tensor, truth: torch.Tensor, crop_center: torch.Tensor, window: float) -> dict[str, float]:
    if truth.numel() == 0:
        return {"medianIou": None, "recall50": None, "medianCenterPx": None, "medianWidthRatio": None, "count": 0}
    crops = local_sample(images, crop_center.view(-1, 1, 2), window, 32)[:, 0]
    with torch.no_grad():
        prediction = refiner(crops)
    center = crop_center + prediction[:, :2] * window
    size = prediction[:, 2:].exp().clamp(0.25, 320)
    boxes = torch.stack((center[:, 0] - size[:, 0] * 0.5, center[:, 1] - size[:, 1] * 0.5, center[:, 0] + size[:, 0] * 0.5, center[:, 1] + size[:, 1] * 0.5), dim=-1)
    iou = _iou_pairs(boxes, truth)
    width = (truth[:, 2] - truth[:, 0]).clamp(min=1e-3)
    return {
        "medianIou": _num(float(iou.median())) if iou.numel() else None,
        "recall50": _num(float((iou >= 0.5).float().mean())) if iou.numel() else None,
        "medianCenterPx": _num(float((center - torch.stack(((truth[:, 0] + truth[:, 2]) * 0.5, (truth[:, 1] + truth[:, 3]) * 0.5), dim=-1)).norm(dim=-1).median())) if iou.numel() else None,
        "medianWidthRatio": _num(float((size[:, 0] / width).median())) if iou.numel() else None,
        "count": int(iou.numel()),
    }


def _local_oracle(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict], device: torch.device) -> dict[str, object]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(4101)
    backgrounds = images[torch.randint(0, images.shape[0], (128,), generator=generator)]
    report: dict[str, object] = {"windows": {}}
    assigned = _assigned_geometry(model, images, targets)
    for window in (32.0, 96.0):
        crops, crop_targets = _local_batch(backgrounds, torch.zeros(backgrounds.shape[0], 2, device=device), window, generator, _TEST_WIDTHS)
        # _local_batch paints its own objects; the centers argument is unused. Rebuild explicitly.
        del crops, crop_targets
        painted, boxes = _objects_from(backgrounds, generator, _TRAIN_WIDTHS)
        noise = (torch.rand(boxes.shape[0], 2, generator=torch.Generator(device="cpu").manual_seed(7)) - 0.5) * min(window * 0.5, 24)
        noise = noise.to(device)
        crop_center = boxes[:, :2] + noise
        crops = local_sample(painted, crop_center.view(-1, 1, 2), window, 32)[:, 0]
        target = torch.stack(
            (
                (boxes[:, 0] - crop_center[:, 0]) / window,
                (boxes[:, 1] - crop_center[:, 1]) / window,
                boxes[:, 2].clamp(min=0.25).log(),
                boxes[:, 3].clamp(min=0.25).log(),
            ),
            dim=-1,
        )
        refiner = _train_local(3, crops, target, device)
        held_out = _local_batch(backgrounds[:32], torch.zeros(32, 2, device=device), window, torch.Generator(device="cpu").manual_seed(1234), _TEST_WIDTHS)
        with torch.no_grad():
            held_prediction = refiner(held_out[0])
        held_center = (held_prediction[:, :2] - held_out[1][:, :2]).abs().mean()
        modes = {}
        for name, narrow in (("narrow", True), ("wide", False)):
            mask = assigned["narrow"] if narrow else ~assigned["narrow"]
            truth = assigned["truth"][mask]
            image_index = assigned["image"][mask]
            selected_images = images[image_index]
            modes[name] = {
                "groundTruthCenter": _score_local(refiner, selected_images, truth, assigned["gtCenter"][mask], window),
                "perturbed8px": _score_local(refiner, selected_images, truth, assigned["gtCenter"][mask] + assigned["perturb"][mask], window),
                "predictedCenter": _score_local(refiner, selected_images, truth, assigned["predCenter"][mask], window),
            }
        report["windows"][str(int(window))] = {
            "syntheticHeldOutOffsetMaeFraction": _num(float(held_center)),
            "realTransfer": modes,
            "parameters": sum(parameter.numel() for parameter in refiner.parameters()),
        }
    report["leaveOneImage"] = _loo_local(images, targets, assigned, device)
    return report


def _assigned_geometry(model: AirportVisionNetV2, images: torch.Tensor, targets: list[dict]) -> dict[str, torch.Tensor]:
    model.eval()
    with torch.no_grad():
        outputs = model(images)
    truth_rows = []
    pred_rows = []
    gt_rows = []
    image_rows = []
    narrow_rows = []
    height, width = int(images.shape[-2]), int(images.shape[-1])
    for index, target in enumerate(targets):
        roles = supervision_roles(outputs["logits"][index].float(), outputs["boxes"][index].float(), target, (height, width))
        truth = target["boxes"].float()[roles["target_index"]]
        chosen = outputs["boxes"][index].float()[roles["query_index"]]
        truth_rows.append(truth)
        pred_rows.append(torch.stack((chosen[:, 0] * width, chosen[:, 1] * height), dim=-1))
        gt_rows.append(torch.stack(((truth[:, 0] + truth[:, 2]) * 0.5, (truth[:, 1] + truth[:, 3]) * 0.5), dim=-1))
        image_rows.append(torch.full((truth.shape[0],), index, device=images.device, dtype=torch.long))
        narrow_rows.append((truth[:, 2] - truth[:, 0]) < 8)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(11)
    count = int(sum(int(row.shape[0]) for row in truth_rows))
    perturb = (torch.rand(count, 2, generator=generator) - 0.5) * 16
    return {
        "truth": torch.cat(truth_rows),
        "predCenter": torch.cat(pred_rows),
        "gtCenter": torch.cat(gt_rows),
        "image": torch.cat(image_rows),
        "narrow": torch.cat(narrow_rows),
        "perturb": perturb.to(images.device),
    }


def _loo_local(images: torch.Tensor, targets: list[dict], assigned: dict[str, torch.Tensor], device: torch.device) -> dict[str, object]:
    """Train on ground-truth crops from three images and score the fourth at the predicted center."""
    folds = []
    window = 32.0
    for held in range(images.shape[0]):
        train_crops = []
        train_targets = []
        for image_index, target in enumerate(targets):
            if image_index == held:
                continue
            truth = target["boxes"].float()
            if truth.numel() == 0:
                continue
            center = torch.stack(((truth[:, 0] + truth[:, 2]) * 0.5, (truth[:, 1] + truth[:, 3]) * 0.5), dim=-1)
            noise = (torch.rand(center.shape[0], 8, 2, device=device) - 0.5) * 16
            expanded_center = (center.unsqueeze(1) + noise).reshape(-1, 2)
            expanded_truth = truth.unsqueeze(1).expand(-1, 8, -1).reshape(-1, 4)
            crops = local_sample(images[image_index : image_index + 1].expand(expanded_center.shape[0], -1, -1, -1), expanded_center.view(-1, 1, 2), window, 32)[:, 0]
            dx = ((expanded_truth[:, 0] + expanded_truth[:, 2]) * 0.5 - expanded_center[:, 0]) / window
            dy = ((expanded_truth[:, 1] + expanded_truth[:, 3]) * 0.5 - expanded_center[:, 1]) / window
            target_row = torch.stack((dx, dy, (expanded_truth[:, 2] - expanded_truth[:, 0]).clamp(min=0.25).log(), (expanded_truth[:, 3] - expanded_truth[:, 1]).clamp(min=0.25).log()), dim=-1)
            train_crops.append(crops)
            train_targets.append(target_row)
        refiner = _train_local(3, torch.cat(train_crops), torch.cat(train_targets), device)
        mask = assigned["image"] == held
        selected = images[assigned["image"][mask]]
        truth = assigned["truth"][mask]
        narrow = assigned["narrow"][mask]
        folds.append(
            {
                "heldOutImage": held,
                "narrowPredictedCenter": _score_local(refiner, selected[narrow], truth[narrow], assigned["predCenter"][mask][narrow], window),
                "narrowGroundTruthCenter": _score_local(refiner, selected[narrow], truth[narrow], assigned["gtCenter"][mask][narrow], window),
                "widePredictedCenter": _score_local(refiner, selected[~narrow], truth[~narrow], assigned["predCenter"][mask][~narrow], window),
            }
        )
    return {"window": 32, "folds": folds}


def _load(seed: int, device: torch.device) -> AirportVisionNetV2:
    model = AirportVisionNetV2().to(device).eval()
    load_checkpoint(_RUNS / f"four-image-attention-1-seed-{seed}.pt", model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def main() -> None:
    device = _device()
    prepared, _descriptions = _four_samples(device)
    images = torch.stack([sample for sample, _target in prepared])
    targets = [target for _sample, target in prepared]
    trained = _load(4101, device)
    fresh = AirportVisionNetV2().to(device).eval()
    for parameter in fresh.parameters():
        parameter.requires_grad_(False)
    alignment = _alignment(trained, device)
    bias = {name: value for name, value in alignment["constantBiasX"].items() if value is not None}
    print(json.dumps({"stage": "alignment", "bias": alignment["constantBiasX"]}), flush=True)
    synthetic_trained = _synthetic_probes(trained, images, bias, 4101)
    print(json.dumps({"stage": "synthetic-trained", "rgb": synthetic_trained["levels"]["rgb8"], "fused8": synthetic_trained["levels"]["fused8"]}), flush=True)
    synthetic_random = _synthetic_probes(fresh, images, {}, 4101)
    print(json.dumps({"stage": "synthetic-random", "rgb": synthetic_random["levels"]["rgb8"], "fused8": synthetic_random["levels"]["fused8"]}), flush=True)
    real_shift = _real_shift_probe(trained, images, targets, bias)
    print(json.dumps({"stage": "real-shift", "fold0": real_shift["folds"][0]["levels"]["fused8"]}), flush=True)
    capture = {str(seed): _capture(_load(seed, device), images, targets) for seed in (4101, 4102, 4103)}
    print(json.dumps({"stage": "capture", "4101narrowMiss": capture["4101"]["narrowMiss"]}), flush=True)
    local = _local_oracle(trained, images, targets, device)
    print(json.dumps({"stage": "local", "window32": local["windows"]["32"]["realTransfer"]["narrow"]}), flush=True)
    report = {
        "reconcile": _reconcile(),
        "letterbox": _letterbox(),
        "alignment": alignment,
        "syntheticTrainedEncoder": synthetic_trained,
        "syntheticRandomEncoder": synthetic_random,
        "realShiftLeaveOneImage": real_shift,
        "capture": capture,
        "localOracle": local,
        "tokenCount": global_token_count(320, 320),
    }
    # Drop per-object capture rows from the three seeds after summarizing; the summaries remain.
    for seed in report["capture"].values():
        seed.pop("objects", None)
    _DOCS.mkdir(parents=True, exist_ok=True)
    _RECORD.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"wrote": str(_RECORD), "tokens": report["tokenCount"]}), flush=True)


if __name__ == "__main__":
    main()
