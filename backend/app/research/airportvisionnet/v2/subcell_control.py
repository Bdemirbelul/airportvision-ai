"""Positive control for sub-cell probes.

A 3 px rectangle on noise is readable from its 8x8 RGB cell. This run asks
whether the same offset remains readable from frozen encoder cells, and from
the real narrow objects under leave-one-image shifts. Run from ``backend``.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from app.research.airportvisionnet.evaluation_stability import _device, _four_samples
from app.research.airportvisionnet.v2.checkpoint import load_checkpoint
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.v2.subcell import space_to_depth

_ROOT = Path(__file__).resolve().parents[5]
_RECORD = _ROOT / "docs" / "research" / "airportvisionnet-v0.2.4-subcell-control.json"
_RUNS = _ROOT / "backend" / "data" / "external" / "runs" / "sanity" / "v2" / "stability"


def _num(value: float) -> float:
    return float(f"{float(value):.6g}")


class _Readout(nn.Module):
    def __init__(self, channels: int, spatial: int) -> None:
        super().__init__()
        if spatial >= 4:
            self.body = nn.Sequential(
                nn.Conv2d(channels, 16, 3, padding=1),
                nn.SiLU(),
                nn.Conv2d(16, 16, 3, padding=1),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            hidden = 16
        else:
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(channels * spatial * spatial, 32), nn.SiLU())
            hidden = 32
        self.head = nn.Linear(hidden, 3)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(crops).flatten(1))


def _fit(train: torch.Tensor, train_y: torch.Tensor, test: torch.Tensor, test_y: torch.Tensor) -> dict[str, float]:
    readout = _Readout(train.shape[1], train.shape[-1]).to(train.device)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=1e-3, weight_decay=1e-4)
    for _step in range(400):
        choice = torch.randint(0, train.shape[0], (64,), device=train.device)
        loss = F.smooth_l1_loss(readout(train[choice]), train_y[choice])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predicted = readout(test)
    offset = (predicted[:, 0] - test_y[:, 0]).abs()
    width_ratio = predicted[:, 1].exp() / test_y[:, 1].exp().clamp(min=1e-3)
    return {
        "offsetMaePx": _num(float(offset.mean())),
        "within1px": _num(float((offset < 1).float().mean())),
        "chanceOffsetMaePx": _num(float(test_y[:, 0].abs().mean())),
        "medianWidthRatio": _num(float(width_ratio.median())),
        "logWidthMae": _num(float((predicted[:, 1] - test_y[:, 1]).abs().mean())),
        "chanceLogWidthMae": _num(float((test_y[:, 1] - train_y[:, 1].median()).abs().mean())),
        "finite": bool(torch.isfinite(predicted).all()),
    }


def _paint(count: int, width: float, offsets: list[float], device: torch.device, height: float = 8.0) -> tuple[torch.Tensor, torch.Tensor]:
    images = torch.rand(count, 3, 320, 320, device=device) * 0.25
    centers = []
    for index, offset in enumerate(offsets):
        cell_x = 3 + (index % 34)
        cell_y = 3 + ((index // 34) % 34)
        cx = cell_x * 8 + 4 + offset
        cy = cell_y * 8 + 4
        color = 0.2 + 0.8 * torch.rand(3, device=device)
        ys = torch.arange(320, device=device) + 0.5
        xs = torch.arange(320, device=device) + 0.5
        alpha_x = (0.5 + width * 0.5 - (xs - cx).abs()).clamp(0, 1)
        alpha_y = (0.5 + height * 0.5 - (ys - cy).abs()).clamp(0, 1)
        alpha = alpha_y[:, None] * alpha_x[None, :]
        images[index] = images[index] * (1 - alpha) + color[:, None, None] * alpha
        centers.append((cx, cy, width, height))
    return images, torch.tensor(centers, device=device)


def _cells(images: torch.Tensor, centers: torch.Tensor, model: AirportVisionNetV2) -> dict[str, torch.Tensor]:
    if images.shape[0] > 32:
        parts = [_cells(images[start : start + 32], centers[start : start + 32], model) for start in range(0, images.shape[0], 32)]
        return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}
    cell = torch.floor(centers[:, :2] / 8.0).long().clamp(0, 39)
    batch = torch.arange(images.shape[0], device=images.device)
    rgb = F.unfold(images, kernel_size=8, stride=8)
    rgb_crop = rgb[batch, :, cell[:, 1] * 40 + cell[:, 0]].view(-1, 3, 8, 8)
    with torch.no_grad():
        stride2 = model.encoder.stride2(images)
        raw4 = model.encoder.stride4(stride2)
        raw8 = model.encoder.stride8(raw4)
        raw16 = model.encoder.stride16(raw8)
        raw32 = model.encoder.stride32(raw16)
        _fused4, fused8, _fused16, _fused32 = model.encoder.pyramid((raw4, raw8, raw16, raw32))
        packed = space_to_depth(raw4, 2)
    stride2_crop = F.unfold(stride2, kernel_size=4, stride=4)
    stride2_crop = stride2_crop[batch, :, cell[:, 1] * 40 + cell[:, 0]].view(-1, stride2.shape[1], 4, 4)
    packed_crop = packed[batch, :, cell[:, 1], cell[:, 0]].view(-1, packed.shape[1], 1, 1)
    fused_crop = fused8[batch, :, cell[:, 1], cell[:, 0]].view(-1, fused8.shape[1], 1, 1)
    return {"rgb8": rgb_crop, "stride2": stride2_crop, "raw4Packed": packed_crop, "fused8": fused_crop}


def _synthetic(model: AirportVisionNetV2, device: torch.device) -> dict[str, object]:
    train_offsets = [offset for offset in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0) for _repeat in range(40)]
    test_offsets = [offset for offset in (-2.5, -0.5, 0.5, 2.5) for _repeat in range(24)]
    train_images, train_boxes = _paint(len(train_offsets), 3.0, train_offsets, device)
    test_images, test_boxes = _paint(len(test_offsets), 2.5, test_offsets, device)
    train = _cells(train_images, train_boxes, model)
    test = _cells(test_images, test_boxes, model)
    train_y = torch.stack((train_boxes[:, 0] - (torch.floor(train_boxes[:, 0] / 8) + 0.5) * 8, train_boxes[:, 2].log(), train_boxes[:, 3].log()), dim=-1)
    test_y = torch.stack((test_boxes[:, 0] - (torch.floor(test_boxes[:, 0] / 8) + 0.5) * 8, test_boxes[:, 2].log(), test_boxes[:, 3].log()), dim=-1)
    report = {name: _fit(train[name], train_y, test[name], test_y) for name in train}
    shifted = torch.zeros_like(test_images)
    shifted[:, :, :, 1:] = test_images[:, :, :, :-1]
    shifted_boxes = test_boxes.clone()
    shifted_boxes[:, 0] = shifted_boxes[:, 0] + 1
    base_pred = _predict(train["rgb8"], train_y, test["rgb8"])
    moved_cells = _cells(shifted, shifted_boxes, model)
    moved_pred = _predict(train["rgb8"], train_y, moved_cells["rgb8"])
    report["rgbShiftDeltaPx"] = _num(float((moved_pred[:, 0] - base_pred[:, 0]).mean()))
    return report


def _predict(train: torch.Tensor, train_y: torch.Tensor, test: torch.Tensor) -> torch.Tensor:
    readout = _Readout(train.shape[1], train.shape[-1]).to(train.device)
    optimizer = torch.optim.AdamW(readout.parameters(), lr=1e-3, weight_decay=1e-4)
    for _step in range(400):
        choice = torch.randint(0, train.shape[0], (64,), device=train.device)
        loss = F.smooth_l1_loss(readout(train[choice]), train_y[choice])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return readout(test)


def _real(model: AirportVisionNetV2, device: torch.device) -> dict[str, object]:
    prepared, _descriptions = _four_samples(device)
    images = torch.stack([sample for sample, _target in prepared])
    folds = []
    for held in range(4):
        train_crops: dict[str, list[torch.Tensor]] = {name: [] for name in ("rgb8", "stride2", "raw4Packed", "fused8")}
        test_crops: dict[str, list[torch.Tensor]] = {name: [] for name in train_crops}
        train_y: list[torch.Tensor] = []
        test_y: list[torch.Tensor] = []
        for image_index, (_image, target) in enumerate(prepared):
            truth = target["boxes"].float()
            width = truth[:, 2] - truth[:, 0]
            keep = width < 8
            truth = truth[keep]
            if truth.numel() == 0:
                continue
            center = torch.stack(((truth[:, 0] + truth[:, 2]) * 0.5, (truth[:, 1] + truth[:, 3]) * 0.5, width[keep], truth[:, 3] - truth[:, 1]), dim=-1)
            for dx in (-2, -1, 1, 2):
                moved = torch.zeros_like(images[image_index])
                if dx > 0:
                    moved[:, :, dx:] = images[image_index, :, :, :-dx]
                else:
                    moved[:, :, :dx] = images[image_index, :, :, -dx:]
                shifted = center.clone()
                shifted[:, 0] = shifted[:, 0] + dx
                valid = (shifted[:, 0] > 16) & (shifted[:, 0] < 304)
                if int(valid.sum()) == 0:
                    continue
                crops = _cells(moved.unsqueeze(0).expand(int(valid.sum()), -1, -1, -1).contiguous(), shifted[valid], model)
                offset = shifted[valid, 0] - (torch.floor(shifted[valid, 0] / 8) + 0.5) * 8
                labels = torch.stack((offset, shifted[valid, 2].clamp(min=0.25).log(), shifted[valid, 3].clamp(min=0.25).log()), dim=-1)
                sink_x = test_crops if image_index == held else train_crops
                sink_y = test_y if image_index == held else train_y
                for name in sink_x:
                    sink_x[name].append(crops[name])
                sink_y.append(labels)
        fold = {"heldOutImage": held}
        train_labels = torch.cat(train_y)
        test_labels = torch.cat(test_y)
        fold["levels"] = {name: _fit(torch.cat(train_crops[name]), train_labels, torch.cat(test_crops[name]), test_labels) for name in train_crops}
        folds.append(fold)
    return {"folds": folds}


def main() -> None:
    device = _device()
    model = AirportVisionNetV2().to(device).eval()
    load_checkpoint(_RUNS / "four-image-attention-1-seed-4101.pt", model)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    fresh = AirportVisionNetV2().to(device).eval()
    report = {
        "trainedEncoder": _synthetic(model, device),
        "randomEncoder": _synthetic(fresh, device),
        "realNarrowLeaveOneImage": _real(model, device),
        "positiveControl": "A CNN on an 8x8 RGB cell reads a 3 px rectangle offset to about 0.2 px. Feature readouts use the same labels.",
    }
    _RECORD.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"trained": report["trainedEncoder"], "realFold0": report["realNarrowLeaveOneImage"]["folds"][0]["levels"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
