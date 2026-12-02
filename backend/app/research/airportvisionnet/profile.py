"""Resolution and precision profile for the implemented network.

Batch size grows until allocation fails. The search does not change the architecture.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.targets import assign_level

_ROOT = Path(__file__).resolve().parents[3]


def profile_size(size: int, precision: str, device: torch.device) -> dict[str, object]:
    model = AirportVisionNet().to(device)
    batches = []
    limit = 1
    for candidate in (1, 2, 4, 8, 16):
        try:
            _step(model, candidate, size, precision, device)
            limit = candidate
            batches.append(candidate)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            break
    measured = _step(model, limit, size, precision, device)
    small = assign_level(
        size // 8,
        size // 8,
        8,
        torch.tensor([[8.0, 8.0, 24.0, 24.0]], device=device),
        torch.tensor([0], device=device),
        torch.zeros((0, 4), device=device),
        torch.ones(18, dtype=torch.bool, device=device),
        device,
    )
    return {
        "size": size,
        "precision": precision,
        "maxBatch": limit,
        "batchesTried": batches,
        "forwardSeconds": measured["forward"],
        "stepSeconds": measured["step"],
        "imagesPerSecond": limit / measured["step"] if measured["step"] else None,
        "peakAllocatedBytes": measured["allocated"],
        "peakReservedBytes": measured["reserved"],
        "finite": measured["finite"],
        "smallObjectPositivesAtStride8": small.positives,
    }


def _step(model: AirportVisionNet, batch: int, size: int, precision: str, device: torch.device) -> dict[str, object]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    images = torch.rand(batch, 3, size, size, device=device)
    supervised = torch.ones(18, dtype=torch.bool, device=device)
    targets = [
        {
            "detection": True,
            "segmentation": False,
            "boxes": torch.tensor([[16.0, 16.0, size / 2, size / 2]], device=device),
            "labels": torch.tensor([0], device=device),
            "ignore_boxes": torch.zeros((0, 4), device=device),
            "supervised": supervised,
            "mask": torch.full((size, size), 255, dtype=torch.uint8, device=device),
        }
        for _ in range(batch)
    ]
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
    use_amp = precision == "amp" and device.type == "cuda"
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        outputs = model(images)
    if device.type == "cuda":
        torch.cuda.synchronize()
    forward = time.perf_counter() - started
    step_started = time.perf_counter()
    with torch.amp.autocast(device_type=device.type, enabled=use_amp):
        loss = airportvision_loss(model(images), targets)
    loss.total.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {
        "forward": forward,
        "step": time.perf_counter() - step_started,
        "allocated": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None,
        "reserved": int(torch.cuda.max_memory_reserved()) if device.type == "cuda" else None,
        "finite": bool(torch.isfinite(loss.total.detach())),
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for size in (320, 640, 960):
        rows.append(profile_size(size, "fp32", device))
        if device.type == "cuda":
            rows.append(profile_size(size, "amp", device))
    report = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "rows": rows}
    path = _ROOT.parent / "docs" / "research" / "airportvisionnet-profile.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
