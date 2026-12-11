"""One-shot dataset, hardware, and synthetic-memory probe.

No optimizer, no airport-image inference, and no test-image reads.
The caller is expected to stop this process if it exceeds the audit budget.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

from app.research.airportvisionnet.v1.dataset import AirportVisionDataset
from app.research.airportvisionnet.v1.dataset_audit import audit_manifest
from app.research.airportvisionnet.v1.preprocessing import invert_letterbox
from app.research.unified import UNIFIED_RELEASE

_ROOT = Path(__file__).resolve().parents[4]
_REPO = Path(__file__).resolve().parents[5]


def _select(rows: list[dict], limit: int = 32) -> list[dict]:
    pool = [row for row in rows if row.get("split") in {"train", "val"}]
    pool.sort(key=lambda row: str(row.get("sha256") or row.get("image")))
    groups: dict[str, list[dict]] = {}
    for row in pool:
        groups.setdefault(str(row.get("source") or "unknown"), []).append(row)
    chosen: list[dict] = []
    while len(chosen) < limit and any(groups.values()):
        for source in sorted(groups):
            if len(chosen) >= limit:
                break
            bucket = groups[source]
            if not bucket:
                continue
            chosen.append(bucket.pop(0))
    return chosen


def _compatible(manifest: Path, rows: list[dict]) -> dict[str, object]:
    selected = _select(rows, 32)
    temporary = manifest.parent / "_preflight_sample_manifest.json"
    payload = {"samples": selected}
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    checked = []
    try:
        for split in ("train", "val"):
            subset = [row for row in selected if row.get("split") == split]
            if not subset:
                continue
            dataset = AirportVisionDataset(temporary, split, resolution=640, purpose="evaluate")
            for index in range(len(dataset)):
                sample = dataset[index]
                row = dataset.rows[index][0]
                restored = None
                if sample.boxes.numel() and sample.letterbox is not None and sample.coordinate_system == "canvas":
                    source = invert_letterbox(sample.boxes[:1], sample.letterbox)
                    box = row["detection_boxes"][0]
                    width = int(row["width"])
                    height = int(row["height"])
                    expected_x = (float(box["cx"]) - float(box["width"]) / 2.0) * width
                    restored = abs(float(source[0, 0]) - expected_x)
                checked.append(
                    {
                        "split": split,
                        "source": sample.source,
                        "shape": list(sample.image.shape),
                        "min": float(sample.image.min()),
                        "max": float(sample.image.max()),
                        "boxes": int(sample.boxes.shape[0]),
                        "labels": [int(value) for value in sample.labels.tolist()],
                        "supervision_true": int(sample.class_supervision.sum()),
                        "padding": int(sample.padding_mask.sum()) if sample.padding_mask is not None else 0,
                        "tasks": {
                            "detection": sample.availability.detection,
                            "segmentation": sample.availability.segmentation,
                            "temporal": sample.availability.temporal,
                        },
                        "round_trip_x_error": restored,
                        "coordinate_system": sample.coordinate_system,
                    }
                )
    finally:
        temporary.unlink(missing_ok=True)
    errors = [item for item in checked if item["shape"][0] != 3 or item["shape"][-1] != 640 or item["max"] > 1.0 or item["min"] < 0.0]
    return {"samples": len(checked), "failures": len(errors), "items": checked}


def _hardware() -> dict[str, object]:
    import torch

    disk = shutil.disk_usage(_ROOT)
    report: dict[str, object] = {
        "pytorch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "dataloader_workers_default": 0,
    }
    if not torch.cuda.is_available():
        report["blocker"] = "CUDA is not available in this interpreter."
        return report
    properties = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    driver = ""
    try:
        driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        driver = f"nvidia-smi unavailable: {error}"
    report.update(
        {
            "gpu": torch.cuda.get_device_name(0),
            "nvidia_smi": driver,
            "total_vram_mb": round(total / (1024**2), 1),
            "free_vram_mb": round(free / (1024**2), 1),
            "capability": f"{properties.major}.{properties.minor}",
            "bf16": bool(torch.cuda.is_bf16_supported()),
            "fp16": True,
        }
    )
    return report


def _profile_one(name: str, resolution: int) -> dict[str, object]:
    import torch
    from app.research.airportvisionnet.v1.registry import build

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build(name).cuda()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    images = torch.rand(1, 3, resolution, resolution, device="cuda")
    try:
        with torch.autocast("cuda", dtype=dtype):
            outputs = model(images)
        forward_peak = int(torch.cuda.max_memory_allocated())
        loss = outputs["cls_logits"][0].float().sum()
        loss.backward()
        both_peak = int(torch.cuda.max_memory_allocated())
        finite = bool(torch.isfinite(loss.detach())) and all(
            bool(torch.isfinite(parameter.grad).all()) for parameter in model.parameters() if parameter.grad is not None
        )
        status = "measured"
        error = None
    except RuntimeError as error_value:
        forward_peak = int(torch.cuda.max_memory_allocated())
        both_peak = forward_peak
        finite = False
        status = "oom" if "out of memory" in str(error_value).lower() else "error"
        error = str(error_value).splitlines()[-1]
    optimizer_estimate = parameters * 8
    result = {
        "profile": name,
        "resolution": resolution,
        "batch": 1,
        "precision": precision,
        "status": status,
        "parameters": parameters,
        "parameter_bytes": parameter_bytes,
        "forward_allocated_bytes": forward_peak,
        "forward_backward_allocated_bytes": both_peak,
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "finite": finite,
        "optimizer_state_estimate_bytes": optimizer_estimate,
        "full_training_estimate_bytes": both_peak + optimizer_estimate,
        "error": error,
        "optimizer_constructed": False,
    }
    del model, images
    torch.cuda.empty_cache()
    return result


def main() -> None:
    started = time.perf_counter()
    manifest = _ROOT / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json"
    audit = audit_manifest(manifest)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    compatibility = _compatible(manifest, list(payload["samples"]))
    hardware = _hardware()
    profiles = []
    deadline = started + 12 * 60
    if hardware.get("cuda_available"):
        for name in ("base", "large", "xl"):
            if time.perf_counter() > deadline:
                profiles.append({"profile": name, "status": "untested", "reason": "audit budget exhausted before this profile"})
                continue
            profiles.append(_profile_one(name, 640))
            if profiles[-1]["status"] == "oom":
                profiles.append({"profile": name, "resolution": 960, "status": "untested", "reason": "640 did not leave room to raise the resolution"})
    report = {
        "elapsed_s": round(time.perf_counter() - started, 2),
        "audit": audit,
        "compatibility": compatibility,
        "hardware": hardware,
        "profiles": profiles,
    }
    destination = _REPO / "docs" / "research" / "airportvisionnet-v1.0-probe.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"elapsed_s": report["elapsed_s"], "samples": audit["samples"], "fingerprint": audit["fingerprint"], "profiles": profiles, "compatibility_failures": compatibility["failures"], "missing_files": audit["missing_train_val_files"]}, indent=2))


if __name__ == "__main__":
    main()
