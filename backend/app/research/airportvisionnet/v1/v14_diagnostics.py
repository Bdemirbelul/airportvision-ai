"""Optimizer-free diagnostics for the integrated v1.4 candidate.

Nothing here steps an optimizer, advances a scheduler, or writes a checkpoint.
Synthetic measurements are not detector AP50.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.v1.decode import evaluation_decode_config
from app.research.airportvisionnet.v1.geometry import ciou_loss, giou_loss, sides_from_reference
from app.research.airportvisionnet.v1.learning_core import v14_campaign_plan, v14_large_config
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.negative_supervision import image_negative_budget
from app.research.airportvisionnet.v1.scale import distance_unit


def _roundtrip(canvas: int, side: float, stride: int) -> dict[str, float]:
    """Encode a centered box as distance bins and decode those bins."""
    center = canvas / 2.0
    box = torch.tensor([[center - side / 2.0, center - side / 2.0, center + side / 2.0, center + side / 2.0]])
    col = int(round(center / stride - 0.5))
    row = col
    cell_x = (col + 0.5) * stride
    cell_y = (row + 0.5) * stride
    unit = distance_unit("reference", canvas, 640)
    sides = sides_from_reference(box, torch.tensor([cell_x]), torch.tensor([cell_y]), stride, unit)[0]
    span = float(stride) * unit
    reconstructed = torch.tensor(
        [
            cell_x - float(sides[0]) * span,
            cell_y - float(sides[1]) * span,
            cell_x + float(sides[2]) * span,
            cell_y + float(sides[3]) * span,
        ]
    )
    return {
        "canvas": float(canvas),
        "side": float(side),
        "stride": float(stride),
        "max_side_bins": float(sides.abs().max()),
        "representable": bool(float(sides.min()) >= -1.0e-4 and float(sides.max()) <= 32.0 + 1.0e-4),
        "roundtrip_error_px": float((reconstructed - box[0]).abs().max()),
    }


def localization_report() -> dict[str, object]:
    rows = []
    for canvas in (640, 800, 960):
        for side, stride in ((12.0, 4), (40.0, 4), (80.0 * canvas / 640.0, 8), (400.0 * canvas / 640.0, 16)):
            rows.append(_roundtrip(canvas, side, stride))
    shifted = torch.tensor([[10.0, 10.0, 30.0, 40.0]])
    target = torch.tensor([[12.0, 14.0, 34.0, 48.0]])
    return {
        "measurement_kind": "synthetic localization round trip",
        "is_detector_ap50": False,
        "optimizer_updates": 0,
        "historical_box_loss": "giou",
        "candidate_box_loss": "ciou",
        "identical_box_ciou": float(ciou_loss(target, target)[0]),
        "shifted_box_giou": float(giou_loss(shifted, target)[0]),
        "shifted_box_ciou": float(ciou_loss(shifted, target)[0]),
        "roundtrips": rows,
    }


def learning_report() -> dict[str, object]:
    absent = image_negative_budget("hybrid_background", [0, 10], [1000, 1000], 3, floor=32, cap=64)
    busy = image_negative_budget("hybrid_background", [80, 1], [5000, 5000], 3, floor=32, cap=64)
    relative = image_negative_budget("positive_relative", [0, 10], [1000, 1000], 3)
    balanced = image_negative_budget("class_balanced_hard_negative", [0, 10], [1000, 1000], 3)
    return {
        "measurement_kind": "negative-budget arithmetic",
        "is_detector_ap50": False,
        "optimizer_updates": 0,
        "hybrid_absent_and_present": absent,
        "hybrid_busy_and_rare": busy,
        "positive_relative_same_inputs": relative,
        "class_balanced_same_inputs": balanced,
        "reading": (
            "hybrid gives an absent class the floor (32), not r=3 and not the other class's count. "
            "A busy class stops at the cap (64). positive_relative gives the absent class 3. "
            "class_balanced gives both classes 30."
        ),
    }


def _stage_drop(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"present": False, "path": str(path)}
    payload = json.loads(path.read_text(encoding="utf-8"))
    canvas = payload.get("canvases", {}).get("640", {})
    block = canvas.get("overall", {})
    pre = float(block.get("pre_topk", 0.0))
    top = float(block.get("post_topk", 0.0))
    nms = float(block.get("post_nms", 0.0))
    classes = {}
    for name in ("aircraft", "tug", "worker", "safety-vest", "cone"):
        row = canvas.get("per_class", {}).get(name, {})
        if not row:
            continue
        class_pre = float(row.get("pre_topk", 0.0))
        class_top = float(row.get("post_topk", 0.0))
        class_nms = float(row.get("post_nms", 0.0))
        classes[name] = {
            "objects": row.get("objects"),
            "pre_topk": class_pre,
            "post_topk": class_top,
            "post_nms": class_nms,
            "lost_at_topk": class_pre - class_top,
            "lost_at_nms": class_top - class_nms,
        }
    return {
        "present": True,
        "pre_topk": pre,
        "post_topk": top,
        "post_nms": nms,
        "lost_at_topk": pre - top,
        "lost_at_nms": top - nms,
        "iou": 0.5,
        "confidence_floor": payload.get("confidence_floor"),
        "replaces_primary_ap": False,
        "classes": classes,
    }


def candidate_pool_report(repository: Path) -> dict[str, object]:
    runs = repository / "backend" / "runs" / "airportvisionnet-v1"
    protocol = evaluation_decode_config()
    return {
        "measurement_kind": "saved stage-recall decomposition",
        "is_detector_ap50": False,
        "optimizer_updates": 0,
        "locked_decoder": {
            "name": protocol.name,
            "confidence_threshold": protocol.confidence_threshold,
            "candidates_per_class": protocol.candidates_per_class,
            "max_detections": protocol.max_detections,
            "nms_iou": protocol.nms_iou,
        },
        "score_filtered_stage": "absent because the locked protocol has no confidence floor",
        "iou_0_75": "not stored in the stage-recall files",
        "campaigns": {
            "b1": _stage_drop(runs / "b1-source-space" / "stage-recall.json"),
            "v11_large_8000": _stage_drop(runs / "v11-large-reference" / "stage-recall-8000.json"),
            "v12_large_recovery": _stage_drop(runs / "v12-large-b1-learning-recovery" / "stage-recall.json"),
        },
    }


def dataset_report(repository: Path) -> dict[str, object]:
    source = repository / "docs" / "research" / "dataset-distribution-audit.json"
    manifest = repository / "backend" / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    published = json.loads(source.read_text(encoding="utf-8")) if source.is_file() else {}
    by_split = published.get("splitByClass", {})
    train = by_split.get("train", {})
    val = by_split.get("val", {})
    return {
        "measurement_kind": "published manifest audit, not a relabel",
        "live_manifest_present": manifest.is_file(),
        "live_manifest_recounted": False,
        "source": str(source),
        "files": published.get("files"),
        "splits_changed": False,
        "test_split_opened": False,
        "train_boxes": train,
        "val_boxes": val,
        "test_boxes_closed": by_split.get("test", {}),
        "train_images_by_source": {
            "airport-ground-operations": 6370,
            "diploma-2": 126,
            "aircraft-turnaround": 339,
        },
        "val_images_by_source": {
            "airport-ground-operations": 74,
            "diploma-2": 856,
            "aircraft-turnaround": 535,
        },
        "stems_in_more_than_one_split": 0,
        "note": (
            "Training boxes are dominated by ground imagery. Validation boxes for equipment "
            "come mostly from diploma and turnaround. Cone, worker, and vest are supervised "
            "on the ground source and are scarce or absent on the other two. Several equipment "
            "classes have fewer than 40 training boxes. The original manifest was not rewritten."
        ),
    }


def parameter_report() -> dict[str, object]:
    config = v14_large_config()
    model = AirportVisionNetV1(config)
    count = parameter_count(model)
    groups: dict[str, int] = {}
    for name, parameter in model.named_parameters():
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + int(parameter.numel())
    return {
        "candidate_parameters": count,
        "historical_joint_large": 23_450_432,
        "within_budget": count <= 23_450_432,
        "component_counts": groups,
        "score_mode": config.score_mode,
        "assignment_mode": config.assignment_mode,
        "background_strategy": config.background_strategy,
        "localization_loss": config.localization_loss,
    }


def memory_report() -> dict[str, object]:
    """One Large detection loss at 640. No optimizer is constructed."""
    if not torch.cuda.is_available():
        return {"measured": False, "reason": "CUDA is not available in this process.", "optimizer_constructed": False}
    from app.research.airportvisionnet.v1.execution import compute_batch_loss
    from app.research.airportvisionnet.v1.objectives import TaskAvailability

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    config = v14_large_config()
    model = AirportVisionNetV1(config).cuda()
    model.train()
    image = torch.rand(1, 3, 640, 640, device="cuda")
    batch = {
        "images": image,
        "boxes": [torch.tensor([[180.0, 180.0, 460.0, 420.0]], device="cuda")],
        "labels": [torch.zeros(1, dtype=torch.long, device="cuda")],
        "masks": [None],
        "availability": [TaskAvailability(True, False, False)],
        "class_supervision": torch.ones(1, config.num_classes, dtype=torch.bool, device="cuda"),
        "ignore_boxes": [torch.zeros((0, 4), device="cuda")],
    }
    try:
        loss = compute_batch_loss(model, batch, "A")
        loss.backward()
        peak = int(torch.cuda.max_memory_allocated())
        finite = bool(torch.isfinite(loss).all())
        received = bool(model._assignment_reports and model._assignment_reports[0].predictions_received)
        return {
            "measured": True,
            "canvas": 640,
            "batch": 1,
            "path": "compute_batch_loss",
            "loss_finite": finite,
            "predictions_received": received,
            "peak_bytes": peak,
            "peak_gib": peak / (1024 ** 3),
            "optimizer_constructed": False,
            "optimizer_step": False,
            "note": "Peak is one detection forward, target build, loss, and backward. It excludes optimizer state.",
        }
    except RuntimeError as exc:
        return {"measured": False, "reason": str(exc), "optimizer_constructed": False}
    finally:
        del model
        torch.cuda.empty_cache()


def write_v14_artifacts(repository: Path) -> None:
    docs = repository / "docs" / "research"
    dataset_report_path = docs / "airportvisionnet-v1.4-dataset-audit.json"
    dataset_report_path.write_text(json.dumps(dataset_report(repository), indent=2) + "\n", encoding="utf-8")
    (docs / "airportvisionnet-v1.4-learning-diagnostics.json").write_text(
        json.dumps({"plan": v14_campaign_plan(), "budgets": learning_report()}, indent=2) + "\n",
        encoding="utf-8",
    )
    (docs / "airportvisionnet-v1.4-localization-diagnostics.json").write_text(
        json.dumps(localization_report(), indent=2) + "\n",
        encoding="utf-8",
    )
    (docs / "airportvisionnet-v1.4-candidate-pool-diagnostics.json").write_text(
        json.dumps(candidate_pool_report(repository), indent=2) + "\n",
        encoding="utf-8",
    )
    budget = parameter_report()
    budget["memory"] = memory_report()
    (docs / "airportvisionnet-v1.4-parameter-budget.json").write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
