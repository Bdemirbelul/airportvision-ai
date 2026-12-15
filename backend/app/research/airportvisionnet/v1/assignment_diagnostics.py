"""Synthetic assignment coverage and saved candidate-stage excerpts.

Assignment coverage counts objects that received a positive cell. Decoded-box
coverage counts ground-truth objects that have a decoded box at a given IoU.
They are different measurements. Neither number is detector AP50.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.registry import v11_config

FOCUS = ("aircraft", "worker", "safety-vest", "cone")


def _square(canvas: int, side: float) -> torch.Tensor:
    center = float(canvas) / 2.0
    half = float(side) / 2.0
    return torch.tensor([[center - half, center - half, center + half, center + half]])


def _summarize(report) -> dict[str, object]:
    return {
        "strategy": report.strategy,
        "placed": report.placed,
        "unmatched": report.unmatched,
        "unrepresentable": report.unrepresentable,
        "outside_canvas": report.outside_canvas,
        "collisions": report.collisions,
        "coverage_lost": report.coverage_lost,
        "fallback_cells": report.fallback_cells,
        "positives_per_level": list(report.positives_per_level),
        "positive_budgets": list(report.positive_budgets),
        "preferred_levels": list(report.preferred_levels),
        "reasons": list(report.reasons),
    }


def _run(boxes: torch.Tensor, labels: torch.Tensor, canvas: int, config) -> dict[str, object]:
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    _levels, report = assign_image(
        boxes,
        labels,
        torch.zeros((0, 4)),
        supervised,
        (canvas, canvas),
        config,
    )
    summary = _summarize(report)
    summary["positives"] = int(sum(report.positives_per_level))
    return summary


def synthetic_assignment_report() -> dict[str, object]:
    """Fixed scenes. The counts describe supervision coverage, not AP50."""
    base = v11_config("base")
    geometry = replace(base, assignment_mode="geometry_adaptive")
    task = replace(base, assignment_mode="task_aligned", assignment_transition="geometric")
    canvas = 640
    scenes: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "cone": (_square(canvas, 12.0), torch.tensor([8])),
        "worker": (_square(canvas, 40.0), torch.tensor([6])),
        "aircraft": (_square(canvas, 420.0), torch.tensor([0])),
        "thin_aircraft": (torch.tensor([[80.0, 300.0, 480.0, 316.0]]), torch.tensor([0])),
        "border": (torch.tensor([[0.0, 0.0, 28.0, 28.0]]), torch.tensor([8])),
        "partial_crop": (torch.tensor([[-20.0, 200.0, 70.0, 280.0]]), torch.tensor([0])),
        "center_outside": (torch.tensor([[-80.0, 20.0, -10.0, 60.0]]), torch.tensor([0])),
        "unrepresentable": (torch.tensor([[-900.0, 200.0, 1500.0, 440.0]]), torch.tensor([0])),
        "overlapping_aircraft": (
            torch.tensor([[120.0, 180.0, 420.0, 460.0], [180.0, 220.0, 480.0, 500.0]]),
            torch.tensor([0, 0]),
        ),
        "aircraft_and_worker": (
            torch.tensor([[80.0, 160.0, 520.0, 480.0], [280.0, 300.0, 316.0, 336.0]]),
            torch.tensor([0, 6]),
        ),
        "aircraft_and_tug": (
            torch.tensor([[80.0, 160.0, 520.0, 480.0], [300.0, 400.0, 380.0, 460.0]]),
            torch.tensor([0, 1]),
        ),
        "dense_cones": (
            torch.tensor([[40.0 + 14.0 * index, 80.0, 50.0 + 14.0 * index, 92.0] for index in range(6)]),
            torch.full((6,), 8, dtype=torch.long),
        ),
    }
    rows = {}
    for name, (boxes, labels) in scenes.items():
        rows[name] = {
            "legacy": _run(boxes, labels, canvas, base),
            "geometry_adaptive": _run(boxes, labels, canvas, geometry),
            "task_aligned_geometric_transition": _run(boxes, labels, canvas, task),
        }
    empty_levels, empty_report = assign_image(
        torch.zeros((0, 4)),
        torch.zeros(0, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(base.num_classes, dtype=torch.bool),
        (canvas, canvas),
        geometry,
    )
    resolution = {}
    for size in (640, 800, 960):
        side = 80.0 * size / 640.0
        box = _square(size, side)
        label = torch.tensor([0])
        resolution[str(size)] = {
            "legacy": _run(box, label, size, base),
            "geometry_adaptive": _run(box, label, size, geometry),
        }
    return {
        "measurement_kind": "synthetic assignment coverage",
        "optimizer_updates": 0,
        "training_authorized": False,
        "is_detector_ap50": False,
        "canvas": canvas,
        "distance_frame": "reference",
        "scenes": rows,
        "empty_image_positives": int(sum(level.positive.sum() for level in empty_levels)),
        "empty_image_strategy": empty_report.strategy,
        "resolution_reference_side_80": resolution,
        "rules": {
            "coarse_level": "A level coarser than P2 is eligible when stride <= geometry_coarse_factor * span. P2 is always eligible on this test.",
            "geometry_coarse_factor": geometry.geometry_coarse_factor,
            "positive_budget": "k = min(assign_topk, valid_cells, max(1, covered_cells // positive_budget_divisor)) when a valid cell exists.",
            "positive_budget_divisor": geometry.positive_budget_divisor,
            "assign_topk_ceiling": geometry.assign_topk,
            "small_object_span_reference": geometry.small_object_span,
            "task_formula": "A = (1 - w) * G + w * p^alpha * IoU^beta * G, with p the semantic probability. Factorized quality is not multiplied.",
            "uninformative_predictions": "When the best candidate IoU is below min_predicted_iou, w is treated as 0.",
        },
    }


def _stage_excerpt(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"present": False, "path": str(path)}
    payload = json.loads(path.read_text(encoding="utf-8"))
    canvases = payload.get("canvases", {})
    extracted = {}
    if isinstance(canvases, dict):
        for name, block in canvases.items():
            if not isinstance(block, dict):
                continue
            per_class = block.get("per_class", {})
            focus = {}
            if isinstance(per_class, dict):
                for key in FOCUS:
                    if key in per_class:
                        focus[key] = per_class[key]
            extracted[str(name)] = {"overall": block.get("overall"), "focus": focus}
    return {
        "present": True,
        "path": str(path),
        "replaces_primary_ap": False,
        "coordinate_frame": payload.get("coordinate_frame"),
        "confidence_floor": payload.get("confidence_floor"),
        "iou_threshold_of_this_file": 0.5,
        "canvases": extracted,
    }


def _ranking_excerpt(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"present": False, "path": str(path)}
    payload = json.loads(path.read_text(encoding="utf-8"))
    campaigns = payload.get("campaigns", {})
    rows = {}
    if isinstance(campaigns, dict):
        for name, block in campaigns.items():
            if not isinstance(block, dict):
                continue
            rows[name] = {
                "pool": block.get("pool"),
                "ap50": block.get("ap50"),
                "oracle_ap50_post_nms": block.get("oracle_ap50_post_nms"),
                "oracle_is_detector_ap50": block.get("oracle_is_detector_ap50"),
                "images": block.get("images"),
            }
    return {"present": True, "campaigns": rows}


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_phase3_artifacts(repository: Path) -> None:
    """Write the Phase 3 JSON files. Does not train and does not rewrite a checkpoint."""
    runs = repository / "backend" / "runs" / "airportvisionnet-v1"
    docs = repository / "docs" / "research"
    assignment = synthetic_assignment_report()
    assignment["checkpoint_sha256"] = {
        "b1": _sha256(runs / "campaign-b1-base" / "update-2000.pt"),
        "v11_large_8000": _sha256(runs / "v11-large-reference" / "update-8000.pt"),
        "v12_large_recovery_2000": _sha256(runs / "v12-large-b1-learning-recovery" / "update-2000.pt"),
    }
    (docs / "airportvisionnet-v1.3-assignment-diagnostic.json").write_text(json.dumps(assignment, indent=2) + "\n", encoding="utf-8")
    coverage = {
        "measurement_kind": "candidate-pool stages from saved diagnostics",
        "optimizer_updates": 0,
        "training_authorized": False,
        "is_detector_ap50": False,
        "stage_definitions": {
            "raw_decoded": "Not stored separately from the valid decoded pool.",
            "score_filtered": "Not a stage. The locked protocol confidence floor is null.",
            "pre_topk": "Valid decoded boxes before the per-class top-k. Recall is at IoU 0.50.",
            "post_topk": "Boxes kept by the per-class top-k, before NMS.",
            "pre_nms": "The saved stage files do not store a separate pre-NMS list beyond post-topk.",
            "post_nms": "Boxes kept by class-wise NMS.",
            "final_retained": "Under the locked protocol this is the post-NMS list.",
        },
        "missing": [
            "IoU 0.75 recall is not in the saved stage-recall files.",
            "Per-object maximum same-class IoU is not stored.",
            "Object-size decoded recall is not stored.",
            "v1.2 Large recovery has no stage-recall file.",
            "Assignment coverage on the validation set was not measured. The synthetic file is a different measurement.",
        ],
        "stage_recall": {
            "b1": _stage_excerpt(runs / "b1-source-space" / "stage-recall.json"),
            "v11_large_8000": _stage_excerpt(runs / "v11-large-reference" / "stage-recall-8000.json"),
            "v12_large_recovery": _stage_excerpt(runs / "v12-large-b1-learning-recovery" / "stage-recall.json"),
        },
        "post_nms_ranking_excerpt": _ranking_excerpt(docs / "airportvisionnet-v1.3-score-ranking-diagnostic.json"),
    }
    (docs / "airportvisionnet-v1.3-candidate-coverage-diagnostic.json").write_text(
        json.dumps(coverage, indent=2) + "\n",
        encoding="utf-8",
    )
