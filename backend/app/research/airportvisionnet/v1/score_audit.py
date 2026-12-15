"""Offline score audit of saved post-NMS predictions.

The oracle ranking uses ground-truth IoU as a sort key. It is an analysis of
the saved boxes. It is not a detector score and it is not used at inference.
The saved files are the decoded candidate list after top-k and NMS, so the
oracle cannot recover a box the decoder discarded.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from app.research.airportvisionnet.v1.evaluation import (
    _average_precision_fast,
    _boxes_of,
    _centers_inside,
    _greedy_gt,
    _ignore_of,
    _labels_of,
    _pairwise_iou,
    _scores_of,
)
from app.research.airportvisionnet.v1.learning import CLASS_NAMES

FOCUS = ("aircraft", "worker", "safety-vest", "cone")


def _quantiles(values: np.ndarray) -> dict[str, float | int]:
    if int(values.size) == 0:
        return {"n": 0}
    return {
        "n": int(values.size),
        "min": float(values.min()),
        "p50": float(np.quantile(values, 0.5)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def _precision_at_recall(matched: np.ndarray, scores: np.ndarray, ground_truth: int, target: float) -> float | None:
    if ground_truth <= 0 or matched.size == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    true_positive = np.cumsum(matched[order].astype(np.float64))
    false_positive = np.cumsum(1.0 - matched[order].astype(np.float64))
    recall = true_positive / float(ground_truth)
    precision = true_positive / (true_positive + false_positive)
    hits = np.flatnonzero(recall >= target)
    if hits.size == 0:
        return None
    return float(precision[int(hits[0])])


def _recall_at_false_positive_budget(
    matched: np.ndarray,
    scores: np.ndarray,
    ground_truth: int,
    images: int,
    budget: float,
) -> float | None:
    if ground_truth <= 0 or images <= 0 or matched.size == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")
    false_positive = np.cumsum(1.0 - matched[order].astype(np.float64))
    true_positive = np.cumsum(matched[order].astype(np.float64))
    allowed = float(budget) * float(images)
    hits = np.flatnonzero(false_positive <= allowed)
    if hits.size == 0:
        return 0.0
    return float(true_positive[int(hits[-1])] / float(ground_truth))


def audit_predictions(predictions: list[dict], truths: list[dict]) -> dict[str, object]:
    """One saved decode. Labels are class indices stored as strings."""
    class_count = len(CLASS_NAMES)
    model_scores: list[list[np.ndarray]] = [[] for _ in range(class_count)]
    model_flags: list[list[np.ndarray]] = [[] for _ in range(class_count)]
    oracle_scores: list[list[np.ndarray]] = [[] for _ in range(class_count)]
    oracle_flags: list[list[np.ndarray]] = [[] for _ in range(class_count)]
    ground_truth = [0 for _ in range(class_count)]
    covered = [0 for _ in range(class_count)]
    categories = {name: 0 for name in ("true_positive", "duplicate", "wrong_class", "poor_localization", "background", "ignored_unmatched")}
    category_scores: dict[str, list[np.ndarray]] = {name: [] for name in ("true_positive", "background", "wrong_class", "poor_localization", "duplicate")}
    size_scores: dict[str, dict[str, list[np.ndarray]]] = {
        name: {"true_positive": [], "false_positive": []} for name in ("small", "medium", "large")
    }
    images = 0
    pearson_count = 0
    sum_score = 0.0
    sum_iou = 0.0
    sum_score_sq = 0.0
    sum_iou_sq = 0.0
    sum_product = 0.0
    for prediction, truth in zip(predictions, truths, strict=True):
        if truth.get("supervision") == "missing":
            continue
        images += 1
        pred_boxes = _boxes_of(prediction.get("boxes"))
        gt_boxes = _boxes_of(truth.get("boxes"))
        pred_labels = np.asarray([int(value) for value in _labels_of(prediction.get("labels"))], dtype=np.int64)
        gt_labels = np.asarray([int(value) for value in _labels_of(truth.get("labels"))], dtype=np.int64)
        scores = _scores_of(prediction.get("scores"))
        ignore = _centers_inside(pred_boxes, _ignore_of(truth.get("ignore")))
        full_iou = _pairwise_iou(pred_boxes, gt_boxes)
        for class_index in range(class_count):
            pred_index = np.flatnonzero(pred_labels == class_index) if pred_labels.size else np.zeros(0, dtype=np.int64)
            gt_index = np.flatnonzero(gt_labels == class_index) if gt_labels.size else np.zeros(0, dtype=np.int64)
            ground_truth[class_index] += int(gt_index.size)
            if pred_index.size == 0:
                continue
            if gt_index.size and full_iou.numel():
                same = full_iou[pred_index][:, gt_index]
                best_same = same.max(dim=1).values.detach().cpu().numpy()
                covered[class_index] += int((same.max(dim=0).values >= 0.5).sum())
            else:
                same = pred_boxes.new_zeros((int(pred_index.size), 0))
                best_same = np.zeros((int(pred_index.size),), dtype=np.float64)
            class_scores = scores[pred_index]
            assigned = _greedy_gt(same, class_scores, 0.5)
            oracle_assigned = _greedy_gt(same, best_same.astype(np.float64), 0.5)
            if full_iou.numel():
                other = full_iou[pred_index].clone()
                if gt_index.size:
                    other[:, gt_index] = 0
                best_other = other.max(dim=1).values.detach().cpu().numpy() if other.shape[1] else np.zeros(int(pred_index.size))
            else:
                best_other = np.zeros((int(pred_index.size),), dtype=np.float64)
            keep = (assigned >= 0) | ~ignore[pred_index]
            model_scores[class_index].append(class_scores[keep])
            model_flags[class_index].append(assigned[keep] >= 0)
            oracle_scores[class_index].append(best_same[keep].astype(np.float64))
            oracle_flags[class_index].append(oracle_assigned[keep] >= 0)
            ignored = ignore[pred_index]
            true_positive = assigned >= 0
            duplicate = ~true_positive & ~ignored & (best_same >= 0.5)
            wrong_class = ~true_positive & ~ignored & ~duplicate & (best_other >= 0.5)
            poor_localization = ~true_positive & ~ignored & ~duplicate & ~wrong_class & (best_same >= 0.1)
            background = ~true_positive & ~ignored & ~duplicate & ~wrong_class & ~poor_localization
            ignored_only = ~true_positive & ignored
            masks = {
                "true_positive": true_positive,
                "duplicate": duplicate,
                "wrong_class": wrong_class,
                "poor_localization": poor_localization,
                "background": background,
            }
            categories["ignored_unmatched"] += int(ignored_only.sum())
            boxes = pred_boxes[pred_index].detach().cpu().numpy()
            widths = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
            heights = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
            areas = widths * heights
            size_ids = np.where(areas < 32.0 * 32.0, 0, np.where(areas < 96.0 * 96.0, 1, 2))
            size_names = ("small", "medium", "large")
            for kind, mask in masks.items():
                categories[kind] += int(mask.sum())
                if int(mask.sum()):
                    category_scores[kind].append(class_scores[mask])
                    for size_index, size_name in enumerate(size_names):
                        selected = mask & (size_ids == size_index)
                        if int(selected.sum()):
                            bucket = "true_positive" if kind == "true_positive" else "false_positive"
                            size_scores[size_name][bucket].append(class_scores[selected])
            pearson_count += int(class_scores.size)
            sum_score += float(class_scores.sum())
            sum_iou += float(best_same.sum())
            sum_score_sq += float(np.square(class_scores).sum())
            sum_iou_sq += float(np.square(best_same).sum())
            sum_product += float((class_scores * best_same).sum())
    per_class: dict[str, object] = {}
    model_values = []
    oracle_values = []
    micro_scores: list[np.ndarray] = []
    micro_flags: list[np.ndarray] = []
    micro_truth = 0
    for class_index, name in enumerate(CLASS_NAMES):
        scores = np.concatenate(model_scores[class_index]) if model_scores[class_index] else np.zeros(0)
        flags = np.concatenate(model_flags[class_index]) if model_flags[class_index] else np.zeros(0, dtype=bool)
        oracle_score = np.concatenate(oracle_scores[class_index]) if oracle_scores[class_index] else np.zeros(0)
        oracle_flag = np.concatenate(oracle_flags[class_index]) if oracle_flags[class_index] else np.zeros(0, dtype=bool)
        ap50 = _average_precision_fast(flags, scores, ground_truth[class_index])
        oracle_ap = _average_precision_fast(oracle_flag, oracle_score, ground_truth[class_index])
        box_positive = oracle_score >= 0.5
        positive_boxes = int(box_positive.sum())
        auprc_boxes = None if positive_boxes == 0 else _average_precision_fast(box_positive, scores, positive_boxes)
        if ap50 is not None:
            model_values.append(ap50)
        if oracle_ap is not None:
            oracle_values.append(oracle_ap)
        if ground_truth[class_index] > 0:
            micro_scores.append(scores)
            micro_flags.append(flags)
            micro_truth += ground_truth[class_index]
        per_class[name] = {
            "ground_truth": ground_truth[class_index],
            "objects_with_a_same_class_box_at_iou_0.50": covered[class_index],
            "max_recall_of_saved_boxes": None
            if ground_truth[class_index] == 0
            else covered[class_index] / ground_truth[class_index],
            "ap50": ap50,
            "oracle_ap50_post_nms": oracle_ap,
            "auprc_best_iou_at_least_0.50": auprc_boxes,
            "true_positive_score": _quantiles(scores[flags] if flags.size else np.zeros(0)),
            "false_positive_score": _quantiles(scores[~flags] if flags.size else np.zeros(0)),
            "precision_at_recall_0.50": _precision_at_recall(flags, scores, ground_truth[class_index], 0.5),
        }
    micro_score = np.concatenate(micro_scores) if micro_scores else np.zeros(0)
    micro_flag = np.concatenate(micro_flags) if micro_flags else np.zeros(0, dtype=bool)
    denominator = math_pearson(pearson_count, sum_score, sum_iou, sum_score_sq, sum_iou_sq, sum_product)
    return {
        "pool": "saved post-NMS decoded boxes",
        "uses_ground_truth_for_inference": False,
        "oracle_uses_ground_truth": True,
        "oracle_is_detector_ap50": False,
        "images": images,
        "ap50": None if not model_values else float(sum(model_values) / len(model_values)),
        "oracle_ap50_post_nms": None if not oracle_values else float(sum(oracle_values) / len(oracle_values)),
        "score_best_iou_pearson": denominator,
        "categories": categories,
        "category_score_p50": {name: _quantiles(np.concatenate(parts) if parts else np.zeros(0)) for name, parts in category_scores.items()},
        "size_score_p50": {
            name: {kind: _quantiles(np.concatenate(parts) if parts else np.zeros(0)) for kind, parts in buckets.items()}
            for name, buckets in size_scores.items()
        },
        "false_positives_per_image_at_score": {
            str(threshold): _false_positives_at(micro_flag, micro_score, images, threshold) for threshold in (0.05, 0.25, 0.50)
        },
        "precision_at_recall": {
            "0.10": _precision_at_recall(micro_flag, micro_score, micro_truth, 0.10),
            "0.50": _precision_at_recall(micro_flag, micro_score, micro_truth, 0.50),
        },
        "recall_at_false_positives_per_image": {
            str(budget): _recall_at_false_positive_budget(micro_flag, micro_score, micro_truth, images, budget)
            for budget in (1, 10, 100)
        },
        "per_class": {name: per_class[name] for name in FOCUS},
        "per_class_ap50": {name: per_class[name]["ap50"] for name in CLASS_NAMES},
        "per_class_oracle_ap50_post_nms": {name: per_class[name]["oracle_ap50_post_nms"] for name in CLASS_NAMES},
    }


def math_pearson(count: int, sum_x: float, sum_y: float, sum_xx: float, sum_yy: float, sum_xy: float) -> float | None:
    if count < 2:
        return None
    numerator = count * sum_xy - sum_x * sum_y
    left = count * sum_xx - sum_x * sum_x
    right = count * sum_yy - sum_y * sum_y
    if left <= 0 or right <= 0:
        return None
    return float(numerator / np.sqrt(left * right))


def _false_positives_at(matched: np.ndarray, scores: np.ndarray, images: int, threshold: float) -> float | None:
    if images <= 0 or matched.size == 0:
        return None
    return float(np.logical_and(~matched, scores >= threshold).sum() / images)


def audit_file(path: Path) -> dict[str, object]:
    """Load one cache, audit it, and drop it. The file is not rewritten."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    report = audit_predictions(payload["predictions"], payload["truths"])
    report["path"] = str(path)
    del payload
    return report


def stage_recall_excerpt(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {"present": False, "path": str(path)}
    payload = json.loads(path.read_text(encoding="utf-8"))
    canvas = payload.get("canvases", {}).get("640", {})
    return {
        "present": True,
        "replaces_primary_ap": payload.get("replaces_primary_ap"),
        "coordinate_frame": payload.get("coordinate_frame"),
        "overall": canvas.get("overall"),
        "aircraft": canvas.get("per_class", {}).get("aircraft"),
        "cone": canvas.get("per_class", {}).get("cone"),
    }
