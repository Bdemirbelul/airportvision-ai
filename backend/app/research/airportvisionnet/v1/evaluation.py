"""Evaluator math on caller-supplied tensors.

Nothing here reads the airport dataset. Low-score boxes stay in the ranking.
An operational threshold is not applied. A metric without ground truth is
``unsupported``, not a silent zero that looks like a perfect score.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from app.research.airportvisionnet.metrics import average_precision, match_class

IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * index, 2) for index in range(10))


def _box_rows(value: object) -> list:
    """Return one box per row. A tensor must not be tested with ``or``."""
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        if value.ndim == 2:
            return [value[index] for index in range(int(value.shape[0]))]
        if value.ndim == 1 and int(value.numel()) == 4:
            return [value]
        return []
    return list(value)


def _area(box: torch.Tensor) -> float:
    return float((box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0))


def _size_name(box: torch.Tensor) -> str:
    area = _area(box)
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def ranked_curve(matched: list[bool], scores: list[float], ground_truth: int) -> list[dict[str, float]]:
    """Score-sorted precision and recall. This is the curve; AP is the 101-point interpolation in ``average_precision``."""
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    true_positive = 0
    false_positive = 0
    points: list[dict[str, float]] = []
    for index in order:
        if matched[index]:
            true_positive += 1
        else:
            false_positive += 1
        precision = true_positive / (true_positive + false_positive)
        recall = 0.0 if ground_truth <= 0 else true_positive / ground_truth
        points.append({"score": float(scores[index]), "precision": precision, "recall": recall})
    return points


def _micro_precision_at_recall(per_class: dict[str, dict[str, object]], recall_target: float = 0.5) -> float | None:
    """Precision at a recall on the pooled class curve. ``precision_at_recall_50`` stays the first sorted class."""
    matched: list[bool] = []
    scores: list[float] = []
    ground_truth = 0
    for name in sorted(per_class):
        bucket = per_class[name]
        matched.extend(bool(flag) for flag in bucket["matched"])  # type: ignore[union-attr]
        scores.extend(float(score) for score in bucket["scores"])  # type: ignore[union-attr]
        ground_truth += int(bucket["ground_truth"])
    return precision_at_recall(ranked_curve(matched, scores, ground_truth), recall_target)


def _false_positives_at_scores(per_class: dict[str, dict[str, object]], images: int, thresholds: tuple[float, ...] = (0.05, 0.50)) -> dict[str, float]:
    """Unmatched boxes at IoU 0.50 whose score reaches each documented threshold.

    The unthresholded false-positive count stays in ``false_positives_per_image``.
    Ranked AP does not use these thresholds.
    """
    report = {}
    for threshold in thresholds:
        count = 0
        for bucket in per_class.values():
            for flag, score in zip(bucket["matched"], bucket["scores"], strict=False):  # type: ignore[arg-type]
                if float(score) >= threshold and not flag:
                    count += 1
        report[f"{threshold:.2f}"] = count / max(int(images), 1)
    return report


def precision_at_recall(curve: list[dict[str, float]], recall_target: float) -> float | None:
    eligible = [point["precision"] for point in curve if point["recall"] + 1.0e-9 >= recall_target]
    if not eligible:
        return None
    return max(eligible)


def recall_at_precision(curve: list[dict[str, float]], precision_target: float) -> float | None:
    eligible = [point["recall"] for point in curve if point["precision"] + 1.0e-9 >= precision_target]
    if not eligible:
        return None
    return max(eligible)


def _center_in_ignore(box: torch.Tensor, regions: list[torch.Tensor]) -> bool:
    center_x = float((box[0] + box[2]) * 0.5)
    center_y = float((box[1] + box[3]) * 0.5)
    for region in regions:
        if float(region[0]) < center_x < float(region[2]) and float(region[1]) < center_y < float(region[3]):
            return True
    return False


def _class_match(prediction: dict[str, object], truth: dict[str, object], class_name: str, threshold: float):
    labels = list(prediction.get("labels") or [])
    scores = list(prediction.get("scores") or [])
    boxes = _box_rows(prediction.get("boxes"))
    truth_labels = list(truth.get("labels") or [])
    truth_boxes = _box_rows(truth.get("boxes"))
    pairs = [(float(scores[index]), boxes[index]) for index, label in enumerate(labels) if str(label) == class_name]
    truth_list = [truth_boxes[index] for index, label in enumerate(truth_labels) if str(label) == class_name]
    matched, ranked, matched_index = match_class(pairs, truth_list, threshold)
    ignore = list(truth.get("ignore") or [])
    kept_matched: list[bool] = []
    kept_scores: list[float] = []
    kept_truth_index: list[int] = []
    kept_pairs = []
    for flag, score, truth_index, pair in zip(matched, ranked, matched_index, pairs, strict=True):
        _raw, box = pair
        if not flag and _center_in_ignore(box, ignore):
            continue
        kept_matched.append(flag)
        kept_scores.append(score)
        kept_truth_index.append(truth_index)
        kept_pairs.append(pair)
    return kept_matched, kept_scores, kept_truth_index, truth_list, kept_pairs


def _labels_of(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [str(int(item)) for item in value.detach().cpu().reshape(-1).tolist()]
    return [str(item) for item in list(value)]


def _scores_of(value: object) -> np.ndarray:
    if value is None:
        return np.zeros((0,), dtype=np.float64)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().reshape(-1).numpy().astype(np.float64, copy=False)
    return np.asarray(list(value), dtype=np.float64)


def _boxes_of(value: object) -> torch.Tensor:
    if value is None:
        return torch.zeros((0, 4), dtype=torch.float32)
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return torch.zeros((0, 4), dtype=torch.float32)
        if value.ndim == 1 and int(value.numel()) == 4:
            return value.detach().cpu().float().reshape(1, 4)
        if value.ndim == 2:
            return value.detach().cpu().float()
        return torch.zeros((0, 4), dtype=torch.float32)
    rows = list(value)
    if not rows:
        return torch.zeros((0, 4), dtype=torch.float32)
    if isinstance(rows[0], torch.Tensor):
        return torch.stack([row.detach().cpu().float().reshape(4) for row in rows], dim=0)
    return torch.tensor(rows, dtype=torch.float32)


def _ignore_of(value: object) -> torch.Tensor:
    if not value:
        return torch.zeros((0, 4), dtype=torch.float32)
    return _boxes_of(value)


def _centers_inside(boxes: torch.Tensor, regions: torch.Tensor) -> np.ndarray:
    """Same strict center test as ``_center_in_ignore``, for every box at once."""
    if boxes.numel() == 0 or regions.numel() == 0:
        return np.zeros((int(boxes.shape[0]),), dtype=bool)
    center_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
    center_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
    inside = (
        (center_x[:, None] > regions[:, 0])
        & (center_x[:, None] < regions[:, 2])
        & (center_y[:, None] > regions[:, 1])
        & (center_y[:, None] < regions[:, 3])
    ).any(dim=1)
    return inside.numpy()


def _pairwise_iou(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """One IoU matrix. Large prediction sets are scored in row chunks."""
    from app.research.airportvisionnet.metrics import box_iou

    if pred.numel() == 0 or truth.numel() == 0:
        return pred.new_zeros((int(pred.shape[0]), int(truth.shape[0])))
    budget = 262_144
    width = max(int(truth.shape[0]), 1)
    if int(pred.shape[0]) * width <= budget:
        return box_iou(pred, truth)
    step = max(1, budget // width)
    return torch.cat([box_iou(pred[start : start + step], truth) for start in range(0, int(pred.shape[0]), step)], dim=0)


def _greedy_gt(iou: torch.Tensor, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Score-ordered greedy match. Equal scores keep their original order.

    The result is the ground-truth index for each prediction, or -1.
    """
    count = int(scores.shape[0])
    matched = np.full((count,), -1, dtype=np.int64)
    if count == 0 or iou.numel() == 0:
        return matched
    matrix = iou.detach().cpu().numpy()
    order = np.argsort(-scores, kind="mergesort")
    used = np.zeros((int(matrix.shape[1]),), dtype=bool)
    for index in order:
        row = matrix[int(index)]
        best = int(row.argmax())
        if float(row[best]) >= threshold and not bool(used[best]):
            used[best] = True
            matched[int(index)] = best
    return matched


def _average_precision_fast(matched: np.ndarray, scores: np.ndarray, ground_truth: int) -> float | None:
    """101-point AP. Same reduction as ``average_precision``, without a Python scan per recall level."""
    if ground_truth <= 0:
        return None
    if matched.size == 0:
        return 0.0
    order = np.argsort(-scores, kind="mergesort")
    true_positive = np.cumsum(matched[order].astype(np.float64))
    false_positive = np.cumsum(1.0 - matched[order].astype(np.float64))
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / float(ground_truth)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    levels = np.arange(101, dtype=np.float64) / 100.0
    index = np.searchsorted(recall, levels, side="left")
    valid = index < recall.shape[0]
    chosen = np.zeros((101,), dtype=np.float64)
    chosen[valid] = envelope[index[valid]]
    return float(chosen.mean())


def _size_ids(boxes: torch.Tensor) -> np.ndarray:
    if boxes.numel() == 0:
        return np.zeros((0,), dtype=np.int64)
    area = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    small = float(32 * 32)
    medium = float(96 * 96)
    return np.where(area.numpy() < small, 0, np.where(area.numpy() < medium, 1, 2)).astype(np.int64)


def official_ap_contract() -> dict[str, object]:
    """The locked AP50 denominator. This does not change the metric.

    The mean includes every class that has at least one ground-truth box on
    the evaluated split. A class with no ground truth returns no AP and is
    left out of the average. The five ground-source classes are not a
    substitute denominator.
    """
    from app.research.airportvisionnet.v1.learning import CLASS_NAMES
    from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

    ground = SOURCE_SUPERVISED_DETECTION["airport-ground-operations"]
    names = {class_id: name for class_id, name in DETECTION_CLASSES}
    return {
        "class_count": len(CLASS_NAMES),
        "names": list(CLASS_NAMES),
        "aggregation": "unweighted mean of classes with at least one ground-truth box",
        "absent_class": "excluded",
        "iou": 0.5,
        "interpolation": "101-point",
        "confidence_floor": None,
        "decoder": "evaluation_decode_config",
        "ground_source_classes_are_not_the_denominator": [names[class_id] for class_id in sorted(ground)],
    }


def detection_scores(
    predictions: list[dict[str, object]],
    truths: list[dict[str, object]],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, object]:
    """Class-aware 101-point AP. No confidence floor is applied before ranking.

    IoU is computed once per image and class and reused at every threshold.
    Matching stays greedy and independent at each threshold. An unmatched
    prediction whose center lies in an ignore region is dropped after matching.
    """
    size_names = ("small", "medium", "large")
    packs = []
    candidates = 0
    for image_index, prediction in enumerate(predictions):
        scores = prediction.get("scores")
        if isinstance(scores, torch.Tensor):
            candidates += int(scores.numel())
        else:
            candidates += len(list(scores or []))
        image_truths = truths[image_index] if image_index < len(truths) else {"boxes": [], "labels": [], "source": "unknown"}
        if image_truths.get("supervision") == "missing":
            continue
        pred_labels = _labels_of(prediction.get("labels"))
        pred_scores = _scores_of(prediction.get("scores"))
        pred_boxes = _boxes_of(prediction.get("boxes"))
        gt_labels = _labels_of(image_truths.get("labels"))
        gt_boxes = _boxes_of(image_truths.get("boxes"))
        ignore = _centers_inside(pred_boxes, _ignore_of(image_truths.get("ignore")))
        classes = sorted(set(pred_labels) | set(gt_labels))
        by_class = {}
        pred_label_array = np.asarray(pred_labels, dtype=object)
        gt_label_array = np.asarray(gt_labels, dtype=object)
        for class_name in classes:
            pred_index = torch.from_numpy(np.flatnonzero(pred_label_array == class_name).astype(np.int64, copy=False))
            gt_index = torch.from_numpy(np.flatnonzero(gt_label_array == class_name).astype(np.int64, copy=False))
            pred_slice = pred_boxes[pred_index] if int(pred_index.numel()) else pred_boxes[:0]
            gt_slice = gt_boxes[gt_index] if int(gt_index.numel()) else gt_boxes[:0]
            by_class[class_name] = {
                "scores": pred_scores[pred_index.numpy()] if int(pred_index.numel()) else np.zeros((0,), dtype=np.float64),
                "iou": _pairwise_iou(pred_slice, gt_slice),
                "ignore": ignore[pred_index.numpy()] if int(pred_index.numel()) else np.zeros((0,), dtype=bool),
                "pred_boxes": pred_slice,
                "gt_boxes": gt_slice,
            }
        packs.append(
            {
                "source": str(image_truths.get("source") or "unknown"),
                "classes": classes,
                "by_class": by_class,
                "gt_sizes": _size_ids(gt_boxes),
            }
        )
        if progress is not None and (len(packs) % 200 == 0 or image_index + 1 == len(predictions)):
            progress(image_index + 1, len(predictions))

    def _collect(threshold: float, *, record_sizes: bool) -> dict[str, dict[str, object]]:
        per_class: dict[str, dict[str, object]] = {}
        per_source: dict[str, dict[str, object]] = {}
        size_buckets = {name: {"matched": [], "scores": [], "ground_truth": 0} for name in size_names}
        false_positives = 0
        for pack in packs:
            if record_sizes:
                for size_id, count in zip(*np.unique(pack["gt_sizes"], return_counts=True), strict=True):
                    size_buckets[size_names[int(size_id)]]["ground_truth"] += int(count)
            for class_name in pack["classes"]:
                group = pack["by_class"][class_name]
                assigned = _greedy_gt(group["iou"], group["scores"], threshold)
                keep = (assigned >= 0) | ~group["ignore"]
                kept_assigned = assigned[keep]
                kept_scores = group["scores"][keep]
                source_bucket = per_source.setdefault(pack["source"], {"matched": [], "scores": [], "ground_truth": 0})
                bucket = per_class.setdefault(class_name, {"matched": [], "scores": [], "ground_truth": 0})
                flags = kept_assigned >= 0
                bucket["matched"].extend(bool(flag) for flag in flags)
                bucket["scores"].extend(float(score) for score in kept_scores)
                bucket["ground_truth"] += int(group["gt_boxes"].shape[0])
                source_bucket["matched"].extend(bool(flag) for flag in flags)
                source_bucket["scores"].extend(float(score) for score in kept_scores)
                source_bucket["ground_truth"] += int(group["gt_boxes"].shape[0])
                false_positives += int((~flags).sum())
                if record_sizes and kept_scores.size:
                    keep_index = torch.from_numpy(np.flatnonzero(keep).astype(np.int64, copy=False))
                    chosen = group["pred_boxes"][keep_index].clone()
                    hits = np.flatnonzero(kept_assigned >= 0)
                    if hits.size:
                        chosen[torch.from_numpy(hits.astype(np.int64, copy=False))] = group["gt_boxes"][
                            torch.from_numpy(kept_assigned[hits].astype(np.int64, copy=False))
                        ]
                    for size_id, flag, score in zip(_size_ids(chosen), flags, kept_scores, strict=True):
                        size_buckets[size_names[int(size_id)]]["matched"].append(bool(flag))
                        size_buckets[size_names[int(size_id)]]["scores"].append(float(score))
        return {"per_class": per_class, "per_source": per_source, "sizes": size_buckets, "false_positives": false_positives}

    primary = _collect(0.5, record_sizes=True)
    per_class = {}
    ap_values = []
    curve: list[dict[str, object]] = []
    for class_name, bucket in sorted(primary["per_class"].items()):
        matched = np.asarray(bucket["matched"], dtype=bool)
        scores = np.asarray(bucket["scores"], dtype=np.float64)
        ap50 = _average_precision_fast(matched, scores, int(bucket["ground_truth"]))
        points = ranked_curve(bucket["matched"], bucket["scores"], int(bucket["ground_truth"]))
        per_class[class_name] = None if ap50 is None else ap50
        if ap50 is not None:
            ap_values.append(ap50)
        curve.append({"class": class_name, "ap50": ap50, "points": points})
    ap50_95_values = []
    per_class_thresholds: dict[str, list[float]] = {}
    for threshold in IOU_THRESHOLDS:
        print(f"val metrics iou {threshold:.2f} images {len(packs)}", flush=True)
        if abs(threshold - 0.5) < 1e-9:
            collected_pass = primary
        else:
            collected_pass = _collect(threshold, record_sizes=False)
        collected = []
        for class_name in sorted(collected_pass["per_class"]):
            bucket = collected_pass["per_class"][class_name]
            value = _average_precision_fast(
                np.asarray(bucket["matched"], dtype=bool),
                np.asarray(bucket["scores"], dtype=np.float64),
                int(bucket["ground_truth"]),
            )
            if value is not None:
                collected.append(value)
                per_class_thresholds.setdefault(class_name, []).append(value)
        if collected:
            ap50_95_values.append(sum(collected) / len(collected))
    sizes = {
        name: _average_precision_fast(np.asarray(bucket["matched"], dtype=bool), np.asarray(bucket["scores"], dtype=np.float64), int(bucket["ground_truth"]))
        for name, bucket in primary["sizes"].items()
    }
    sources = {
        name: _average_precision_fast(np.asarray(bucket["matched"], dtype=bool), np.asarray(bucket["scores"], dtype=np.float64), int(bucket["ground_truth"]))
        for name, bucket in primary["per_source"].items()
    }
    primary_points = curve[0]["points"] if curve else []
    assert isinstance(primary_points, list)
    return {
        "ap50": None if not ap_values else sum(ap_values) / len(ap_values),
        "ap50_95": None if not ap50_95_values else sum(ap50_95_values) / len(ap50_95_values),
        "per_class": per_class,
        "per_source": sources,
        "sizes": sizes,
        "false_positives_per_image": primary["false_positives"] / max(len(packs), 1),
        "precision_recall": curve,
        "precision_at_recall_50": precision_at_recall(primary_points, 0.5),
        "precision_at_recall_50_micro": _micro_precision_at_recall(primary["per_class"]),
        "per_class_ap50_95": {name: sum(values) / len(values) for name, values in per_class_thresholds.items() if values},
        "false_positives_per_image_at_score": _false_positives_at_scores(primary["per_class"], len(packs)),
        "confidence_floor": None,
        "candidates_retained": candidates,
        "interpolation": "101-point",
    }


def detection_scores_reference(
    predictions: list[dict[str, object]],
    truths: list[dict[str, object]],
) -> dict[str, object]:
    """Class-aware 101-point AP. No confidence floor is applied before ranking.

    An image whose supervision is ``missing`` is omitted. It is not scored as
    a verified negative. A ground-truth box with no prediction still increments
    the recall denominator. Unmatched predictions whose centers lie in an
    ignore region are dropped after matching.
    """
    by_class: dict[str, dict[str, list]] = {}
    by_source: dict[str, dict[str, list]] = {}
    size_buckets = {name: {"matched": [], "scores": [], "ground_truth": 0} for name in ("small", "medium", "large")}
    false_positives = 0
    scored_images = 0
    classes_seen: set[str] = set()
    for image_index, prediction in enumerate(predictions):
        image_truths = truths[image_index] if image_index < len(truths) else {"boxes": [], "labels": [], "source": "unknown"}
        if image_truths.get("supervision") == "missing":
            continue
        scored_images += 1
        truth_labels = [str(label) for label in list(image_truths.get("labels") or [])]
        pred_labels = [str(label) for label in list(prediction.get("labels") or [])]
        classes = sorted(set(pred_labels) | set(truth_labels))
        classes_seen.update(classes)
        source = str(image_truths.get("source") or "unknown")
        for class_name in classes:
            matched, ranked, truth_index, truth_list, pairs = _class_match(prediction, image_truths, class_name, 0.5)
            bucket = by_class.setdefault(class_name, {"matched": [], "scores": [], "ground_truth": 0})
            bucket["matched"].extend(matched)
            bucket["scores"].extend(ranked)
            bucket["ground_truth"] += len(truth_list)
            false_positives += sum(1 for flag in matched if not flag)
            source_bucket = by_source.setdefault(source, {"matched": [], "scores": [], "ground_truth": 0})
            source_bucket["matched"].extend(matched)
            source_bucket["scores"].extend(ranked)
            source_bucket["ground_truth"] += len(truth_list)
            for box in truth_list:
                size_buckets[_size_name(box)]["ground_truth"] += 1
            for flag, score, gt_index, (_raw, box) in zip(matched, ranked, truth_index, pairs, strict=True):
                if flag and gt_index >= 0:
                    size_name = _size_name(truth_list[gt_index])
                else:
                    size_name = _size_name(box)
                size_buckets[size_name]["matched"].append(flag)
                size_buckets[size_name]["scores"].append(score)
    per_class = {}
    ap_values = []
    curve: list[dict[str, object]] = []
    for class_name, bucket in sorted(by_class.items()):
        ap50 = average_precision(bucket["matched"], bucket["scores"], int(bucket["ground_truth"]))
        points = ranked_curve(bucket["matched"], bucket["scores"], int(bucket["ground_truth"]))
        per_class[class_name] = None if ap50 is None else ap50
        if ap50 is not None:
            ap_values.append(ap50)
        curve.append({"class": class_name, "ap50": ap50, "points": points})
    ap50_95_values = []
    per_class_thresholds: dict[str, list[float]] = {}
    for threshold in IOU_THRESHOLDS:
        collected = []
        for class_name in sorted(classes_seen):
            matched_flags: list[bool] = []
            ranked_scores: list[float] = []
            ground_truth = 0
            for image_index, prediction in enumerate(predictions):
                image_truths = truths[image_index] if image_index < len(truths) else {"boxes": [], "labels": []}
                if image_truths.get("supervision") == "missing":
                    continue
                matched, ranked, _index, truth_list, _pairs = _class_match(prediction, image_truths, class_name, threshold)
                matched_flags.extend(matched)
                ranked_scores.extend(ranked)
                ground_truth += len(truth_list)
            value = average_precision(matched_flags, ranked_scores, ground_truth)
            if value is not None:
                collected.append(value)
                per_class_thresholds.setdefault(class_name, []).append(value)
        if collected:
            ap50_95_values.append(sum(collected) / len(collected))
    sizes = {name: average_precision(bucket["matched"], bucket["scores"], int(bucket["ground_truth"])) for name, bucket in size_buckets.items()}
    sources = {name: average_precision(bucket["matched"], bucket["scores"], int(bucket["ground_truth"])) for name, bucket in by_source.items()}
    primary = curve[0]["points"] if curve else []
    assert isinstance(primary, list)
    return {
        "ap50": None if not ap_values else sum(ap_values) / len(ap_values),
        "ap50_95": None if not ap50_95_values else sum(ap50_95_values) / len(ap50_95_values),
        "per_class": per_class,
        "per_source": sources,
        "sizes": sizes,
        "false_positives_per_image": false_positives / max(scored_images, 1),
        "precision_recall": curve,
        "precision_at_recall_50": precision_at_recall(primary, 0.5),
        "precision_at_recall_50_micro": _micro_precision_at_recall(by_class),
        "per_class_ap50_95": {name: sum(values) / len(values) for name, values in per_class_thresholds.items() if values},
        "false_positives_per_image_at_score": _false_positives_at_scores(by_class, scored_images),
        "confidence_floor": None,
        "candidates_retained": sum(len(list(item.get("scores") or [])) for item in predictions),
        "interpolation": "101-point",
    }


def segmentation_scores(prediction: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 255) -> dict[str, object]:
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target masks must share a shape.")
    valid = target != ignore_index
    if not bool(valid.any()):
        return {"status": "unsupported", "reason": "no-valid-pixels"}
    invalid_target = (target < 0) | (target >= num_classes)
    if bool((valid & invalid_target).any()):
        raise ValueError("Segmentation targets contain a class id outside the verified range.")
    if int(prediction[valid].min()) < 0 or int(prediction[valid].max()) >= num_classes:
        raise ValueError("Segmentation predictions are outside the class range.")
    pred = prediction[valid]
    truth = target[valid]
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for class_id in range(num_classes):
        for other in range(num_classes):
            confusion[class_id, other] = int(((truth == class_id) & (pred == other)).sum())
    ious = []
    dices = []
    present = 0
    for class_id in range(num_classes):
        intersection = int(((pred == class_id) & (truth == class_id)).sum())
        union = int(((pred == class_id) | (truth == class_id)).sum())
        if union == 0:
            continue
        present += 1
        ious.append(intersection / union)
        denom = int((pred == class_id).sum() + (truth == class_id).sum())
        dices.append((2 * intersection) / denom if denom else 0.0)
    correct = int((pred == truth).sum())
    return {
        "status": "scored",
        "per_class_iou": ious,
        "mean_iou": None if not ious else sum(ious) / len(ious),
        "dice": None if not dices else sum(dices) / len(dices),
        "pixel_accuracy": correct / int(valid.sum()),
        "confusion": confusion.tolist(),
        "classes_present": present,
    }


def tracking_scores(hypotheses: list[list[dict[str, object]]], truths: list[list[dict[str, object]]], iou_threshold: float = 0.5) -> dict[str, object]:
    """Match each frame by class and box IoU. List order is not an identity."""
    if not hypotheses or not truths or any(len(frame) == 0 for frame in truths):
        return {"status": "unsupported", "reason": "no-identity-annotations"}
    switches = 0
    fragments = 0
    false_positives = 0
    missed = 0
    previous: dict[object, object] = {}
    seen: set[object] = set()
    missed_once: set[object] = set()
    for frame_h, frame_t in zip(hypotheses, truths, strict=False):
        mapping, unmatched_predictions, unmatched_truth = _associate_frame(frame_h, frame_t, iou_threshold)
        false_positives += unmatched_predictions
        missed += unmatched_truth
        for truth_id, hypothesis_id in mapping.items():
            if truth_id in previous and previous[truth_id] != hypothesis_id:
                switches += 1
                if truth_id in missed_once:
                    fragments += 1
            seen.add(truth_id)
        for truth_id in previous:
            if truth_id not in mapping and truth_id in seen:
                missed_once.add(truth_id)
        previous = mapping
    return {
        "status": "scored",
        "id_switches": switches,
        "fragmentations": fragments,
        "false_positives": false_positives,
        "missed": missed,
        "identity_consistency": switches == 0,
    }


def _associate_frame(hypotheses: list[dict[str, object]], truths: list[dict[str, object]], iou_threshold: float) -> tuple[dict[object, object], int, int]:
    used_h: set[int] = set()
    used_t: set[int] = set()
    candidates: list[tuple[float, int, int]] = []
    for hyp_index, hypothesis in enumerate(hypotheses):
        for truth_index, truth in enumerate(truths):
            if str(hypothesis.get("label")) != str(truth.get("label")):
                continue
            box_h = hypothesis.get("box")
            box_t = truth.get("box")
            if not isinstance(box_h, torch.Tensor) or not isinstance(box_t, torch.Tensor):
                continue
            iou = float(match_class([(1.0, box_h)], [box_t], iou_threshold)[0][0]) if False else _pair_iou(box_h, box_t)
            if iou >= iou_threshold:
                candidates.append((iou, hyp_index, truth_index))
    mapping: dict[object, object] = {}
    for _iou, hyp_index, truth_index in sorted(candidates, reverse=True):
        if hyp_index in used_h or truth_index in used_t:
            continue
        used_h.add(hyp_index)
        used_t.add(truth_index)
        mapping[truths[truth_index]["id"]] = hypotheses[hyp_index]["id"]
    return mapping, len(hypotheses) - len(used_h), len(truths) - len(used_t)


def _pair_iou(left: torch.Tensor, right: torch.Tensor) -> float:
    area_left = (left[2] - left[0]).clamp(min=0) * (left[3] - left[1]).clamp(min=0)
    area_right = (right[2] - right[0]).clamp(min=0) * (right[3] - right[1]).clamp(min=0)
    x1 = torch.maximum(left[0], right[0])
    y1 = torch.maximum(left[1], right[1])
    x2 = torch.minimum(left[2], right[2])
    y2 = torch.minimum(left[3], right[3])
    intersection = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    return float(intersection / (area_left + area_right - intersection).clamp(min=1e-6))


def scene_scores(predicted: list[str] | None, truth: list[str] | None, kind: str) -> dict[str, object]:
    if truth is None:
        return {"status": "unsupported", "reason": f"no-{kind}-ground-truth", "kind": kind}
    if predicted is None or len(predicted) != len(truth):
        return {"status": "unsupported", "reason": "prediction-length", "kind": kind}
    if not truth:
        return {"status": "unsupported", "reason": "empty-ground-truth", "kind": kind}
    correct = sum(1 for left, right in zip(predicted, truth, strict=True) if left == right)
    return {"status": "scored", "kind": kind, "accuracy": correct / len(truth)}


def event_scores(predicted: list[object] | None, truth: list[object] | None, tolerance_s: float = 0.5) -> dict[str, object]:
    """Match repeated events one-to-one by type, object, and timestamp."""
    if truth is None:
        return {"status": "unsupported", "reason": "no-event-ground-truth"}
    predictions = _event_records(predicted or [])
    gold = _event_records(truth)
    used: set[int] = set()
    true_positive = 0
    for event in gold:
        for index, candidate in enumerate(predictions):
            if index in used:
                continue
            if candidate["type"] != event["type"]:
                continue
            if candidate["object_id"] != event["object_id"]:
                continue
            if abs(candidate["timestamp"] - event["timestamp"]) > tolerance_s:
                continue
            used.add(index)
            true_positive += 1
            break
    precision = true_positive / len(predictions) if predictions else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    return {"status": "scored", "precision": precision, "recall": recall, "matched": true_positive}


def _event_records(events: list[object]) -> list[dict[str, object]]:
    records = []
    for index, event in enumerate(events):
        if isinstance(event, str):
            records.append({"type": event, "timestamp": float(index), "object_id": None})
        else:
            assert isinstance(event, dict)
            records.append({"type": event["type"], "timestamp": float(event["timestamp"]), "object_id": event.get("object_id")})
    return records
