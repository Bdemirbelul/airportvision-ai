"""Evaluator math on caller-supplied tensors.

Nothing here reads the airport dataset. Low-score boxes stay in the ranking.
An operational threshold is not applied. A metric without ground truth is
``unsupported``, not a silent zero that looks like a perfect score.
"""

from __future__ import annotations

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


def detection_scores(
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
