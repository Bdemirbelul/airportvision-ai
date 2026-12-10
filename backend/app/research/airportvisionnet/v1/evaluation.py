"""Evaluator math on caller-supplied tensors.

Nothing here reads the airport dataset. Low-score boxes stay in the ranking.
An operational threshold is not applied. A metric without ground truth is
``unsupported``, not a silent zero that looks like a perfect score.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.metrics import average_precision, match_class

IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * index, 2) for index in range(10))


def _area(box: torch.Tensor) -> float:
    return float((box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0))


def _size_name(box: torch.Tensor) -> str:
    area = _area(box)
    if area < 32.0 * 32.0:
        return "small"
    if area < 96.0 * 96.0:
        return "medium"
    return "large"


def detection_scores(
    predictions: list[dict[str, object]],
    truths: list[dict[str, object]],
) -> dict[str, object]:
    """One dict per image. Predictions keep every score. Truths are verified boxes only."""
    by_class: dict[str, dict[str, list]] = {}
    by_source: dict[str, dict[str, list]] = {}
    size_buckets = {name: {"matched": [], "scores": [], "ground_truth": 0} for name in ("small", "medium", "large")}
    images = max(len(predictions), 1)
    false_positives = 0
    for image_index, prediction in enumerate(predictions):
        image_truths = truths[image_index] if image_index < len(truths) else {"boxes": [], "labels": [], "source": "unknown"}
        labels = list(prediction.get("labels") or [])
        scores = list(prediction.get("scores") or [])
        boxes = list(prediction.get("boxes") or [])
        truth_labels = list(image_truths.get("labels") or [])
        truth_boxes = list(image_truths.get("boxes") or [])
        classes = sorted(set(str(label) for label in labels) | set(str(label) for label in truth_labels))
        for class_name in classes:
            pred_pairs = [(float(scores[index]), boxes[index]) for index, label in enumerate(labels) if str(label) == class_name]
            truth_list = [truth_boxes[index] for index, label in enumerate(truth_labels) if str(label) == class_name]
            matched, ranked, _used = match_class(pred_pairs, truth_list, 0.5)
            bucket = by_class.setdefault(class_name, {"matched": [], "scores": [], "ground_truth": 0})
            bucket["matched"].extend(matched)
            bucket["scores"].extend(ranked)
            bucket["ground_truth"] += len(truth_list)
            false_positives += sum(1 for flag in matched if not flag)
            for box in truth_list:
                size_buckets[_size_name(box)]["ground_truth"] += 1
            for flag, score, (_score, box) in zip(matched, ranked, pred_pairs, strict=True):
                size_name = _size_name(box)
                size_buckets[size_name]["matched"].append(flag)
                size_buckets[size_name]["scores"].append(score)
        source = str(image_truths.get("source") or "unknown")
        source_bucket = by_source.setdefault(source, {"matched": [], "scores": [], "ground_truth": 0})
        for class_name, bucket in by_class.items():
            del class_name
        matched_all, ranked_all, _ = match_class(
            [(float(scores[index]), boxes[index]) for index in range(len(boxes))],
            truth_boxes,
            0.5,
        )
        source_bucket["matched"].extend(matched_all)
        source_bucket["scores"].extend(ranked_all)
        source_bucket["ground_truth"] += len(truth_boxes)
    per_class = {}
    ap_values = []
    curve = []
    for class_name, bucket in sorted(by_class.items()):
        ap50 = average_precision(bucket["matched"], bucket["scores"], int(bucket["ground_truth"]))
        per_class[class_name] = None if ap50 is None else ap50
        if ap50 is not None:
            ap_values.append(ap50)
            curve.append({"class": class_name, "ap50": ap50})
    ap50_95_values = []
    for threshold in IOU_THRESHOLDS:
        collected = []
        for class_name in sorted(by_class):
            matched_flags: list[bool] = []
            ranked_scores: list[float] = []
            ground_truth = 0
            for image_index, prediction in enumerate(predictions):
                image_truths = truths[image_index] if image_index < len(truths) else {"boxes": [], "labels": []}
                labels = list(prediction.get("labels") or [])
                scores = list(prediction.get("scores") or [])
                boxes = list(prediction.get("boxes") or [])
                truth_labels = list(image_truths.get("labels") or [])
                truth_boxes = list(image_truths.get("boxes") or [])
                pairs = [(float(scores[index]), boxes[index]) for index, label in enumerate(labels) if str(label) == class_name]
                truth_list = [truth_boxes[index] for index, label in enumerate(truth_labels) if str(label) == class_name]
                matched, ranked, _used = match_class(pairs, truth_list, threshold)
                matched_flags.extend(matched)
                ranked_scores.extend(ranked)
                ground_truth += len(truth_list)
            value = average_precision(matched_flags, ranked_scores, ground_truth)
            if value is not None:
                collected.append(value)
        if collected:
            ap50_95_values.append(sum(collected) / len(collected))
    sizes = {
        name: average_precision(bucket["matched"], bucket["scores"], int(bucket["ground_truth"]))
        for name, bucket in size_buckets.items()
    }
    sources = {
        name: average_precision(bucket["matched"], bucket["scores"], int(bucket["ground_truth"]))
        for name, bucket in by_source.items()
    }
    return {
        "ap50": None if not ap_values else sum(ap_values) / len(ap_values),
        "ap50_95": None if not ap50_95_values else sum(ap50_95_values) / len(ap50_95_values),
        "per_class": per_class,
        "per_source": sources,
        "sizes": sizes,
        "false_positives_per_image": false_positives / images,
        "precision_recall": curve,
        "confidence_floor": None,
        "candidates_retained": sum(len(list(item.get("scores") or [])) for item in predictions),
    }


def segmentation_scores(prediction: torch.Tensor, target: torch.Tensor, num_classes: int, ignore_index: int = 255) -> dict[str, object]:
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target masks must share a shape.")
    valid = target != ignore_index
    if not bool(valid.any()):
        return {"status": "unsupported", "reason": "no-valid-pixels"}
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


def tracking_scores(hypotheses: list[list[int]], truths: list[list[int]]) -> dict[str, object]:
    if not hypotheses or not truths or any(len(frame) == 0 for frame in truths):
        return {"status": "unsupported", "reason": "no-identity-annotations"}
    switches = 0
    fragments = 0
    previous: dict[int, int] = {}
    for frame_h, frame_t in zip(hypotheses, truths, strict=False):
        mapping = {}
        for hyp, truth in zip(frame_h, frame_t, strict=False):
            mapping[truth] = hyp
            if truth in previous and previous[truth] != hyp:
                switches += 1
                fragments += 1
        previous = mapping
    return {"status": "scored", "id_switches": switches, "fragmentations": fragments, "identity_consistency": switches == 0}


def scene_scores(predicted: list[str] | None, truth: list[str] | None, kind: str) -> dict[str, object]:
    if truth is None:
        return {"status": "unsupported", "reason": f"no-{kind}-ground-truth", "kind": kind}
    if predicted is None or len(predicted) != len(truth):
        return {"status": "unsupported", "reason": "prediction-length", "kind": kind}
    if not truth:
        return {"status": "unsupported", "reason": "empty-ground-truth", "kind": kind}
    correct = sum(1 for left, right in zip(predicted, truth, strict=True) if left == right)
    return {"status": "scored", "kind": kind, "accuracy": correct / len(truth)}


def event_scores(predicted: list[str], truth: list[str] | None) -> dict[str, object]:
    if truth is None:
        return {"status": "unsupported", "reason": "no-event-ground-truth"}
    pred = set(predicted)
    gold = set(truth)
    true_positive = len(pred & gold)
    precision = true_positive / len(pred) if pred else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    return {"status": "scored", "precision": precision, "recall": recall}
