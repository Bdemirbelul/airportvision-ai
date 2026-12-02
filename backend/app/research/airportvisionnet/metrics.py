"""Detection metrics on verified boxes.

Matching is per image. A prediction whose center lies in a quarantined box is
omitted: it is not a false positive and it is not a true positive. A prediction
outside those boxes can still be a false positive when the source is not
exhaustive, so these scores are not a complete-scene AP.
"""

from __future__ import annotations

import torch


def box_iou(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.numel() == 0 or right.numel() == 0:
        return left.new_zeros((left.shape[0], right.shape[0]))
    area_left = (left[:, 2] - left[:, 0]).clamp(min=0) * (left[:, 3] - left[:, 1]).clamp(min=0)
    area_right = (right[:, 2] - right[:, 0]).clamp(min=0) * (right[:, 3] - right[:, 1]).clamp(min=0)
    inter_left = torch.maximum(left[:, None, 0], right[None, :, 0])
    inter_top = torch.maximum(left[:, None, 1], right[None, :, 1])
    inter_right = torch.minimum(left[:, None, 2], right[None, :, 2])
    inter_bottom = torch.minimum(left[:, None, 3], right[None, :, 3])
    intersection = (inter_right - inter_left).clamp(min=0) * (inter_bottom - inter_top).clamp(min=0)
    union = area_left[:, None] + area_right[None, :] - intersection
    return intersection / union.clamp(min=1e-6)


def center_inside(boxes: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0 or region.numel() == 0:
        return torch.zeros(boxes.shape[0], dtype=torch.bool)
    center_x = (boxes[:, 0] + boxes[:, 2]) * 0.5
    center_y = (boxes[:, 1] + boxes[:, 3]) * 0.5
    x1, y1, x2, y2 = region.unbind(-1)
    return ((center_x[:, None] > x1) & (center_x[:, None] < x2) & (center_y[:, None] > y1) & (center_y[:, None] < y2)).any(dim=1)


def average_precision(matched: list[bool], scores: list[float], ground_truth: int) -> float | None:
    """101-point interpolated average precision. None when the class has no verified boxes."""
    if ground_truth <= 0:
        return None
    order = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    true_positive = 0
    false_positive = 0
    curve: list[tuple[float, float]] = []
    for index in order:
        if matched[index]:
            true_positive += 1
        else:
            false_positive += 1
        precision = true_positive / (true_positive + false_positive)
        recall = true_positive / ground_truth
        curve.append((precision, recall))
    interpolated = []
    for point in range(101):
        recall_level = point / 100
        interpolated.append(max((precision for precision, recall in curve if recall >= recall_level), default=0.0))
    return sum(interpolated) / len(interpolated)


def match_class(
    predictions: list[tuple[float, torch.Tensor]],
    truths: list[torch.Tensor],
    threshold: float,
) -> tuple[list[bool], list[float], list[int]]:
    """Greedy score-ordered matching inside one image. Each ground-truth box is used once."""
    order = sorted(range(len(predictions)), key=lambda index: predictions[index][0], reverse=True)
    used: set[int] = set()
    matched = [False] * len(predictions)
    matched_index = [-1] * len(predictions)
    if truths:
        truth = torch.stack(truths)
    else:
        truth = torch.zeros((0, 4))
    for index in order:
        if not truths:
            continue
        ious = box_iou(predictions[index][1].view(1, 4), truth)[0]
        best = int(ious.argmax())
        if float(ious[best]) >= threshold and best not in used:
            used.add(best)
            matched[index] = True
            matched_index[index] = best
    scores = [score for score, _box in predictions]
    return matched, scores, matched_index


def summarize_detections(
    predictions: list[dict[str, torch.Tensor]],
    truths: list[dict[str, torch.Tensor]],
    class_names: list[str],
    small_area: float = 32 * 32,
) -> dict[str, object]:
    """Score decoded boxes against verified boxes in the same image.

    ``meanMatchedIou`` is the mean, over verified boxes, of the best same-class
    prediction IoU in that image. A miss contributes 0. ``precisionAt50`` and
    ``recallAt50`` use greedy one-to-one matching at IoU 0.5. Small-object AP
    keeps only ground truth under ``small_area`` and drops a prediction that
    matches a larger box of the same class, so that box is neither a true
    positive nor a false positive for the small-object score.
    """
    per_class: dict[str, dict[str, float | int | None]] = {}
    matched_ious: list[float] = []
    true_positive = 0
    false_positive = 0
    total = 0
    small_ap50_values: list[float] = []
    small_ap_values: list[float] = []
    for name_index, name in enumerate(class_names):
        image_predictions: list[list[tuple[float, torch.Tensor]]] = []
        image_truths: list[list[torch.Tensor]] = []
        class_truths = 0
        class_true = 0
        class_false = 0
        for prediction, truth in zip(predictions, truths, strict=True):
            ignore = truth["ignore"]
            keep = ~center_inside(prediction["boxes"], ignore) if prediction["boxes"].numel() else torch.zeros(prediction["boxes"].shape[0], dtype=torch.bool)
            selected = (prediction["labels"] == name_index) & keep
            pairs = [
                (float(score), box)
                for score, box in zip(prediction["scores"][selected], prediction["boxes"][selected], strict=True)
            ]
            boxes = [box for box in truth["boxes"][truth["labels"] == name_index]]
            image_predictions.append(pairs)
            image_truths.append(boxes)
            class_truths += len(boxes)
            if boxes and pairs:
                best = box_iou(torch.stack(boxes), torch.stack([box for _score, box in pairs])).max(dim=1).values
            elif boxes:
                best = torch.zeros(len(boxes))
            else:
                best = torch.zeros(0)
            matched_ious.extend(float(value) for value in best)
            flags, _scores, _indices = match_class(pairs, boxes, 0.5)
            class_true += sum(1 for flag in flags if flag)
            class_false += sum(1 for flag in flags if not flag)
        total += class_truths
        true_positive += class_true
        false_positive += class_false
        ap50 = _ap_images(image_predictions, image_truths, 0.5)
        ap_thresholds = [_ap_images(image_predictions, image_truths, 0.5 + 0.05 * step) for step in range(10)]
        ap_values = [value for value in ap_thresholds if value is not None]
        small_ap50 = _ap_small(image_predictions, image_truths, 0.5, small_area)
        if small_ap50 is not None:
            small_ap50_values.append(small_ap50)
            small_curve = [_ap_small(image_predictions, image_truths, 0.5 + 0.05 * step, small_area) for step in range(10)]
            small_curve_values = [value for value in small_curve if value is not None]
            if small_curve_values:
                small_ap_values.append(sum(small_curve_values) / len(small_curve_values))
        per_class[name] = {
            "groundTruth": class_truths,
            "ap50": ap50,
            "ap50To95": None if not ap_values else sum(ap_values) / len(ap_values),
            "precisionAt50": None if class_true + class_false == 0 else class_true / (class_true + class_false),
            "recallAt50": None if class_truths == 0 else class_true / class_truths,
        }
    ap50_values = [row["ap50"] for row in per_class.values() if isinstance(row["ap50"], float)]
    ap_summary = [row["ap50To95"] for row in per_class.values() if isinstance(row["ap50To95"], float)]
    return {
        "perClass": per_class,
        "ap50": None if not ap50_values else sum(ap50_values) / len(ap50_values),
        "ap50To95": None if not ap_summary else sum(ap_summary) / len(ap_summary),
        "precisionAt50": None if true_positive + false_positive == 0 else true_positive / (true_positive + false_positive),
        "recallAt50": None if total == 0 else true_positive / total,
        "meanMatchedIou": None if not matched_ious else sum(matched_ious) / len(matched_ious),
        "positiveRecallAt50": None if total == 0 else true_positive / total,
        "smallAp50": None if not small_ap50_values else sum(small_ap50_values) / len(small_ap50_values),
        "smallAp50To95": None if not small_ap_values else sum(small_ap_values) / len(small_ap_values),
        "groundTruth": total,
        "protocol": (
            "per-image greedy matching at the decoded score threshold; "
            "quarantined centers omitted; small AP drops predictions matched to larger boxes; "
            "meanMatchedIou counts a miss as 0; not a frozen-test score and not a complete-scene AP"
        ),
    }


def _ap_images(
    predictions: list[list[tuple[float, torch.Tensor]]],
    truths: list[list[torch.Tensor]],
    threshold: float,
) -> float | None:
    matched: list[bool] = []
    scores: list[float] = []
    ground_truth = 0
    for image_predictions, image_truths in zip(predictions, truths, strict=True):
        flags, image_scores, _indices = match_class(image_predictions, image_truths, threshold)
        matched.extend(flags)
        scores.extend(image_scores)
        ground_truth += len(image_truths)
    return average_precision(matched, scores, ground_truth)


def _ap_small(
    predictions: list[list[tuple[float, torch.Tensor]]],
    truths: list[list[torch.Tensor]],
    threshold: float,
    small_area: float,
) -> float | None:
    matched: list[bool] = []
    scores: list[float] = []
    ground_truth = 0
    for image_predictions, image_truths in zip(predictions, truths, strict=True):
        small: list[torch.Tensor] = []
        large: list[torch.Tensor] = []
        for box in image_truths:
            area = float((box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0))
            if area < small_area:
                small.append(box)
            else:
                large.append(box)
        ground_truth += len(small)
        flags, image_scores, indices = match_class(image_predictions, small + large, threshold)
        for flag, score, gt_index in zip(flags, image_scores, indices, strict=True):
            if flag and gt_index >= len(small):
                continue
            matched.append(flag)
            scores.append(score)
    return average_precision(matched, scores, ground_truth)
