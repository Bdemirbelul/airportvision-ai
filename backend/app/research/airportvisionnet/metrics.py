"""Detection metrics on verified boxes.

Matching is per image and per class. Valid ground truth is matched first, in
descending score order, at the requested IoU. A prediction that wins a valid
box is a true positive even when its center also lies in a quarantined region.
An unmatched prediction whose center lies in a quarantined region is omitted:
it is neither a true positive nor a false positive. Any other unmatched
prediction is a false positive. Quarantined annotations are not ground truth
and never leave the recall denominator short of the verified boxes. A
prediction outside those regions can still be a false positive when the source
is not exhaustive, so these scores are not a complete-scene AP.

``ignore_policy="suppress-before-match"`` is the previous order, retained so a
run can be scored both ways. It removes center-in-quarantine predictions
before matching.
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


def _class_pairs(prediction: dict[str, torch.Tensor], truth: dict[str, torch.Tensor], class_index: int) -> tuple[list[tuple[float, torch.Tensor, bool]], list[torch.Tensor]]:
    selected = prediction["labels"] == class_index
    boxes = prediction["boxes"][selected]
    scores = prediction["scores"][selected]
    inside = center_inside(boxes, truth["ignore"]) if boxes.numel() else torch.zeros(0, dtype=torch.bool)
    pairs = [
        (float(score), box, bool(flag))
        for score, box, flag in zip(scores, boxes, inside, strict=True)
    ]
    ground_truth = [box for box in truth["boxes"][truth["labels"] == class_index]]
    return pairs, ground_truth


def _decisions(
    pairs: list[tuple[float, torch.Tensor, bool]],
    truths: list[torch.Tensor],
    threshold: float,
    ignore_policy: str,
) -> list[tuple[bool, float, torch.Tensor, int]]:
    """Return scored predictions after the ignore policy. Each row is flag, score, box, gt index."""
    if ignore_policy == "suppress-before-match":
        candidates = [pair for pair in pairs if not pair[2]]
    elif ignore_policy == "match-then-suppress":
        candidates = list(pairs)
    else:
        raise ValueError(f"Unknown ignore policy {ignore_policy}.")
    flags, scores, indices = match_class([(score, box) for score, box, _inside in candidates], truths, threshold)
    kept: list[tuple[bool, float, torch.Tensor, int]] = []
    for flag, score, (_raw_score, box, inside), gt_index in zip(flags, scores, candidates, indices, strict=True):
        if ignore_policy == "match-then-suppress" and not flag and inside:
            continue
        kept.append((flag, score, box, gt_index))
    return kept


def summarize_detections(
    predictions: list[dict[str, torch.Tensor]],
    truths: list[dict[str, torch.Tensor]],
    class_names: list[str],
    small_area: float = 32 * 32,
    ignore_policy: str = "match-then-suppress",
) -> dict[str, object]:
    """Score decoded boxes against verified boxes in the same image.

    ``meanMatchedIou`` is the mean, over verified boxes, of the best IoU among
    same-class predictions that remain after ``ignore_policy``. A miss
    contributes 0. ``precisionAt50`` and ``recallAt50`` use greedy one-to-one
    matching at IoU 0.5. Small-object AP keeps only ground truth under
    ``small_area`` and drops a prediction that matches a larger box of the
    same class, so that box is neither a true positive nor a false positive
    for the small-object score. Verified boxes stay in the recall denominator
    whether or not a prediction was omitted.
    """
    per_class: dict[str, dict[str, float | int | None]] = {}
    matched_ious: list[float] = []
    true_positive = 0
    false_positive = 0
    total = 0
    small_ap50_values: list[float] = []
    small_ap_values: list[float] = []
    for name_index, name in enumerate(class_names):
        image_predictions: list[list[tuple[float, torch.Tensor, bool]]] = []
        image_truths: list[list[torch.Tensor]] = []
        class_truths = 0
        class_true = 0
        class_false = 0
        for prediction, truth in zip(predictions, truths, strict=True):
            pairs, boxes = _class_pairs(prediction, truth, name_index)
            image_predictions.append(pairs)
            image_truths.append(boxes)
            class_truths += len(boxes)
            kept = _decisions(pairs, boxes, 0.5, ignore_policy)
            if boxes and kept:
                best = box_iou(torch.stack(boxes), torch.stack([item[2] for item in kept])).max(dim=1).values
            elif boxes:
                best = torch.zeros(len(boxes))
            else:
                best = torch.zeros(0)
            matched_ious.extend(float(value) for value in best)
            class_true += sum(1 for flag, _score, _box, _index in kept if flag)
            class_false += sum(1 for flag, _score, _box, _index in kept if not flag)
        total += class_truths
        true_positive += class_true
        false_positive += class_false
        ap50 = _ap_images(image_predictions, image_truths, 0.5, ignore_policy)
        ap_thresholds = [
            _ap_images(image_predictions, image_truths, 0.5 + 0.05 * step, ignore_policy) for step in range(10)
        ]
        ap_values = [value for value in ap_thresholds if value is not None]
        small_ap50 = _ap_small(image_predictions, image_truths, 0.5, small_area, ignore_policy)
        if small_ap50 is not None:
            small_ap50_values.append(small_ap50)
            small_curve = [
                _ap_small(image_predictions, image_truths, 0.5 + 0.05 * step, small_area, ignore_policy) for step in range(10)
            ]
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
        "truePositive": true_positive,
        "falsePositive": false_positive,
        "protocol": (
            "per-image greedy matching at the decoded score threshold; "
            f"ignore policy {ignore_policy}; valid matches precede quarantine suppression; "
            "verified boxes remain in the recall denominator; "
            "small AP drops predictions matched to larger boxes; "
            "meanMatchedIou counts a miss as 0; not a frozen-test score and not a complete-scene AP"
        ),
    }


def _ap_images(
    predictions: list[list[tuple[float, torch.Tensor, bool]]],
    truths: list[list[torch.Tensor]],
    threshold: float,
    ignore_policy: str,
) -> float | None:
    matched: list[bool] = []
    scores: list[float] = []
    ground_truth = 0
    for image_predictions, image_truths in zip(predictions, truths, strict=True):
        kept = _decisions(image_predictions, image_truths, threshold, ignore_policy)
        matched.extend(flag for flag, _score, _box, _index in kept)
        scores.extend(score for _flag, score, _box, _index in kept)
        ground_truth += len(image_truths)
    return average_precision(matched, scores, ground_truth)


def _ap_small(
    predictions: list[list[tuple[float, torch.Tensor, bool]]],
    truths: list[list[torch.Tensor]],
    threshold: float,
    small_area: float,
    ignore_policy: str,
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
        kept = _decisions(image_predictions, small + large, threshold, ignore_policy)
        for flag, score, _box, gt_index in kept:
            if flag and gt_index >= len(small):
                continue
            matched.append(flag)
            scores.append(score)
    return average_precision(matched, scores, ground_truth)


def ap50_for_area_band(
    predictions: list[dict[str, torch.Tensor]],
    truths: list[dict[str, torch.Tensor]],
    class_names: list[str],
    min_area: float,
    max_area: float,
    ignore_policy: str = "match-then-suppress",
) -> float | None:
    """Macro AP50 for ground truth whose area is in ``[min_area, max_area)``.

    A prediction matched to a box outside the band is omitted, matching the
    small-object rule. This does not change unrestricted AP.
    """
    values: list[float] = []
    for name_index, _name in enumerate(class_names):
        matched: list[bool] = []
        scores: list[float] = []
        ground_truth = 0
        for prediction, truth in zip(predictions, truths, strict=True):
            pairs, boxes = _class_pairs(prediction, truth, name_index)
            band: list[torch.Tensor] = []
            other: list[torch.Tensor] = []
            for box in boxes:
                area = float((box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0))
                if min_area <= area < max_area:
                    band.append(box)
                else:
                    other.append(box)
            ground_truth += len(band)
            kept = _decisions(pairs, band + other, 0.5, ignore_policy)
            for flag, score, _box, gt_index in kept:
                if flag and gt_index >= len(band):
                    continue
                matched.append(flag)
                scores.append(score)
        score = average_precision(matched, scores, ground_truth)
        if score is not None:
            values.append(score)
    if not values:
        return None
    return sum(values) / len(values)
