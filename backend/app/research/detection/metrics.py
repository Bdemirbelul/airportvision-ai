"""Confidence-ranked detection metrics.

A prediction is a true positive at IoU threshold t when it is the
highest-confidence prediction that has not already been matched and its
intersection-over-union with an unmatched ground-truth box of the same class
is at least t. Each ground-truth box and each prediction is used at most once.

Average precision uses the COCO 101-point interpolation. A class with no
non-difficult ground-truth box has no average precision. An empty image with
no predictions does not create a precision or a recall.
"""

from __future__ import annotations

from dataclasses import dataclass, field

IOU_THRESHOLDS = tuple(round(0.50 + 0.05 * step, 2) for step in range(10))
SMALL_AREA = 32 * 32
MEDIUM_AREA = 96 * 96


class DetectionMetricError(ValueError):
    """The supplied boxes cannot be scored."""


@dataclass(frozen=True)
class DetBox:
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    difficult: bool = False


@dataclass(frozen=True)
class ImageDetections:
    image_id: str
    width: int
    height: int
    ground_truth: tuple[DetBox, ...] = ()
    predictions: tuple[DetBox, ...] = ()


@dataclass(frozen=True)
class ClassScore:
    class_name: str
    ground_truth: int
    predictions: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None
    ap50: float | None
    ap75: float | None
    map50_95: float | None


@dataclass(frozen=True)
class DetectionScore:
    images: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    f1: float | None
    iou_threshold: float
    ap50: float | None
    ap75: float | None
    map50_95: float | None
    per_class: tuple[ClassScore, ...]
    per_size: dict[str, ClassScore]
    absent_classes: tuple[str, ...]
    note: str
    definitions: tuple[str, ...] = field(default_factory=tuple)


def intersection_over_union(left: DetBox, right: DetBox) -> float:
    """Area of the intersection divided by the area of the union."""
    _require_box(left, "left")
    _require_box(right, "right")
    ix1 = max(left.x1, right.x1)
    iy1 = max(left.y1, right.y1)
    ix2 = min(left.x2, right.x2)
    iy2 = min(left.y2, right.y2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if intersection <= 0:
        return 0.0
    union = _area(left) + _area(right) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def size_name(box: DetBox) -> str:
    area = _area(box)
    if area < SMALL_AREA:
        return "small"
    if area < MEDIUM_AREA:
        return "medium"
    return "large"


def validate_images(images: list[ImageDetections]) -> None:
    seen: set[str] = set()
    for image in images:
        if not image.image_id or image.image_id in seen:
            raise DetectionMetricError(f"Image id {image.image_id!r} is missing or repeated.")
        seen.add(image.image_id)
        if image.width <= 0 or image.height <= 0:
            raise DetectionMetricError(f"{image.image_id} has no positive image size.")
        for box in (*image.ground_truth, *image.predictions):
            _require_box(box, image.image_id)
            if box.x1 < -1 or box.y1 < -1 or box.x2 > image.width + 1 or box.y2 > image.height + 1:
                raise DetectionMetricError(f"{image.image_id} has a box outside the image.")
            if not 0.0 <= box.confidence <= 1.0:
                raise DetectionMetricError(f"{image.image_id} has a confidence outside 0 to 1.")


def score_detections(images: list[ImageDetections], class_names: list[str] | None = None) -> DetectionScore:
    """Score one split. Invalid boxes raise instead of being dropped."""
    validate_images(images)
    names = list(class_names or _observed_classes(images))
    per_class = tuple(_class_score(images, name) for name in names)
    present = [row for row in per_class if row.ground_truth > 0]
    absent = tuple(row.class_name for row in per_class if row.ground_truth == 0)
    micro = _micro(present)
    sizes = {name: _size_score(images, name) for name in ("small", "medium", "large")}
    note = _note(images, present, absent)
    return DetectionScore(
        images=len(images),
        true_positives=micro.true_positives,
        false_positives=micro.false_positives,
        false_negatives=micro.false_negatives,
        precision=micro.precision,
        recall=micro.recall,
        f1=micro.f1,
        iou_threshold=0.5,
        ap50=_mean(row.ap50 for row in present),
        ap75=_mean(row.ap75 for row in present),
        map50_95=_mean(row.map50_95 for row in present),
        per_class=per_class,
        per_size=sizes,
        absent_classes=absent,
        note=note,
        definitions=DEFINITIONS,
    )


DEFINITIONS = (
    "IoU = intersection area / union area.",
    "Matching is one-to-one and confidence-ranked. A second overlapping prediction is a false positive.",
    "Precision = TP / (TP + FP). Recall = TP / (TP + FN). F1 = 2PR / (P + R). Counts use IoU 0.50.",
    "AP is the mean of the maximum precision at 101 recall levels 0.00, 0.01, ..., 1.00.",
    "AP50 uses IoU 0.50. AP75 uses IoU 0.75. mAP50-95 is the mean of AP at IoU 0.50 through 0.95 in steps of 0.05.",
    "A class with no non-difficult ground-truth box has no AP. Difficult boxes are ignored by both the positive count and a prediction that matches only them.",
    "Object size uses pixel area: small is below 1024, medium is below 9216, and large is the rest. This is not a distance in metres.",
)


def _class_score(images: list[ImageDetections], class_name: str) -> ClassScore:
    truths = _count_truth(images, class_name)
    predictions = _count_predictions(images, class_name)
    tp, fp, fn = _counts_at(images, class_name, 0.5)
    ap50 = _average_precision(images, class_name, 0.5)
    ap75 = _average_precision(images, class_name, 0.75)
    series = [_average_precision(images, class_name, threshold) for threshold in IOU_THRESHOLDS]
    defined = [value for value in series if value is not None]
    return ClassScore(
        class_name=class_name,
        ground_truth=truths,
        predictions=predictions,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=_ratio(tp, tp + fp),
        recall=_ratio(tp, tp + fn),
        f1=_f1(_ratio(tp, tp + fp), _ratio(tp, tp + fn)),
        ap50=ap50,
        ap75=ap75,
        map50_95=sum(defined) / len(defined) if defined else None,
    )


def _size_score(images: list[ImageDetections], size: str) -> ClassScore:
    """Score one pixel-area bucket across classes.

    Ground-truth boxes of another size are ignored. A prediction that matches
    only an ignored box is ignored. An unmatched prediction is a false positive
    only when its own area is in this bucket.
    """
    prepared = [_prepare_size(image, size) for image in images]
    truths = sum(1 for image in prepared for box in image.ground_truth if not box.difficult)
    if truths == 0 and not any(image.predictions for image in prepared):
        return _empty_score(size)
    tp, fp, fn = _counts_at(prepared, "object", 0.5, size)
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    ap50 = _average_precision(prepared, "object", 0.5, size)
    ap75 = _average_precision(prepared, "object", 0.75, size)
    series = [_average_precision(prepared, "object", threshold, size) for threshold in IOU_THRESHOLDS]
    defined = [value for value in series if value is not None]
    return ClassScore(
        size,
        truths,
        sum(1 for image in prepared for _box in image.predictions),
        tp,
        fp,
        fn,
        precision,
        recall,
        _f1(precision, recall),
        ap50,
        ap75,
        sum(defined) / len(defined) if defined else None,
    )


def _prepare_size(image: ImageDetections, size: str) -> ImageDetections:
    truths = tuple(
        DetBox(
            "object",
            box.x1,
            box.y1,
            box.x2,
            box.y2,
            box.confidence,
            box.difficult or size_name(box) != size,
        )
        for box in image.ground_truth
    )
    predictions = tuple(
        DetBox("object", box.x1, box.y1, box.x2, box.y2, box.confidence, False)
        for box in image.predictions
    )
    return ImageDetections(image.image_id, image.width, image.height, truths, predictions)


def _average_precision(
    images: list[ImageDetections],
    class_name: str,
    threshold: float,
    area: str | None = None,
) -> float | None:
    positives = _count_truth(images, class_name)
    if positives == 0:
        return None
    ranked = _ranked(images, class_name, threshold, area)
    if not ranked:
        return 0.0
    true_positive = 0
    false_positive = 0
    recalls: list[float] = []
    precisions: list[float] = []
    for matched in ranked:
        if matched:
            true_positive += 1
        else:
            false_positive += 1
        recalls.append(true_positive / positives)
        precisions.append(true_positive / (true_positive + false_positive))
    return _interpolate(recalls, precisions)


def _ranked(
    images: list[ImageDetections],
    class_name: str,
    threshold: float,
    area: str | None = None,
) -> list[bool]:
    rows: list[tuple[float, str, int, bool]] = []
    truths: dict[str, list[DetBox]] = {}
    for image in images:
        truths[image.image_id] = [box for box in image.ground_truth if box.class_name == class_name]
        for index, box in enumerate(image.predictions):
            if box.class_name != class_name:
                continue
            rows.append((box.confidence, image.image_id, index, box.difficult))
    rows.sort(key=lambda row: (-row[0], row[1], row[2]))
    used: dict[str, set[int]] = {image_id: set() for image_id in truths}
    matched: list[bool] = []
    predictions = {
        (image.image_id, index): box
        for image in images
        for index, box in enumerate(image.predictions)
        if box.class_name == class_name
    }
    for confidence, image_id, index, _ignored in rows:
        prediction = predictions[(image_id, index)]
        choice = None
        choice_overlap = threshold
        difficult_only = False
        for truth_index, truth in enumerate(truths[image_id]):
            if truth_index in used[image_id]:
                continue
            overlap = intersection_over_union(prediction, truth)
            if overlap >= choice_overlap:
                choice = truth_index
                choice_overlap = overlap
                difficult_only = truth.difficult
        if choice is None:
            if area is not None and size_name(prediction) != area:
                continue
            matched.append(False)
            continue
        used[image_id].add(choice)
        if difficult_only:
            continue
        matched.append(True)
    return matched


def _counts_at(
    images: list[ImageDetections],
    class_name: str,
    threshold: float,
    area: str | None = None,
) -> tuple[int, int, int]:
    ranked = _ranked(images, class_name, threshold, area)
    true_positives = sum(1 for item in ranked if item)
    false_positives = sum(1 for item in ranked if not item)
    false_negatives = _count_truth(images, class_name) - true_positives
    return true_positives, false_positives, false_negatives


def _interpolate(recalls: list[float], precisions: list[float]) -> float:
    envelope: list[float] = []
    highest = 0.0
    for precision in reversed(precisions):
        highest = max(highest, precision)
        envelope.append(highest)
    envelope.reverse()
    total = 0.0
    for step in range(101):
        target = step / 100
        value = 0.0
        for recall, precision in zip(recalls, envelope, strict=True):
            if recall >= target:
                value = precision
                break
        total += value
    return total / 101


def _count_truth(images: list[ImageDetections], class_name: str) -> int:
    return sum(
        1
        for image in images
        for box in image.ground_truth
        if box.class_name == class_name and not box.difficult
    )


def _count_predictions(images: list[ImageDetections], class_name: str) -> int:
    return sum(1 for image in images for box in image.predictions if box.class_name == class_name)


def _observed_classes(images: list[ImageDetections]) -> list[str]:
    names = {
        box.class_name
        for image in images
        for box in (*image.ground_truth, *image.predictions)
    }
    return sorted(names)


def _micro(rows: list[ClassScore]) -> ClassScore:
    if not rows:
        return _empty_score("all")
    true_positives = sum(row.true_positives for row in rows)
    false_positives = sum(row.false_positives for row in rows)
    false_negatives = sum(row.false_negatives for row in rows)
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    return ClassScore(
        "all",
        sum(row.ground_truth for row in rows),
        sum(row.predictions for row in rows),
        true_positives,
        false_positives,
        false_negatives,
        precision,
        recall,
        _f1(precision, recall),
        None,
        None,
        None,
    )


def _empty_score(name: str) -> ClassScore:
    return ClassScore(name, 0, 0, 0, 0, 0, None, None, None, None, None, None)


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None
    return 2 * precision * recall / (precision + recall)


def _mean(values: object) -> float | None:
    numbers = [value for value in values if isinstance(value, float)]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _note(images: list[ImageDetections], present: list[ClassScore], absent: tuple[str, ...]) -> str:
    if not images:
        return "No images were supplied. Accuracy is not defined."
    if not present and all(not image.predictions for image in images):
        return "The evaluated images have no verified objects and no predictions. Accuracy is not defined."
    if not present:
        return "No class has a verified ground-truth box. Average precision is not defined."
    if absent:
        return "Average precision is omitted for classes that have no verified ground-truth box."
    return "Scored with confidence-ranked one-to-one matching. This is not evidence of production generalization."


def _area(box: DetBox) -> float:
    return max(0.0, box.x2 - box.x1) * max(0.0, box.y2 - box.y1)


def _require_box(box: DetBox, label: str) -> None:
    values = (box.x1, box.y1, box.x2, box.y2)
    if any(value != value or value in {float("inf"), float("-inf")} for value in values):
        raise DetectionMetricError(f"{label} has a non-finite box.")
    if box.x2 <= box.x1 or box.y2 <= box.y1:
        raise DetectionMetricError(f"{label} has a box with no positive area.")
    if not box.class_name:
        raise DetectionMetricError(f"{label} has a box with no class.")
