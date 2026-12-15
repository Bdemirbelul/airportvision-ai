"""Campaign B learning controls.

The functions here change supervision, sampling, augmentation, or the
continuation contract. They do not build an optimizer and they do not start
training. The default ModelConfig remains the Campaign A objective: unweighted
quality focal loss, no class weights, and no small-object zoom.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import torch

from app.research.airportvisionnet.v1.optimization import OptimizerSpec, scheduled_learning_rate
from app.research.airportvisionnet.vocabulary import CANONICAL_TO_DETECTION, DETECTION_CLASSES, SOURCE_SUPERVISED_DETECTION

CLASS_NAMES: tuple[str, ...] = tuple(name for _class_id, name in DETECTION_CLASSES)
REPEAT_CAP = 4
WEIGHT_CAP = 8.0
PRIMARY_CAMPAIGN = "b1-balanced-continuation"


def reference_count(counts: Sequence[int]) -> int:
    """Lower median of the positive class counts. A class at this count has weight 1."""
    present = sorted(int(count) for count in counts if int(count) > 0)
    if not present:
        raise ValueError("Class weights need at least one positive count.")
    return present[(len(present) - 1) // 2]


def positive_class_weights(counts: Sequence[int], *, cap: float = WEIGHT_CAP) -> tuple[float, ...]:
    """Inverse-square-root weights relative to the median class.

    ``w_c = min(cap, sqrt(n_ref / n_c))`` for a class with objects. A class
    with no objects stays at 1. The positive classification term divides by
    the sum of the weights on the positive cells, so equal per-cell losses
    still average to the same value. The cap is a fixed contract.
    """
    if cap < 1:
        raise ValueError("The class-weight cap must be at least 1.")
    if len(counts) != len(CLASS_NAMES) and len(counts) < 1:
        raise ValueError("Class counts cannot be empty.")
    anchor = reference_count(counts)
    weights: list[float] = []
    for count in counts:
        count = int(count)
        if count < 0:
            raise ValueError("A class count cannot be negative.")
        if count == 0:
            weights.append(1.0)
            continue
        weights.append(min(float(cap), math.sqrt(anchor / count)))
    return tuple(weights)


def sample_repeats(per_image: Sequence[Sequence[int]], corpus: Sequence[int], *, cap: int = REPEAT_CAP) -> list[int]:
    """Repeat each image by the rarest class it contains, at most ``cap`` times.

    Every image remains in the epoch at least once. A class at the reference
    count contributes a repeat of 1. This is a multiset, not a with-replacement
    draw, so the repeat count is the exact exposure.
    """
    if cap < 1:
        raise ValueError("The repeat cap must be at least 1.")
    anchor = reference_count(corpus)
    repeats: list[int] = []
    for counts in per_image:
        if len(counts) != len(corpus):
            raise ValueError("Each image needs one count per class.")
        factor = 1.0
        for count, total in zip(counts, corpus, strict=True):
            if int(count) <= 0 or int(total) <= 0:
                continue
            factor = max(factor, math.sqrt(anchor / int(total)))
        repeats.append(max(1, min(cap, int(math.floor(factor)))))
    return repeats


def sequence_capped_repeats(
    per_image: Sequence[Sequence[int]],
    corpus: Sequence[int],
    sequence_ids: Sequence[str],
    *,
    length_limit: int = 400,
    stride: int = 8,
    rare_count: int = 200,
    cap: int = REPEAT_CAP,
) -> list[int]:
    """Keep every short sequence. Thin long sequences without dropping rare objects.

    A sequence longer than ``length_limit`` keeps frames that contain a class
    with fewer than ``rare_count`` training objects, and every ``stride``-th
    remaining frame. Other frames in that sequence are omitted from the epoch.
    The omitted frames stay in the manifest. This does not change validation.
    """
    if stride < 1 or length_limit < 1 or rare_count < 1:
        raise ValueError("Stride, length limit, and rare-count must be positive.")
    if len(sequence_ids) != len(per_image):
        raise ValueError("Each image needs one sequence id.")
    base = sample_repeats(per_image, corpus, cap=cap)
    groups: dict[str, list[int]] = {}
    for index, sequence_id in enumerate(sequence_ids):
        groups.setdefault(str(sequence_id), []).append(index)
    rare = {class_index for class_index, count in enumerate(corpus) if 0 < int(count) < rare_count}
    repeats = list(base)
    for indexes in groups.values():
        if len(indexes) <= length_limit:
            continue
        for position, index in enumerate(indexes):
            counts = per_image[index]
            if any(int(counts[class_index]) > 0 for class_index in rare if class_index < len(counts)):
                repeats[index] = max(1, int(base[index]))
            elif position % stride == 0:
                repeats[index] = 1
            else:
                repeats[index] = 0
    return repeats


def source_balanced_repeats(
    per_image: Sequence[Sequence[int]],
    corpus: Sequence[int],
    sequence_ids: Sequence[str],
    sources: Sequence[str],
    *,
    length_limit: int = 400,
    stride: int = 8,
    rare_count: int = 200,
    cap: int = REPEAT_CAP,
    minority_cap: int = 4,
    dominant_sources: Sequence[str] = ("airport-ground-operations",),
) -> list[int]:
    """Sequence cap, then a bounded lift for the minority camera sources.

    Ground frames keep at most one draw. Diploma and turnaround frames that
    survive the sequence cap are drawn at most ``minority_cap`` times. The
    cap does not invent boxes, and a class with a handful of images stays a
    handful of images.
    """
    if minority_cap < 1:
        raise ValueError("The minority-source cap must be positive.")
    if len(sources) != len(per_image):
        raise ValueError("Each image needs one source.")
    base = sequence_capped_repeats(
        per_image,
        corpus,
        sequence_ids,
        length_limit=length_limit,
        stride=stride,
        rare_count=rare_count,
        cap=cap,
    )
    dominant = set(dominant_sources)
    rare = {class_index for class_index, count in enumerate(corpus) if 0 < int(count) < rare_count}
    repeats: list[int] = []
    for index, count in enumerate(base):
        kept = int(count)
        if kept <= 0:
            repeats.append(0)
            continue
        counts = per_image[index]
        holds_rare = any(int(counts[class_index]) > 0 for class_index in rare if class_index < len(counts))
        if str(sources[index]) in dominant:
            repeats.append(min(kept, 1))
        elif holds_rare:
            repeats.append(minority_cap)
        else:
            repeats.append(min(minority_cap, max(1, kept)))
    return repeats


def suppress_near_duplicates(
    repeats: Sequence[int],
    sequence_ids: Sequence[str],
    frame_indexes: Sequence[int],
    hashes: Sequence[int | None],
    per_image: Sequence[Sequence[int]],
    corpus: Sequence[int],
    *,
    hamming_limit: int = 6,
    rare_count: int = 200,
) -> list[int]:
    """Drop a later near-copy inside one sequence unless it holds a rare class.

    ``hashes`` are 64-bit average hashes. ``None`` means the image was not
    opened, and that frame is left unchanged. This does not delete the file.
    """
    if hamming_limit < 0 or hamming_limit > 64:
        raise ValueError("Hamming limit must lie in [0, 64].")
    width = len(repeats)
    if not (len(sequence_ids) == len(frame_indexes) == len(hashes) == len(per_image) == width):
        raise ValueError("Near-duplicate suppression needs one record per image.")
    rare = {class_index for class_index, count in enumerate(corpus) if 0 < int(count) < rare_count}
    groups: dict[str, list[int]] = {}
    for index, sequence_id in enumerate(sequence_ids):
        groups.setdefault(str(sequence_id), []).append(index)
    kept = [int(value) for value in repeats]
    for indexes in groups.values():
        ordered = sorted(indexes, key=lambda index: (int(frame_indexes[index]), index))
        previous: int | None = None
        for index in ordered:
            digest = hashes[index]
            if previous is None or digest is None or hashes[previous] is None or kept[index] <= 0:
                if kept[index] > 0 and digest is not None:
                    previous = index
                continue
            distance = int(digest ^ int(hashes[previous])).bit_count()
            counts = per_image[index]
            holds_rare = any(int(counts[class_index]) > 0 for class_index in rare if class_index < len(counts))
            if distance <= hamming_limit and not holds_rare:
                kept[index] = 0
            elif kept[index] > 0:
                previous = index
    return kept


def sampling_diversity(repeats: Sequence[int], sequence_ids: Sequence[str], sources: Sequence[str]) -> dict[str, int]:
    """Unique images and sequences that a repeat schedule actually draws."""
    if not (len(repeats) == len(sequence_ids) == len(sources)):
        raise ValueError("Diversity needs one source and sequence per repeat.")
    images = sequences = draws = 0
    seen_sequences: set[str] = set()
    by_source: dict[str, int] = {}
    for repeat, sequence_id, source in zip(repeats, sequence_ids, sources, strict=True):
        count = int(repeat)
        if count <= 0:
            continue
        images += 1
        draws += count
        seen_sequences.add(str(sequence_id))
        by_source[str(source)] = by_source.get(str(source), 0) + 1
    sequences = len(seen_sequences)
    return {
        "unique_images": images,
        "unique_sequences": sequences,
        "draws": draws,
        **{f"images_{name}": count for name, count in sorted(by_source.items())},
    }


def _box_class(box: dict, allowed: frozenset[int]) -> int | None:
    class_id = box.get("classId")
    if class_id is None or int(class_id) not in allowed or int(class_id) not in CANONICAL_TO_DETECTION:
        return None
    return CANONICAL_TO_DETECTION[int(class_id)]


def balance_from_rows(rows: Sequence[tuple[dict, object]]) -> dict[str, object]:
    """Object counts and per-image repeats from manifest rows already in memory.

    Images are not opened. A class outside the source vocabulary is not counted.
    """
    width = len(CLASS_NAMES)
    corpus = [0 for _ in range(width)]
    per_image: list[list[int]] = []
    for row, contract in rows:
        source = str(getattr(contract, "source", None) or row.get("source") or "")
        allowed = SOURCE_SUPERVISED_DETECTION.get(source, frozenset())
        detection = getattr(contract, "detection", None) or row.get("detection_supervision")
        counts = [0 for _ in range(width)]
        if detection == "available":
            for box in row.get("detection_boxes") or []:
                if not isinstance(box, dict):
                    continue
                index = _box_class(box, allowed)
                if index is None:
                    continue
                counts[index] += 1
                corpus[index] += 1
        per_image.append(counts)
    return {
        "counts": corpus,
        "names": list(CLASS_NAMES),
        "reference_count": reference_count(corpus) if any(corpus) else 0,
        "weights": list(positive_class_weights(corpus)) if any(corpus) else [1.0 for _ in corpus],
        "repeats": sample_repeats(per_image, corpus) if any(corpus) else [1 for _ in per_image],
        "per_image": per_image,
    }


def focus_small_object(
    boxes: torch.Tensor,
    canvas: int,
    generator: torch.Generator,
    *,
    max_area: float = 32.0 * 32.0,
    target_side: float = 48.0,
    scale_limit: float = 3.0,
) -> tuple[float, tuple[float, float]] | None:
    """Zoom toward one small box so its long side approaches ``target_side``.

    The scale is capped and reduced until the chosen box still fits on the
    canvas. The translation places that box's center on the canvas center
    under the same formula used by ``transform_boxes``. A canvas that already
    contains no small box is left unchanged.
    """
    if boxes.numel() == 0 or canvas < 2 or scale_limit < 1:
        return None
    widths = (boxes[:, 2] - boxes[:, 0]).clamp(min=0)
    heights = (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    areas = widths * heights
    small = torch.nonzero(areas < max_area, as_tuple=False).flatten()
    if int(small.numel()) == 0:
        return None
    pick = int(small[int(torch.randint(int(small.numel()), (1,), generator=generator))])
    side = float(torch.maximum(widths[pick], heights[pick]).clamp(min=1.0))
    fit = 0.9 * float(canvas) / side
    scale = min(float(scale_limit), fit, max(1.0, target_side / side))
    if scale <= 1.01:
        return None
    center = (canvas - 1) * 0.5
    cx = float((boxes[pick, 0] + boxes[pick, 2]) * 0.5)
    cy = float((boxes[pick, 1] + boxes[pick, 3]) * 0.5)
    return scale, ((center - cx) * scale, (center - cy) * scale)


def continuation_plan(
    mode: str,
    *,
    checkpoint: str | None,
    learning_rate: float,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
) -> dict[str, object]:
    """Describe a continuation. This does not construct AdamW or load a file."""
    if mode not in {"fresh", "resume", "warm_start"}:
        raise ValueError("Continuation mode must be fresh, resume, or warm_start.")
    if mode != "fresh" and not checkpoint:
        raise ValueError(f"{mode} names the checkpoint that supplies the weights.")
    if learning_rate <= 0 or total_steps < 1 or warmup_steps < 0 or not 0 < min_lr_ratio <= 1:
        raise ValueError("The fine-tuning schedule needs a positive learning rate, a step budget, and a floor ratio in (0, 1].")
    spec = OptimizerSpec(
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=min_lr_ratio,
    )
    curve = {
        str(step): scheduled_learning_rate(step, spec)
        for step in (0, warmup_steps, total_steps // 2, max(total_steps - 1, 0))
    }
    if mode == "resume":
        state = {
            "weights": "restore",
            "optimizer_state": "restore",
            "scheduler": "restore",
            "rng": "restore",
            "sampler": "restore",
            "learning_rate": "continue the recorded cosine schedule",
        }
    elif mode == "warm_start":
        state = {
            "weights": "restore",
            "optimizer_state": "reinitialize",
            "scheduler": "restart",
            "rng": "reseed",
            "sampler": "restart",
            "learning_rate": "new warmup and cosine, independent of the saved step",
        }
    else:
        state = {
            "weights": "random",
            "optimizer_state": "new",
            "scheduler": "new",
            "rng": "seed",
            "sampler": "new",
            "learning_rate": "new warmup and cosine",
        }
    return {
        "mode": mode,
        "checkpoint": checkpoint,
        "state": state,
        "peak_learning_rate": learning_rate,
        "warmup_steps": warmup_steps,
        "total_steps": total_steps,
        "min_lr_ratio": min_lr_ratio,
        "floor_learning_rate": learning_rate * min_lr_ratio,
        "learning_rate_after_completed_steps": curve,
    }


def load_campaign(name: str, root: Path | None = None) -> dict[str, object]:
    """Read a prepared campaign file. Execution stays off."""
    directory = root or Path(__file__).resolve().parent / "campaigns"
    path = directory / f"{name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("execute") is not False or payload.get("training_authorized") is not False:
        raise ValueError(f"{path.name} must keep execute and training_authorized false.")
    return payload


def primary_campaign() -> dict[str, object]:
    payload = load_campaign(PRIMARY_CAMPAIGN)
    if payload.get("recommended") is not True:
        raise ValueError("The primary campaign file must be marked recommended.")
    return payload


def prediction_census(predictions: Sequence[dict], truths: Sequence[dict], *, iou_threshold: float = 0.5) -> dict[str, object]:
    """Match saved decoded boxes at one IoU threshold. This does not run the network.

    A prediction is a true positive when greedy score order matches it to a
    same-class ground-truth box. An unmatched prediction whose center lies
    strictly inside an ignore region is dropped, matching the evaluator.
    """
    import numpy as np

    from app.research.airportvisionnet.v1.evaluation import _centers_inside, _pairwise_iou

    if len(predictions) != len(truths):
        raise ValueError("Predictions and truths must describe the same images.")
    true_scores: list[float] = []
    false_scores: list[float] = []
    true_iou: list[float] = []
    false_max_iou: list[float] = []
    per_class_tp = [0 for _ in CLASS_NAMES]
    per_class_fp = [0 for _ in CLASS_NAMES]
    confusion: dict[str, int] = {}
    duplicate_pairs = 0
    duplicate_images = 0
    scored_images = 0
    for prediction, truth in zip(predictions, truths, strict=True):
        if truth.get("supervision") == "missing":
            continue
        scored_images += 1
        pred_boxes = _as_boxes(prediction.get("boxes"))
        pred_labels = [int(value) for value in prediction.get("labels") or []]
        pred_scores = [float(value) for value in prediction.get("scores") or []]
        gt_boxes = _as_boxes(truth.get("boxes"))
        gt_labels = [int(value) for value in truth.get("labels") or []]
        ignore = _as_boxes(truth.get("ignore"))
        if pred_boxes.shape[0] != len(pred_labels) or pred_boxes.shape[0] != len(pred_scores):
            raise ValueError("Each prediction needs one label and one score.")
        if gt_boxes.shape[0] != len(gt_labels):
            raise ValueError("Each ground-truth box needs one label.")
        pred_labels_np = np.asarray(pred_labels, dtype=np.int64)
        pred_scores_np = np.asarray(pred_scores, dtype=np.float64)
        gt_labels_np = np.asarray(gt_labels, dtype=np.int64)
        ignored = np.zeros(int(pred_boxes.shape[0]), dtype=bool)
        if ignore.numel() and pred_boxes.numel():
            ignored = np.asarray(_centers_inside(pred_boxes, ignore))
        if pred_boxes.numel() and gt_boxes.numel():
            iou = _pairwise_iou(pred_boxes, gt_boxes).numpy()
        else:
            iou = np.zeros((int(pred_boxes.shape[0]), int(gt_boxes.shape[0])), dtype=np.float32)
        matched = np.zeros(int(pred_boxes.shape[0]), dtype=bool)
        for class_index in range(len(CLASS_NAMES)):
            pred_index = np.flatnonzero(pred_labels_np == class_index)
            gt_index = np.flatnonzero(gt_labels_np == class_index)
            if pred_index.size == 0:
                continue
            order = pred_index[np.argsort(-pred_scores_np[pred_index], kind="stable")]
            if gt_index.size == 0 or iou.shape[1] == 0:
                keep = order[~ignored[order]]
                false_scores.extend(pred_scores_np[keep].tolist())
                false_max_iou.extend([0.0] * int(keep.size))
                per_class_fp[class_index] += int(keep.size)
                continue
            sub = iou[np.ix_(order, gt_index)]
            taken = np.zeros(int(gt_index.size), dtype=bool)
            for row, pred_i in enumerate(order.tolist()):
                best = int(sub[row].argmax())
                overlap = float(sub[row, best])
                if overlap >= iou_threshold and not bool(taken[best]):
                    taken[best] = True
                    matched[pred_i] = True
                    true_scores.append(float(pred_scores_np[pred_i]))
                    true_iou.append(overlap)
                    per_class_tp[class_index] += 1
                elif not bool(ignored[pred_i]):
                    false_scores.append(float(pred_scores_np[pred_i]))
                    false_max_iou.append(overlap)
                    per_class_fp[class_index] += 1
        if iou.shape[1] > 0:
            best_overlap = iou.max(axis=1)
            best_gt = iou.argmax(axis=1)
            unmatched = np.flatnonzero(~matched)
            keep = best_overlap[unmatched] >= iou_threshold
            chosen = unmatched[keep]
            for pred_i in chosen.tolist():
                column = int(best_gt[pred_i])
                if int(gt_labels_np[column]) == int(pred_labels_np[pred_i]):
                    continue
                key = f"{CLASS_NAMES[int(pred_labels_np[pred_i])]}->{CLASS_NAMES[int(gt_labels_np[column])]}"
                confusion[key] = confusion.get(key, 0) + 1
        high = [i for i, score in enumerate(pred_scores) if score >= 0.25]
        high = sorted(high, key=lambda i: pred_scores[i], reverse=True)[:64]
        if len(high) >= 2:
            pair = _pairwise_iou(pred_boxes[high], pred_boxes[high])
            hits = 0
            for left in range(len(high)):
                for right in range(left + 1, len(high)):
                    if pred_labels[high[left]] != pred_labels[high[right]] and float(pair[left, right]) >= 0.5:
                        hits += 1
            duplicate_pairs += hits
            if hits:
                duplicate_images += 1
    return {
        "scored_images": scored_images,
        "true_positives": len(true_scores),
        "false_positives": len(false_scores),
        "true_positive_scores": _histogram(true_scores),
        "false_positive_scores": _histogram(false_scores),
        "true_positive_iou": _iou_histogram(true_iou),
        "false_positive_max_iou": _iou_histogram(false_max_iou),
        "per_class_true_positives": {name: per_class_tp[index] for index, name in enumerate(CLASS_NAMES)},
        "per_class_false_positives": {name: per_class_fp[index] for index, name in enumerate(CLASS_NAMES)},
        "cross_class_confusion": confusion,
        "cross_class_duplicate_pairs": duplicate_pairs,
        "images_with_cross_class_duplicates": duplicate_images,
    }


def _as_boxes(value: object) -> torch.Tensor:
    if value is None:
        return torch.zeros((0, 4), dtype=torch.float32)
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return torch.zeros((0, 4), dtype=torch.float32)
        return value.detach().cpu().float().reshape(-1, 4)
    rows = list(value)
    if not rows:
        return torch.zeros((0, 4), dtype=torch.float32)
    if isinstance(rows[0], torch.Tensor):
        return torch.stack([row.detach().cpu().float().reshape(4) for row in rows], dim=0)
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)


def _histogram(scores: Sequence[float]) -> dict[str, int]:
    edges = (0.0, 0.05, 0.25, 0.50, 0.75, 1.01)
    labels = ("0.00-0.05", "0.05-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.01")
    counts = {label: 0 for label in labels}
    for score in scores:
        for start, end, label in zip(edges, edges[1:], labels, strict=True):
            if start <= score < end:
                counts[label] += 1
                break
    return counts


def _iou_histogram(values: Sequence[float]) -> dict[str, int]:
    labels = ("0.00-0.10", "0.10-0.30", "0.30-0.50", "0.50-0.75", "0.75-0.90", "0.90-1.01")
    edges = (0.0, 0.10, 0.30, 0.50, 0.75, 0.90, 1.01)
    counts = {label: 0 for label in labels}
    for value in values:
        for start, end, label in zip(edges, edges[1:], labels, strict=True):
            if start <= value < end:
                counts[label] += 1
                break
    return counts
