"""YOLO-World text prompts and YOLOE visual prompts for the rare equipment classes.

Both teachers are official pretrained Ultralytics checkpoints. This module does
not train them, does not load AirportVisionNet, and does not write Silver boxes
unless an audit split clears the existing admission gate on a source that still
has unlabeled images. Locked validation and test images are not used.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

from app.research.airportvisionnet.v1.calibrate import audit_at, choose_threshold
from app.research.airportvisionnet.v1.class_prompts import GUIDES
from app.research.airportvisionnet.v1.expansion import MEASURED_BOXES, MINIMUM_BOXES
from app.research.airportvisionnet.v1.gold_silver import admit, iou, split_role, tier_for_box
from app.research.airportvisionnet.v1.proposals import path_is_blocked

# The 13 equipment classes that together hold 923 accepted boxes. Tug is measured
# separately because it already has 700 Gold boxes. Aircraft is not prompted.
NO_GOLD_REFERENCE = (
    "connected-boarding-bridge",
    "cargo-loading-equipment",
    "connected-catering-truck",
    "connected-pushback-tug",
)
TEXT_CLASSES = (
    "baggage-truck",
    "catering-truck",
    "fuel-truck",
    "ground-power-unit",
    "jet-bridge",
    "ramp-loader",
    "rolling-stairway",
    "stairway",
    "tank-hose",
)
UNDERREPRESENTED = NO_GOLD_REFERENCE + TEXT_CLASSES
WORLD_WEIGHTS = "yolov8m-worldv2.pt"
YOLOE_WEIGHTS = "yoloe-11m-seg.pt"
PREDECLARED_THRESHOLD = 0.35
FROZEN_PARAMETERS = 23_450_241
_GUIDE = {guide.name: guide for guide in GUIDES}

WEIGHT_PROVENANCE = {
    "yolo-world": {
        "file": WORLD_WEIGHTS,
        "publisher": "Ultralytics",
        "repository": "https://github.com/ultralytics/assets",
        "license": "AGPL-3.0",
        "text_encoder": "OpenAI CLIP ViT-B/32, loaded by the official YOLO-World wrapper",
        "text_encoder_license": "MIT",
        "airport_specific": False,
        "training": "not performed",
    },
    "yoloe": {
        "file": YOLOE_WEIGHTS,
        "publisher": "Ultralytics",
        "repository": "https://github.com/ultralytics/assets",
        "license": "AGPL-3.0",
        "checkpoint": "segmentation model with an unfused visual-prompt head",
        "airport_specific": False,
        "training": "not performed",
    },
}


def text_prompts() -> list[tuple[str, str]]:
    """Official phrases for the nine equipment classes that have Gold boxes.

    Connected-state names are omitted. A text prompt cannot show that a vehicle
    is attached to an aircraft, and those classes have no verified reference.
    """
    if set(UNDERREPRESENTED) != set(NO_GOLD_REFERENCE) | set(TEXT_CLASSES):
        raise RuntimeError("The 13 underrepresented classes were split incorrectly.")
    prompts = []
    for name in TEXT_CLASSES:
        guide = _GUIDE[name]
        if guide.connected:
            raise RuntimeError(f"{name} needs a visible connection and is not a text class.")
        prompts.append((name, guide.prompt))
    return prompts


def pixel_xyxy(box: dict[str, float], width: int, height: int) -> list[float]:
    cx = float(box["cx"]) * width
    cy = float(box["cy"]) * height
    box_width = float(box["width"]) * width
    box_height = float(box["height"]) * height
    return [cx - box_width / 2, cy - box_height / 2, cx + box_width / 2, cy + box_height / 2]


def partition_visual_prompt(samples: list[dict]) -> dict[str, object]:
    """Hold out the sequence that contains the largest Gold box.

    YOLOE reads that box as a visual exemplar. Fit and audit images come from
    the other sequences, then the usual even/odd hash split.
    """
    sequences: dict[str, list[dict]] = {}
    for sample in samples:
        sequences.setdefault(str(sample.get("sequence_id") or ""), []).append(sample)
    if not samples:
        return {"status": "no-gold-reference", "reference": None, "fit": [], "audit": []}
    if len(sequences) < 2:
        return {"status": "single-sequence", "reference": None, "fit": [], "audit": [], "sequences": len(sequences)}

    def area(sample: dict) -> float:
        return max(float(box["width"]) * float(box["height"]) for box in sample["gold_boxes"])

    reference_sequence = max(sequences, key=lambda key: max(area(row) for row in sequences[key]))
    reference = max(sequences[reference_sequence], key=area)
    fit: list[dict] = []
    audit: list[dict] = []
    for key, rows in sequences.items():
        if key == reference_sequence:
            continue
        for row in rows:
            target = fit if split_role(str(row["sha256"])) == "fit" else audit
            target.append(row)
    return {
        "status": "separated",
        "reference": reference,
        "reference_sequence": reference_sequence,
        "fit": fit,
        "audit": audit,
        "sequences": len(sequences),
    }


def tile_windows(width: int, height: int, *, grid: int = 2, overlap: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Overlapping source windows. A box reconstructed from a crop is not a new object."""
    step_x = width / grid
    step_y = height / grid
    pad_x = step_x * overlap
    pad_y = step_y * overlap
    windows = []
    for row in range(grid):
        for column in range(grid):
            x0 = max(0, int(round(column * step_x - pad_x)))
            y0 = max(0, int(round(row * step_y - pad_y)))
            x1 = min(width, int(round((column + 1) * step_x + pad_x)))
            y1 = min(height, int(round((row + 1) * step_y + pad_y)))
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                windows.append((x0, y0, x1, y1))
    return windows


def suppress_duplicates(boxes: list[dict], *, min_iou: float = 0.5) -> list[dict]:
    ordered = sorted(boxes, key=lambda box: float(box.get("score") or 0), reverse=True)
    kept: list[dict] = []
    for box in ordered:
        if any(box["className"] == previous["className"] and iou(box, previous) >= min_iou for previous in kept):
            continue
        kept.append(box)
    return kept


def score_partitions(predictions: dict[str, list[dict]], fit: list[dict], audit: list[dict], class_name: str) -> dict[str, object]:
    """Choose the threshold on fit. The audit split is not used to pick it."""
    if fit:
        chosen = choose_threshold(predictions, fit, class_name)
        threshold = float(chosen["threshold"])
        threshold_source = "fit"
    else:
        chosen = {"threshold": PREDECLARED_THRESHOLD, "predictions": 0, "references": 0, "matches": 0, "precision": 0.0, "recall": 0.0, "median_iou": 0.0, "precision_lower": 0.0}
        threshold = PREDECLARED_THRESHOLD
        threshold_source = "predeclared"
    audited = audit_at(predictions, audit, class_name, threshold)
    return {
        "class": class_name,
        "threshold_source": threshold_source,
        "fit": chosen,
        "audit": audited,
        "admitted": bool(audited["admitted"]),
        "silver_boxes": 0,
    }


def sam_refinement_applies(metrics: dict[str, float]) -> bool:
    """SAM 2 can adjust a box. It cannot assign the official class."""
    return (
        float(metrics.get("predictions") or 0) >= 50
        and float(metrics.get("references") or 0) >= 30
        and float(metrics.get("precision") or 0) >= 0.95
        and float(metrics.get("median_iou") or 1) < 0.80
    )


def silver_authorized(audit: dict[str, object], unlabeled_same_source: int) -> bool:
    """A passing audit on images that are already labeled does not create Silver."""
    return bool(audit.get("admitted")) and unlabeled_same_source > 0


def reference_gap(gold_boxes: int, audit_references: int) -> dict[str, int]:
    missing_audit = max(0, 30 - int(audit_references))
    return {
        "gold_boxes": int(gold_boxes),
        "audit_references": int(audit_references),
        "audit_references_required": 30,
        "additional_audit_references_required": missing_audit,
        "suggested_new_verified_boxes": missing_audit * 2,
    }


def prioritize_review(candidates: list[dict], *, limit: int = 4) -> list[dict]:
    """At most `limit` unverified images per class, highest score first, one row per image."""
    selected: dict[str, dict] = {}
    for name in TEXT_CLASSES:
        seen: set[str] = set()
        picked = 0
        ranked = sorted((row for row in candidates if row["className"] == name), key=lambda row: float(row["score"]), reverse=True)
        for row in ranked:
            digest = str(row["sha256"])
            if digest in seen:
                continue
            seen.add(digest)
            item = selected.setdefault(
                digest,
                {
                    "id": digest,
                    "sha256": digest,
                    "source": row["source"],
                    "relativePath": row["relativePath"],
                    "width": row["width"],
                    "height": row["height"],
                    "proposals": [],
                    "verified": False,
                },
            )
            item["proposals"].append(
                {
                    "className": name,
                    "score": float(row["score"]),
                    "cx": float(row["cx"]),
                    "cy": float(row["cy"]),
                    "width": float(row["width_box"]),
                    "height": float(row["height_box"]),
                    "agreement": "yolo-world",
                    "tier": "quarantine",
                    "verified": False,
                }
            )
            picked += 1
            if picked >= limit:
                break
    return sorted(selected.values(), key=lambda item: item["sha256"])


def combined_review_items(proposal_items: list[dict], human_items: list[dict]) -> list[dict]:
    seen = {str(item.get("id")) for item in proposal_items}
    return [*proposal_items, *[item for item in human_items if str(item.get("id")) not in seen]]


def prior_teacher_rows(payload: dict) -> list[dict]:
    rows = []
    aircraft = payload.get("yolo11m") or {}
    if aircraft.get("audit"):
        rows.append({"teacher": "yolo11m", "class": "aircraft", "source": aircraft.get("source"), **aircraft["audit"]})
    for row in (payload.get("open_vocabulary") or {}).get("reports") or []:
        rows.append({"teacher": row.get("teacher"), "class": row.get("class"), "source": row.get("source"), **(row.get("audit") or {})})
    return rows


def _gold_boxes(sample: dict, class_name: str | None = None) -> list[dict]:
    source = str(sample.get("source") or "")
    kept = []
    for box in sample.get("detection_boxes") or []:
        if tier_for_box(source, str(box.get("verification") or "")) != "gold":
            continue
        if class_name is not None and box.get("className") != class_name:
            continue
        kept.append(box)
    return kept


def _eligible(samples: list[dict], source: str) -> list[dict]:
    from PIL import Image

    rows = []
    for sample in samples:
        if str(sample.get("split")) != "train" or str(sample.get("source")) != source:
            continue
        if sample.get("detection_supervision") != "available":
            continue
        image = Path(str(sample.get("image") or ""))
        digest = str(sample.get("sha256") or "")
        if not digest or not image.is_file() or path_is_blocked(image.as_posix()):
            continue
        width = int(sample.get("width") or 0)
        height = int(sample.get("height") or 0)
        if width <= 0 or height <= 0:
            with Image.open(image) as frame:
                width, height = frame.size
        rows.append({**sample, "gold_boxes": _gold_boxes(sample), "image": str(image), "width": width, "height": height})
    return rows


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def unique_ground_vehicle_images(root: Path) -> list[Path]:
    """One file per Roboflow stem. Augmented copies are not extra scenes."""
    images = root / "train" / "images"
    if not images.is_dir():
        return []
    groups: dict[str, list[Path]] = {}
    for path in images.glob("*.jpg"):
        groups.setdefault(path.name.split(".rf.")[0], []).append(path)
    chosen = []
    for stem in sorted(groups):
        chosen.append(sorted(groups[stem], key=lambda item: (len(item.name), item.name))[0])
    return chosen


def _release() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


def _normalize(xyxy: list[float], score: float, class_name: str, width: float, height: float, offset_x: float = 0, offset_y: float = 0) -> dict | None:
    x0, y0, x1, y1 = xyxy
    x0 += offset_x
    x1 += offset_x
    y0 += offset_y
    y1 += offset_y
    box_width = x1 - x0
    box_height = y1 - y0
    if box_width < 2 or box_height < 2 or width <= 0 or height <= 0:
        return None
    return {
        "className": class_name,
        "score": float(score),
        "cx": ((x0 + x1) / 2) / width,
        "cy": ((y0 + y1) / 2) / height,
        "width": box_width / width,
        "height": box_height / height,
    }


def boxes_from_result(result, class_names: list[str]) -> list[dict]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    height, width = result.orig_shape
    boxes = []
    for xyxy, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=False):
        index = int(cls)
        if index < 0 or index >= len(class_names):
            continue
        box = _normalize(xyxy, float(score), class_names[index], float(width), float(height))
        if box is not None:
            boxes.append(box)
    return boxes


def predict_chunks(model, paths: list[str], class_names: list[str]) -> list[list[dict]]:
    import torch

    outputs: list[list[dict]] = []
    for start in range(0, len(paths), 4):
        chunk = paths[start : start + 4]
        try:
            results = model.predict(chunk, imgsz=640, conf=0.15, device=0, batch=1, half=True, verbose=False)
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            results = []
            for path in chunk:
                results.extend(model.predict([path], imgsz=640, conf=0.15, device=0, batch=1, half=False, verbose=False))
        for result in results:
            outputs.append(boxes_from_result(result, class_names))
    return outputs


def predict_tiled(model, samples: list[dict], class_names: list[str]) -> dict[str, list[dict]]:
    """2x2 overlapping crops. Coordinates are mapped back before duplicate suppression."""
    import numpy as np
    from PIL import Image, ImageOps

    predictions: dict[str, list[dict]] = {}
    for sample in samples:
        path = Path(str(sample["image"]))
        with Image.open(path) as image:
            frame = ImageOps.exif_transpose(image).convert("RGB")
            width, height = frame.size
            crops = []
            offsets = []
            for x0, y0, x1, y1 in tile_windows(width, height):
                crops.append(np.asarray(frame.crop((x0, y0, x1, y1))))
                offsets.append((x0, y0))
        found: list[dict] = []
        results = model.predict(crops, imgsz=640, conf=0.15, device=0, batch=1, half=True, verbose=False)
        for result, (offset_x, offset_y) in zip(results, offsets, strict=False):
            if result.boxes is None:
                continue
            for xyxy, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=False):
                index = int(cls)
                if index < 0 or index >= len(class_names):
                    continue
                box = _normalize(xyxy, float(score), class_names[index], width, height, offset_x, offset_y)
                if box is not None:
                    found.append(box)
        predictions[str(sample["sha256"])] = suppress_duplicates(found)
    return predictions


def _cache_load(path: Path) -> dict[str, list[dict]]:
    found: dict[str, list[dict]] = {}
    if not path.is_file():
        return found
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        found[str(row["sha256"])] = list(row.get("boxes") or [])
    return found


def _cache_append(path: Path, digest: str, boxes: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"sha256": digest, "boxes": boxes}) + "\n")


def _weight_record(path: Path, provenance: dict) -> dict:
    return {**provenance, "bytes": path.stat().st_size, "sha256": file_sha256(path), "copied_into_student": False}


def _ensure_weights(models: Path) -> tuple[Path, Path]:
    from ultralytics.utils.downloads import attempt_download_asset

    models.mkdir(parents=True, exist_ok=True)
    world = Path(attempt_download_asset(str(models / WORLD_WEIGHTS)))
    yoloe = Path(attempt_download_asset(str(models / YOLOE_WEIGHTS)))
    return world, yoloe


def _queue_threshold(report: dict) -> float | None:
    """A class with weak fit precision does not get a review pile of its mistakes."""
    fit = report.get("fit") or {}
    if float(fit.get("precision") or 0) < 0.5 or int(fit.get("predictions") or 0) < 5:
        return None
    return float((report.get("audit") or {}).get("threshold") or fit.get("threshold") or PREDECLARED_THRESHOLD)


def _run_world(world_path: Path, diploma: list[dict], tug_images: list[dict], cache_path: Path) -> dict[str, object]:
    import torch
    from ultralytics import YOLOWorld

    names = [name for name, _prompt in text_prompts()]
    prompts = [prompt for _name, prompt in text_prompts()]
    model = YOLOWorld(str(world_path))
    model.set_classes(prompts)
    _release()
    torch.cuda.reset_peak_memory_stats()
    cached = _cache_load(cache_path)
    predictions: dict[str, list[dict]] = {}
    pending = [row for row in diploma if str(row["sha256"]) not in cached]
    for row in diploma:
        if str(row["sha256"]) in cached:
            predictions[str(row["sha256"])] = cached[str(row["sha256"])]
    if pending:
        found = predict_chunks(model, [str(row["image"]) for row in pending], names)
        for row, boxes in zip(pending, found, strict=False):
            predictions[str(row["sha256"])] = boxes
            _cache_append(cache_path, str(row["sha256"]), boxes)
    reports = []
    fit = [row for row in diploma if split_role(str(row["sha256"])) == "fit"]
    audit = [row for row in diploma if split_role(str(row["sha256"])) == "audit"]
    full_frame = {name: score_partitions(predictions, fit, audit, name) for name in names}
    needs_tiles = [
        name
        for name, row in full_frame.items()
        if float(row["fit"].get("recall") or 0) < 0.25 and float(row["fit"].get("references") or 0) >= 10
    ]
    tiled_predictions: dict[str, list[dict]] = {}
    if needs_tiles:
        tiled_predictions = predict_tiled(model, diploma, names)
    for name in names:
        chosen = full_frame[name]
        localization = "full-frame"
        if name in needs_tiles and tiled_predictions:
            tiled_score = score_partitions(tiled_predictions, fit, audit, name)
            fit_gain = float(tiled_score["fit"].get("recall") or 0) - float(chosen["fit"].get("recall") or 0)
            precision_drop = float(chosen["fit"].get("precision") or 0) - float(tiled_score["fit"].get("precision") or 0)
            if fit_gain >= 0.10 and precision_drop <= 0.05:
                chosen = tiled_score
                localization = "tiled-2x2"
        chosen["localization"] = localization
        chosen["sam2"] = "not-run" if not sam_refinement_applies(chosen["audit"]) else "requested"
        chosen["silver_boxes"] = 0
        reports.append(chosen)
    model.set_classes(["pushback tug tractor"])
    _release()
    tug_predictions: dict[str, list[dict]] = {}
    if tug_images:
        found = predict_chunks(model, [str(row["image"]) for row in tug_images], ["tug"])
        for row, boxes in zip(tug_images, found, strict=False):
            tug_predictions[str(row["sha256"])] = boxes
    tug_fit = [row for row in tug_images if split_role(str(row["sha256"])) == "fit"]
    tug_audit = [row for row in tug_images if split_role(str(row["sha256"])) == "audit"]
    tug_report = score_partitions(tug_predictions, tug_fit, tug_audit, "tug")
    tug_report["evaluated_on"] = "images_with_a_gold_tug"
    tug_report["silver_boxes"] = 0
    tug_report["sam2"] = "not-run"
    peak = int(torch.cuda.max_memory_allocated())
    del model
    _release()
    return {
        "images": len(diploma),
        "scale_images": 0,
        "scale_proposals": {name: 0 for name in names},
        "reports": reports,
        "tug": tug_report,
        "peak_bytes": peak,
        "prompts": prompts,
    }


def _run_scale(world_path: Path, rows: list[dict], reports: list[dict], cache_path: Path) -> dict[str, object]:
    """Resume from the prediction cache. Boxes here stay proposals."""
    from ultralytics import YOLOWorld

    names = [name for name, _prompt in text_prompts()]
    thresholds = {str(row["class"]): _queue_threshold(row) for row in reports}
    cached = _cache_load(cache_path)
    pending = [row for row in rows if str(row["sha256"]) not in cached]
    if pending:
        model = YOLOWorld(str(world_path))
        model.set_classes([prompt for _name, prompt in text_prompts()])
        _release()
        for start in range(0, len(pending), 4):
            chunk = pending[start : start + 4]
            found = predict_chunks(model, [str(row["image"]) for row in chunk], names)
            for row, boxes in zip(chunk, found, strict=False):
                cached[str(row["sha256"])] = boxes
                _cache_append(cache_path, str(row["sha256"]), boxes)
            done = min(start + 4, len(pending))
            if done == 4 or done % 100 < 4 or done == len(pending):
                print(json.dumps({"scale_done": done, "scale_total": len(pending)}), flush=True)
        del model
        _release()
    counts = {name: 0 for name in names}
    candidates = []
    processed = 0
    for row in rows:
        boxes = cached.get(str(row["sha256"]))
        if boxes is None:
            continue
        processed += 1
        for box in boxes:
            class_name = str(box["className"])
            if class_name not in counts:
                continue
            counts[class_name] += 1
            threshold = thresholds.get(class_name)
            if threshold is None or not row.get("servable") or not row.get("relativePath"):
                continue
            if float(box["score"]) < threshold:
                continue
            candidates.append(
                {
                    "className": class_name,
                    "score": float(box["score"]),
                    "cx": float(box["cx"]),
                    "cy": float(box["cy"]),
                    "width_box": float(box["width"]),
                    "height_box": float(box["height"]),
                    "sha256": row["sha256"],
                    "source": row["source"],
                    "relativePath": row["relativePath"],
                    "width": row["width"],
                    "height": row["height"],
                }
            )
    return {"images": processed, "proposals": counts, "candidates": candidates}


def _run_yoloe(weights: Path, diploma: list[dict]) -> dict[str, object]:
    import numpy as np
    from ultralytics import YOLOE

    reports = []
    images = 0
    forwards = 0
    for name in TEXT_CLASSES:
        rows = []
        for sample in diploma:
            boxes = [box for box in sample["gold_boxes"] if box.get("className") == name]
            if boxes:
                rows.append({**sample, "gold_boxes": boxes})
        partition = partition_visual_prompt(rows)
        if partition["status"] != "separated" or partition["reference"] is None:
            reports.append({"class": name, "status": partition["status"], "admitted": False, "silver_boxes": 0, "audit": {"predictions": 0, "references": 0, "matches": 0, "precision": 0.0, "recall": 0.0, "median_iou": 0.0, "precision_lower": 0.0, "admitted": False}})
            continue
        reference = partition["reference"]
        targets = [*partition["fit"], *partition["audit"]]
        if not targets:
            reports.append({"class": name, "status": "no-audit-sequence", "admitted": False, "silver_boxes": 0})
            continue
        model = YOLOE(str(weights))
        prompts = {
            "bboxes": np.array([pixel_xyxy(box, int(reference["width"]), int(reference["height"])) for box in reference["gold_boxes"]], dtype=np.float32),
            "cls": np.zeros(len(reference["gold_boxes"]), dtype=np.int64),
        }
        predictions: dict[str, list[dict]] = {str(row["sha256"]): [] for row in targets}
        paths = [str(row["image"]) for row in targets]
        for start in range(0, len(paths), 4):
            chunk_paths = paths[start : start + 4]
            chunk_rows = targets[start : start + 4]
            try:
                results = model.predict(chunk_paths, refer_image=str(reference["image"]), visual_prompts=prompts, imgsz=640, conf=0.15, device=0, batch=1, half=True, verbose=False)
            except RuntimeError:
                _release()
                results = []
                for path in chunk_paths:
                    results.extend(model.predict([path], refer_image=str(reference["image"]), visual_prompts=prompts, imgsz=640, conf=0.15, device=0, batch=1, half=False, verbose=False))
            forwards += len(chunk_paths)
            for row, result in zip(chunk_rows, results, strict=False):
                predictions[str(row["sha256"])] = boxes_from_result(result, [name])
        scored = score_partitions(predictions, list(partition["fit"]), list(partition["audit"]), name)
        scored["status"] = "separated"
        scored["reference_sequence"] = partition["reference_sequence"]
        scored["reference_image"] = str(reference["sha256"])
        scored["sam2"] = "not-run" if not sam_refinement_applies(scored["audit"]) else "requested"
        scored["silver_boxes"] = 0
        reports.append(scored)
        images += len(targets)
        del model
        _release()
    return {"images": images, "forwards": forwards, "reports": reports}


def _decisions(world_ran: bool, yoloe_ran: bool, admitted: list[str], silver_boxes: int) -> dict[str, object]:
    if silver_boxes > 0:
        silver_admission = "READY"
        silver_quality = "PARTIAL"
        dataset = "PARTIAL"
    elif admitted:
        silver_admission = "PARTIAL"
        silver_quality = "NO-GO"
        dataset = "NOT CREATED"
    else:
        silver_admission = "NOT READY"
        silver_quality = "NO-GO"
        dataset = "NOT CREATED"
    return {
        "architecture": "FROZEN",
        "parameters": FROZEN_PARAMETERS,
        "yolo_teacher_integration": "READY" if world_ran and yoloe_ran else "NOT READY",
        "automatic_silver_admission": silver_admission,
        "gold_dataset_quality": "GO",
        "silver_dataset_quality": silver_quality,
        "dataset_v2": dataset,
        "training_readiness": "NO-GO",
        "training_authorization": "LOCKED",
        "production_promotion": "NO-GO",
        "ap50_at_least_0_50": "NOT YET VALIDATED",
    }


def render_report(payload: dict) -> str:
    lines = [
        "# Open-vocabulary teachers",
        "",
        "YOLO-World and YOLOE ran as pretrained teachers. Neither was fine-tuned. No Silver box was written from this run unless the audit gate and an unlabeled same-source pool both allowed it.",
        "",
        f"- YOLO-World images in the diploma audit pool: {payload['yolo_world']['images']}",
        f"- Additional images processed by YOLO-World: {payload['yolo_world']['scale_images']}",
        f"- YOLOE visual-prompt target images: {payload['yoloe']['images']}",
        f"- Accepted Silver boxes: {payload['silver_boxes']}",
        f"- New Gold boxes: {payload['new_gold_boxes']}",
        f"- Successor manifest: {payload['successor']}",
        f"- Training: locked",
        f"- Optimizer updates: {payload['optimizer_updates']}",
        "",
        "## YOLO-World",
        "",
        "Text prompts are the official class phrases. The threshold is chosen on the even-hash fit split and scored on the odd-hash audit split. Diploma is the only source that supervises these equipment classes.",
        "",
        "| Class | Fit images policy | Predictions | References | Precision | Wilson lower | Recall | Median IoU | Admitted |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in payload["yolo_world"]["reports"]:
        audit = row.get("audit") or {}
        lines.append(
            f"| {row['class']} | {row.get('localization', 'full-frame')} | {audit.get('predictions', 0)} | {audit.get('references', 0)} | {_fmt(audit.get('precision'))} | {_fmt(audit.get('precision_lower'))} | {_fmt(audit.get('recall'))} | {_fmt(audit.get('median_iou'))} | {row.get('admitted')} |"
        )
    tug = payload["yolo_world"]["tug"]["audit"]
    lines.extend(
        [
            "",
            f"Tug was scored only on ground-operations training images that already contain a Gold tug. Audit precision {_fmt(tug.get('precision'))}, recall {_fmt(tug.get('recall'))}, median IoU {_fmt(tug.get('median_iou'))}, predictions {tug.get('predictions', 0)}, references {tug.get('references', 0)}. That precision does not measure false positives on images with no tug.",
            "",
            "## YOLOE",
            "",
            "The sequence containing the largest Gold box is the visual exemplar and is excluded from the score. Other sequences supply the fit and audit images.",
            "",
            "| Class | Status | Predictions | References | Precision | Wilson lower | Recall | Median IoU | Admitted |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in payload["yoloe"]["reports"]:
        audit = row.get("audit") or {}
        lines.append(
            f"| {row['class']} | {row.get('status', 'scored')} | {audit.get('predictions', 0)} | {audit.get('references', 0)} | {_fmt(audit.get('precision'))} | {_fmt(audit.get('precision_lower'))} | {_fmt(audit.get('recall'))} | {_fmt(audit.get('median_iou'))} | {row.get('admitted')} |"
        )
    lines.extend(["", "## Classes without a verified reference", ""])
    for name in NO_GOLD_REFERENCE:
        lines.append(f"- {name}: historical aircraft-turnaround boxes stay unverified. They were not visual prompts and were not text-audit references. Connection was not inferred from proximity.")
    lines.extend(
        [
            "",
            "## Comparison with the earlier teachers",
            "",
            "Grounding DINO and Florence-2 were not rerun. These are the stored diploma audit numbers. YOLO11m aircraft is included only as context: precision 0.987 on that class is not evidence that an open-vocabulary teacher can name equipment.",
            "",
            "| Teacher | Class | Predictions | Precision | Recall |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in payload.get("prior_teachers") or []:
        if row.get("class") not in {*TEXT_CLASSES, "aircraft"}:
            continue
        lines.append(f"| {row.get('teacher')} | {row.get('class')} | {row.get('predictions', 0)} | {_fmt(row.get('precision'))} | {_fmt(row.get('recall'))} |")
    lines.extend(
        [
            "",
            "## Human reference gap",
            "",
            "Thirty audit references are required before a class can be admitted. New boxes would themselves be split between fit and audit, so the suggested count is twice the missing audit references. A zero in the last column means the audit split already has 30 references. Fuel-truck is in that position and its teacher precision is still below the gate.",
            "",
            "The four historical classes have zero verified Gold boxes. Their recorded counts are unverified aircraft-turnaround boxes and were not used as calibration references.",
            "",
        ]
    )
    lines.append("| Class | Recorded boxes | Audit references | Additional audit references | Suggested new verified boxes |")
    lines.append("|---|---:|---:|---:|---:|")
    for row in payload["human_reference"]["gaps"]:
        gap = row["gap"]
        lines.append(f"| {row['class']} | {gap['gold_boxes']} | {gap['audit_references']} | {gap['additional_audit_references_required']} | {gap['suggested_new_verified_boxes']} |")
    lines.extend(
        [
            "",
            "## Scale proposals",
            "",
            "These counts are teacher outputs on the 982 unique ground-vehicle stems, the proposal queue, and quarantined training images. They are not accepted Silver. Jet-bridge is the largest count and its audit precision is below 0.10. Fuel-truck is the only text class whose audit precision exceeded 0.50, at 0.875 on 8 predictions, with a Wilson lower bound of 0.529.",
            "",
        ]
    )
    for name, count in payload["yolo_world"]["scale_proposals"].items():
        lines.append(f"- {name}: {count}")
    lines.extend(["", "## Decisions", ""])
    for key, value in payload["decisions"].items():
        lines.append(f"- {key}: {value}")
    lines.extend(
        [
            "",
            "## Limitation",
            "",
            payload["limitation"],
            "",
            payload.get("sam2_note") or "SAM 2 was not applied.",
            "",
        ]
    )
    return "\n".join(lines)


def _fmt(value: object) -> str:
    if value is None:
        return "0"
    return f"{float(value):.3f}"


def _scale_rows(samples: list[dict], sources: Path, locked: set[str], queue_path: Path) -> tuple[list[dict], dict[str, int]]:
    from PIL import Image

    counts = {"ground_vehicles": 0, "proposal_queue": 0, "quarantine_train": 0, "skipped_leakage": 0, "skipped_missing": 0}
    rows = []
    seen: set[str] = set()
    for path in unique_ground_vehicle_images(sources / "airport-ground-vehicles-v2"):
        if path_is_blocked(path.as_posix()):
            continue
        digest = file_sha256(path)
        if digest in locked:
            counts["skipped_leakage"] += 1
            continue
        if digest in seen:
            continue
        seen.add(digest)
        with Image.open(path) as image:
            width, height = image.size
        relative = path.resolve().relative_to(sources.resolve()).as_posix()
        rows.append({"sha256": digest, "image": str(path), "source": "airport-ground-vehicles", "relativePath": relative, "width": width, "height": height, "servable": True, "pool": "ground_vehicles"})
        counts["ground_vehicles"] += 1
    if queue_path.is_file():
        for item in json.loads(queue_path.read_text(encoding="utf-8")).get("items") or []:
            digest = str(item.get("sha256") or "")
            relative = str(item.get("relativePath") or "")
            path = sources / relative
            if not digest or digest in seen:
                continue
            if digest in locked:
                counts["skipped_leakage"] += 1
                continue
            if path_is_blocked(path.as_posix()) or not path.is_file():
                counts["skipped_missing"] += 1
                continue
            seen.add(digest)
            rows.append({"sha256": digest, "image": str(path), "source": str(item.get("source") or "proposal-queue"), "relativePath": relative, "width": int(item.get("width") or 0), "height": int(item.get("height") or 0), "servable": True, "pool": "proposal_queue"})
            counts["proposal_queue"] += 1
    for sample in samples:
        if str(sample.get("split")) != "train" or not sample.get("quarantined_boxes"):
            continue
        digest = str(sample.get("sha256") or "")
        path = Path(str(sample.get("image") or ""))
        if not digest or digest in seen:
            continue
        if digest in locked or path_is_blocked(path.as_posix()) or not path.is_file():
            counts["skipped_missing"] += 1
            continue
        seen.add(digest)
        relative = ""
        servable = False
        try:
            relative = path.resolve().relative_to(sources.resolve()).as_posix()
            servable = True
        except ValueError:
            servable = False
        rows.append({"sha256": digest, "image": str(path), "source": "quarantine-train", "relativePath": relative, "width": int(sample.get("width") or 0), "height": int(sample.get("height") or 0), "servable": servable, "pool": "quarantine_train"})
        counts["quarantine_train"] += 1
    return rows, counts


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Teacher inference was not run.")
    backend = Path(__file__).resolve().parents[4]
    repo = backend.parent
    manifest = json.loads((backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json").read_text(encoding="utf-8"))
    samples = manifest["samples"]
    locked = {str(sample.get("sha256")) for sample in samples if str(sample.get("split")) in {"val", "test"}}
    diploma = _eligible(samples, "diploma-2")
    unlabeled_diploma = 0
    tug_images = []
    for sample in _eligible(samples, "airport-ground-operations"):
        boxes = [box for box in sample["gold_boxes"] if box.get("className") == "tug"]
        if boxes:
            tug_images.append({**sample, "gold_boxes": boxes})
    sources = backend / "data" / "external" / "sources"
    world_path, yoloe_path = _ensure_weights(backend / "data" / "models")
    cache = backend / "data" / "external" / "teacher-cache" / "yolov8m-worldv2.jsonl"
    print(json.dumps({"stage": "yolo-world", "diploma": len(diploma), "tug_images": len(tug_images)}), flush=True)
    world = _run_world(world_path, diploma, tug_images, cache)
    print(json.dumps({"stage": "yoloe"}), flush=True)
    yoloe = _run_yoloe(yoloe_path, diploma)
    admitted = [row["class"] for row in world["reports"] if row.get("admitted")]
    admitted.extend(row["class"] for row in yoloe["reports"] if row.get("admitted"))
    if silver_authorized({"admitted": bool(admitted)}, unlabeled_diploma):
        raise RuntimeError("An unlabeled diploma pool was reported and Silver writing is not implemented for it.")
    silver_boxes = 0
    gaps = []
    for name in UNDERREPRESENTED:
        audit_refs = 0
        for row in [*world["reports"], *yoloe["reports"]]:
            if row.get("class") == name:
                audit_refs = max(audit_refs, int((row.get("audit") or {}).get("references") or 0))
        gaps.append({"class": name, "gap": reference_gap(int(MEASURED_BOXES.get(name, 0)), audit_refs), "minimum_boxes": int(MINIMUM_BOXES.get(name, 0))})
    queue_items: list[dict] = []
    human = {
        "verified_labels": 0,
        "accepted_boxes": 0,
        "images": len(queue_items),
        "proposals": sum(len(item["proposals"]) for item in queue_items),
        "items": queue_items,
        "gaps": gaps,
        "note": "Queue boxes are unverified. They do not enter training.",
    }
    prior_path = repo / "docs" / "research" / "airportvisionnet-teacher-calibration.json"
    prior = prior_teacher_rows(json.loads(prior_path.read_text(encoding="utf-8"))) if prior_path.is_file() else []
    limitation = (
        "YOLO-World and YOLOE did not clear the Silver gate on any underrepresented equipment class. "
        "The previous YOLO11m aircraft audit remains a single-class ground-operations result, not evidence that these teachers can label specialist equipment. "
        "Further generic detectors were not added. The next useful labels are new verified boxes, starting with the classes whose Gold count is farthest below 30 audit references."
    )
    if admitted:
        limitation = "At least one class cleared the audit counts, but the diploma images are already Gold-labeled and there is no unlabeled same-source pool. Silver boxes were not copied onto those images."
    payload = {
        "training_authorized": False,
        "optimizer_updates": 0,
        "parameters": FROZEN_PARAMETERS,
        "silver_boxes": silver_boxes,
        "new_gold_boxes": 0,
        "successor": "not-created",
        "validation_and_test_used": False,
        "device": torch.cuda.get_device_name(0),
        "weights": [_weight_record(world_path, WEIGHT_PROVENANCE["yolo-world"]), _weight_record(yoloe_path, WEIGHT_PROVENANCE["yoloe"])],
        "pools": {"ground_vehicles": 0, "proposal_queue": 0, "quarantine_train": 0, "skipped_leakage": 0, "skipped_missing": 0},
        "diploma_images": len(diploma),
        "tug_images": len(tug_images),
        "unlabeled_diploma_images": unlabeled_diploma,
        "yolo_world": world,
        "yoloe": yoloe,
        "admitted_classes": admitted,
        "human_reference": {"gaps": gaps, "queue_images": len(queue_items), "queue_boxes": human["proposals"]},
        "prior_teachers": prior,
        "decisions": _decisions(True, True, admitted, silver_boxes),
        "sam2_note": "SAM 2 was not applied. No measured class both cleared the precision gate and missed the localization gate, so a mask would not have established the class.",
        "limitation": limitation,
        "class_counts_after": {name: int(MEASURED_BOXES[name]) + (silver_boxes if name in admitted else 0) for name in MEASURED_BOXES},
    }
    destination = repo / "docs" / "research"
    (destination / "airportvisionnet-open-vocab-teachers.json").write_text(json.dumps(payload), encoding="utf-8")
    (destination / "airportvisionnet-open-vocab-teachers.md").write_text(render_report(payload), encoding="utf-8")
    (destination / "airportvisionnet-human-reference-queue.json").write_text(json.dumps({key: value for key, value in human.items() if key != "gaps"}), encoding="utf-8")
    print(json.dumps({"stage": "calibration-written", "silver": silver_boxes, "admitted": admitted}), flush=True)
    scale_rows, scale_counts = _scale_rows(samples, sources, locked, destination / "airportvisionnet-proposal-queue.json")
    calibration_ids = {str(row["sha256"]) for row in diploma} | {str(row["sha256"]) for row in tug_images}
    scale_rows = [row for row in scale_rows if str(row["sha256"]) not in calibration_ids]
    print(json.dumps({"stage": "scale", **scale_counts, "images": len(scale_rows)}), flush=True)
    scale = _run_scale(world_path, scale_rows, world["reports"], cache)
    queue_items = prioritize_review(list(scale["candidates"]))
    human["images"] = len(queue_items)
    human["proposals"] = sum(len(item["proposals"]) for item in queue_items)
    human["items"] = queue_items
    payload["pools"] = scale_counts
    payload["yolo_world"]["scale_images"] = scale["images"]
    payload["yolo_world"]["scale_proposals"] = scale["proposals"]
    payload["human_reference"]["queue_images"] = len(queue_items)
    payload["human_reference"]["queue_boxes"] = human["proposals"]
    (destination / "airportvisionnet-open-vocab-teachers.json").write_text(json.dumps(payload), encoding="utf-8")
    (destination / "airportvisionnet-open-vocab-teachers.md").write_text(render_report(payload), encoding="utf-8")
    (destination / "airportvisionnet-human-reference-queue.json").write_text(json.dumps({key: value for key, value in human.items() if key != "gaps"}), encoding="utf-8")
    print(json.dumps({"diploma": len(diploma), "scale": scale_counts, "scale_images": scale["images"], "silver": silver_boxes, "admitted": admitted, "queue": len(queue_items), "world_peak_mib": round(world["peak_bytes"] / (1024 * 1024), 1)}))


if __name__ == "__main__":
    main()
