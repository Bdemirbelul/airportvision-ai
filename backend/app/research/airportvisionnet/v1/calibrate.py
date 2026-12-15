"""Measure teachers against Gold training boxes. This module does not train.

Validation and test rows are ignored. A passing audit admits no boxes by itself:
unmatched predictions on an already labeled image are the false positives.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from app.research.airportvisionnet.v1.gold_silver import admit, match_counts, official_from_coco, split_role, tier_for_box

YOLO_WEIGHTS = "yolo11m.pt"
THRESHOLDS = (0.25, 0.35, 0.5, 0.65, 0.8)


def gold_inventory(samples: list[dict]) -> dict[str, object]:
    gold: dict[str, int] = defaultdict(int)
    historical: dict[str, int] = defaultdict(int)
    images = 0
    for sample in samples:
        if str(sample.get("split")) != "train" or sample.get("detection_supervision") != "available":
            continue
        images += 1
        source = str(sample.get("source") or "")
        for box in sample.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            if tier_for_box(source, str(box.get("verification") or "")) == "gold":
                gold[name] += 1
            else:
                historical[name] += 1
    return {"training_images": images, "gold": dict(gold), "historical_unverified": dict(historical)}


def _grouped(samples: list[dict], *, source: str, class_name: str | None = None) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {"fit": [], "audit": []}
    for sample in samples:
        if str(sample.get("split")) != "train" or str(sample.get("source")) != source:
            continue
        if sample.get("detection_supervision") != "available":
            continue
        digest = str(sample.get("sha256") or "")
        if not digest:
            continue
        boxes = [
            box
            for box in sample.get("detection_boxes") or []
            if tier_for_box(source, str(box.get("verification") or "")) == "gold"
            and (class_name is None or box.get("className") == class_name)
        ]
        if class_name is not None and not boxes:
            continue
        grouped[split_role(digest)].append({**sample, "gold_boxes": boxes})
    return grouped


def choose_threshold(fit_predictions: dict[str, list[dict]], fit_samples: list[dict], class_name: str) -> dict[str, object]:
    rows = []
    for threshold in THRESHOLDS:
        predictions = [
            box
            for sample in fit_samples
            for box in fit_predictions.get(str(sample["sha256"]), [])
            if float(box.get("score") or 0) >= threshold and box.get("className") == class_name
        ]
        references = [box for sample in fit_samples for box in sample["gold_boxes"] if box.get("className") == class_name]
        rows.append({"threshold": threshold, **match_counts(predictions, references)})
    qualifying = [row for row in rows if row["precision"] >= 0.95 and row["predictions"] >= 20]
    if qualifying:
        return max(qualifying, key=lambda row: row["recall"])
    return max(rows, key=lambda row: (row["precision"], row["recall"]))


def audit_at(predictions: dict[str, list[dict]], samples: list[dict], class_name: str, threshold: float) -> dict[str, object]:
    kept_predictions: list[dict] = []
    references: list[dict] = []
    for sample in samples:
        kept_predictions.extend(box for box in predictions.get(str(sample["sha256"]), []) if float(box.get("score") or 0) >= threshold and box.get("className") == class_name)
        references.extend(box for box in sample["gold_boxes"] if box.get("className") == class_name)
    metrics = match_counts(kept_predictions, references)
    return {**metrics, "threshold": threshold, "admitted": admit(metrics), "class": class_name}


def yolo_aircraft(samples: list[dict], weights: Path, *, limit: int = 160) -> dict[str, object]:
    """COCO airplane scored only against Gold aircraft on ground-operations training images."""
    from ultralytics import YOLO

    grouped = _grouped(samples, source="airport-ground-operations", class_name="aircraft")
    chosen = {role: [row for row in rows if Path(str(row.get("image") or "")).is_file()][: limit // 2] for role, rows in grouped.items()}
    model = YOLO(str(weights))
    names = {int(key): str(value) for key, value in dict(model.names).items()}
    airplane_ids = [index for index, name in names.items() if official_from_coco(name) == "aircraft"]
    predictions: dict[str, list[dict]] = {}
    paths = [row["image"] for rows in chosen.values() for row in rows]
    results = []
    for start in range(0, len(paths), 4):
        results.extend(model.predict(paths[start : start + 4], imgsz=640, conf=0.15, device=0, batch=1, verbose=False, classes=airplane_ids or None))
    for row, result in zip([item for rows in chosen.values() for item in rows], results, strict=False):
        width = float(row.get("width") or 1)
        height = float(row.get("height") or 1)
        boxes = []
        if result.boxes is not None:
            for xyxy, score, cls in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist(), strict=False):
                name = official_from_coco(names.get(int(cls), ""))
                if name != "aircraft":
                    continue
                x0, y0, x1, y1 = xyxy
                boxes.append(
                    {
                        "className": "aircraft",
                        "score": float(score),
                        "cx": ((x0 + x1) / 2) / width,
                        "cy": ((y0 + y1) / 2) / height,
                        "width": (x1 - x0) / width,
                        "height": (y1 - y0) / height,
                    }
                )
        predictions[str(row["sha256"])] = boxes
    fit = choose_threshold(predictions, chosen["fit"], "aircraft")
    threshold = float(fit["threshold"] or 0.5)
    audited = audit_at(predictions, chosen["audit"], "aircraft", threshold)
    return {
        "teacher": "yolo11m",
        "weights": YOLO_WEIGHTS,
        "source": "airport-ground-operations",
        "mapped_from": "airplane",
        "fit_images": len(chosen["fit"]),
        "audit_images": len(chosen["audit"]),
        "fit": fit,
        "audit": audited,
        "silver_boxes": 0,
    }


def open_vocab(samples: list[dict]) -> dict[str, object]:
    """Score Grounding DINO and Florence-2 on diploma training images only."""
    import torch

    from app.research.airportvisionnet.v1.assist import detect_florence, detect_grounding_dino

    grouped = _grouped(samples, source="diploma-2")
    rows = [*grouped["fit"], *grouped["audit"]]
    paths = [Path(str(row["image"])) for row in rows]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    by_sha = {str(row["sha256"]): Path(str(row["image"])).as_posix() for row in rows}
    dino = detect_grounding_dino(paths, device)
    florence = detect_florence(paths, device)
    classes = sorted({str(box.get("className")) for row in rows for box in row["gold_boxes"]})
    reports = []
    for teacher, found in (("grounding-dino-tiny", dino), ("florence-2-base", florence)):
        predictions: dict[str, list[dict]] = {}
        for digest, key in by_sha.items():
            predictions[digest] = list(found.get(key, []))
        for class_name in classes:
            fit = choose_threshold(predictions, grouped["fit"], class_name)
            threshold = float(fit["threshold"] or 0.5)
            audited = audit_at(predictions, grouped["audit"], class_name, threshold)
            reports.append({"teacher": teacher, "source": "diploma-2", "class": class_name, "fit": fit, "audit": audited, "silver_boxes": 0})
    return {"images": len(rows), "reports": reports}


def main() -> None:
    backend = Path(__file__).resolve().parents[4]
    repo = backend.parent
    manifest = json.loads((backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json").read_text(encoding="utf-8"))
    samples = manifest["samples"]
    inventory = gold_inventory(samples)
    yolo = yolo_aircraft(samples, backend / "data" / "models" / YOLO_WEIGHTS)
    vocab = open_vocab(samples)
    admitted = [yolo["audit"]] + [row["audit"] for row in vocab["reports"]]
    payload = {
        "gold_training_images": inventory["training_images"],
        "gold_boxes": inventory["gold"],
        "historical_unverified_boxes": inventory["historical_unverified"],
        "silver_boxes": 0,
        "admitted_classes": [row["class"] for row in admitted if row.get("admitted")],
        "yolo11m": yolo,
        "open_vocabulary": vocab,
        "policy": {
            "min_audit_predictions": 50,
            "min_audit_references": 30,
            "min_precision": 0.95,
            "min_precision_lower": 0.90,
            "min_median_iou": 0.80,
            "validation_and_test_used": False,
            "training_authorized": False,
        },
    }
    destination = repo / "docs" / "research" / "airportvisionnet-teacher-calibration.json"
    destination.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({"silver": 0, "admitted": payload["admitted_classes"], "yolo_audit_precision": yolo["audit"]["precision"], "yolo_audit_n": yolo["audit"]["predictions"]}))


if __name__ == "__main__":
    main()
