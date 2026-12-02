"""Reconcile airport-unified-v1.0.0 and measure polygon supervision.

This does not rewrite v1.0.0 and does not approve a person mapping.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from app.research.airportvisionnet.vocabulary import CANONICAL_TO_SEGMENTATION, SEGMENTATION_CLASSES
from app.research.unified import IGNORE_INDEX, ONTOLOGY_VERSION, SUPERVISION_RELEASE, UNIFIED_RELEASE
from app.research.unified.airport_v1 import ground_sequence
from app.research.unified.masks import coco_shapes, semantic_mask
from app.research.unified.ontology import HIERARCHY_PROPOSALS

_ROOT = Path(__file__).resolve().parents[3]


def stem_of(file_name: str) -> str:
    return Path(file_name).name.split(".rf.")[0]


def representative_name(names: list[str]) -> str:
    return min(names)


def reconcile(manifest_path: Path, ground_root: Path, diploma_root: Path) -> dict[str, object]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    samples = manifest["samples"]
    by_split = Counter(sample["split"] for sample in samples)
    detection = [sample for sample in samples if sample.get("detection_supervision") == "available"]
    detection_splits = Counter(sample["split"] for sample in detection)
    absent = [sample for sample in samples if sample.get("detection_supervision") != "available"]
    absent_reasons = Counter(_absent_reason(sample) for sample in absent)
    stems: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    for sample in samples:
        stems[(str(sample["source"]), stem_of(str(sample["image"])))].append((Path(str(sample["image"])).name, str(sample["split"])))
    pair_splits = Counter()
    crossing = []
    representatives = Counter()
    held_mates = Counter()
    for (source, _stem), rows in stems.items():
        pair_splits[f"{source}:{len(rows)}"] += 1
        splits = {split for _name, split in rows}
        if len(splits) > 1:
            crossing.append({"source": source, "splits": sorted(splits)})
        representative = representative_name([name for name, _split in rows])
        for name, split in rows:
            if name == representative:
                representatives[split] += 1
            else:
                held_mates[split] += 1
    ground_sequences = Counter(
        ground_sequence(Path(sample["image"]).name)
        for sample in samples
        if sample["source"] == "airport-ground-operations"
    )
    person = _box_report(samples, "person", quarantined=True)
    worker = _box_report(samples, "worker", quarantined=False)
    polygons = _polygon_report(ground_root)
    diploma_geometry = _diploma_geometry(diploma_root)
    return {
        "datasetVersion": SUPERVISION_RELEASE,
        "builtFrom": UNIFIED_RELEASE,
        "ontologyVersion": ONTOLOGY_VERSION,
        "files": len(samples),
        "uniqueHashes": manifest["counts"]["uniqueHashes"],
        "allSplits": dict(by_split),
        "detectionEligible": {
            "train": detection_splits["train"],
            "val": detection_splits["val"],
            "test": detection_splits["test"],
            "total": len(detection),
        },
        "excludedFromDetection": {
            "images": len(absent),
            "reasons": dict(absent_reasons),
            "bySource": dict(Counter(sample["source"] for sample in absent)),
        },
        "sourceStems": dict(pair_splits),
        "stemsCrossingSplits": crossing,
        "evaluationPairMatesHeldOutOfMetrics": dict(held_mates),
        "evaluationRepresentatives": dict(representatives),
        "groundSequenceFiles": dict(ground_sequences),
        "worker": worker,
        "quarantinedPerson": person,
        "diplomaPersonGeometry": diploma_geometry,
        "polygons": polygons,
        "hierarchy": list(HIERARCHY_PROPOSALS),
        "avssIncluded": False,
        "semanticBackgroundAssumed": False,
    }


def _absent_reason(sample: dict) -> str:
    quarantined = sample.get("quarantined_boxes") or []
    if quarantined and not sample.get("detection_boxes"):
        labels = sorted({str(box.get("sourceLabel")) for box in quarantined})
        return "only-quarantined:" + ",".join(labels)
    if sample.get("instance_polygons"):
        return "polygons-without-verified-box"
    return "no-annotation"


def _box_report(samples: list[dict], label: str, *, quarantined: bool) -> dict[str, object]:
    areas = []
    crowded = 0
    images = 0
    by_source = Counter()
    for sample in samples:
        boxes = sample["quarantined_boxes"] if quarantined else (sample.get("detection_boxes") or [])
        selected = [box for box in boxes if str(box.get("className") or box.get("sourceLabel")).casefold() == label]
        if not selected:
            continue
        images += 1
        by_source[str(sample["source"])] += len(selected)
        pixel_boxes = []
        for box in selected:
            width = float(box["width"]) * int(sample["width"])
            height = float(box["height"]) * int(sample["height"])
            area = width * height
            areas.append(area)
            pixel_boxes.append((float(box["cx"]), float(box["cy"]), float(box["width"]), float(box["height"])))
        if _crowded(pixel_boxes):
            crowded += 1
    ordered = sorted(areas)
    return {
        "boxes": len(areas),
        "images": images,
        "bySource": dict(by_source),
        "pixelArea": _area_summary(ordered),
        "imagesWithOverlappingBoxes": crowded,
        "occlusionLabeled": False,
    }


def _area_summary(areas: list[float]) -> dict[str, object]:
    if not areas:
        return {"min": None, "median": None, "max": None, "below32sq": 0, "below96sq": 0, "large": 0}
    return {
        "min": areas[0],
        "median": areas[len(areas) // 2],
        "max": areas[-1],
        "below32sq": sum(1 for area in areas if area < 32 * 32),
        "below96sq": sum(1 for area in areas if 32 * 32 <= area < 96 * 96),
        "large": sum(1 for area in areas if area >= 96 * 96),
    }


def _crowded(boxes: list[tuple[float, float, float, float]]) -> bool:
    for left in range(len(boxes)):
        for right in range(left + 1, len(boxes)):
            if _iou(boxes[left], boxes[right]) > 0.1:
                return True
    return False


def _iou(left: tuple[float, float, float, float], right: tuple[float, float, float, float]) -> float:
    def edges(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        cx, cy, width, height = box
        return cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2

    a1, b1, a2, b2 = edges(left)
    c1, d1, c2, d2 = edges(right)
    intersection = max(0.0, min(a2, c2) - max(a1, c1)) * max(0.0, min(b2, d2) - max(b1, d1))
    union = left[2] * left[3] + right[2] * right[3] - intersection
    return intersection / union if union else 0.0


def _polygon_report(ground_root: Path) -> dict[str, object]:
    aliases = {name: class_id for class_id, name in SEGMENTATION_CLASSES}
    totals = Counter()
    class_pixels = Counter()
    images = 0
    eligible = 0
    for split in ("train", "valid", "test"):
        payload = json.loads((ground_root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
        grouped: dict[int, list[dict]] = defaultdict(list)
        for annotation in payload["annotations"]:
            grouped[int(annotation["image_id"])].append(annotation)
        for record in payload["images"]:
            shapes, preparation = coco_shapes(grouped.get(int(record["id"]), []), categories, "airport-ground-operations")
            totals["box-only"] += preparation["box-only"]
            result = semantic_mask(int(record["width"]), int(record["height"]), shapes, aliases)
            totals["painted"] += result.painted_polygons
            totals["invalid"] += result.invalid_polygons
            totals["unmapped-polygons"] += result.unmapped_polygons
            totals["overlap-pixels"] += result.overlap_pixels
            values, counts = np.unique(result.mask, return_counts=True)
            supervised = 0
            for value, count in zip(values, counts, strict=True):
                if int(value) == IGNORE_INDEX:
                    totals["ignored-pixels"] += int(count)
                else:
                    class_pixels[int(value)] += int(count)
                    supervised += int(count)
            totals["supervised-pixels"] += supervised
            images += 1
            if supervised:
                eligible += 1
    names = {class_id: name for class_id, name in SEGMENTATION_CLASSES}
    return {
        "images": images,
        "segmentationEligibleImages": eligible,
        "counts": dict(totals),
        "classPixels": {names.get(class_id, str(class_id)): int(count) for class_id, count in class_pixels.items()},
        "compactClassIds": {name: CANONICAL_TO_SEGMENTATION[class_id] for class_id, name in SEGMENTATION_CLASSES},
        "ignoreIndex": IGNORE_INDEX,
        "backgroundPixels": 0,
    }


def _diploma_geometry(diploma_root: Path) -> dict[str, int]:
    valid = 0
    invalid = 0
    for split in ("train", "valid", "test"):
        payload = json.loads((diploma_root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
        width = {int(item["id"]): int(item["width"]) for item in payload["images"]}
        height = {int(item["id"]): int(item["height"]) for item in payload["images"]}
        for annotation in payload["annotations"]:
            if categories.get(int(annotation["category_id"]), "").casefold() != "person":
                continue
            box = annotation["bbox"]
            image_id = int(annotation["image_id"])
            if len(box) == 4 and box[2] > 0 and box[3] > 0 and box[0] < width[image_id] and box[1] < height[image_id]:
                valid += 1
            else:
                invalid += 1
    return {"validBoxes": valid, "invalidBoxes": invalid, "quarantineReason": "coverage-not-documented"}


def write_contact_sheet(manifest_path: Path, destination: Path) -> list[str]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=True)
    wanted = {
        "worker": ("detection_boxes", "worker"),
        "person": ("quarantined_boxes", "person"),
        "safety-vest": ("detection_boxes", "safety-vest"),
        "ground-support-equipment": ("quarantined_boxes", "ground support equipment"),
    }
    written = []
    tiles = []
    for name, (field, label) in wanted.items():
        crop = _first_crop(manifest["samples"], field, label)
        if crop is None:
            continue
        sheet = destination / f"{name}.jpg"
        cv2.imwrite(str(sheet), crop)
        written.append(name)
        tiles.append(cv2.resize(crop, (160, 120)))
    if tiles:
        cv2.imwrite(str(destination / "review-contact-sheet.jpg"), cv2.hconcat(tiles))
    return written


def _first_crop(samples: list[dict], field: str, label: str) -> np.ndarray | None:
    ranked = []
    for sample in samples:
        if sample.get("split") != "train":
            continue
        for box in sample.get(field) or []:
            observed = str(box.get("className") or box.get("sourceLabel")).casefold()
            if observed == label.casefold():
                area = float(box["width"]) * float(box["height"])
                ranked.append((area, sample, box))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    chosen = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    crops = []
    for _area, sample, box in chosen:
        image = _decode(Path(sample["image"]))
        if image is None:
            continue
        height, width = image.shape[:2]
        cx = float(box["cx"]) * width
        cy = float(box["cy"]) * height
        box_width = float(box["width"]) * width
        box_height = float(box["height"]) * height
        left = max(0, int(cx - box_width / 2))
        top = max(0, int(cy - box_height / 2))
        crop = image[top : top + max(1, int(box_height)), left : left + max(1, int(box_width))]
        if crop.size:
            crops.append(cv2.resize(crop, (160, 120)))
    return cv2.hconcat(crops) if crops else None


def _decode(path: Path) -> np.ndarray | None:
    buffer = np.fromfile(path, dtype=np.uint8)
    if buffer.size == 0:
        return None
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def main() -> None:
    manifest_path = _ROOT / "data" / "external" / "unified" / UNIFIED_RELEASE / "manifest.json"
    ground_root = _ROOT / "data" / "external" / "sources" / "airport-ground-operations"
    diploma_root = _ROOT / "data" / "external" / "sources" / "diploma-2"
    report = reconcile(manifest_path, ground_root, diploma_root)
    destination = _ROOT / "data" / "external" / "unified" / SUPERVISION_RELEASE
    destination.mkdir(parents=True, exist_ok=True)
    report["contactSheet"] = write_contact_sheet(manifest_path, destination / "previews")
    (destination / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    review = {
        "status": "pending-operator",
        "questions": [
            {
                "id": "worker-as-airport-worker",
                "proposal": "person/airport-worker",
                "source": "airport-ground-operations",
                "raw": "worker",
                "decision": None,
                "reason": "Geometry can be measured. The label does not say every visible person was boxed, and a worker is not automatically every person.",
            },
            {
                "id": "diploma-person-coverage",
                "proposal": "use-as-positive-person-only",
                "source": "diploma-2",
                "raw": "person",
                "decision": None,
                "reason": report["diplomaPersonGeometry"]["quarantineReason"],
                "validBoxes": report["diplomaPersonGeometry"]["validBoxes"],
                "invalidBoxes": report["diplomaPersonGeometry"]["invalidBoxes"],
            },
            {
                "id": "ground-support-equipment",
                "proposal": "keep-quarantined",
                "source": "airport-ground-operations",
                "raw": "ground support equipment",
                "decision": None,
                "reason": "No subclass is visible from the label alone. A parent class is not trained.",
            },
        ],
    }
    docs = _ROOT.parent / "docs" / "research"
    (docs / "operator-review-airport-unified-v1.1.json").write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8")
    (docs / "airport-unified-v1.1.0-summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("files", "detectionEligible", "excludedFromDetection", "polygons", "worker", "quarantinedPerson")}, indent=2))


if __name__ == "__main__":
    main()
