"""Build airport-unified-v1.0.0 from the local COCO exports and the turnaround set.

Ambiguous labels are counted and omitted from training boxes. Instance polygons
are recorded and are not painted into a semantic mask. Person boxes stay out of
the training targets until coverage is verified.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from app.research.unified import ONTOLOGY_VERSION, UNIFIED_RELEASE
from app.research.unified.ontology import class_by_name, mapping_for
from app.research.unified.splits import assign_by_size, average_hash_bits, leakage
from app.research.unified.turnaround import avss_reserved_dir, normalize_coco_box

_VIDEO = re.compile(r"^(?P<video>.+?(?:mp4|mov|webm))", re.IGNORECASE)
_GROUND = re.compile(r"^(\d+)_sample_")


def ground_sequence(file_name: str) -> str:
    stem = Path(file_name).name.split(".rf.")[0]
    match = _GROUND.match(stem)
    return f"ground:{match.group(1)}" if match else f"ground:still:{stem}"


def diploma_sequence(file_name: str) -> str:
    stem = Path(file_name).name.split(".rf.")[0]
    match = _VIDEO.match(stem)
    if match:
        return "diploma:video:" + match.group("video")
    return "diploma:still:" + stem


def build_release(
    ground_root: Path,
    diploma_root: Path,
    turnaround_manifest: Path | None,
    recall_dir: Path | None,
    reserved_dir: Path | None,
) -> dict[str, object]:
    samples: list[dict[str, object]] = []
    issues: list[dict[str, str]] = []
    samples.extend(_coco_samples(ground_root, "airport-ground-operations", ground_sequence, issues))
    samples.extend(_coco_samples(diploma_root, "diploma-2", diploma_sequence, issues))
    if turnaround_manifest and turnaround_manifest.is_file():
        samples.extend(_turnaround_samples(turnaround_manifest))
    merges = _merge_exact_and_named_duplicates(samples)
    assignments = assign_by_size(samples)
    for sample in samples:
        key = f"sequence_id:{sample['sequence_id']}"
        sample["split"] = assignments.get(key, "unassigned")
    reserved = _reserve(samples, recall_dir, reserved_dir)
    for sample in samples:
        sample.pop("_hash_bits", None)
    counts = _counts(samples)
    return {
        "datasetVersion": UNIFIED_RELEASE,
        "ontologyVersion": ONTOLOGY_VERSION,
        "counts": counts,
        "classCounts": dict(_class_counts(samples)),
        "person": _person_report(samples),
        "issues": issues[:200],
        "issueCount": len(issues),
        "leakage": leakage(samples),
        "merges": merges,
        "benchmarkReservation": reserved,
        "license": {
            "airport-ground-operations": "CC BY 4.0",
            "diploma-2": "CC BY 4.0",
            "aircraft-turnaround": "MIT",
            "avss": "unresolved",
        },
        "avssIncluded": False,
        "semanticMasksFabricated": 0,
        "samples": samples,
    }


def _coco_samples(root: Path, source: str, sequence_for, issues: list[dict[str, str]]) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for split in ("train", "valid", "test"):
        payload = json.loads((root / split / "_annotations.coco.json").read_text(encoding="utf-8"))
        categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
        grouped: dict[int, list[dict]] = {}
        for annotation in payload["annotations"]:
            grouped.setdefault(int(annotation["image_id"]), []).append(annotation)
        for record in payload["images"]:
            path = root / split / str(record["file_name"])
            image = _decode(path)
            if image is None:
                issues.append({"file": str(path.name), "reason": "unreadable-image", "source": source})
                continue
            height, width = image.shape[:2]
            if int(record["width"]) != width or int(record["height"]) != height:
                issues.append({"file": path.name, "reason": "dimension-mismatch", "source": source})
                continue
            boxes: list[dict[str, object]] = []
            quarantined: list[dict[str, object]] = []
            polygons = 0
            for annotation in grouped.get(int(record["id"]), []):
                raw = categories.get(int(annotation["category_id"]), "")
                if raw.casefold() in {"airport-ground-operations", "turnaround-managment"}:
                    issues.append({"file": path.name, "reason": "supercategory-annotation", "source": source})
                    continue
                parsed = _box(annotation, raw, source, width, height)
                if isinstance(parsed, str):
                    issues.append({"file": path.name, "reason": parsed, "label": raw, "source": source})
                    continue
                kind, box, has_polygon = parsed
                polygons += int(has_polygon)
                (boxes if kind == "train" else quarantined).append(box)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            samples.append(
                {
                    "sample_id": f"{source}-{digest[:16]}",
                    "image": str(path),
                    "width": width,
                    "height": height,
                    "sha256": digest,
                    "detection_boxes": boxes or None,
                    "quarantined_boxes": quarantined,
                    "mask": None,
                    "detection_supervision": "available" if boxes else "absent",
                    "segmentation_supervision": "absent",
                    "instance_supervision": "available" if polygons else "absent",
                    "instance_polygons": polygons,
                    "known_detection_classes": sorted({str(box["className"]) for box in boxes}),
                    "source": source,
                    "sequence_id": sequence_for(str(record["file_name"])),
                    "source_split": split,
                    "license": "CC BY 4.0",
                    "verification": "publisher-definition",
                    "split": "unassigned",
                    "ontology_version": ONTOLOGY_VERSION,
                    "person_coverage": "unknown" if source == "diploma-2" else "not-annotated",
                    "_hash_bits": _average_hash(image),
                }
            )
    return samples


def _box(annotation: dict, raw: str, source: str, width: int, height: int):
    record = mapping_for(source, raw)
    if record is None:
        return "unknown-class"
    normalized = normalize_coco_box(list(annotation["bbox"]), width, height)
    if isinstance(normalized, str):
        return normalized
    polygon = _polygon(annotation.get("segmentation"))
    cx, cy, box_width, box_height = normalized
    canonical_name = record.canonical
    class_id = None
    if canonical_name:
        canonical = class_by_name(canonical_name)
        class_id = None if canonical is None else canonical.class_id
    box = {
        "className": canonical_name or raw,
        "classId": class_id,
        "cx": cx,
        "cy": cy,
        "width": box_width,
        "height": box_height,
        "sourceLabel": raw,
        "verification": record.verification,
    }
    if record.verification != "verified" or not record.detection or class_id is None:
        return "quarantine", box, polygon
    return "train", box, polygon


def _polygon(segmentation: object) -> bool:
    return isinstance(segmentation, list) and any(isinstance(item, list) and len(item) >= 6 for item in segmentation)


def _turnaround_samples(manifest_path: Path) -> list[dict[str, object]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = manifest_path.parents[2] / "sources" / "aircraft-turnaround" / "aircraft-turnaround-dataset"
    samples = []
    for sample in payload["samples"]:
        if sample.get("detection_supervision") != "available":
            continue
        samples.append(
            {
                "sample_id": sample["sample_id"],
                "image": str(root / sample["image"]),
                "width": sample["width"],
                "height": sample["height"],
                "sha256": sample["sha256"],
                "detection_boxes": sample["detection_boxes"],
                "quarantined_boxes": [],
                "mask": None,
                "detection_supervision": "available",
                "segmentation_supervision": "absent",
                "instance_supervision": "absent",
                "instance_polygons": 0,
                "known_detection_classes": list(sample.get("known_detection_classes") or []),
                "source": "aircraft-turnaround",
                "sequence_id": "turnaround:" + str(sample["sequence_id"]),
                "source_split": sample.get("split"),
                "license": "MIT",
                "verification": "publisher-definition",
                "split": "unassigned",
                "ontology_version": ONTOLOGY_VERSION,
                "person_coverage": "not-annotated",
                "_hash_bits": int(sample.get("average_hash") or 0),
            }
        )
    return samples


def _merge_exact_and_named_duplicates(samples: list[dict[str, object]]) -> list[dict[str, str]]:
    parent = {str(sample["sequence_id"]): str(sample["sequence_id"]) for sample in samples}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    merges: list[dict[str, str]] = []
    by_hash: dict[str, str] = {}
    for sample in samples:
        previous = by_hash.get(str(sample["sha256"]))
        current = str(sample["sequence_id"])
        if previous and find(previous) != find(current):
            parent[find(current)] = find(previous)
            merges.append({"reason": "exact-hash", "left": previous, "right": current})
        by_hash.setdefault(str(sample["sha256"]), current)
    named = {str(sample["sequence_id"]) for sample in samples if "ryanair" in str(sample["sequence_id"]).casefold() and "bratislava" in str(sample["sequence_id"]).casefold()}
    named_list = sorted(named)
    for right in named_list[1:]:
        parent[find(right)] = find(named_list[0])
        merges.append({"reason": "same-named-ryanair-sequence", "left": named_list[0], "right": right})
    for sample in samples:
        sample["sequence_id"] = find(str(sample["sequence_id"]))
    return merges


def _reserve(samples: list[dict[str, object]], recall_dir: Path | None, reserved_dir: Path | None) -> dict[str, object]:
    hashes: set[str] = set()
    for folder in (recall_dir, reserved_dir):
        if folder and Path(folder).is_dir():
            for path in Path(folder).glob("*.jpg"):
                hashes.add(hashlib.sha256(path.read_bytes()).hexdigest())
    reserved = {str(sample["sequence_id"]) for sample in samples if str(sample["sha256"]) in hashes}
    for sample in samples:
        if str(sample["sequence_id"]) in reserved:
            sample["split"] = "reserved-benchmark"
    return {"referenceHashes": len(hashes), "exactMatches": len(reserved), "sequencesReserved": sorted(reserved)}


def _counts(samples: list[dict[str, object]]) -> dict[str, object]:
    by_source: dict[str, Counter[str]] = {}
    for sample in samples:
        bucket = by_source.setdefault(str(sample["source"]), Counter())
        bucket["images"] += 1
        bucket[str(sample["split"])] += 1
        if sample["detection_supervision"] == "available" and sample["split"] == "train":
            bucket["trainDetection"] += 1
    return {
        "images": len(samples),
        "uniqueHashes": len({sample["sha256"] for sample in samples}),
        "train": sum(1 for sample in samples if sample["split"] == "train" and sample["detection_supervision"] == "available"),
        "val": sum(1 for sample in samples if sample["split"] == "val" and sample["detection_supervision"] == "available"),
        "test": sum(1 for sample in samples if sample["split"] == "test" and sample["detection_supervision"] == "available"),
        "segmentation": sum(1 for sample in samples if sample["segmentation_supervision"] == "available"),
        "instance": sum(1 for sample in samples if sample["instance_supervision"] == "available"),
        "bySource": {key: dict(value) for key, value in by_source.items()},
    }


def _class_counts(samples: list[dict[str, object]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for sample in samples:
        if sample["split"] not in {"train", "val", "test"}:
            continue
        for box in sample["detection_boxes"] or []:
            counts[str(box["className"])] += 1
    return counts


def _person_report(samples: list[dict[str, object]]) -> dict[str, object]:
    quarantined = 0
    for sample in samples:
        quarantined += sum(1 for box in sample["quarantined_boxes"] if str(box["sourceLabel"]).casefold() == "person")
    return {
        "diplomaPersonBoxesQuarantined": quarantined,
        "trainingPersonBoxes": 0,
        "reason": "Diploma does not document complete person coverage, ground labels workers separately, turnaround has no person class, and AVSS person labels are pending.",
    }


def _decode(path: Path):
    import cv2

    if not path.is_file():
        return None
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def _average_hash(image: np.ndarray) -> int:
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    return average_hash_bits([int(value) for value in small.reshape(-1)])


def write_contact_sheet(samples: list[dict[str, object]], destination: Path) -> list[str]:
    """One publisher box crop per verified class. Ambiguous labels are omitted."""
    import cv2

    destination.mkdir(parents=True, exist_ok=True)
    chosen: dict[str, tuple[dict, dict]] = {}
    for sample in samples:
        if sample.get("split") != "train":
            continue
        for box in sample.get("detection_boxes") or []:
            name = str(box["className"])
            chosen.setdefault(name, (sample, box))
    written: list[str] = []
    tiles = []
    for name, (sample, box) in sorted(chosen.items()):
        image = _decode(Path(str(sample["image"])))
        if image is None:
            continue
        height, width = image.shape[:2]
        box_width = float(box["width"]) * width
        box_height = float(box["height"]) * height
        left = max(0, int(float(box["cx"]) * width - box_width / 2))
        top = max(0, int(float(box["cy"]) * height - box_height / 2))
        crop = image[top : top + int(box_height), left : left + int(box_width)]
        if crop.size == 0:
            continue
        tile = cv2.resize(crop, (160, 120), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, name[:18], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 220, 255), 1)
        tiles.append(tile)
        written.append(name)
    if tiles:
        sheet = cv2.hconcat(tiles[:8]) if len(tiles) > 1 else tiles[0]
        ok, encoded = cv2.imencode(".jpg", sheet)
        if ok:
            (destination / "contact-sheet.jpg").write_bytes(encoded.tobytes())
    return written


def main() -> None:
    from app.research.unified.archive import extract_zip

    backend = Path(__file__).resolve().parents[3]
    datasets = backend / "data" / "datasets"
    sources = backend / "data" / "external" / "sources"
    ground_zip = datasets / "Airport Ground Operations.v1-2026-07-30-final-version.coco.zip"
    diploma_zip = datasets / "diploma-2.v1i.coco.zip"
    ground = extract_zip(ground_zip, sources / "airport-ground-operations")
    diploma = extract_zip(diploma_zip, sources / "diploma-2")
    recall = backend / "data" / "detection-datasets" / "airport-recall-eval" / "images"
    manifest = build_release(
        Path(str(ground["destination"])),
        Path(str(diploma["destination"])),
        backend / "data" / "external" / "unified" / "airportvision-unified-0.2.0" / "manifest.json",
        recall if recall.is_dir() else None,
        avss_reserved_dir(),
    )
    destination = backend / "data" / "external" / "unified" / UNIFIED_RELEASE
    destination.mkdir(parents=True, exist_ok=True)
    manifest["contactSheet"] = write_contact_sheet(manifest["samples"], destination / "previews")
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    summary = {key: value for key, value in manifest.items() if key != "samples"}
    summary["archives"] = {"ground": ground, "diploma": diploma}
    (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["counts"], indent=2))
    print("person", summary["person"])
    print("leakage", summary["leakage"])
    print("merges", len(summary["merges"]), "reserved", summary["benchmarkReservation"])


if __name__ == "__main__":
    main()
