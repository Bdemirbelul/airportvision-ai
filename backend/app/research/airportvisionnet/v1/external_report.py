"""Write the external-acquisition reports from measured probe results.

Image archives stay outside the repository. This module records decisions
and, when a local NASA tree exists, inspects every decoded file.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from app.research.airportvisionnet.v1.admission import RAW_DECISIONS, inspect_yolo_tree
from app.research.airportvisionnet.v1.class_review import quarantine_queue
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

DOWNLOAD_DATE = "2026-12-15"
APRON_FINE = (
    "Airside Safety Vehicle",
    "Ambulance Vehicle",
    "Business Jet",
    "Cargo Airplane",
    "Cleaning Vehicle",
    "Common Aircraft",
    "Container Trolley",
    "Container Trolley Type A",
    "Container Trolley Type B",
    "Container Trolley Type C",
    "Conveyer Vehicle",
    "Fire Truck",
    "Forklift",
    "Helicopter",
    "Loading Ramp",
    "Loading Vehicle",
    "Other Objects",
    "Other Vehicles",
    "Passenger Bus",
    "Passenger Jet",
    "Passenger Stairway",
    "Pedestrian Crossing",
    "Person Wearing Reflective Vests",
    "Rescue Helicopter",
    "Sanitary Truck",
    "Snowplow",
    "Speed Limit 30",
    "Standard Car",
    "Standard Truck",
    "Tank Truck",
    "Taxiing Vehicle",
    "Tow Vehicle",
    "Tractor",
    "Traffic Barrier",
    "Traffic Cone",
    "Traffic Cone - Off",
    "Traffic Cone - On",
    "Traffic Cone - Standard",
    "Traffic Sign",
    "Transport Container",
    "Transport Vehicle",
    "Warning Sign",
    "Person",
)


def source_registry() -> dict[str, object]:
    return {
        "recorded_on": DOWNLOAD_DATE,
        "credentials_used": False,
        "sources": [
            {
                "id": "nagano-real1",
                "publisher": "Nutchanon Suvittawat, airport-turnaroundmy-own",
                "url": "https://universe.roboflow.com/airport-turnaroundmy-own/airport_turnaround_nagano_real1",
                "version_url": "https://universe.roboflow.com/airport-turnaroundmy-own/airport_turnaround_nagano_real1/dataset/2",
                "version": "v2 2025-05-28, 1446 images, 640x640 stretch, no augmentations",
                "paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13363769/",
                "download_date": DOWNLOAD_DATE,
                "http_status": {"api": 401, "coco_export_page": "login dialog"},
                "archive_sha256": None,
                "download_status": "blocked",
                "raw_images": 0,
                "decoded_images": 0,
                "license_listing": "CC BY 4.0 on the Roboflow project and on the paper",
                "underlying_media": "Webcam footage cited as webcamtaxi.com Shinshu Matsumoto Airport. That site's reuse terms were not retrieved as a grant.",
                "commercial_eligibility": "unresolved",
                "annotation_generation": "manual bounding boxes, according to the paper; files were not downloaded",
                "decision": "BLOCKED",
            },
            {
                "id": "ait-apron",
                "publisher": "AIT Austrian Institute of Technology",
                "url": "https://github.com/apronai/apron-dataset",
                "access_portal": "https://wilddash.cc/aprondataset",
                "taxonomy_blob": "0a7776cd9e085aa40dfcd1aef87ab33b2c5083ac",
                "download_date": DOWNLOAD_DATE,
                "archive_sha256": None,
                "download_status": "blocked-registration",
                "raw_images": 0,
                "decoded_images": 0,
                "license_listing": "Non-commercial research, teaching, publication, or personal experimentation. Registration and approval required.",
                "commercial_eligibility": "research-only",
                "annotation_generation": "not downloaded",
                "decision": "BLOCKED",
                "registration": "https://wilddash.cc/accounts/login",
            },
            {
                "id": "airport-ground-vehicles",
                "publisher": "airport-gse",
                "url": "https://universe.roboflow.com/airport-gse/airport-ground-vehicles/dataset/2",
                "http_status": 401,
                "download_date": DOWNLOAD_DATE,
                "archive_sha256": None,
                "download_status": "blocked",
                "raw_images": 0,
                "decoded_images": 0,
                "license_listing": "MIT was listed on a previous public page. This session's API call returned 401 before a file or license body was downloaded.",
                "commercial_eligibility": "unresolved",
                "annotation_generation": "not downloaded",
                "decision": "BLOCKED",
            },
            {
                "id": "airplane-turnaround-9740",
                "publisher": "airplaneturnarounddetection / airport-gse",
                "urls": [
                    "https://api.roboflow.com/airplaneturnarounddetection/airplane-turnaround-object-detection-dataset-final/1",
                    "https://api.roboflow.com/airport-gse/airplane-turnaround-object-detection-dataset-final-fp8h7/1",
                ],
                "http_status": 401,
                "download_date": DOWNLOAD_DATE,
                "archive_sha256": None,
                "download_status": "blocked",
                "raw_images": 0,
                "decoded_images": 0,
                "leakage_against_locked_splits": "not measured; no images were downloaded",
                "reported_map50_not_used": 0.978,
                "decision": "BLOCKED",
            },
            {
                "id": "nasa-aeroconf",
                "publisher": "Aero-MOVE",
                "url": "https://huggingface.co/datasets/Aero-MOVE/NASA_Labeled_AEROCONF",
                "dataset_sha": "e849b31c15bc5fb86ef1500a1a4abf6ce9c05dba",
                "download_date": DOWNLOAD_DATE,
                "license_listing": "cc-by-nc-4.0",
                "commercial_eligibility": "research-only",
                "annotation_generation": "images/train: 2466 images and 3826 automatic boxes. test_3class: 254 images and 263 hand boxes in aircraft, person, and ground_vehicle. Neither group is admitted.",
                "decision": "QUARANTINE",
            },
            {
                "id": "aircraft-turnaround-activity",
                "url": "https://universe.roboflow.com/apron-activities/aircraft-turnaround-dataset",
                "download_status": "not-requested",
                "decision": "EXCLUDED",
                "reason": "Activity regions are not converted into physical object boxes.",
            },
        ],
    }


def taxonomy_registry() -> dict[str, object]:
    mappings = []
    for raw, decision in sorted(RAW_DECISIONS.items()):
        mappings.append({"raw": raw, **decision, "images_inspected": 0})
    return {
        "ontology": "airportvision-ontology-0.5.0",
        "official_detection_classes": [name for _class_id, name in DETECTION_CLASSES],
        "apron_fine_names_from_github_blob_0a7776cd": list(APRON_FINE),
        "verified_equivalent_count": sum(1 for item in mappings if item["status"] == "VERIFIED_EQUIVALENT"),
        "mappings": mappings,
    }


def write_reports(
    destination: Path,
    nasa_root: Path | None,
    locked_sha256: set[str],
    manifest_path: Path | None = None,
) -> dict[str, object]:
    destination.mkdir(parents=True, exist_ok=True)
    registry = source_registry()
    nasa = next(item for item in registry["sources"] if item["id"] == "nasa-aeroconf")  # type: ignore[index]
    inspection = None
    groups = None
    if nasa_root is not None and nasa_root.is_dir() and any(_dataset_images(nasa_root)):
        inspection = inspect_yolo_tree(nasa_root, annotation_generation="automatic-pseudo-label", locked_sha256=locked_sha256)
        groups = filename_groups(nasa_root)
        nasa["raw_images"] = inspection["images_found"]
        nasa["decoded_images"] = inspection["decoded"]
        nasa["unique_stems"] = groups["unique_stems"]
        nasa["filename_clip_groups"] = groups["filename_clip_groups"]
        nasa["exact_duplicate_extras"] = inspection["exact_hash_extras"]
        nasa["near_duplicate_sorted_hash_pairs"] = inspection["near_duplicate_pairs_in_sorted_hash"]
        nasa["archive_sha256"] = tree_sha256(nasa_root)
        nasa["dataset_revision"] = nasa.get("dataset_sha")
        nasa["download_status"] = "local-tree-inspected"
        nasa["accepted_boxes"] = 0
        nasa["rejected_boxes"] = inspection["rejected_boxes"]
        nasa["provisional_boxes"] = inspection["provisional_boxes"]
        nasa["decision"] = "QUARANTINE"
        names = _yaml_names(nasa_root / "data.yaml")
        counts = inspection["class_id_counts"]
        nasa["inspection"] = {
            "images_found": inspection["images_found"],
            "decoded": inspection["decoded"],
            "unreadable": inspection["unreadable"],
            "exif_orientations_not_identity": inspection["exif_orientations_not_identity"],
            "invalid_boxes": inspection["invalid_boxes"],
            "boxes": inspection["boxes"],
            "locked_split_sha256_overlaps": inspection["locked_split_sha256_overlaps"],
            "exact_hash_extras": inspection["exact_hash_extras"],
            "near_duplicate_pairs_in_sorted_hash": inspection["near_duplicate_pairs_in_sorted_hash"],
            "near_duplicate_method": "Adjacent pairs after sorting 8x8 average hashes, Hamming distance at most 6. This is not a consecutive-frame count.",
            "accepted_boxes": 0,
            "provisional_boxes": inspection["provisional_boxes"],
            "rejected_boxes": inspection["rejected_boxes"],
            "repairs_applied": 0,
            "pseudo_label_counts": {
                names[int(class_id)] if class_id.isdigit() and int(class_id) < len(names) else class_id: count
                for class_id, count in sorted(counts.items(), key=lambda item: int(item[0]) if str(item[0]).isdigit() else 0)
            },
            "images_by_top_folder": groups["images_by_top_folder"],
            "label_splits": label_split_counts(nasa_root),
            "manual_test_counts": nasa_group_counts(nasa_root).get("test", {}),
            "label_groups": {
                "train": "automatic, not admitted",
                "test_3class": "hand-labeled 3-class, not admitted",
            },
        }
        train_counts = nasa_group_counts(nasa_root).get("train")
        if train_counts:
            nasa["inspection"]["pseudo_label_counts"] = train_counts
    else:
        nasa["download_status"] = "incomplete-or-absent"
        nasa["raw_images"] = 0
        nasa["decoded_images"] = 0
        nasa["accepted_boxes"] = 0
    (destination / "airportvisionnet-external-source-registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    (destination / "airportvisionnet-taxonomy-mapping-registry.json").write_text(json.dumps(taxonomy_registry(), indent=2), encoding="utf-8")
    quality = {
        "human_boxes_reviewed": 0,
        "reference_boxes": 0,
        "sample_size_per_source_class": 0,
        "wrong_class_rate": None,
        "missing_object_rate": None,
        "invalid_box_rate_on_nasa_pseudo_labels": None
        if inspection is None or not inspection["boxes"]
        else inspection["invalid_boxes"] / inspection["boxes"],
        "median_iou": None,
        "confidence_intervals": None,
        "reason": "No independent reference boxes exist for the downloaded files. No operator completed a 60-image class-correctness sample. Structural validity was measured on every decoded NASA image. Class-correctness, missing-object, and IoU rates are not invented.",
        "nasa_structural": None
        if inspection is None
        else {
            "decoded": inspection["decoded"],
            "invalid_boxes": inspection["invalid_boxes"],
            "boxes": inspection["boxes"],
            "repairs_applied": 0,
        },
        "thresholds_are_project_policy": True,
        "accepted_unverified_pseudo_labels": 0,
        "existing_quarantine_boxes_relabeled": 0,
    }
    (destination / "airportvisionnet-annotation-quality-metrics.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
    leakage = {
        "method": ["sha256 of file bytes against locked val and test", "decoded 8x8 average hash, reported only inside the NASA tree"],
        "validation_or_test_files_modified": 0,
        "external_images_admitted_to_training": 0,
        "nagano": "not compared; download blocked",
        "ground_vehicles": "not compared; download blocked",
        "turnaround_9740": "not compared; download blocked",
        "apron": "not compared; download blocked",
        "nasa_sha256_overlaps_with_locked_manifest": None if inspection is None else inspection["locked_split_sha256_overlaps"],
        "nasa_overlap_examples_capped": None if inspection is None else inspection["locked_overlap_examples"],
        "nasa_exact_duplicate_extras": None if inspection is None else inspection["exact_hash_extras"],
        "nasa_sorted_hash_near_pairs": None if inspection is None else inspection["near_duplicate_pairs_in_sorted_hash"],
    }
    (destination / "airportvisionnet-duplicate-leakage-report.json").write_text(json.dumps(leakage, indent=2), encoding="utf-8")
    inventory = train_inventory(manifest_path) if manifest_path is not None and manifest_path.is_file() else []
    classes = []
    for row in inventory:
        classes.append(
            {
                "class": row["class"],
                "training_boxes_before": row["boxes"],
                "training_images_before": row["images"],
                "training_sequences_before": row["sequences"],
                "accepted_new_boxes": 0,
                "training_boxes_after": row["boxes"],
                "training_images_after": row["images"],
                "provisional_boxes_admitted": 0,
            }
        )
    if not classes:
        classes = [{"class": name, "accepted_new_boxes": 0, "training_boxes_after": None} for _class_id, name in DETECTION_CLASSES]
    coverage = {
        "manifest": "airport-unified-v1.0.0",
        "before_equals_after": True,
        "accepted_new_boxes": 0,
        "classes": classes,
        "planning_target_boxes_per_rare_class": 500,
        "planning_target_still_unmet": True,
        "note": "NASA pseudo-label counts stay on the source registry. They are not added to these official classes.",
    }
    (destination / "airportvisionnet-rare-class-coverage-report.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
    if manifest_path is not None and manifest_path.is_file():
        queue = quarantine_queue(manifest_path, offset=0, limit=10_000)
        (destination / "airportvisionnet-pending-human-review.json").write_text(
            json.dumps(
                {
                    "status": "pending-human-review",
                    "reviewed_boxes": 0,
                    "corrected_boxes": 0,
                    "accepted_mappings": 0,
                    "rejected_proposals": 0,
                    "promoted": 0,
                    "total_images": queue["total"],
                    "items": queue["items"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    rejected_boxes = 0 if inspection is None else inspection["rejected_boxes"]
    (destination / "airportvisionnet-accepted-samples.json").write_text(
        json.dumps({"dataset": "airport-unified-v1.0.0", "accepted_samples": [], "accepted_boxes": 0}, indent=2),
        encoding="utf-8",
    )
    (destination / "airportvisionnet-rejected-samples.json").write_text(
        json.dumps(
            {
                "accepted_into_training": 0,
                "sources": [
                    {
                        "id": "nasa-aeroconf",
                        "decision": "QUARANTINE",
                        "reason": "Labels are automatic pseudo-labels, validation repeats training, and the licence is CC BY-NC 4.0.",
                        "rejected_boxes": rejected_boxes,
                        "provisional_boxes_not_admitted": rejected_boxes,
                    },
                    {"id": "nagano-real1", "decision": "BLOCKED", "rejected_boxes": 0, "reason": "Official export returned 401."},
                    {"id": "ait-apron", "decision": "BLOCKED", "rejected_boxes": 0, "reason": "Registration required. Access was not bypassed."},
                    {"id": "airport-ground-vehicles", "decision": "BLOCKED", "rejected_boxes": 0, "reason": "Official export returned 401."},
                    {"id": "airplane-turnaround-9740", "decision": "BLOCKED", "rejected_boxes": 0, "reason": "Official export returned 401."},
                    {"id": "aircraft-turnaround-activity", "decision": "EXCLUDED", "rejected_boxes": 0, "reason": "Activity regions are not object boxes."},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"nasa": nasa, "inspection": inspection}


def locked_hashes(manifest_path: Path) -> set[str]:
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    return {str(sample.get("sha256")) for sample in samples if sample.get("sha256") and str(sample.get("split")) in {"val", "test"}}


def train_inventory(manifest_path: Path) -> list[dict[str, object]]:
    samples = json.loads(manifest_path.read_text(encoding="utf-8"))["samples"]
    official = [name for _class_id, name in DETECTION_CLASSES]
    boxes = {name: 0 for name in official}
    images: dict[str, set[str]] = {name: set() for name in official}
    sequences: dict[str, set[str]] = {name: set() for name in official}
    for sample in samples:
        if str(sample.get("split")) != "train":
            continue
        seen: set[str] = set()
        for box in sample.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            if name not in boxes:
                continue
            boxes[name] += 1
            seen.add(name)
        digest = str(sample.get("sha256") or "")
        sequence = str(sample.get("sequence_id") or "")
        for name in seen:
            images[name].add(digest)
            sequences[name].add(sequence)
    return [
        {"class": name, "boxes": boxes[name], "images": len(images[name]), "sequences": len(sequences[name])}
        for name in official
    ]


def _dataset_images(root: Path):
    return (
        path
        for path in root.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and ".cache" not in path.parts
    )


def filename_groups(root: Path) -> dict[str, object]:
    stems: set[str] = set()
    clips: set[str] = set()
    folders: Counter[str] = Counter()
    for path in _dataset_images(root):
        stems.add(path.stem)
        clips.add(path.stem.rsplit("_", 1)[0] if "_" in path.stem else path.stem)
        relative = path.relative_to(root)
        folders[relative.parts[0] if len(relative.parts) > 1 else "."] += 1
    return {"unique_stems": len(stems), "filename_clip_groups": len(clips), "images_by_top_folder": dict(folders)}


def tree_sha256(root: Path) -> str:
    rows: list[str] = []
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and ".cache" not in path.parts and ".git" not in path.parts
    )
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{path.relative_to(root).as_posix()}\t{path.stat().st_size}\t{digest}")
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def nasa_group_counts(root: Path) -> dict[str, dict[str, int]]:
    """Count train boxes by the 23 names and test boxes by the 3 hand labels."""
    metadata = root / "metadata.csv"
    if not metadata.is_file():
        return {}
    import csv

    train_names = _yaml_names(root / "data.yaml")
    test_names = _yaml_names(root / "test_3class" / "data.yaml") or ["aircraft", "person", "ground_vehicle"]
    train: dict[str, int] = {name: 0 for name in train_names}
    test: dict[str, int] = {name: 0 for name in test_names}
    with metadata.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image = root / row["file_name"]
            relative = image.relative_to(root)
            parts = list(relative.parts)
            if "images" in parts:
                parts[parts.index("images")] = "labels"
                label = root.joinpath(*parts).with_suffix(".txt")
            else:
                label = image.with_suffix(".txt")
            if not label.is_file():
                continue
            names = train_names if row["split"] == "train" else test_names
            target = train if row["split"] == "train" else test
            for line in label.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5 or not fields[0].isdigit():
                    continue
                class_id = int(fields[0])
                if class_id < len(names):
                    target[names[class_id]] += 1
    return {"train": train, "test": test}


def label_split_counts(root: Path) -> dict[str, object]:
    """Count YOLO lines per top-level folder. Empty files are not verified-empty."""
    splits: dict[str, object] = {}
    for folder in ("images", "test_3class"):
        base = root / folder
        if not base.is_dir():
            continue
        boxes = 0
        empty = 0
        missing = 0
        images = [path for path in base.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
        for image in images:
            relative = image.relative_to(root)
            parts = list(relative.parts)
            if "images" in parts:
                parts[parts.index("images")] = "labels"
                label = root.joinpath(*parts).with_suffix(".txt")
            else:
                label = image.with_suffix(".txt")
            if not label.is_file():
                missing += 1
                continue
            lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not lines:
                empty += 1
            boxes += len(lines)
        splits[folder] = {"images": len(images), "boxes": boxes, "empty_label_files": empty, "missing_label_files": missing}
    return splits


def _yaml_names(path: Path) -> list[str]:
    if not path.is_file():
        return []
    names: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or not stripped[0].isdigit() or ":" not in stripped:
            continue
        names.append(stripped.split(":", 1)[1].strip().strip('"'))
    return names


def main() -> None:
    backend = Path(__file__).resolve().parents[4]
    repo = backend.parent
    destination = repo / "docs" / "research"
    nasa_root = backend / "data" / "external" / "sources" / "nasa-aeroconf"
    manifest = backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    locked = locked_hashes(manifest) if manifest.is_file() else set()
    result = write_reports(destination, nasa_root if nasa_root.is_dir() else None, locked, manifest if manifest.is_file() else None)
    inspection = result["inspection"] or {}
    print(
        json.dumps(
            {
                "decoded": inspection.get("decoded"),
                "boxes": inspection.get("boxes"),
                "invalid_boxes": inspection.get("invalid_boxes"),
                "overlaps": inspection.get("locked_split_sha256_overlaps"),
                "exact_extras": inspection.get("exact_hash_extras"),
                "accepted": inspection.get("accepted_boxes"),
            }
        )
    )


if __name__ == "__main__":
    main()
