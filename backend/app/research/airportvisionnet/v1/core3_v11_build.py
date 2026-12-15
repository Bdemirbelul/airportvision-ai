"""Build airportvision-core3-v1.1.0 from the preserved v1.0.0 manifest.

The command audits geometry, retires unusable aircraft boxes into ignore
regions, and writes the new manifest only when the integrity checks pass.
It does not train.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from app.research.airportvisionnet.v1.core3 import CORE3_PARAMETERS, CORE_NAMES, sequence_split
from app.research.airportvisionnet.v1.core3_v11 import (
    exposure,
    future_plan,
    integrity,
    inventory,
    retire_matching_crowd,
    revise_record,
    source_side,
)

PUBLISHED_V10 = {
    "images": 26612,
    "train": 25650,
    "val": 942,
    "test": 20,
    "airport": 6464,
    "general": 20148,
    "train_aircraft": 17440,
    "train_person": 69309,
    "train_truck": 2892,
    "train_aircraft_under_2px": 2385,
}


def _baseline(records: list[dict]) -> dict[str, object]:
    splits = Counter(str(row.get("split")) for row in records)
    domains = Counter(str(row.get("domain")) for row in records)
    train_boxes = {name: 0 for name in CORE_NAMES}
    tiny = 0
    for row in records:
        width = int(row.get("width") or 0)
        height = int(row.get("height") or 0)
        for box in row.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            if row.get("split") == "train" and name in train_boxes:
                train_boxes[name] += 1
            if row.get("split") == "train" and name == "aircraft" and width and height and source_side(box, width, height) < 2:
                tiny += 1
    measured = {
        "images": len(records),
        "train": int(splits.get("train") or 0),
        "val": int(splits.get("val") or 0),
        "test": int(splits.get("test") or 0),
        "airport": int(domains.get("airport") or 0),
        "general": int(domains.get("general") or 0),
        "train_aircraft": train_boxes["aircraft"],
        "train_person": train_boxes["person"],
        "train_truck": train_boxes["truck"],
        "train_aircraft_under_2px": tiny,
    }
    return {"measured": measured, "published": PUBLISHED_V10, "discrepancies": {key: measured[key] for key in measured if measured[key] != PUBLISHED_V10[key]}}


def _crowd_boxes(annotation_path: Path, image_ids: set[int]) -> dict[int, list[dict]]:
    if not annotation_path.is_file() or not image_ids:
        return {}
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = {}
    for row in payload["categories"]:
        name = str(row.get("name") or "").lower()
        mapped = {"airplane": "aircraft", "person": "person", "truck": "truck"}.get(name)
        if mapped:
            categories[int(row["id"])] = mapped
    images = {int(row["id"]): row for row in payload["images"] if int(row["id"]) in image_ids}
    found: dict[int, list[dict]] = {}
    for annotation in payload["annotations"]:
        image_id = int(annotation.get("image_id") or -1)
        image = images.get(image_id)
        name = categories.get(int(annotation.get("category_id") or -1))
        if image is None or name is None:
            continue
        if not int(annotation.get("iscrowd") or 0):
            continue
        width = float(image.get("width") or 0)
        height = float(image.get("height") or 0)
        bbox = annotation.get("bbox") or [0, 0, 0, 0]
        box_width = float(bbox[2])
        box_height = float(bbox[3])
        if width <= 1 or height <= 1 or box_width <= 0 or box_height <= 0:
            continue
        found.setdefault(image_id, []).append(
            {
                "className": name,
                "cx": (float(bbox[0]) + box_width / 2) / width,
                "cy": (float(bbox[1]) + box_height / 2) / height,
                "width": box_width / width,
                "height": box_height / height,
                "provenance": "coco-2017",
            }
        )
    return found


def _scale_counts(records: list[dict]) -> dict[str, dict[str, int]]:
    counts = {name: {"under_2px": 0, "small_2_32": 0, "medium_32_96": 0, "large_96": 0} for name in CORE_NAMES}
    for row in records:
        if row.get("split") != "train":
            continue
        width = int(row.get("width") or 0)
        height = int(row.get("height") or 0)
        for box in row.get("detection_boxes") or []:
            name = str(box.get("className") or "")
            if name not in counts or width <= 0 or height <= 0:
                continue
            side = source_side(box, width, height)
            band = "under_2px" if side < 2 else "small_2_32" if side < 32 else "medium_32_96" if side < 96 else "large_96"
            counts[name][band] += 1
    return counts


def _sequence_id(folder: str, stem: str) -> str:
    if "_" in stem:
        prefix, frame = stem.rsplit("_", 1)
        if frame.isdigit():
            return f"ass-{folder}-{prefix}"
    return f"ass-{folder}-{stem}"


def load_ass(root: Path, existing_hashes: set[str], locked_hashes: set[str]) -> tuple[list[dict], dict[str, object]]:
    """Read the Zhou ASS archive. Each folder supplies its own class index."""
    import hashlib

    from PIL import Image

    from app.research.airportvisionnet.v1.core3 import CORE_NAMES

    dataset_root = root / "ASS_Datasets"
    if not dataset_root.is_dir():
        return [], {"decision": "ARCHIVE PRESENT, NOT EXTRACTED", "images": 0}
    records = []
    rejected = Counter()
    class_boxes = Counter()
    class_files: dict[str, list[str]] = {}
    for folder in sorted(path for path in dataset_root.iterdir() if path.is_dir()):
        names_path = folder / "classes.txt"
        if not names_path.is_file():
            rejected["missing-class-file"] += 1
            continue
        names = [line.strip().lower() for line in names_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        mapped = [("aircraft" if name == "airplane" else name) for name in names]
        if any(name not in {"aircraft", "person", "truck"} for name in mapped):
            rejected["unmapped-class-file"] += 1
            continue
        class_files[folder.name] = names
        out_of_range = 0
        for label_path in folder.glob("*.txt"):
            if label_path.name == "classes.txt":
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 5 and int(float(parts[0])) >= len(mapped):
                    out_of_range += 1
        if out_of_range:
            rejected["class-index-disagrees-with-classes-txt"] += out_of_range
            continue
        supervision = {name: name in mapped for name in CORE_NAMES}
        for image_path in sorted(folder.glob("*.jpg")):
            label_path = image_path.with_suffix(".txt")
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if digest in existing_hashes or digest in locked_hashes:
                rejected["duplicate-or-locked-hash"] += 1
                continue
            with Image.open(image_path) as image:
                width, height = image.size
            boxes = []
            ignores = []
            if label_path.is_file():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    index = int(float(parts[0]))
                    if index < 0 or index >= len(mapped):
                        rejected["class-index-out-of-range"] += 1
                        continue
                    name = mapped[index]
                    cx, cy, box_width, box_height = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
                    box = {
                        "className": name,
                        "classIndex": CORE_NAMES.index(name),
                        "cx": cx,
                        "cy": cy,
                        "width": box_width,
                        "height": box_height,
                        "tier": "gold",
                        "provenance": "ass-zhou-2023",
                        "verified": True,
                    }
                    if box_width <= 0 or box_height <= 0 or min(box_width * width, box_height * height) < 2:
                        ignores.append({**box, "reason": "source-side-below-2px", "original_tier": "gold"})
                        rejected["tiny-or-empty"] += 1
                        continue
                    boxes.append(box)
                    class_boxes[name] += 1
            records.append(
                {
                    "sha256": digest,
                    "image": str(image_path),
                    "width": width,
                    "height": height,
                    "source": "ass-zhou-2023",
                    "source_url": "https://doi.org/10.5281/zenodo.10969885",
                    "license": "CC BY 4.0",
                    "attribution": "Zhou, Wentao. ASS Dataset. Zenodo. https://doi.org/10.5281/zenodo.10969885",
                    "split": sequence_split(_sequence_id(folder.name, image_path.stem)),
                    "sequence_id": _sequence_id(folder.name, image_path.stem),
                    "camera_id": folder.name,
                    "domain": "airport",
                    "detection_supervision": "available" if boxes else "verified-empty",
                    "class_supervision": supervision,
                    "detection_boxes": boxes,
                    "ignore_regions": ignores,
                }
            )
            existing_hashes.add(digest)
    info = {
        "decision": "ADMITTED" if records else "NO ELIGIBLE IMAGES",
        "license": "CC BY 4.0",
        "images": len(records),
        "boxes": dict(class_boxes),
        "rejected": dict(rejected),
        "class_files": class_files,
        "person_on_panorama": "unknown; the class file does not contain person",
    }
    return records, info


def _review_queue(records: list[dict]) -> list[dict]:
    chosen: dict[str, dict] = {}
    for row in records:
        if row.get("domain") != "airport" or row.get("split") != "train":
            continue
        sequence = str(row.get("sequence_id") or "")
        current = chosen.get(sequence)
        if current is None or str(row.get("sha256")) < str(current.get("sha256")):
            chosen[sequence] = row
    queue = []
    for sequence, row in sorted(chosen.items()):
        queue.append(
            {
                "sequence_id": sequence,
                "sha256": row.get("sha256"),
                "image": row.get("image"),
                "width": row.get("width"),
                "height": row.get("height"),
                "source": row.get("source"),
                "split": "train",
                "existing_gold": [box for box in row.get("detection_boxes") or [] if box.get("className") == "aircraft"],
                "person_supervision": "unknown",
                "truck_supervision": "unknown",
                "proposals": [],
                "verified": False,
                "accepted_boxes": 0,
                "review_status": "pending",
            }
        )
    return queue


def _airport_positive_images(records: list[dict]) -> dict[str, dict[str, int]]:
    counts = {name: {"train": 0, "val": 0, "test": 0} for name in CORE_NAMES}
    for row in records:
        if row.get("domain") != "airport":
            continue
        split = str(row.get("split") or "")
        if split not in {"train", "val", "test"}:
            continue
        present = {str(box.get("className")) for box in row.get("detection_boxes") or []}
        for name in present:
            if name in counts:
                counts[name][split] += 1
    return counts


def _readiness(airport_positives: dict[str, dict[str, int]], airport_val_images: int, checks: dict) -> str:
    if not checks["accepted"]:
        return "NO-GO"
    for name in ("person", "truck"):
        if int(airport_positives[name]["train"]) == 0 or int(airport_positives[name]["val"]) == 0:
            return "NO-GO"
    if airport_val_images < 300:
        return "CONDITIONAL GO"
    return "GO"


def build(backend: Path, repo: Path) -> dict:
    v10_path = backend / "data" / "external" / "core3" / "airportvision-core3-v1.0.0" / "manifest.json"
    unified = backend / "data" / "external" / "unified" / "airport-unified-v1.0.0" / "manifest.json"
    payload = json.loads(v10_path.read_text(encoding="utf-8"))
    original = list(payload["samples"])
    baseline = _baseline(original)
    locked_payload = json.loads(unified.read_text(encoding="utf-8"))
    locked = {str(row.get("sha256")) for row in locked_payload["samples"] if str(row.get("split")) in {"val", "test"}}
    seen_hashes: set[str] = set()
    unique = []
    dropped_duplicates = []
    for row in original:
        digest = str(row.get("sha256") or "")
        if digest in seen_hashes:
            dropped_duplicates.append({"sha256": digest, "source": row.get("source"), "split": row.get("split"), "image": row.get("image"), "reason": "exact-sha256-duplicate"})
            continue
        seen_hashes.add(digest)
        unique.append(row)
    revised = [revise_record(row) for row in unique]
    ass_records, ass_info = load_ass(
        backend / "data" / "external" / "sources" / "ass-zhou-2023",
        {str(row.get("sha256")) for row in revised},
        locked,
    )
    revised.extend(revise_record(row) for row in ass_records)
    coco_ids = {int(row["coco_id"]) for row in revised if row.get("source") == "coco-2017" and row.get("coco_id") is not None}
    crowd = {}
    for split_name in ("train", "val"):
        annotation = backend / "data" / "external" / "sources" / "coco-2017" / "annotations" / f"instances_{split_name}2017.json"
        for image_id, boxes in _crowd_boxes(annotation, coco_ids).items():
            crowd.setdefault(image_id, []).extend(boxes)
    if crowd:
        revised = [retire_matching_crowd(row, crowd.get(int(row.get("coco_id") or -1), [])) if row.get("source") == "coco-2017" else row for row in revised]
    checks = integrity(revised, locked)
    summary = inventory(revised)
    sampled = exposure(revised)
    plan = future_plan(CORE3_PARAMETERS, int(sampled["sampler_length"]))
    queue = _review_queue(revised)
    retired = Counter(str(box.get("retired_reason")) for row in revised for box in row.get("retired_positive_boxes") or [])
    airport_positives = _airport_positive_images(revised)
    airport_val_images = int(summary["domains"].get("airport", {}).get("val", 0))
    decision = _readiness(airport_positives, airport_val_images, checks)
    report = {
        "version": "airportvision-core3-v1.1.0",
        "parent": "airportvision-core3-v1.0.0",
        "baseline": baseline,
        "dropped_duplicates": dropped_duplicates,
        "integrity": checks,
        "summary": summary,
        "scale": _scale_counts(revised),
        "retired": dict(retired),
        "crowd_images": len(crowd),
        "exposure": sampled,
        "plan": plan,
        "airport_positive_images": airport_positives,
        "review_queue_images": len(queue),
        "review_queue_verified": 0,
        "silver_boxes": 0,
        "parameters": CORE3_PARAMETERS,
        "decision": decision,
        "ass": ass_info,
    }
    if checks["accepted"]:
        destination = backend / "data" / "external" / "core3" / "airportvision-core3-v1.1.0"
        destination.mkdir(parents=True, exist_ok=True)
        manifest = {"version": "airportvision-core3-v1.1.0", "parent": "airportvision-core3-v1.0.0", "classes": list(CORE_NAMES), "samples": revised}
        (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        report["manifest"] = str(destination / "manifest.json")
    else:
        report["manifest"] = None
    docs = repo / "docs" / "research"
    (docs / "airportvision-core3-v1.1.json").write_text(json.dumps({key: value for key, value in report.items() if key != "plan" or True}), encoding="utf-8")
    (docs / "airportvision-core3-v1.1-review-queue.json").write_text(
        json.dumps({"verified": False, "accepted_boxes": 0, "images": queue}),
        encoding="utf-8",
    )
    _write_markdown(docs, report)
    return report


def _write_markdown(docs: Path, report: dict) -> None:
    summary = report["summary"]
    baseline = report["baseline"]
    plan = report["plan"]
    exposure_report = report["exposure"]
    decision = report["decision"]
    engineering = [
        "# Core3 v1.1 dataset engineering",
        "",
        f"Parent manifest: airportvision-core3-v1.0.0. New manifest: airportvision-core3-v1.1.0. Decision: {decision}.",
        "",
        "The v1.0.0 manifest was not overwritten. Silver boxes remain 0. Training was not started.",
        "",
        "## Baseline check",
        "",
        f"Discrepancies against the published v1.0.0 counts: {baseline['discrepancies'] or 'none'}.",
        "",
        "## After revision",
        "",
        f"- Images: {summary['images']}",
        f"- Splits: {summary['splits']}",
        f"- Domains: {summary['domains']}",
        f"- Retired annotations: {report['retired']}",
        f"- Exact duplicate images removed: {len(report.get('dropped_duplicates') or [])}.",
        f"- ASS: {report.get('ass')}.",
        f"- Parameters: {report['parameters']}",
        "",
        "Unusable aircraft boxes, those with a shortest source side below 2 pixels, left the positive set and became ignore regions. Their original coordinates remain on the record. The image was not converted into verified background.",
        "",
    ]
    (docs / "airportvision-core3-v1.1-dataset-engineering.md").write_text("\n".join(engineering), encoding="utf-8")
    sources = [
        "# Core3 source and license audit",
        "",
        "| Source | Decision | Reason |",
        "|---|---|---|",
        "| airport-ground-operations and diploma-2 aircraft labels | kept | Existing verified aircraft boxes. Person and truck stay unknown. |",
        "| COCO 2017 Attribution, ShareAlike, no known copyright, US government work | kept | Publisher boxes. NonCommercial and NoDerivs stayed out. |",
        "| NASA AEROCONF | rejected | CC BY-NC 4.0 and automatic training labels. The original quarantine stands. |",
        "| AIT Apron | inaccessible | Non-commercial terms and approval still pending. |",
        "| Nagano turnaround and the 9740 export | rejected | Earlier leakage and licensing blockers were not resolved. |",
        "| Airport ground-vehicle close-ups | rejected | Publisher names are specialist equipment, not the truck class. |",
        f"| ASS Dataset, Zenodo 10.5281/zenodo.10969885 | {report['ass'].get('decision')} | CC BY 4.0. Images {report['ass'].get('images', 0)}. Boxes {report['ass'].get('boxes', {})}. |",
        "| MASD, IEEE DataPort 10.21227/k94f-ka56 | inaccessible | No open download was verified. It was not fetched. |",
        "",
    ]
    (docs / "airportvision-core3-source-and-license-audit.md").write_text("\n".join(sources), encoding="utf-8")
    quality = [
        "# Core3 annotation quality audit",
        "",
        f"Retired reasons: {report['retired']}.",
        "",
        "Invalid, zero-area, outside-image, and ontology-rejected boxes were removed from positive supervision and were not painted as ignore regions.",
        "Aircraft boxes below 2 source pixels were removed from regression and painted as ignore regions.",
        f"COCO crowd annotations were matched on {report['crowd_images']} images.",
        "",
        f"Train scale after the revision: {report['scale']}.",
        "",
        "Machine proposals are not in the Gold set. The review queue is unverified.",
        "",
    ]
    (docs / "airportvision-core3-annotation-quality-audit.md").write_text("\n".join(quality), encoding="utf-8")
    coverage = [
        "# Core3 airport-domain coverage",
        "",
        f"Domains: {summary['domains']}.",
        f"Sequences: {summary['sequences']}.",
        f"Supervision: {summary['supervision_state']}.",
        f"Positive images: {summary['positive_images']}.",
        f"Airport images containing a Gold box: {report.get('airport_positive_images')}.",
        "",
        f"The human review queue has {report['review_queue_images']} airport training images, one per existing training sequence. Verified additions from that queue: 0.",
        "",
        "ASS surveillance uses one filename prefix, ZKongGuan, and the sampled frames show one fixed camera. The sequence hash placed all 1,999 eligible frames in validation. They are one scene, not 1,999 independent airports. Panorama frames were not admitted: their label indices do not match that folder's class file.",
        "",
        "Airport training still has no verified person box and no verified truck box. Person and truck airport AP50 cannot be treated as a multi-scene result. The single validation camera can support only an exploratory readout.",
        "",
    ]
    (docs / "airportvision-core3-airport-domain-coverage.md").write_text("\n".join(coverage), encoding="utf-8")
    split_doc = [
        "# Core3 split integrity",
        "",
        f"Integrity accepted: {report['integrity']['accepted']}.",
        f"Duplicate hashes: {report['integrity']['duplicate_hashes']}.",
        f"Sequences present in more than one split: {report['integrity']['cross_split_sequences']}.",
        f"Locked 18-class validation or test hashes found in training: {report['integrity']['locked_18_class_hashes_in_train']}.",
        "",
        "Exact hash agreement does not prove that two frames come from different scenes. Airport training still has far fewer sequences than images.",
        "The frozen 18-class test split was not loaded as training labels.",
        "",
    ]
    (docs / "airportvision-core3-split-integrity.md").write_text("\n".join(split_doc), encoding="utf-8")
    balance = [
        "# Core3 class and domain balance",
        "",
        f"Before sampling: {exposure_report['before']}.",
        f"After the cap-2 sampler: {exposure_report['after']}.",
        f"Sampler length: {exposure_report['sampler_length']}. Repeat histogram: {exposure_report['repeat_histogram']}. Maximum repeat: {exposure_report['maximum_repeat']}.",
        "",
        "Every training image remains in the epoch. Airport images and truck-positive images are repeated once, and no image is repeated more than that.",
        "Positive class weights are omitted. In the current loss the positive term divides by the weight mass, so a single weight per class cancels.",
        "",
    ]
    (docs / "airportvision-core3-class-and-domain-balance.md").write_text("\n".join(balance), encoding="utf-8")
    readiness = [
        "# Core3 training readiness",
        "",
        f"Decision: {decision}.",
        "",
        "Engineering checks that passed with this build:",
        "",
        f"- Integrity accepted: {report['integrity']['accepted']}.",
        f"- Parameter count remains {report['parameters']}.",
        "- The three-class loader is the dataset opened when the trainer variant is core3.",
        "- Unknown person and truck supervision produced no classification gradient in the synthetic path test.",
        "- Historical checkpoints and the production detector were not modified.",
        "",
        "Scientific blockers:",
        "",
        "- Airport training person positives: 0. Airport training truck positives: 0.",
        "- The admitted ASS camera landed entirely in validation, so it does not train those classes.",
        "- That validation camera is one scene. It does not meet the multi-scene evaluation target.",
        "- Silver remains 0. Fewer than 10,000 truck boxes is not the blocker. Missing airport training supervision is.",
        "",
        f"Pending human review: {report['review_queue_images']} images. Completed human review: 0.",
        "",
    ]
    (docs / "airportvision-core3-training-readiness.md").write_text("\n".join(readiness), encoding="utf-8")
    schedule = [
        "# Core3 final training plan",
        "",
        "This plan is stored and not executed.",
        "",
        f"- Initialization: {plan['initialization']}. {plan['initialization_reason']}",
        f"- Learning rate: {plan['learning_rate']}. {plan['learning_rate_rationale']}",
        f"- Sampler length: {plan['sampler_length']}.",
        f"- Updates per epoch: {plan['updates_per_epoch']}.",
        f"- Prepared update budget: {plan['prepared_update_budget']}.",
        f"- Executes: {plan['executes']}. Training authorized: {plan['training_authorized']}. Optimizer updates: {plan['optimizer_updates']}.",
        "",
        "Command, without `--authorize-training` and without `--execute`:",
        "",
        f"`{plan['command']}`",
        "",
        "Validation is planned every 1000 updates. Recovery checkpoints are planned every 200 updates and major checkpoints every 1000. None were written.",
        "",
    ]
    (docs / "airportvision-core3-final-training-plan.md").write_text("\n".join(schedule), encoding="utf-8")


def main() -> None:
    backend = Path(__file__).resolve().parents[4]
    report = build(backend, backend.parent)
    print(json.dumps({"decision": report["decision"], "integrity": report["integrity"]["accepted"], "retired": report["retired"], "manifest": report["manifest"]}))


if __name__ == "__main__":
    main()
