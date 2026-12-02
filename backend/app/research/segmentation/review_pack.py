"""Operator review pack for the research map, cameras, repairs, and license.

This module writes review files and sample crops. It does not set verified,
does not assign official AVSS class ids, does not set trainingUse to allowed,
and does not treat a failed overlap test as proof of independent cameras.
"""

from __future__ import annotations

import hashlib
import html
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from app.research.segmentation.cameras import camera_overlap_diagnostics
from app.research.segmentation.coverage import recommend_group_split, sequence_class_sets
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.io import read_bgr, read_unchanged, write_image
from app.research.segmentation.mapping import SemanticClassMap, normalize_label
from app.research.segmentation.preview import compose_contact_sheet
from app.research.segmentation.raster import round_pixel
from app.research.segmentation.repairs import repair_approval_template, repair_status_report
from app.research.segmentation.splits import sequence_frames
from app.research.segmentation.topology import assess_repair

SEPARATION_PAIRS = (
    ("car", "other car"),
    ("car", "boarding bridge car"),
    ("boarding bridge", "boarding bridge car"),
)
SEPARATION_LABELS = ("car", "other car", "boarding bridge", "boarding bridge car")
RELATIONSHIPS = {"unknown", "same-camera", "independent", "overlapping-view"}
LOCKED_OUTPUT_NAMES = {"avss-seg-0.1.0", "aircraft-v1"}


def semantic_separation_report(mapping: SemanticClassMap) -> dict[str, object]:
    """List the three open name pairs. Research ids stay as they are."""

    by_name = {item.name: item for item in mapping.classes}
    pairs = []
    for left_name, right_name in SEPARATION_PAIRS:
        left = by_name.get(left_name)
        right = by_name.get(right_name)
        pairs.append(
            {
                "left": left_name,
                "right": right_name,
                "leftId": None if left is None else left.id,
                "rightId": None if right is None else right.id,
                "idsDistinct": left is not None and right is not None and left.id != right.id,
                "operatorDecision": "undecided",
                "approveChange": False,
                "officialAvssClassId": None,
                "status": "needs-operator",
            }
        )
    return {
        "verified": False,
        "officialAvssClassIds": False,
        "idsChanged": False,
        "pairs": pairs,
        "note": (
            "These research ids stay distinct until an operator approves a change. "
            "No official AVSS class id is inferred."
        ),
    }


def review_separation_decisions(mapping: SemanticClassMap, decisions: list[dict]) -> dict[str, object]:
    """Record an explicit merge request. This does not renumber ids or write a map."""

    current = {item.name: item.id for item in mapping.classes}
    by_pair = {
        (str(row.get("left")), str(row.get("right"))): row
        for row in decisions
        if isinstance(row, dict)
    }
    changes = []
    for left_name, right_name in SEPARATION_PAIRS:
        row = by_pair.get((left_name, right_name), {})
        decision = str(row.get("operatorDecision") or "undecided")
        explicit = row.get("approveChange") is True and bool(str(row.get("note") or "").strip())
        accepted = decision == "merge" and explicit
        changes.append(
            {
                "left": left_name,
                "right": right_name,
                "leftId": current.get(left_name),
                "rightId": current.get(right_name),
                "operatorDecision": decision,
                "accepted": accepted,
                "idsPreserved": True,
                "reason": (
                    "The merge is recorded for a later mask version. Research ids were not renumbered."
                    if accepted
                    else "Distinct research ids were preserved."
                ),
            }
        )
    return {
        "verified": False,
        "officialAvssClassIds": False,
        "mappingWritten": False,
        "idsPreserved": True,
        "currentIds": current,
        "changes": changes,
    }


def research_mapping_template(mapping: SemanticClassMap) -> dict[str, object]:
    """A 20-class research review. Downloading it does not verify the map."""

    return {
        "verified": False,
        "officialAvssClassIds": False,
        "officialAvssVerification": False,
        "trainingUse": "unresolved",
        "researchAttestation": {"checked": False, "note": "", "recordsVerifiedFlag": False},
        "classes": [
            {
                "id": item.id,
                "name": item.name,
                "proposedFrom": list(item.proposed_from),
                "status": item.status,
                "operatorDecision": "undecided",
                "officialAvssClassId": None,
            }
            for item in mapping.classes
        ],
        "note": (
            "Research-id attestation is separate from official AVSS id verification. "
            "This file does not set verified or trainingUse."
        ),
    }


def accept_research_attestation(payload: dict) -> dict[str, object]:
    """Read an operator file and leave verified false."""

    attestation = payload.get("researchAttestation") if isinstance(payload.get("researchAttestation"), dict) else {}
    checked = attestation.get("checked") is True and bool(str(attestation.get("note") or "").strip())
    classes = [row for row in payload.get("classes") or [] if isinstance(row, dict)]
    approved = [row for row in classes if row.get("operatorDecision") == "approve-research-id"]
    return {
        "verified": False,
        "officialAvssClassIds": False,
        "officialAvssVerification": False,
        "trainingUse": "unresolved",
        "ignoredVerificationClaim": payload.get("verified") is True or payload.get("officialAvssVerification") is True,
        "ignoredTrainingClaim": payload.get("trainingUse") == "allowed",
        "researchAttestationRecorded": checked,
        "classesAttested": len(approved),
        "classCount": len(classes),
        "mapUpdated": False,
        "note": "The research attestation was not copied onto verified. Official AVSS ids stay unassigned.",
    }


def validate_research_decisions(mapping: SemanticClassMap, payload: dict) -> dict[str, object]:
    """Check a research-review file against the current map. The map file is not written."""

    expected = {item.id: item for item in mapping.classes}
    classes = payload.get("classes") if isinstance(payload.get("classes"), list) else []
    problems = []
    if not isinstance(payload.get("classes"), list):
        problems.append("classes is not a list")
    seen: set[int] = set()
    approved = 0
    for row in classes:
        if not isinstance(row, dict):
            problems.append("A class row is not an object.")
            continue
        class_id = row.get("id")
        name = str(row.get("name") or "")
        decision = str(row.get("operatorDecision") or "undecided")
        item = expected.get(class_id)
        if item is None:
            problems.append(f"{name or class_id}: id is not in the research map")
        elif item.name != name:
            problems.append(f"{name}: name does not match research class {item.name}")
        if class_id in seen:
            problems.append(f"{name or class_id}: duplicate id")
        if isinstance(class_id, int):
            seen.add(class_id)
        if decision != "approve-research-id":
            problems.append(f"{name or class_id}: operator decision is {decision}")
        else:
            approved += 1
        if row.get("officialAvssClassId") is not None:
            problems.append(f"{name or class_id}: an official AVSS class id was supplied")
    for item in mapping.classes:
        if item.id not in seen:
            problems.append(f"{item.name}: missing from the attestation")
    distinct_names = ("car", "other car", "boarding bridge", "boarding bridge car")
    distinct_ids = {item.name: item.id for item in mapping.classes if item.name in distinct_names}
    distinct_preserved = len(distinct_ids) == 4 and len(set(distinct_ids.values())) == 4
    if not distinct_preserved:
        problems.append("car, other car, boarding bridge, and boarding bridge car do not have four distinct research ids")
    attestation = payload.get("researchAttestation") if isinstance(payload.get("researchAttestation"), dict) else {}
    note = str(attestation.get("note") or "").strip()
    checked = attestation.get("checked") is True and bool(note)
    missing = []
    if not checked:
        missing.append(
            "Operator visual attestation is unchecked. Independent review of the source crops and semantic distinctions has not been recorded."
        )
    missing.append("AVSS training permission has not been established. trainingUse stays unresolved.")
    return {
        "mappingVersion": mapping.mapping_version,
        "classCount": len(mapping.classes),
        "decisionCount": len(classes),
        "decisionsApproveResearchId": approved,
        "allApproveResearchId": approved == len(mapping.classes) and not problems,
        "idsMatchMap": not problems,
        "distinctIdsPreserved": distinct_preserved,
        "distinctIds": distinct_ids,
        "verified": False,
        "officialAvssClassIds": False,
        "officialAvssVerification": False,
        "trainingUse": "unresolved",
        "researchAttestationChecked": attestation.get("checked") is True,
        "researchAttestationRecorded": checked,
        "independentVerificationComplete": False,
        "ignoredVerificationClaim": payload.get("verified") is True or payload.get("officialAvssVerification") is True,
        "ignoredTrainingClaim": payload.get("trainingUse") == "allowed",
        "mapUpdated": False,
        "sourceAnnotationsModified": False,
        "datasetsModified": False,
        "trainingStarted": False,
        "problems": problems,
        "attestationNote": note,
        "missingAttestations": missing,
        "note": (
            "Class decisions were checked against the research map. verified stays false and trainingUse stays unresolved. "
            "No official AVSS class id was assigned."
        ),
    }


def camera_relationship_template(sequence_ids: list[str]) -> dict[str, object]:
    names = sorted(set(sequence_ids))
    return {
        "camerasConfirmed": False,
        "independenceInferredFromOverlap": False,
        "operatorNote": "",
        "relationships": [
            {"left": left, "right": right, "relationship": "unknown", "note": ""}
            for left, right in itertools.combinations(names, 2)
        ],
        "note": (
            "Set each relationship explicitly. A failed overlap test does not fill these rows "
            "and does not prove the folders are independent cameras."
        ),
    }


def interpret_camera_record(payload: dict, *, overlap_found: bool = False) -> dict[str, object]:
    """Accept only an explicit operator record. Overlap evidence cannot confirm independence."""

    rows = [row for row in payload.get("relationships") or [] if isinstance(row, dict)]
    explicit = []
    unknown = []
    for row in rows:
        relationship = str(row.get("relationship") or "unknown")
        noted = bool(str(row.get("note") or "").strip())
        if relationship in RELATIONSHIPS - {"unknown"} and noted:
            explicit.append(row)
        else:
            unknown.append({"left": row.get("left"), "right": row.get("right"), "relationship": relationship})
    confirmed = (
        payload.get("camerasConfirmed") is True
        and bool(str(payload.get("operatorNote") or "").strip())
        and bool(rows)
        and not unknown
    )
    return {
        "camerasConfirmed": confirmed,
        "independenceInferredFromOverlap": False,
        "overlapFound": overlap_found,
        "overlapIsNotIndependence": not overlap_found,
        "explicitRelationships": len(explicit),
        "unknownRelationships": unknown,
        "trainingAuthorized": False,
        "note": (
            "Camera confirmation comes only from the operator record. "
            "No overlap match is not evidence that the folders are independent cameras."
        ),
    }


def validate_supplied_license(paths: list[Path]) -> dict[str, object]:
    """Read only the files the caller supplies. Do not turn them into trainingUse allowed."""

    documents = []
    for path in paths:
        if not path.is_file():
            documents.append({"path": str(path), "found": False})
            continue
        raw = path.read_bytes()
        documents.append(
            {
                "path": str(path),
                "found": True,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
                "appliedAsAuthorization": False,
            }
        )
    return {
        "trainingUse": "unresolved",
        "licenseApplied": False,
        "documents": documents,
        "note": (
            "No supplied document was copied onto the mapping as a training authorization. "
            "trainingUse stays unresolved when data-use terms are missing or unapplied."
        ),
    }


def dataset_freeze_report(
    mapping: SemanticClassMap,
    *,
    separation: dict[str, object],
    repairs: dict[str, object],
    cameras: dict[str, object],
    split: dict[str, object],
    coverage: dict[str, object],
    license_report: dict[str, object],
    pixel_coverage: dict[str, object] | None = None,
) -> dict[str, object]:
    uncertain = [
        f"{pair['left']} / {pair['right']}"
        for pair in separation.get("pairs") or []
        if pair.get("operatorDecision") == "undecided" or pair.get("status") == "needs-operator"
    ]
    return {
        "mappingVersion": mapping.mapping_version,
        "verified": False,
        "officialAvssClassIds": False,
        "trainingUse": "unresolved",
        "trainingAuthorized": False,
        "measuredAccuracy": None,
        "readiness": "BLOCK",
        "approvedMapping": [
            {
                "id": item.id,
                "name": item.name,
                "status": item.status,
                "proposedFrom": list(item.proposed_from),
                "officialAvssClassId": None,
            }
            for item in mapping.classes
        ],
        "uncertainClasses": uncertain,
        "polygonRepairs": repairs,
        "cameraGrouping": {
            "camerasConfirmed": False,
            "independenceInferred": False,
            "possibleOverlaps": cameras.get("possibleOverlaps") or [],
            "overlapResult": cameras.get("overlapResult"),
        },
        "candidateSplit": {
            "provisional": True,
            "groupsConfirmed": False,
            "recommended": split.get("recommended"),
            "frameCounts": split.get("frameCounts"),
            "missingClasses": split.get("missingClasses"),
            "missingClassCount": split.get("missingClassCount"),
        },
        "classCoverage": {"labels": coverage, "pixels": pixel_coverage},
        "license": license_report,
        "remainingHumanDecisions": [
            "Decide car / other car, car / boarding bridge car, and boarding bridge / boarding bridge car.",
            "Attest the 20 AirportVision research ids. That attestation does not set verified and does not assign official AVSS ids.",
            "Approve or reject each of the polygon repair candidates. Group actions apply only after that group is reviewed.",
            "Record the camera relationship for every folder pair. Do not treat a failed overlap test as independence.",
            "Approve or replace the provisional folder split.",
            "Supply the data-use terms before trainingUse can leave unresolved.",
        ],
        "nextAction": (
            "Complete the human reviews listed here. Do not start AVSS training while readiness is BLOCK."
        ),
    }


def write_dataset_review(
    roots: list[Path],
    destination: Path,
    mapping: SemanticClassMap,
    *,
    repair_rows: list[dict] | None = None,
    dataset_dir: Path | None = None,
    license_paths: list[Path] | None = None,
    examples_per_class: int = 3,
    camera_samples: int = 4,
) -> dict[str, object]:
    """Write the review pack. Source JSON and existing dataset directories are not modified."""

    if destination.name in LOCKED_OUTPUT_NAMES:
        raise SegmentationDataError(f"Refusing to write the review pack over {destination.name}.")
    destination.mkdir(parents=True, exist_ok=True)
    separation = semantic_separation_report(mapping)
    separation_dir = destination / "separation"
    _write_separation_examples(roots, separation_dir, examples_per_class)
    _emit(separation_dir / "separation.json", separation)
    mapping_dir = destination / "mapping"
    examples = _write_class_examples(roots, mapping_dir / "crops", [item.name for item in mapping.classes], 1)
    mapping_document = research_mapping_template(mapping)
    mapping_document["examples"] = examples
    _emit(mapping_dir / "research-mapping-review.json", mapping_document)
    (mapping_dir / "research-mapping-review.html").write_text(_mapping_page(mapping_document), encoding="utf-8")
    camera_dir = destination / "cameras"
    cameras = _write_camera_pack(roots, camera_dir, camera_samples)
    repair_dir = destination / "repairs"
    repair_document = _write_repair_pack(roots, repair_dir, repair_rows or [])
    license_report = validate_supplied_license(license_paths or [])
    _emit(destination / "license" / "license-validation.json", license_report)
    coverage = sequence_class_sets(roots)
    try:
        split = recommend_group_split(coverage)
    except ValueError:
        split = {
            "provisional": True,
            "groupsConfirmed": False,
            "recommended": None,
            "frameCounts": coverage.get("frameCounts"),
            "missingClasses": {},
            "missingClassCount": None,
            "note": "A provisional split needs at least three sequence folders.",
        }
    pixels = None if dataset_dir is None else _pixel_coverage(dataset_dir)
    freeze = dataset_freeze_report(
        mapping,
        separation=separation,
        repairs=repair_document["status"],
        cameras=cameras,
        split=split,
        coverage=coverage,
        license_report=license_report,
        pixel_coverage=pixels,
    )
    _emit(destination / "freeze-report.json", freeze)
    (destination / "index.html").write_text(_index_page(freeze), encoding="utf-8")
    return freeze


def _write_separation_examples(roots: list[Path], destination: Path, per_class: int) -> None:
    chosen = _select_examples(roots, list(SEPARATION_LABELS), per_class)
    crops = destination / "crops"
    written = []
    for row in chosen:
        path = _write_crop(roots, crops, row)
        if path is not None:
            written.append({**row, "crop": path.name})
    _emit(destination / "examples.json", {"examples": written, "officialAvssClassIds": False, "verified": False})
    (destination / "separation.html").write_text(_separation_page(written), encoding="utf-8")


def _write_class_examples(roots: list[Path], destination: Path, labels: list[str], per_class: int) -> list[dict]:
    chosen = _select_examples(roots, labels, per_class)
    written = []
    for row in chosen:
        path = _write_crop(roots, destination, row)
        if path is not None:
            written.append({**row, "crop": path.name})
    return written


def _select_examples(roots: list[Path], labels: list[str], per_class: int) -> list[dict]:
    wanted = set(labels)
    found: dict[str, list[dict]] = {label: [] for label in labels}
    for sequence_id, annotation, _image in sequence_frames(roots):
        before = annotation.read_bytes()
        try:
            payload = json.loads(before.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            continue
        if annotation.read_bytes() != before:
            raise SegmentationDataError(f"Review scan wrote {annotation.name}.")
        for index, shape in enumerate(payload.get("shapes") or []):
            if not isinstance(shape, dict):
                continue
            name = normalize_label(str(shape.get("label") or ""))
            if name not in wanted:
                continue
            points = _points(shape)
            if points is None:
                continue
            area = _box_area(points)
            found[name].append(
                {
                    "label": name,
                    "sequenceId": sequence_id,
                    "annotation": annotation.name,
                    "shapeIndex": index,
                    "area": area,
                }
            )
    chosen = []
    for label in labels:
        rows = found.get(label) or []
        if not rows:
            continue
        rows.sort(key=lambda item: (item["area"], item["sequenceId"], item["annotation"], item["shapeIndex"]))
        if len(rows) <= per_class:
            picked = rows
        else:
            indexes = {round(position * (len(rows) - 1) / max(per_class - 1, 1)) for position in range(per_class)}
            picked = [rows[index] for index in sorted(indexes)]
        for row in picked:
            chosen.append({key: value for key, value in row.items() if key != "area"})
    return chosen


def _write_crop(roots: list[Path], destination: Path, row: dict) -> Path | None:
    folder = next((path for path in roots if path.name == row["sequenceId"]), None)
    if folder is None:
        return None
    annotation = folder / str(row["annotation"])
    before = annotation.read_bytes()
    payload = json.loads(before.decode("utf-8"))
    shape = (payload.get("shapes") or [])[int(row["shapeIndex"])]
    points = _points(shape)
    image_name = payload.get("imagePath") if isinstance(payload.get("imagePath"), str) else annotation.with_suffix(".jpg").name
    image = read_bgr(folder / image_name)
    if image is None or points is None:
        return None
    crop = _crop_polygon(image, points)
    if crop is None:
        return None
    sample_id = f"{row['label'].replace(' ', '-')}-{row['sequenceId']}-{annotation.stem}-{row['shapeIndex']}"
    path = destination / f"{sample_id}.png"
    destination.mkdir(parents=True, exist_ok=True)
    if not write_image(path, crop):
        raise SegmentationDataError(f"Could not write {path.name}.")
    if annotation.read_bytes() != before:
        raise SegmentationDataError(f"Review crop wrote {annotation.name}.")
    return path


def _write_camera_pack(roots: list[Path], destination: Path, samples: int) -> dict[str, object]:
    diagnostic = camera_overlap_diagnostics(roots, samples_per_sequence=samples)
    diagnostic["camerasConfirmed"] = False
    diagnostic["independenceInferred"] = False
    if diagnostic.get("possibleOverlaps"):
        diagnostic["overlapResult"] = (
            "At least one sampled pair met the overlap threshold. That is a review item, not a camera id."
        )
    else:
        diagnostic["overlapResult"] = (
            "No sampled pair met the overlap threshold. This is not proof that the folders are independent cameras."
        )
    sheets = _camera_sheets(roots, destination / "sheets", samples)
    diagnostic["sheets"] = sheets
    names = list((diagnostic.get("samplesPerSequence") or {}).keys())
    _emit(destination / "camera-identity.json", diagnostic)
    _emit(destination / "camera-relationships.json", camera_relationship_template(names))
    (destination / "camera-identity.html").write_text(_camera_page(diagnostic, names), encoding="utf-8")
    return diagnostic


def _camera_sheets(roots: list[Path], destination: Path, samples: int) -> dict[str, str]:
    grouped: dict[str, list[Path]] = {}
    for sequence_id, _annotation, image in sequence_frames(roots):
        grouped.setdefault(sequence_id, []).append(image)
    written = {}
    destination.mkdir(parents=True, exist_ok=True)
    for name, paths in sorted(grouped.items()):
        picked = _spread(paths, samples)
        tiles = []
        for path in picked:
            image = read_bgr(path)
            if image is None:
                continue
            frame = _limit(_label_image(image, f"{name} {path.name}"), 360)
            tiles.append(frame)
            landmark = _center_crop(image)
            if landmark is not None:
                tiles.append(_limit(_label_image(landmark, f"{name} center"), 360))
        if not tiles:
            continue
        sheet = compose_contact_sheet(tiles, columns=2)
        output = destination / f"{name}.png"
        if not write_image(output, sheet):
            raise SegmentationDataError(f"Could not write {output.name}.")
        written[name] = output.name
    return written


def _write_repair_pack(roots: list[Path], destination: Path, rows: list[dict]) -> dict[str, object]:
    template = repair_approval_template(rows)
    previews = []
    preview_dir = destination / "previews"
    for row in rows:
        path = _write_repair_preview(roots, preview_dir, row)
        if path is not None:
            previews.append(
                {
                    "sequenceId": row.get("sequenceId"),
                    "annotation": row.get("annotation"),
                    "shapeIndex": row.get("shapeIndex"),
                    "severity": row.get("severity"),
                    "crop": path.name,
                }
            )
    template["previewCount"] = len(previews)
    template["sourceModified"] = False
    status = repair_status_report(rows, template)
    _emit(destination / "repair-review.json", template)
    (destination / "repair-review.html").write_text(_repair_page(template, previews), encoding="utf-8")
    return {"template": template, "status": status, "previews": len(previews)}


def _write_repair_preview(roots: list[Path], destination: Path, row: dict) -> Path | None:
    sequence = str(row.get("sequenceId") or "")
    folder = next((path for path in roots if path.name == sequence), None)
    if folder is None:
        return None
    annotation = folder / str(row.get("annotation"))
    if not annotation.is_file():
        return None
    before = annotation.read_bytes()
    payload = json.loads(before.decode("utf-8"))
    shapes = payload.get("shapes") or []
    index = int(row.get("shapeIndex") or 0)
    if index >= len(shapes) or not isinstance(shapes[index], dict):
        return None
    points = _points(shapes[index])
    if points is None:
        return None
    image_name = payload.get("imagePath") if isinstance(payload.get("imagePath"), str) else annotation.with_suffix(".jpg").name
    image = read_bgr(folder / image_name)
    if image is None:
        return None
    assessment = assess_repair(
        points,
        int(payload["imageWidth"]),
        int(payload["imageHeight"]),
        label=str(shapes[index].get("label") or ""),
        class_id=1,
    )
    if assessment.mask is None or assessment.crop is None:
        if annotation.read_bytes() != before:
            raise SegmentationDataError(f"Repair preview wrote {annotation.name}.")
        return None
    from app.research.segmentation.preview import write_repair_preview

    sample_id = f"{sequence}-{annotation.stem}-{row.get('severity')}-{index}"
    written = write_repair_preview(destination, sample_id, image, points, assessment.mask, assessment.crop)
    if annotation.read_bytes() != before:
        raise SegmentationDataError(f"Repair preview wrote {annotation.name}.")
    return Path(written)


def _pixel_coverage(dataset_dir: Path) -> dict[str, object]:
    samples_path = dataset_dir / "samples.jsonl"
    if not samples_path.is_file():
        return {"present": False}
    present: dict[str, set[int]] = {}
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("status") != "written":
            continue
        mask = read_unchanged(dataset_dir / str(row.get("mask") or ""))
        if mask is None:
            continue
        split = str(row.get("split") or "unassigned")
        values = present.setdefault(split, set())
        values.update(int(value) for value in np.unique(mask) if int(value) != 255)
    return {"present": True, "classIdsBySplit": {split: sorted(values) for split, values in sorted(present.items())}}


def _crop_polygon(image: np.ndarray, points: list[tuple[float, float]]) -> np.ndarray | None:
    height, width = image.shape[:2]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x0 = max(0, int(min(xs)) - 16)
    y0 = max(0, int(min(ys)) - 16)
    x1 = min(width, int(max(xs)) + 17)
    y1 = min(height, int(max(ys)) + 17)
    if x1 <= x0 or y1 <= y0:
        return None
    crop = image[y0:y1, x0:x1].copy()
    contour = np.array([[round_pixel(x - x0), round_pixel(y - y0)] for x, y in points], dtype=np.int32)
    if len(contour) >= 2:
        cv2.polylines(crop, [contour], True, (0, 255, 255), 2)
    return _limit(crop, 480)


def _center_crop(image: np.ndarray) -> np.ndarray | None:
    height, width = image.shape[:2]
    x0, x1 = width // 3, width - width // 3
    y0, y1 = height // 3, height - height // 3
    if x1 <= x0 or y1 <= y0:
        return None
    return image[y0:y1, x0:x1].copy()


def _label_image(image: np.ndarray, text: str) -> np.ndarray:
    labeled = image.copy()
    cv2.rectangle(labeled, (0, 0), (labeled.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(labeled, text[:80], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return labeled


def _limit(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale >= 1:
        return image
    return cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)


def _spread(paths: list[Path], count: int) -> list[Path]:
    if len(paths) <= count:
        return list(paths)
    indexes = {round(position * (len(paths) - 1) / (count - 1)) for position in range(count)}
    return [paths[index] for index in sorted(indexes)]


def _points(shape: dict) -> list[tuple[float, float]] | None:
    raw = shape.get("points")
    if not isinstance(raw, list) or len(raw) < 3:
        return None
    points = []
    for point in raw:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            return None
        points.append((float(point[0]), float(point[1])))
    return points


def _box_area(points: list[tuple[float, float]]) -> float:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))


def _emit(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def _separation_page(examples: list[dict]) -> str:
    cards = []
    for row in examples:
        cards.append(
            "<figure>"
            f"<img src=\"crops/{html.escape(str(row['crop']))}\" alt=\"{html.escape(str(row['label']))}\">"
            f"<figcaption>{html.escape(str(row['label']))} id stays on its current research class. "
            f"{html.escape(str(row['sequenceId']))} / {html.escape(str(row['annotation']))}</figcaption>"
            "</figure>"
        )
    return _page(
        "Semantic separation review",
        "<p class=\"banner\">car, other car, boarding bridge, and boarding bridge car keep their current research ids. "
        "This page does not merge them and does not assign official AVSS ids.</p>"
        "<p>Open pairs: car / other car, car / boarding bridge car, boarding bridge / boarding bridge car.</p>"
        + "".join(cards),
    )


def _mapping_page(document: dict) -> str:
    rows = []
    for index, item in enumerate(document["classes"]):
        example = next((row for row in document.get("examples") or [] if row["label"] == item["name"]), None)
        image = ""
        if example is not None:
            image = f"<img src=\"crops/{html.escape(str(example['crop']))}\" alt=\"{html.escape(item['name'])}\">"
        rows.append(
            "<tr>"
            f"<td>{item['id']}</td><td>{html.escape(item['name'])}</td><td>{html.escape(item['status'])}</td>"
            f"<td>{image}</td><td>null</td>"
            f"<td><select data-class=\"{index}\">"
            "<option value=\"undecided\" selected>undecided</option>"
            "<option value=\"approve-research-id\">approve research id</option>"
            "<option value=\"reject\">reject</option>"
            "</select></td></tr>"
        )
    payload = json.dumps(
        [{"id": item["id"], "name": item["name"]} for item in document["classes"]]
    )
    body = (
        "<p class=\"banner\">Approving a research id does not set verified and does not assign an official AVSS class id. "
        f"trainingUse stays {html.escape(str(document['trainingUse']))}.</p>"
        "<h1>AirportVision research classes</h1>"
        "<table><thead><tr><th>Research id</th><th>Name</th><th>Status</th><th>Source crop</th>"
        "<th>Official AVSS id</th><th>Research decision</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        "<h1>Separate attestations</h1>"
        "<label><input id=\"research\" type=\"checkbox\"> I have reviewed these AirportVision research ids.</label>"
        "<p><input id=\"research-note\" type=\"text\" placeholder=\"Research attestation note\"></p>"
        "<label><input id=\"official\" type=\"checkbox\" disabled> Official AVSS id verification stays off.</label>"
        "<p><button id=\"download\" type=\"button\">Download research review</button></p>"
        f"<script>const classes = {payload};"
        "document.getElementById('download').addEventListener('click', () => {"
        "const decisions = classes.map((item, index) => Object.assign({}, item, {"
        "operatorDecision: document.querySelector(`select[data-class=\"${index}\"]`).value,"
        "officialAvssClassId: null}));"
        "const body = JSON.stringify({verified: false, officialAvssClassIds: false, officialAvssVerification: false,"
        "trainingUse: 'unresolved', researchAttestation: {checked: document.getElementById('research').checked,"
        "note: document.getElementById('research-note').value, recordsVerifiedFlag: false}, classes: decisions}, null, 2);"
        "const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([body], {type: 'application/json'}));"
        "link.download = 'research-mapping-attestation.json'; link.click();});</script>"
    )
    return _page("Research mapping review", body)


def _camera_page(diagnostic: dict, names: list[str]) -> str:
    sheets = diagnostic.get("sheets") or {}
    figures = []
    for name in names:
        sheet = sheets.get(name)
        if sheet:
            figures.append(
                f"<figure><img src=\"sheets/{html.escape(str(sheet))}\" alt=\"{html.escape(name)}\">"
                f"<figcaption>Folder {html.escape(name)}. Frames and center crops are for comparison.</figcaption></figure>"
            )
    pair_rows = []
    for pair in diagnostic.get("pairs") or []:
        pair_rows.append(
            "<tr>"
            f"<td>{html.escape(str(pair['left']))}</td><td>{html.escape(str(pair['right']))}</td>"
            f"<td>{pair['medianOrbInliers']}</td><td>{pair['minDhashDistance']}</td>"
            f"<td>{'review' if pair.get('possibleOverlap') else 'below threshold'}</td>"
            "</tr>"
        )
    body = (
        "<p class=\"banner\">A folder name is not a camera id. No sampled overlap is not proof of independent cameras. "
        "camerasConfirmed stays false until an operator records every relationship.</p>"
        f"<p>{html.escape(str(diagnostic.get('overlapResult') or ''))}</p>"
        + "".join(figures)
        + "<table><thead><tr><th>Left</th><th>Right</th><th>Median ORB inliers</th><th>Minimum dHash</th><th>Overlap test</th></tr></thead><tbody>"
        + "".join(pair_rows)
        + "</tbody></table>"
        "<p>Edit camera-relationships.json. Leave relationship as unknown until the relationship is known.</p>"
    )
    return _page("Camera identity review", body)


def _repair_page(template: dict, previews: list[dict]) -> str:
    preview_name = {
        (str(row["sequenceId"]), str(row["annotation"]), int(row["shapeIndex"])): row["crop"]
        for row in previews
    }
    rows = []
    for index, row in enumerate(template["decisions"]):
        key = (str(row.get("sequenceId")), str(row.get("annotation")), int(row.get("shapeIndex")))
        crop = preview_name.get(key)
        image = f"<img src=\"previews/{html.escape(crop)}\" alt=\"repair preview\">" if crop else ""
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('severity')))}</td>"
            f"<td>{html.escape(str(row.get('sequenceId')))}</td>"
            f"<td>{html.escape(str(row.get('annotation')))}</td>"
            f"<td>{row.get('shapeIndex')}</td>"
            f"<td>{html.escape(str(row.get('label')))}</td>"
            f"<td>{image}</td>"
            f"<td><select data-row=\"{index}\">"
            "<option value=\"undecided\" selected>undecided</option>"
            "<option value=\"approve\">approve</option>"
            "<option value=\"reject\">reject</option>"
            "</select></td></tr>"
        )
    groups = []
    for index, group in enumerate(template["groupActions"]):
        groups.append(
            "<p>"
            f"<strong>{html.escape(str(group['severity']))}</strong> "
            f"<select data-group=\"{index}\"><option value=\"none\" selected>none</option>"
            "<option value=\"approve-remaining\">approve remaining</option>"
            "<option value=\"reject-remaining\">reject remaining</option></select> "
            f"<label><input data-group-reviewed=\"{index}\" type=\"checkbox\"> group reviewed</label> "
            f"<input data-group-note=\"{index}\" type=\"text\" placeholder=\"Group note\">"
            "</p>"
        )
    payload = json.dumps(
        [
            {
                "sequenceId": row.get("sequenceId"),
                "annotation": row.get("annotation"),
                "shapeIndex": row.get("shapeIndex"),
                "severity": row.get("severity"),
                "label": row.get("label"),
            }
            for row in template["decisions"]
        ]
    )
    body = (
        "<p class=\"banner\">Original LabelMe JSON and the current mask version stay unchanged. "
        "Approved rows can be applied only into a new dataset id. This page does not apply them.</p>"
        "<p>The left side of a preview is the original ring. The right side is the repair candidate. "
        "Red marks the candidate class pixels. Ignore pixels stay unpainted.</p>"
        + "".join(groups)
        + "<table><thead><tr><th>Severity</th><th>Folder</th><th>Annotation</th><th>Shape</th><th>Label</th>"
        "<th>Preview</th><th>Decision</th></tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
        "<p><input id=\"note\" type=\"text\" placeholder=\"Operator note\"></p>"
        "<p><button id=\"download\" type=\"button\">Download repair decisions</button></p>"
        f"<script>const rows = {payload};"
        "document.getElementById('download').addEventListener('click', () => {"
        "const decisions = rows.map((row, index) => Object.assign({}, row, {"
        "operatorDecision: document.querySelector(`select[data-row=\"${index}\"]`).value, approved: false,"
        "candidateDecision: 'accepted-candidate'}));"
        "const groupActions = ['severe','moderate','mild'].map((severity, index) => ({severity, "
        "action: document.querySelector(`select[data-group=\"${index}\"]`).value, "
        "groupReviewed: document.querySelector(`input[data-group-reviewed=\"${index}\"]`).checked, "
        "note: document.querySelector(`input[data-group-note=\"${index}\"]`).value}));"
        "const body = JSON.stringify({reviewed: false, operatorNote: document.getElementById('note').value, "
        "appliesRepairs: false, groupActions, decisions}, null, 2);"
        "const link = document.createElement('a'); link.href = URL.createObjectURL(new Blob([body], {type: 'application/json'}));"
        "link.download = 'repair-decisions.json'; link.click();});</script>"
    )
    return _page("Polygon repair review", body)


def _index_page(freeze: dict) -> str:
    items = "".join(f"<li>{html.escape(str(item))}</li>" for item in freeze["remainingHumanDecisions"])
    return _page(
        "Dataset freeze review",
        "<p class=\"banner\">Readiness is BLOCK. verified is false. trainingUse is unresolved. "
        "This pack does not authorize training.</p>"
        f"<p>Mapping version {html.escape(str(freeze['mappingVersion']))}. "
        f"Uncertain classes: {html.escape(', '.join(freeze['uncertainClasses']) or 'none')}.</p>"
        "<ul>"
        "<li><a href=\"separation/separation.html\">Semantic separation crops</a></li>"
        "<li><a href=\"mapping/research-mapping-review.html\">Research mapping review</a></li>"
        "<li><a href=\"cameras/camera-identity.html\">Camera identity sheets</a></li>"
        "<li><a href=\"repairs/repair-review.html\">Polygon repair review</a></li>"
        "<li><a href=\"freeze-report.json\">Freeze report</a></li>"
        "</ul>"
        f"<h1>Remaining human decisions</h1><ol>{items}</ol>"
        f"<p>{html.escape(str(freeze['nextAction']))}</p>",
    )


def _page(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
body {{ font-family: sans-serif; margin: 24px; }}
table {{ border-collapse: collapse; width: 100%; margin: 16px 0 32px; }}
th, td {{ border: 1px solid #ccc; padding: 6px 8px; text-align: left; vertical-align: top; }}
th {{ background: #f4f4f4; }}
img {{ max-width: 420px; height: auto; }}
figure {{ display: inline-block; margin: 8px; vertical-align: top; }}
.banner {{ background: #fff4d6; border: 1px solid #e0c36a; padding: 12px 16px; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
