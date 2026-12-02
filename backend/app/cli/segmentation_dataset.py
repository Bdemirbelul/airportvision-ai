"""Prepare a LabelMe semantic segmentation dataset without training.

Run from the backend directory:

    python -m app.cli.segmentation_dataset inventory --root <folder> --output inventory.json
    python -m app.cli.segmentation_dataset propose-mapping --root <folder> --output mapping.json
    python -m app.cli.segmentation_dataset validate --root <folder> --mapping mapping.json --accept-proposed
    python -m app.cli.segmentation_dataset split --root <folder> --seed 4101 --output split.json
    python -m app.cli.segmentation_dataset preview --root <folder> --mapping mapping.json --output <dir> --limit 5 --accept-proposed
    python -m app.cli.segmentation_dataset export --root <folder> --id avss-seg-0.1.0 --mapping mapping.json --output <dir> --seed 4101 --accept-proposed
    python -m app.cli.segmentation_dataset readiness --root <folder> --mapping mapping.json --output <qa-dir> --dataset <export-dir> --accept-proposed

``--accept-proposed`` uses an unverified map for a provisional export. It does not approve labels or set trainingUse to allowed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.export import export_segmentation
from app.research.segmentation.io import read_bgr
from app.research.segmentation.audit import audit_polygons, mapping_review
from app.research.segmentation.leakage import cross_split_similarity
from app.research.segmentation.mapping import (
    counts_from_inventory,
    inventory_labels,
    load_mapping,
    propose_mapping,
    training_blockers,
    write_mapping,
)
from app.research.segmentation.preview import write_boundary_preview, write_preview, write_repair_preview
from app.research.segmentation.readiness import training_readiness
from app.research.segmentation.raster import rasterize_polygons
from app.research.segmentation.splits import assign_sequence_splits, load_group_confirmation, sequence_frames
from app.research.segmentation.validate import validate_dataset


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    roots = [Path(path) for path in (getattr(args, "root", None) or [])]
    missing = [str(path) for path in roots if not path.is_dir()]
    if missing:
        print("Folder not found: " + ", ".join(missing), file=sys.stderr)
        return 2
    try:
        return _run(args, roots)
    except SegmentationDataError as exc:
        print(exc.message, file=sys.stderr)
        return 2


def _run(args: argparse.Namespace, roots: list[Path]) -> int:
    if args.command == "inventory":
        document = inventory_labels(roots)
        _emit(document, args.output)
        print(
            f"Frames {document['frames']}. Labels {len(document['labels'])}. "
            f"Case conflicts {len(document['caseConflicts'])}. "
            f"Synonym conflicts {len(document['synonymConflicts'])}."
        )
        return 0
    if args.command == "propose-mapping":
        counts = counts_from_inventory(inventory_labels(roots))
        write_mapping(Path(args.output), propose_mapping(counts))
        print(f"Wrote an unverified mapping to {args.output}. trainingUse remains unresolved.")
        return 0
    if args.command == "repair-template":
        return _repair_template(args)
    if args.command == "contact-sheet":
        return _contact_sheet(args, roots)
    if args.command == "camera-overlap":
        return _camera_overlap(args, roots)
    if args.command == "split-coverage":
        return _split_coverage(args, roots)
    mapping = load_mapping(Path(args.mapping))
    if args.command == "validate":
        summary = validate_dataset(roots, mapping, accept_proposed=args.accept_proposed)
        summary["blockers"] = training_blockers(mapping, groups_confirmed=False)
        _emit(summary, args.output)
        print(
            f"Frames {summary['frames']}. Size mismatches {summary['sizeMismatches']}. "
            f"Invalid polygons {summary['invalidPolygons']}. Unknown labels {len(summary['unknownLabels'])}."
        )
        for blocker in summary["blockers"]:
            print(f"Blocked: {blocker}")
        return 3 if args.strict and summary["blockers"] else 0
    if args.command == "split":
        confirmed = load_group_confirmation(Path(args.confirmation) if args.confirmation else None)
        document = assign_sequence_splits(roots, args.seed, groups_confirmed=confirmed)
        document["blockers"] = training_blockers(mapping, groups_confirmed=confirmed)
        _emit(document, args.output)
        print(f"Groups confirmed: {confirmed}. Scoring blocked: {document['scoringBlocked']}.")
        for risk in document["risks"]:
            print(f"Leakage: {risk}")
        return 0
    if args.command == "preview":
        _preview(roots, mapping, Path(args.output), args.limit, args.accept_proposed)
        print(f"Wrote {args.limit} preview sets to {args.output}. Colors are visualization only.")
        return 0
    if args.command == "readiness":
        return _readiness(args, roots, mapping)
    if args.command == "mapping-approval":
        return _mapping_approval(args, roots, mapping)
    if args.command == "apply-repairs":
        return _apply_repairs(args, roots, mapping)
    if args.command == "blockers":
        return _blockers(args, mapping)
    if args.command == "apply-mapping-decisions":
        return _apply_mapping_decisions(args, mapping)
    if args.command == "dataset-review":
        return _dataset_review(args, roots, mapping)
    if args.command == "record-research-review":
        return _record_research_review(args, mapping)
    if args.command == "preparation-status":
        return _preparation_status(args, roots, mapping)
    header = export_segmentation(
        roots,
        Path(args.output),
        dataset_id=args.id,
        mapping=mapping,
        seed=args.seed,
        accept_proposed=args.accept_proposed,
        groups_confirmed=load_group_confirmation(Path(args.confirmation) if args.confirmation else None),
        chunk_size=args.chunk_size,
    )
    print(
        f"Wrote {header['sampleCount']} masks to {args.output}. "
        f"trainingBlocked={header['trainingBlocked']}. measuredAccuracy={header['measuredAccuracy']}."
    )
    for blocker in header["blockers"]:
        print(f"Blocked: {blocker}")
    return 0


def _readiness(args: argparse.Namespace, roots: list[Path], mapping) -> int:
    """Write QA reports. This does not modify source JSON or trainingUse."""

    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    inventory = inventory_labels(roots)
    review = mapping_review(mapping, inventory)
    audit = audit_polygons(roots, mapping, accept_proposed=args.accept_proposed)
    split = assign_sequence_splits(roots, args.seed, groups_confirmed=False)
    confirmed = load_group_confirmation(Path(args.confirmation) if args.confirmation else None)
    leakage = cross_split_similarity(roots, split["assignments"])
    dataset_dir = Path(args.dataset) if args.dataset else None
    report = training_readiness(
        mapping,
        groups_confirmed=confirmed,
        dataset_dir=dataset_dir,
        repair_summary=audit["repairs"],
        boundary_summary=audit["boundaries"],
        leakage=leakage,
    )
    _emit(review, str(destination / "mapping-review.json"))
    _emit({"repairs": audit["repairs"], "rows": audit["repairRows"]}, str(destination / "polygon-quality.json"))
    _emit({"boundaries": audit["boundaries"], "rows": audit["boundaryRows"]}, str(destination / "boundary-quality.json"))
    _emit(leakage, str(destination / "leakage.json"))
    _emit(report, str(destination / "readiness.json"))
    written = _qa_previews(roots, audit["repairRows"], audit["boundaryRows"], destination / "previews")
    print(f"Readiness {report['status']}. Repair previews {written}. trainingUse remains {mapping.training_use}.")
    for check in report["checks"]:
        print(f"{check['status']}: {check['id']}. {check['detail']}")
    return 3 if report["status"] == "BLOCK" else 0


def _mapping_approval(args, roots, mapping) -> int:
    from app.research.segmentation.approval import write_mapping_approval

    review = mapping_review(mapping, inventory_labels(roots))
    paths = write_mapping_approval(Path(args.output), mapping, review)
    print(f"Wrote {paths['html']}. verified remains false. trainingUse remains {mapping.training_use}.")
    return 0


def _repair_template(args) -> int:
    from app.research.segmentation.repairs import repair_approval_template, repair_status_report

    payload = json.loads(Path(args.repairs).read_text(encoding="utf-8"))
    rows = payload.get("rows") or payload.get("repairRows") or []
    template = repair_approval_template(rows)
    report = repair_status_report(rows)
    _emit(template, args.output)
    if args.report:
        _emit(report, args.report)
    print(f"Repair template has {len(rows)} unapproved candidates.")
    return 0


def _apply_repairs(args, roots, mapping) -> int:
    from app.research.segmentation.repairs import apply_approved_repairs

    report = apply_approved_repairs(
        roots,
        Path(args.output),
        dataset_id=args.id,
        mapping=mapping,
        seed=args.seed,
        accept_proposed=args.accept_proposed,
        approval_path=Path(args.approval),
        parent_dataset=Path(args.parent) if args.parent else None,
    )
    print(
        f"Applied {report['applied']} repairs to {args.output}. "
        f"trainingBlocked={report['trainingBlocked']}. measuredAccuracy={report['measuredAccuracy']}."
    )
    return 0


def _contact_sheet(args, roots) -> int:
    from app.research.segmentation.contact import render_contact_sheets

    payload = json.loads(Path(args.repairs).read_text(encoding="utf-8"))
    rows = payload.get("rows") or payload.get("repairRows") or []
    report = render_contact_sheets(roots, rows, Path(args.output))
    _emit(report, str(Path(args.output) / "contact-sheet.json"))
    print(f"Contact sheets: {', '.join(report['sheets'])}.")
    return 0


def _camera_overlap(args, roots) -> int:
    from app.research.segmentation.cameras import camera_overlap_diagnostics

    report = camera_overlap_diagnostics(roots, samples_per_sequence=args.samples)
    _emit(report, args.output)
    print(
        f"Camera pairs {len(report['pairs'])}. Possible overlaps {len(report['possibleOverlaps'])}. "
        "camerasConfirmed=false."
    )
    return 0


def _split_coverage(args, roots) -> int:
    from app.research.segmentation.coverage import coverage_matrix, recommend_group_split, sequence_class_sets

    coverage = sequence_class_sets(roots)
    blocked = []
    if args.camera_report:
        camera = json.loads(Path(args.camera_report).read_text(encoding="utf-8"))
        blocked = [(pair["left"], pair["right"]) for pair in camera.get("possibleOverlaps") or []]
    recommendation = recommend_group_split(coverage, blocked_pairs=blocked)
    document = {"coverage": coverage, "matrix": coverage_matrix(coverage), "recommendation": recommendation}
    _emit(document, args.output)
    chosen = recommendation["recommended"]
    print(
        f"Provisional split train={','.join(chosen['train'])} val={chosen['val']} test={chosen['test']}. "
        f"Missing class cells {recommendation['missingClassCount']}. groupsConfirmed=false."
    )
    return 0


def _apply_mapping_decisions(args, mapping) -> int:
    from app.research.segmentation.decisions import (
        apply_review_decisions,
        destination_mapping_version,
        load_review_decisions,
    )
    from app.research.segmentation.mapping import write_mapping

    output = Path(args.output)
    version = destination_mapping_version(mapping.mapping_version, output)
    payload = load_review_decisions(Path(args.decisions))
    updated, report = apply_review_decisions(mapping, payload, version=version)
    _emit(report, args.report)
    if report["decisionsApplied"]:
        write_mapping(Path(args.output), updated)
        print(
            f"Wrote {args.output} version {updated.mapping_version}. "
            f"verified={updated.verified}. trainingUse={updated.training_use}. "
            f"Unresolved rows {len(report['unresolved'])}."
        )
        return 0 if not report["unresolved"] else 3
    print("Decisions were not applied. The current map was left unchanged.")
    for error in report["errors"]:
        print(error)
    return 2


def _dataset_review(args, roots, mapping) -> int:
    from app.research.segmentation.review_pack import write_dataset_review

    rows = []
    if args.repairs:
        payload = json.loads(Path(args.repairs).read_text(encoding="utf-8"))
        rows = payload.get("rows") or payload.get("repairRows") or []
    freeze = write_dataset_review(
        roots,
        Path(args.output),
        mapping,
        repair_rows=rows,
        dataset_dir=Path(args.dataset) if args.dataset else None,
        license_paths=[Path(path) for path in (args.license or [])],
        examples_per_class=args.examples,
        camera_samples=args.camera_samples,
    )
    print(
        f"Wrote {args.output}. Readiness {freeze['readiness']}. "
        f"verified={freeze['verified']}. trainingUse={freeze['trainingUse']}. "
        f"trainingAuthorized={freeze['trainingAuthorized']}."
    )
    for item in freeze["remainingHumanDecisions"]:
        print(f"Decision: {item}")
    return 0


def _preparation_status(args, roots, mapping) -> int:
    """Write review, split, and blocker reports. This does not export a dataset or train."""

    from app.research.segmentation.coverage import recommend_group_split, sequence_class_sets
    from app.research.segmentation.leakage import cross_split_similarity
    from app.research.segmentation.preparation import (
        dataset_version_permitted,
        mapping_integrity,
        mask_coverage_for_assignment,
        repair_priority_report,
        split_reconciliation,
    )

    repair_payload = json.loads(Path(args.repairs).read_text(encoding="utf-8"))
    rows = repair_payload.get("rows") or repair_payload.get("repairRows") or []
    repairs = repair_priority_report(rows)
    attestation = {}
    if args.attestation:
        attestation = json.loads(Path(args.attestation).read_text(encoding="utf-8"))
    integrity = mapping_integrity(mapping, attestation if "decisionsApproveResearchId" in attestation else None)
    if args.attestation and "decisionsApproveResearchId" not in attestation:
        from app.research.segmentation.review_pack import validate_research_decisions

        checked = validate_research_decisions(mapping, attestation)
        integrity = mapping_integrity(mapping, checked)
    header = json.loads((Path(args.dataset) / "dataset.json").read_text(encoding="utf-8"))
    exported_assignments = (header.get("split") or {}).get("assignments") or {}
    coverage = sequence_class_sets(roots)
    recommended = recommend_group_split(coverage)
    proposed_assignments = {name: "train" for name in recommended["recommended"]["train"]}
    proposed_assignments[recommended["recommended"]["val"]] = "val"
    proposed_assignments[recommended["recommended"]["test"]] = "test"
    leakage = cross_split_similarity(roots, proposed_assignments)
    class_names = {item.id: item.name for item in mapping.classes}
    pixels = mask_coverage_for_assignment(Path(args.dataset), proposed_assignments, class_names)
    version = dataset_version_permitted(
        mapping_verified=mapping.verified,
        repairs_approved=int(repairs["approved"]),
        groups_confirmed=False,
        training_use=mapping.training_use,
    )
    document = {
        "trainingUse": "unresolved",
        "trainingBlocked": True,
        "trainingAuthorized": False,
        "verified": False,
        "officialAvssClassIds": False,
        "benchmarkClaimed": False,
        "measuredAccuracy": None,
        "datasetWritten": False,
        "sourceAnnotationsModified": False,
        "mapping": integrity,
        "repairs": repairs,
        "split": split_reconciliation(
            {"datasetId": header.get("datasetId"), "assignments": exported_assignments, "seed": header.get("seed")},
            {"assignments": proposed_assignments, "recommendation": recommended},
            leakage,
        ),
        "classCoverage": {"labels": recommended.get("missingClasses"), "pixels": pixels},
        "newDatasetVersion": version,
        "remainingHumanApprovals": [
            "Check the research visual attestation. approve-research-id does not set verified and does not assign official AVSS ids.",
            "Approve or reject each repair. Severe plane rows are first. A severity batch applies only after that group is explicitly reviewed.",
            "Record physical camera relationships. The proposed split does not confirm independent cameras.",
            "Supply source-backed training permission before trainingUse can leave unresolved.",
        ],
        "authorizedTrainingCommand": (
            "python -m app.cli.segmentation_train "
            "--config app/research/segmentation/configs/avseg-real.json "
            "--dataset data/segmentation-datasets/avss-seg-0.1.3 "
            "--output data/research-experiments/avseg-real"
        ),
    }
    _emit(document, args.output)
    print(
        f"Preparation status written. datasetWritten={document['datasetWritten']}. "
        f"trainingBlocked={document['trainingBlocked']}. repairsApproved={repairs['approved']}."
    )
    return 0


def _record_research_review(args, mapping) -> int:
    from app.research.segmentation.review_pack import validate_research_decisions

    payload = json.loads(Path(args.attestation).read_text(encoding="utf-8"))
    report = validate_research_decisions(mapping, payload)
    _emit(report, args.output)
    print(
        f"Research decisions {report['decisionsApproveResearchId']}/{report['classCount']}. "
        f"verified={report['verified']}. trainingUse={report['trainingUse']}. "
        f"attestationRecorded={report['researchAttestationRecorded']}."
    )
    for item in report["missingAttestations"]:
        print(f"Missing: {item}")
    for problem in report["problems"]:
        print(f"Problem: {problem}")
    return 0 if report["allApproveResearchId"] else 2


def _blockers(args, mapping) -> int:
    from app.research.segmentation.blockers import exact_blockers, load_header

    qa = Path(args.qa) if args.qa else None
    repair = _optional_json(qa / "polygon-repair-report.json") if qa else None
    camera = _optional_json(qa / "camera-overlap.json") if qa else None
    split = _optional_json(qa / "split-recommendation.json") if qa else None
    if split and "recommendation" in split:
        split = split["recommendation"]
    report = exact_blockers(
        mapping,
        dataset_header=load_header(Path(args.dataset) if args.dataset else None),
        repair_report=repair,
        camera_report=camera,
        split_report=split,
    )
    _emit(report, args.output)
    print(f"Readiness {report['status']}. trainingAuthorized={report['trainingAuthorized']}.")
    for item in report["blockers"]:
        print(f"BLOCK: {item['id']}. {item['action']}")
    return 3 if report["status"] == "BLOCK" else 0


def _optional_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _qa_previews(
    roots: list[Path],
    rows: list[dict],
    boundary_rows: list[dict],
    destination: Path,
) -> int:
    chosen = []
    for decision in ("accepted-candidate", "ambiguous", "rejected"):
        match = next((row for row in rows if row["decision"] == decision), None)
        if match is not None:
            chosen.append(match)
    for severity in ("severe", "moderate", "mild"):
        match = next((row for row in rows if row["severity"] == severity and row not in chosen), None)
        if match is not None:
            chosen.append(match)
    if not chosen and rows:
        chosen.append(rows[0])
    written = 0
    for row in chosen:
        image, points, assessment = _reload_case(roots, row)
        if image is None or points is None:
            continue
        sample_id = f"{row['sequenceId']}-{Path(str(row['annotation'])).stem}-{row['decision']}-{row['severity']}"
        if assessment is None or assessment.mask is None or assessment.crop is None:
            write_boundary_preview(destination, sample_id, image, points)
        else:
            write_repair_preview(destination, sample_id, image, points, assessment.mask, assessment.crop)
        written += 1
        del image
    for category in ("harmless-clip", "mostly-outside", "partial-outside"):
        match = next((row for row in boundary_rows if row["category"] == category), None)
        if match is None:
            continue
        image, points, _assessment = _reload_case(roots, match)
        if image is None:
            continue
        write_boundary_preview(
            destination,
            f"{match['sequenceId']}-{Path(str(match['annotation'])).stem}-{match['category']}",
            image,
            points,
        )
        written += 1
        del image
    return written


def _reload_case(roots: list[Path], row: dict):
    from app.research.segmentation.topology import assess_repair

    sequence = str(row["sequenceId"])
    name = str(row["annotation"])
    folder = next((path for path in roots if path.name == sequence), None)
    if folder is None:
        return None, None, None
    annotation = folder / name
    payload = json.loads(annotation.read_text(encoding="utf-8"))
    shape = (payload.get("shapes") or [])[int(row["shapeIndex"])]
    points = [(float(point[0]), float(point[1])) for point in shape["points"]]
    image_name = payload.get("imagePath") if isinstance(payload.get("imagePath"), str) else annotation.with_suffix(".jpg").name
    image = read_bgr(folder / image_name)
    assessment = assess_repair(
        points,
        int(payload["imageWidth"]),
        int(payload["imageHeight"]),
        label=str(shape.get("label") or ""),
        class_id=13 if str(shape.get("label") or "").casefold() == "plane" else 1,
    )
    return image, points, assessment


def _preview(roots: list[Path], mapping, destination: Path, limit: int, accept_proposed: bool) -> None:
    from app.research.segmentation.mapping import alias_table

    aliases = alias_table(mapping, accept_proposed=accept_proposed)
    written = 0
    for sequence_id, annotation, image in sequence_frames(roots):
        if written >= limit:
            return
        payload = json.loads(annotation.read_text(encoding="utf-8"))
        decoded = read_bgr(image)
        width = payload.get("imageWidth")
        height = payload.get("imageHeight")
        if decoded is None or decoded.shape[1] != width or decoded.shape[0] != height:
            continue
        shapes = [shape for shape in payload.get("shapes") or [] if isinstance(shape, dict)]
        result = rasterize_polygons(
            width,
            height,
            shapes,
            aliases,
            overlap_policy=mapping.overlap_policy,
            ignore_index=mapping.ignore_index,
        )
        write_preview(destination, f"{sequence_id}-{annotation.stem}", decoded, result.mask, mapping)
        del result, decoded
        written += 1


def _emit(document: dict, output: str | None) -> None:
    text = json.dumps(document, indent=2) + "\n"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a semantic segmentation dataset. This command does not train.")
    sub = parser.add_subparsers(dest="command", required=True)
    inventory = sub.add_parser("inventory")
    _roots(inventory)
    inventory.add_argument("--output")
    propose = sub.add_parser("propose-mapping")
    _roots(propose)
    propose.add_argument("--output", required=True)
    validate = sub.add_parser("validate")
    _roots(validate)
    _mapping(validate)
    validate.add_argument("--output")
    validate.add_argument("--strict", action="store_true")
    split = sub.add_parser("split")
    _roots(split)
    _mapping(split)
    split.add_argument("--seed", type=int, required=True)
    split.add_argument("--output")
    split.add_argument("--confirmation")
    preview = sub.add_parser("preview")
    _roots(preview)
    _mapping(preview)
    preview.add_argument("--output", required=True)
    preview.add_argument("--limit", type=int, default=5)
    export = sub.add_parser("export")
    _roots(export)
    _mapping(export)
    export.add_argument("--id", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--seed", type=int, required=True)
    export.add_argument("--confirmation")
    export.add_argument("--chunk-size", type=int, default=32)
    ready = sub.add_parser("readiness")
    _roots(ready)
    _mapping(ready)
    ready.add_argument("--output", required=True)
    ready.add_argument("--dataset")
    ready.add_argument("--seed", type=int, default=4101)
    ready.add_argument("--confirmation")
    approval = sub.add_parser("mapping-approval")
    _roots(approval)
    _mapping(approval)
    approval.add_argument("--output", required=True)
    template = sub.add_parser("repair-template")
    template.add_argument("--repairs", required=True)
    template.add_argument("--output", required=True)
    template.add_argument("--report")
    apply = sub.add_parser("apply-repairs")
    _roots(apply)
    _mapping(apply)
    apply.add_argument("--approval", required=True)
    apply.add_argument("--id", required=True)
    apply.add_argument("--output", required=True)
    apply.add_argument("--seed", type=int, required=True)
    apply.add_argument("--parent")
    sheets = sub.add_parser("contact-sheet")
    _roots(sheets)
    sheets.add_argument("--repairs", required=True)
    sheets.add_argument("--output", required=True)
    cameras = sub.add_parser("camera-overlap")
    _roots(cameras)
    cameras.add_argument("--output", required=True)
    cameras.add_argument("--samples", type=int, default=3)
    coverage = sub.add_parser("split-coverage")
    _roots(coverage)
    coverage.add_argument("--output", required=True)
    coverage.add_argument("--camera-report")
    blocked = sub.add_parser("blockers")
    _mapping(blocked)
    blocked.add_argument("--dataset")
    blocked.add_argument("--qa")
    blocked.add_argument("--output")
    pack = sub.add_parser("dataset-review")
    _roots(pack)
    _mapping(pack)
    pack.add_argument("--output", required=True)
    pack.add_argument("--repairs")
    pack.add_argument("--dataset")
    pack.add_argument("--license", action="append")
    pack.add_argument("--examples", type=int, default=3)
    pack.add_argument("--camera-samples", type=int, default=4)
    status = sub.add_parser("preparation-status")
    _roots(status)
    _mapping(status)
    status.add_argument("--dataset", required=True)
    status.add_argument("--repairs", required=True)
    status.add_argument("--attestation")
    status.add_argument("--output", required=True)
    attested = sub.add_parser("record-research-review")
    _mapping(attested)
    attested.add_argument("--attestation", required=True)
    attested.add_argument("--output", required=True)
    reviewed = sub.add_parser("apply-mapping-decisions")
    _mapping(reviewed)
    reviewed.add_argument("--decisions", required=True)
    reviewed.add_argument("--output", required=True)
    reviewed.add_argument("--report")
    return parser


def _roots(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", action="append", required=True)


def _mapping(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--accept-proposed", action="store_true")


if __name__ == "__main__":
    raise SystemExit(main())
