import json
from pathlib import Path

import cv2
import numpy as np

from app.cli.segmentation_dataset import main
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.mapping import load_mapping, propose_mapping, write_mapping
from app.research.segmentation.repairs import repair_approval_template
from app.research.segmentation.repairs import _approved_keys
from app.research.segmentation.review_pack import (
    accept_research_attestation,
    camera_relationship_template,
    interpret_camera_record,
    research_mapping_template,
    review_separation_decisions,
    semantic_separation_report,
    validate_research_decisions,
    validate_supplied_license,
    write_dataset_review,
)


def test_separation_review_keeps_distinct_ids_until_an_explicit_merge():
    mapping = propose_mapping(
        {"car": 2, "other car": 1, "boarding bridge": 2, "boarding bridge car": 1, "plane": 1}
    )
    report = semantic_separation_report(mapping)
    ids = {item.name: item.id for item in mapping.classes}

    assert report["verified"] is False
    assert report["officialAvssClassIds"] is False
    assert report["idsChanged"] is False
    assert [pair["operatorDecision"] for pair in report["pairs"]] == ["undecided", "undecided", "undecided"]
    assert len({ids["car"], ids["other car"], ids["boarding bridge"], ids["boarding bridge car"]}) == 4
    silent = review_separation_decisions(
        mapping,
        [{"left": "car", "right": "other car", "operatorDecision": "merge", "approveChange": False, "note": ""}],
    )
    explicit = review_separation_decisions(
        mapping,
        [{"left": "car", "right": "other car", "operatorDecision": "merge", "approveChange": True, "note": "Same vehicle."}],
    )

    assert silent["idsPreserved"] is True
    assert silent["mappingWritten"] is False
    assert silent["changes"][0]["accepted"] is False
    assert explicit["changes"][0]["accepted"] is True
    assert explicit["verified"] is False
    assert explicit["officialAvssClassIds"] is False
    assert explicit["currentIds"]["car"] != explicit["currentIds"]["other car"]


def test_research_attestation_does_not_set_verified_or_official_ids():
    mapping = propose_mapping({"plane": 1, "car": 1})
    template = research_mapping_template(mapping)
    claimed = dict(template)
    claimed["verified"] = True
    claimed["officialAvssVerification"] = True
    claimed["researchAttestation"] = {"checked": True, "note": "Reviewed the crops.", "recordsVerifiedFlag": True}
    claimed["classes"][0]["operatorDecision"] = "approve-research-id"
    report = accept_research_attestation(claimed)

    assert template["verified"] is False
    assert template["trainingUse"] == "unresolved"
    assert all(item["officialAvssClassId"] is None for item in template["classes"])
    assert report["verified"] is False
    assert report["officialAvssClassIds"] is False
    assert report["ignoredVerificationClaim"] is True
    assert report["researchAttestationRecorded"] is True
    assert report["mapUpdated"] is False


def test_reviewed_research_decisions_do_not_verify_the_map_or_allow_training(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    mapping_path = root / "app" / "research" / "segmentation" / "maps" / "semantic-classes-0.1.2.json"
    before = mapping_path.read_bytes()
    mapping = load_mapping(mapping_path)
    payload = {
        "verified": True,
        "officialAvssVerification": True,
        "trainingUse": "allowed",
        "researchAttestation": {
            "checked": False,
            "note": "Class decisions are filled in. Visual attestation remains pending.",
            "recordsVerifiedFlag": False,
        },
        "classes": [
            {"id": item.id, "name": item.name, "operatorDecision": "approve-research-id", "officialAvssClassId": None}
            for item in mapping.classes
        ],
    }
    report = validate_research_decisions(mapping, payload)
    output = tmp_path / "research-mapping-attestation-validation.json"
    code = main(
        [
            "record-research-review",
            "--mapping",
            str(mapping_path),
            "--attestation",
            str(root / "research-mapping-attestation-reviewed-draft.json"),
            "--output",
            str(output),
        ]
    )
    stored = json.loads(output.read_text(encoding="utf-8"))

    assert report["allApproveResearchId"] is True
    assert report["decisionsApproveResearchId"] == 20
    assert report["distinctIdsPreserved"] is True
    assert len(set(report["distinctIds"].values())) == 4
    assert report["verified"] is False
    assert report["trainingUse"] == "unresolved"
    assert report["researchAttestationRecorded"] is False
    assert report["ignoredVerificationClaim"] is True
    assert report["ignoredTrainingClaim"] is True
    assert report["mapUpdated"] is False
    assert mapping_path.read_bytes() == before
    assert code == 0
    assert stored["verified"] is False
    assert stored["trainingUse"] == "unresolved"
    assert stored["allApproveResearchId"] is True
    assert stored["researchAttestationChecked"] is False
    assert stored["sourceAnnotationsModified"] is False
    assert stored["datasetsModified"] is False
    assert stored["trainingStarted"] is False


def test_camera_record_requires_an_explicit_relationship():
    template = camera_relationship_template(["001", "002"])
    unanswered = interpret_camera_record(template, overlap_found=False)
    recorded = interpret_camera_record(
        {
            "camerasConfirmed": True,
            "operatorNote": "001 and 002 are different masts.",
            "relationships": [
                {"left": "001", "right": "002", "relationship": "independent", "note": "Different terminals."}
            ],
        },
        overlap_found=False,
    )

    assert template["camerasConfirmed"] is False
    assert template["independenceInferredFromOverlap"] is False
    assert unanswered["camerasConfirmed"] is False
    assert unanswered["overlapIsNotIndependence"] is True
    assert recorded["camerasConfirmed"] is True
    assert recorded["independenceInferredFromOverlap"] is False
    assert recorded["trainingAuthorized"] is False


def test_group_repair_action_waits_for_review_and_loses_to_a_row_reject():
    template = repair_approval_template(
        [
            {"sequenceId": "001", "annotation": "a.json", "shapeIndex": 0, "severity": "severe", "decision": "accepted-candidate"},
            {"sequenceId": "001", "annotation": "b.json", "shapeIndex": 1, "severity": "severe", "decision": "accepted-candidate"},
        ]
    )
    template["groupActions"][0]["action"] = "approve-remaining"
    assert _approved_keys(template) == set()
    template["groupActions"][0]["groupReviewed"] = True
    template["groupActions"][0]["note"] = "Looked at both severe crops."
    assert len(_approved_keys(template)) == 2
    template["decisions"][1]["operatorDecision"] = "reject"
    keys = _approved_keys(template)
    assert keys == {("001", "a.json", 0)}


def test_missing_license_documents_stay_unresolved(tmp_path: Path):
    empty = validate_supplied_license([])
    present = tmp_path / "terms.txt"
    present.write_text("Training is allowed for this file.", encoding="utf-8")
    supplied = validate_supplied_license([present, tmp_path / "missing.txt"])

    assert empty["trainingUse"] == "unresolved"
    assert empty["licenseApplied"] is False
    assert supplied["trainingUse"] == "unresolved"
    assert supplied["documents"][0]["appliedAsAuthorization"] is False
    assert supplied["documents"][1]["found"] is False


def test_dataset_review_writes_a_blocked_pack_without_touching_sources(tmp_path: Path):
    folder = tmp_path / "001"
    _write_frame(
        folder,
        "frame",
        [
            _polygon("car", [[1, 1], [8, 1], [8, 8], [1, 8]]),
            _polygon("other car", [[12, 1], [18, 1], [18, 8], [12, 8]]),
            _polygon("plane", [[0, 0], [10, 1], [0, 4], [3, 0]]),
        ],
    )
    source = (folder / "frame.json").read_bytes()
    mapping = propose_mapping({"car": 1, "other car": 1, "boarding bridge": 1, "boarding bridge car": 1, "plane": 1})
    protected = tmp_path / "avss-seg-0.1.0"
    protected.mkdir()
    try:
        write_dataset_review([folder], protected, mapping)
    except SegmentationDataError as exc:
        assert "avss-seg-0.1.0" in exc.message
    else:
        raise AssertionError("The review pack wrote over a locked dataset name.")
    output = tmp_path / "review"
    freeze = write_dataset_review(
        [folder],
        output,
        mapping,
        repair_rows=[
            {
                "sequenceId": "001",
                "annotation": "frame.json",
                "shapeIndex": 2,
                "label": "plane",
                "severity": "mild",
                "decision": "accepted-candidate",
            }
        ],
    )

    assert (folder / "frame.json").read_bytes() == source
    assert freeze["verified"] is False
    assert freeze["trainingUse"] == "unresolved"
    assert freeze["trainingAuthorized"] is False
    assert freeze["readiness"] == "BLOCK"
    assert freeze["cameraGrouping"]["camerasConfirmed"] is False
    assert (output / "index.html").is_file()
    assert (output / "separation" / "separation.html").is_file()
    assert (output / "mapping" / "research-mapping-review.html").is_file()
    assert (output / "cameras" / "camera-relationships.json").is_file()
    assert (output / "repairs" / "repair-review.json").is_file()
    stored = json.loads((output / "repairs" / "repair-review.json").read_text(encoding="utf-8"))
    assert stored["reviewed"] is False
    assert stored["decisions"][0]["approved"] is False
    relationships = json.loads((output / "cameras" / "camera-relationships.json").read_text(encoding="utf-8"))
    assert relationships["camerasConfirmed"] is False


def test_dataset_review_command_refuses_to_authorize_training(tmp_path: Path):
    folder = tmp_path / "002"
    _write_frame(folder, "frame", [_polygon("plane", [[2, 2], [10, 2], [10, 8], [2, 8]])])
    mapping_path = tmp_path / "mapping.json"
    write_mapping(mapping_path, propose_mapping({"plane": 1}))
    output = tmp_path / "review"
    code = main(
        [
            "dataset-review",
            "--root",
            str(folder),
            "--mapping",
            str(mapping_path),
            "--output",
            str(output),
            "--license",
            str(tmp_path / "absent-license.txt"),
        ]
    )
    freeze = json.loads((output / "freeze-report.json").read_text(encoding="utf-8"))

    assert code == 0
    assert freeze["trainingAuthorized"] is False
    assert freeze["license"]["trainingUse"] == "unresolved"
    assert freeze["license"]["licenseApplied"] is False


def _polygon(label: str, points: list[list[float]]) -> dict:
    return {"label": label, "points": points, "shape_type": "polygon"}


def _write_frame(folder: Path, stem: str, shapes: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    image[:, :] = (30, 40, 50)
    cv2.imwrite(str(folder / f"{stem}.jpg"), image)
    payload = {"shapes": shapes, "imagePath": f"{stem}.jpg", "imageWidth": 40, "imageHeight": 30}
    (folder / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")
