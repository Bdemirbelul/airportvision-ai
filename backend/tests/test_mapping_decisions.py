import json
from pathlib import Path

from app.research.segmentation.decisions import apply_review_decisions
from app.research.segmentation.mapping import propose_mapping, write_mapping, load_mapping


def test_review_decisions_merge_case_only_and_keep_vehicles_apart(tmp_path: Path):
    mapping = propose_mapping(
        {
            "Lawn": 2,
            "lawn": 5,
            "car": 4,
            "other car": 1,
            "boarding bridge": 2,
            "boarding bridge car": 1,
            "plane": 3,
        }
    )
    payload = {
        "verified": True,
        "trainingUse": "allowed",
        "decisions": [
            _decision("Lawn", "lawn", _id(mapping, "lawn"), "approve-proposed-id"),
            _decision("lawn", "lawn", _id(mapping, "lawn"), "approve-proposed-id"),
            _decision("car", "car", _id(mapping, "car"), "approve-proposed-id"),
            _decision("other car", "other car", _id(mapping, "other car"), "keep-separate"),
            _decision("boarding bridge", "boarding bridge", _id(mapping, "boarding bridge"), "keep-separate"),
            _decision("boarding bridge car", "boarding bridge car", _id(mapping, "boarding bridge car"), "approve-proposed-id"),
            _decision("plane", "plane", _id(mapping, "plane"), "undecided"),
        ],
    }
    updated, report = apply_review_decisions(mapping, payload)
    path = tmp_path / "semantic-classes-0.1.1.json"
    write_mapping(path, updated)
    stored = load_mapping(path)
    ids = {item.name: item.id for item in stored.classes}

    assert stored.verified is False
    assert stored.training_use == "unresolved"
    assert stored.official_avss_class_ids is False
    assert stored.mapping_version == "0.1.1"
    assert [item.id for item in stored.classes] == [item.id for item in mapping.classes]
    assert len({ids["car"], ids["other car"], ids["boarding bridge"], ids["boarding bridge car"]}) == 4
    assert report["caseMergesAccepted"] == ["lawn"]
    assert report["ignoredVerificationClaim"] is True
    assert report["sourceAnnotationsModified"] is False
    assert report["trainingStarted"] is False
    assert any(row["rawLabel"] == "plane" for row in report["unresolved"])
    assert any("mappingVerified is false" in item for item in report["remainingBeforeTraining"])
    lawn = next(item for item in stored.classes if item.name == "lawn")
    assert lawn.status == "case-alias-accepted"
    assert set(lawn.proposed_from) == {"Lawn", "lawn"}


def test_case_fold_inside_a_distinct_name_does_not_merge_the_four_classes():
    mapping = propose_mapping(
        {
            "car": 2,
            "other car": 2,
            "Other Car": 1,
            "boarding bridge": 2,
            "boarding bridge car": 1,
            "Boarding bridge car": 1,
        }
    )
    payload = {
        "verified": True,
        "trainingUse": "allowed",
        "decisions": [
            _decision(raw, normalized, _id(mapping, normalized), "approve-proposed-id")
            for raw, normalized in (
                ("car", "car"),
                ("other car", "other car"),
                ("Other Car", "other car"),
                ("boarding bridge", "boarding bridge"),
                ("boarding bridge car", "boarding bridge car"),
                ("Boarding bridge car", "boarding bridge car"),
            )
        ],
    }
    updated, report = apply_review_decisions(mapping, payload)
    ids = {item.name: item.id for item in updated.classes}

    assert len({ids["car"], ids["other car"], ids["boarding bridge"], ids["boarding bridge car"]}) == 4
    assert report["caseMergesAccepted"] == ["boarding bridge car", "other car"]
    assert report["verified"] is False
    assert report["trainingUse"] == "unresolved"
    assert report["ignoredVerificationClaim"] is True
    assert report["unresolved"] == []
    assert next(item for item in updated.classes if item.name == "other car").status == "case-alias-accepted"
    assert next(item for item in updated.classes if item.name == "boarding bridge car").status == "case-alias-accepted"
    assert all(item.status == "needs-approval" for item in updated.conflicts if item.kind == "possible-synonym")
    assert any("car / other car" in item for item in report["remainingBeforeTraining"])


def test_output_filename_version_does_not_replace_an_earlier_map(tmp_path: Path):
    from app.cli.segmentation_dataset import main as dataset_main

    source = propose_mapping({"plane": 1, "Lawn": 1, "lawn": 1}).model_copy(update={"mapping_version": "0.1.1"})
    maps = tmp_path / "maps"
    maps.mkdir()
    previous = maps / "semantic-classes-0.1.0.json"
    current = maps / "semantic-classes-0.1.1.json"
    write_mapping(previous, source.model_copy(update={"mapping_version": "0.1.0"}))
    write_mapping(current, source)
    before_previous = previous.read_bytes()
    before_current = current.read_bytes()
    decisions = tmp_path / "decisions.json"
    decisions.write_text(
        json.dumps(
            {
                "verified": False,
                "trainingUse": "unresolved",
                "decisions": [
                    _decision("plane", "plane", _id(source, "plane"), "approve-proposed-id"),
                    _decision("Lawn", "lawn", _id(source, "lawn"), "approve-proposed-id"),
                    _decision("lawn", "lawn", _id(source, "lawn"), "approve-proposed-id"),
                ],
            }
        ),
        encoding="utf-8",
    )
    output = maps / "semantic-classes-0.1.2.json"
    report = tmp_path / "report.json"
    code = dataset_main(
        [
            "apply-mapping-decisions",
            "--mapping",
            str(current),
            "--decisions",
            str(decisions),
            "--output",
            str(output),
            "--report",
            str(report),
        ]
    )
    stored = load_mapping(output)

    assert code == 0
    assert stored.mapping_version == "0.1.2"
    assert stored.verified is False
    assert stored.training_use == "unresolved"
    assert previous.read_bytes() == before_previous
    assert current.read_bytes() == before_current
    again = dataset_main(
        [
            "apply-mapping-decisions",
            "--mapping",
            str(current),
            "--decisions",
            str(decisions),
            "--output",
            str(output),
            "--report",
            str(report),
        ]
    )
    replaced = dataset_main(
        [
            "apply-mapping-decisions",
            "--mapping",
            str(previous),
            "--decisions",
            str(decisions),
            "--output",
            str(current),
            "--report",
            str(report),
        ]
    )

    assert again == 2
    assert replaced == 2
    assert previous.read_bytes() == before_previous
    assert current.read_bytes() == before_current
    assert load_mapping(output).mapping_version == "0.1.2"


def test_review_decisions_reject_a_file_that_changes_a_class_id():
    mapping = propose_mapping({"plane": 1, "lawn": 1, "Lawn": 1})
    payload = {
        "decisions": [
            _decision("plane", "plane", 99, "approve-proposed-id"),
            _decision("lawn", "lawn", _id(mapping, "lawn"), "approve-proposed-id"),
            _decision("Lawn", "lawn", _id(mapping, "lawn"), "approve-proposed-id"),
        ]
    }
    _updated, report = apply_review_decisions(mapping, payload)

    assert report["decisionsApplied"] is False
    assert any("does not match" in error for error in report["errors"])
    assert report["verified"] is False
    assert report["trainingUse"] == "unresolved"


def test_shipped_review_map_keeps_0_1_0_and_0_1_1():
    root = Path(__file__).resolve().parents[1]
    maps = root / "app" / "research" / "segmentation" / "maps"
    reviewed = load_mapping(maps / "semantic-classes-0.1.2.json")
    previous = load_mapping(maps / "semantic-classes-0.1.1.json")
    original = load_mapping(maps / "semantic-classes-0.1.0.json")
    decisions = json.loads((root / "mapping-decisions.json").read_text(encoding="utf-8"))
    written = {label: item for item in reviewed.classes for label in item.proposed_from}
    accepted = {
        "airport terminal",
        "apron",
        "boarding bridge car",
        "landmark",
        "lawn",
        "liaison road",
        "other car",
        "pole",
        "runway",
    }

    assert original.mapping_version == "0.1.0"
    assert previous.mapping_version == "0.1.1"
    assert reviewed.mapping_version == "0.1.2"
    assert reviewed.verified is False
    assert reviewed.training_use == "unresolved"
    assert reviewed.official_avss_class_ids is False
    assert [item.id for item in reviewed.classes] == [item.id for item in original.classes] == [item.id for item in previous.classes]
    assert all(item.status == "proposed" for item in original.classes)
    assert all(item.status == "proposed" for item in previous.classes)
    assert {item.name for item in reviewed.classes if item.status == "case-alias-accepted"} == accepted
    assert len({item.id for item in reviewed.classes if item.name in {"car", "other car", "boarding bridge", "boarding bridge car"}}) == 4
    assert len(decisions["decisions"]) == 29
    assert len(written) == 29
    for row in decisions["decisions"]:
        item = written[row["rawLabel"]]
        assert row["operatorDecision"] == "approve-proposed-id"
        assert row["proposedClassId"] == item.id
        assert row["normalizedLabel"] == item.name
    report = json.loads((root / "docs" / "mapping-decision-validation.json").read_text(encoding="utf-8"))
    assert report["mappingVersion"] == "0.1.2"
    assert report["unresolved"] == []
    assert report["decisionsApplied"] is True
    assert report["verified"] is False
    assert report["sourceAnnotationsModified"] is False
    assert report["trainingStarted"] is False


def _id(mapping, name: str) -> int:
    return next(item.id for item in mapping.classes if item.name == name)


def _decision(raw: str, normalized: str, class_id: int, decision: str) -> dict:
    return {
        "rawLabel": raw,
        "normalizedLabel": normalized,
        "proposedClassId": class_id,
        "operatorDecision": decision,
        "verified": False,
        "officialAvssClassId": None,
    }
