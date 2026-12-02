import json
from pathlib import Path

from app.cli.segmentation_train import main
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.experiment import TrainConfig, train_experiment
from app.research.segmentation.preparation import data_use_provenance, training_preparation


def test_repair_report_does_not_invent_approvals_and_blocks_a_new_dataset():
    from app.research.segmentation.mapping import load_mapping
    from app.research.segmentation.preparation import (
        dataset_version_permitted,
        mapping_integrity,
        repair_priority_report,
    )

    rows = [
        {"sequenceId": "001", "annotation": "a.json", "shapeIndex": 1, "normalizedLabel": "person", "severity": "severe", "decision": "accepted-candidate"},
        {"sequenceId": "001", "annotation": "b.json", "shapeIndex": 0, "normalizedLabel": "plane", "severity": "severe", "decision": "accepted-candidate"},
        {"sequenceId": "006", "annotation": "c.json", "shapeIndex": 2, "normalizedLabel": "plane", "severity": "mild", "decision": "accepted-candidate"},
    ]
    report = repair_priority_report(rows)
    mapping = load_mapping(Path(__file__).resolve().parents[1] / "app" / "research" / "segmentation" / "maps" / "semantic-classes-0.1.2.json")
    integrity = mapping_integrity(mapping, {"decisionsApproveResearchId": 20, "researchAttestationRecorded": False})
    version = dataset_version_permitted(mapping_verified=False, repairs_approved=0, groups_confirmed=False, training_use="unresolved")

    assert [row["label"] for row in report["rows"]] == ["plane", "person", "plane"]
    assert report["approved"] == 0
    assert report["approvalsInvented"] is False
    assert report["batchApproval"]["applied"] is False
    assert report["severePlane"][0]["shapeIndex"] == 0
    assert integrity["verified"] is False
    assert integrity["officialAvssClassIds"] is False
    assert integrity["distinctIdsPreserved"] is True
    assert version["permitted"] is False
    assert version["datasetWritten"] is False
    assert version["trainingBlocked"] is True
    assert version["trainingUse"] == "unresolved"


def test_reported_invitation_is_not_training_permission():
    provenance = data_use_provenance(
        "The user downloaded AVSS from the official site and reports that the site invites download and use."
    )
    plan = training_preparation(user_report=provenance["userReport"])

    assert provenance["sourceUrl"] == "http://www.agvs-caac.com/avss/avss.html"
    assert provenance["reportedInvitation"] is True
    assert provenance["verifiedLegalPermission"] is False
    assert provenance["licenseText"] == ""
    assert provenance["trainingUse"] == "unresolved"
    assert provenance["trainingAuthorized"] is False
    assert plan["trainingAuthorized"] is False
    assert plan["benchmarkClaimed"] is False
    assert plan["measuredAccuracy"] is None
    assert plan["avssTrainingStarted"] is False
    assert plan["repairs"]["approved"] == 0
    assert plan["repairs"]["applied"] == 0
    assert plan["repairs"]["datasetWritten"] is False
    assert plan["split"]["groupsConfirmed"] is False
    assert plan["split"]["physicalCamerasKnown"] is False
    assert plan["split"]["knownGroupLeakage"] is False
    assert plan["verified"] is False


def test_real_config_refuses_the_current_avss_export(tmp_path: Path):
    blocked = tmp_path / "avss-seg-0.1.0"
    blocked.mkdir()
    (blocked / "dataset.json").write_text(
        json.dumps({"trainingUse": "unresolved", "trainingBlocked": True, "mappingVerified": False, "groupsConfirmed": False}),
        encoding="utf-8",
    )
    config = TrainConfig.from_json(
        Path(__file__).resolve().parents[1] / "app" / "research" / "segmentation" / "configs" / "avseg-real.json"
    )
    config.dataset = str(blocked)

    try:
        train_experiment(config, tmp_path / "real", smoke=False)
    except SegmentationDataError as exc:
        assert "refused" in exc.message
        assert "unresolved" in exc.message
    else:
        raise AssertionError("The unresolved AVSS export was trained.")
    assert not (tmp_path / "real" / "best.pt").exists()


def test_preflight_does_not_train_avss(tmp_path: Path):
    config = Path(__file__).resolve().parents[1] / "app" / "research" / "segmentation" / "configs" / "avseg-real.json"
    output = tmp_path / "preflight"
    code = main(["--config", str(config), "--preflight", "--output", str(output)])
    report = json.loads((output / "preflight.json").read_text(encoding="utf-8"))

    assert code == 0
    assert report["avssTraining"] is False
    assert report["trainingStarted"] is False
    assert report["benchmarkClaimed"] is False
    assert report["measuredAccuracy"] is None
    assert report["status"] in {"PASS", "OOM", "NO_CUDA"}
    assert not (output / "best.pt").exists()
