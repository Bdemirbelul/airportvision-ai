import json
from pathlib import Path

import cv2
import numpy as np
import torch

from app.cli.segmentation_dataset import main as dataset_main
from app.research.segmentation.approval import write_mapping_approval
from app.research.segmentation.blockers import exact_blockers
from app.research.segmentation.cameras import camera_overlap_diagnostics
from app.research.segmentation.contact import select_contact_rows
from app.research.segmentation.coverage import recommend_group_split
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.experiment import (
    TrainConfig,
    scores,
    segmentation_loss,
    train_experiment,
)
from app.research.segmentation.mapping import propose_mapping, write_mapping
from app.research.segmentation.preview import compose_contact_sheet
from app.research.segmentation.repairs import apply_approved_repairs, repair_approval_template
import pytest


def test_mapping_approval_page_keeps_ambiguous_names_separate(tmp_path: Path):
    mapping = propose_mapping({"car": 4, "other car": 1, "boarding bridge": 2, "boarding bridge car": 1, "plane": 3})
    review = {
        "rows": [
            {
                "rawLabel": label,
                "normalizedLabel": label,
                "proposedClassId": mapping.classes[[item.name for item in mapping.classes].index(label)].id,
                "polygonCount": count,
                "ambiguity": ["keep-separate-pending-semantic-verification"],
                "verified": False,
                "officialAvssClassId": None,
            }
            for label, count in (
                ("car", 4),
                ("other car", 1),
                ("boarding bridge", 2),
                ("boarding bridge car", 1),
                ("plane", 3),
            )
        ]
    }
    paths = write_mapping_approval(tmp_path, mapping, review)
    document = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    page = Path(paths["html"]).read_text(encoding="utf-8")
    ids = {row["normalizedLabel"]: row["proposedClassId"] for row in document["rows"]}

    assert document["verified"] is False
    assert document["officialAvssClassIds"] is False
    assert document["trainingUse"] == "unresolved"
    assert len({ids["car"], ids["other car"], ids["boarding bridge"], ids["boarding bridge car"]}) == 4
    assert "does not approve" in page
    assert "verified stays false" in page


def test_apply_repairs_requires_approval_and_leaves_sources_and_parent_masks(tmp_path: Path):
    folder = tmp_path / "001"
    _write_frame(
        folder,
        "frame",
        [
            _polygon("plane", [[0, 0], [10, 1], [0, 4], [3, 0]]),
            _polygon("plane", [[20, 0], [30, 1], [20, 4], [23, 0]]),
            _polygon("apron", [[0, 12], [15, 12], [15, 20], [0, 20]]),
        ],
    )
    source = (folder / "frame.json").read_bytes()
    mapping = propose_mapping({"plane": 1, "apron": 1})
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "dataset.json").write_text("parent", encoding="utf-8")
    parent_bytes = (parent / "dataset.json").read_bytes()
    template = repair_approval_template(
        [
            {"sequenceId": "001", "annotation": "frame.json", "shapeIndex": 0, "label": "plane", "severity": "mild", "decision": "accepted-candidate"},
            {"sequenceId": "001", "annotation": "frame.json", "shapeIndex": 1, "label": "plane", "severity": "mild", "decision": "accepted-candidate"},
        ]
    )
    approval = tmp_path / "approval.json"
    approval.write_text(json.dumps(template), encoding="utf-8")
    with pytest.raises(SegmentationDataError):
        apply_approved_repairs(
            [folder],
            tmp_path / "blocked",
            dataset_id="avss-seg-0.1.1",
            mapping=mapping,
            seed=4101,
            accept_proposed=True,
            approval_path=approval,
            created_at="2026-11-22T00:00:00Z",
        )
    template["reviewed"] = True
    template["operatorNote"] = "Accepted the first plane outline after looking at the crop."
    template["decisions"][0]["approved"] = True
    approval.write_text(json.dumps(template), encoding="utf-8")
    with pytest.raises(SegmentationDataError):
        apply_approved_repairs(
            [folder],
            parent,
            dataset_id="avss-seg-0.1.1",
            mapping=mapping,
            seed=4101,
            accept_proposed=True,
            approval_path=approval,
            parent_dataset=parent,
            created_at="2026-11-22T00:00:00Z",
        )
    with pytest.raises(SegmentationDataError):
        apply_approved_repairs(
            [folder],
            tmp_path / "locked-id",
            dataset_id="avss-seg-0.1.0",
            mapping=mapping,
            seed=4101,
            accept_proposed=True,
            approval_path=approval,
            created_at="2026-11-22T00:00:00Z",
        )
    report = apply_approved_repairs(
        [folder],
        tmp_path / "avss-seg-0.1.1",
        dataset_id="avss-seg-0.1.1",
        mapping=mapping,
        seed=4101,
        accept_proposed=True,
        approval_path=approval,
        parent_dataset=parent,
        created_at="2026-11-22T00:00:00Z",
    )
    mask = cv2.imdecode(np.fromfile(tmp_path / "avss-seg-0.1.1" / "masks" / "001-frame.png", dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    assert (folder / "frame.json").read_bytes() == source
    assert (parent / "dataset.json").read_bytes() == parent_bytes
    assert report["applied"] == 1
    assert report["sourceModified"] is False
    assert report["trainingBlocked"] is True
    assert report["measuredAccuracy"] is None
    assert mask is not None
    assert set(np.unique(mask).tolist()) <= {0, 1, 255}
    assert 1 in mask
    header = json.loads((tmp_path / "avss-seg-0.1.1" / "dataset.json").read_text(encoding="utf-8"))
    assert header["samplesSha256"]
    assert header["trainingUse"] == "unresolved"


def test_contact_selection_keeps_every_severe_row():
    rows = [
        {"severity": "severe", "normalizedLabel": "plane", "shapeIndex": 0},
        {"severity": "severe", "normalizedLabel": "plane", "shapeIndex": 1},
        {"severity": "moderate", "normalizedLabel": "person", "shapeIndex": 2},
        {"severity": "moderate", "normalizedLabel": "person", "shapeIndex": 3},
        {"severity": "mild", "normalizedLabel": "car", "shapeIndex": 4},
    ]
    selected = select_contact_rows(rows)
    sheet = compose_contact_sheet([np.zeros((20, 30, 3), dtype=np.uint8), np.zeros((18, 24, 3), dtype=np.uint8)])

    assert len(selected["severe"]) == 2
    assert len(selected["moderate"]) == 1
    assert len(selected["mild"]) == 1
    assert sheet.ndim == 3


def test_camera_diagnostic_does_not_confirm_independence(tmp_path: Path):
    _write_frame(tmp_path / "001", "a", [_polygon("plane", [[1, 1], [8, 1], [8, 8], [1, 8]])])
    _write_frame(tmp_path / "002", "b", [_polygon("lawn", [[1, 1], [8, 1], [8, 8], [1, 8]])])
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[:, :] = (255, 0, 0)
    cv2.imwrite(str(tmp_path / "002" / "b.jpg"), image)
    report = camera_overlap_diagnostics([tmp_path / "001", tmp_path / "002"], samples_per_sequence=1)

    assert report["camerasConfirmed"] is False
    assert "not cameras" in report["note"]


def test_recommended_split_stays_provisional_and_can_keep_a_pair_together():
    coverage = {
        "frameCounts": {"001": 40, "002": 30, "003": 20, "004": 10},
        "classes": ["plane", "bus", "lawn"],
        "bySequence": {
            "001": ["plane", "bus", "lawn"],
            "002": ["plane", "bus", "lawn"],
            "003": ["plane"],
            "004": ["lawn"],
        },
    }
    report = recommend_group_split(coverage, blocked_pairs=[("001", "002")])

    assert report["provisional"] is True
    assert report["groupsConfirmed"] is False
    assert report["scoringBlocked"] is True
    assert set(report["recommended"]["train"]) >= {"001", "002"}


def test_exact_blockers_stay_closed_for_the_unverified_map():
    mapping = propose_mapping({"plane": 1})
    report = exact_blockers(
        mapping,
        dataset_header={"trainingUse": "unresolved", "trainingBlocked": True, "groupsConfirmed": False},
        repair_report={"candidates": 270, "applied": 0},
        split_report={"provisional": True},
    )

    assert report["status"] == "BLOCK"
    assert report["trainingAuthorized"] is False
    assert report["measuredAccuracy"] is None
    assert {item["id"] for item in report["blockers"]} >= {"mapping-verification", "training-license", "camera-groups", "dataset-gate", "split"}


def test_loss_ignores_index_255_and_perfect_overlap_scores_one():
    logits = torch.zeros(1, 3, 4, 4)
    ignored = torch.full((1, 4, 4), 255)
    assert float(segmentation_loss(logits, ignored)) == 0.0

    target = torch.zeros(1, 4, 4, dtype=torch.long)
    target[:, :, 2:] = 1
    target[0, 0, 0] = 255
    perfect = torch.full((1, 3, 4, 4), -8.0)
    perfect[0, 0, :, :2] = 8
    perfect[0, 1, :, 2:] = 8
    perfect[0, 2, 0, 0] = 8
    metric = scores(perfect, target, num_classes=3)

    assert metric["miou"] == pytest.approx(1.0)
    assert metric["dice"] == pytest.approx(1.0)
    assert float(segmentation_loss(perfect, target, boundary=True)) < float(segmentation_loss(logits, target, boundary=True))


def test_smoke_training_refuses_blocked_avss_and_does_not_claim_a_benchmark(tmp_path: Path):
    blocked = tmp_path / "avss-seg-0.1.0"
    blocked.mkdir()
    (blocked / "dataset.json").write_text(
        json.dumps(
            {
                "trainingUse": "unresolved",
                "trainingBlocked": True,
                "mappingVerified": False,
                "groupsConfirmed": False,
                "measuredAccuracy": None,
            }
        ),
        encoding="utf-8",
    )
    config = TrainConfig(experiment="avseg", dataset=str(blocked), epochs=2, patience=1, amp=True)
    with pytest.raises(SegmentationDataError):
        train_experiment(config, tmp_path / "real", smoke=False)

    for experiment in ("baseline", "avseg", "avseg-boundary"):
        report = train_experiment(
            TrainConfig(experiment=experiment, epochs=2, patience=1, amp=True, seed=4101),
            tmp_path / experiment,
            smoke=True,
        )
        checkpoint = torch.load(tmp_path / experiment / "best.pt", map_location="cpu", weights_only=False)
        assert report["source"] == "synthetic-smoke"
        assert report["benchmarkClaimed"] is False
        assert report["measuredAccuracy"] is None
        assert report["ampEnabled"] is False or report["cudaAvailable"] is True
        assert checkpoint["benchmarkClaimed"] is False
        assert checkpoint["measuredAccuracy"] is None
        assert (tmp_path / experiment / "last.pt").is_file()


def test_cli_repair_template_and_blockers_do_not_authorize_training(tmp_path: Path):
    repairs = tmp_path / "repairs.json"
    repairs.write_text(
        json.dumps({"rows": [{"sequenceId": "001", "annotation": "a.json", "shapeIndex": 0, "label": "plane", "severity": "mild", "decision": "accepted-candidate"}]}),
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.json"
    write_mapping(mapping, propose_mapping({"plane": 1}))
    code = dataset_main(["repair-template", "--repairs", str(repairs), "--output", str(tmp_path / "template.json"), "--report", str(tmp_path / "report.json")])
    template = json.loads((tmp_path / "template.json").read_text(encoding="utf-8"))
    status = dataset_main(["blockers", "--mapping", str(mapping), "--output", str(tmp_path / "blockers.json")])
    blockers = json.loads((tmp_path / "blockers.json").read_text(encoding="utf-8"))

    assert code == 0
    assert template["reviewed"] is False
    assert template["decisions"][0]["approved"] is False
    assert status == 3
    assert blockers["trainingAuthorized"] is False


def _polygon(label: str, points: list[list[float]]) -> dict:
    return {"label": label, "points": points, "shape_type": "polygon", "group_id": None}


def _write_frame(folder: Path, stem: str, shapes: list[dict], size: tuple[int, int] = (40, 30)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = (20, 30, 40)
    cv2.imwrite(str(folder / f"{stem}.jpg"), image)
    payload = {"shapes": shapes, "imagePath": f"{stem}.jpg", "imageWidth": width, "imageHeight": height}
    (folder / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")
