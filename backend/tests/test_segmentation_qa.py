import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from app.cli.segmentation_dataset import main
from app.research.segmentation.audit import audit_polygons, mapping_review
from app.research.segmentation.export import export_segmentation
from app.research.segmentation.mapping import propose_mapping, write_mapping
from app.research.segmentation.readiness import training_readiness
from app.research.segmentation.topology import assess_boundary, assess_repair, paint_polygon_parts


def test_repairable_bowtie_keeps_aircraft_off_background():
    assessment = assess_repair(
        [(0, 0), (10, 10), (0, 10), (10, 0)],
        30,
        30,
        label="plane",
        class_id=13,
    )

    assert assessment.decision in {"accepted-candidate", "ambiguous"}
    assert assessment.components == 2
    assert assessment.mask is not None
    assert set(np.unique(assessment.mask).tolist()) <= {13, 255}
    assert 2 not in assessment.mask
    assert "Aircraft" in assessment.reason
    assert assessment.source_modified is False


def test_polygon_outside_the_frame_is_rejected_and_unpainted():
    assessment = assess_repair(
        [(-40, -40), (-30, -30), (-40, -30), (-30, -40)],
        20,
        20,
        label="plane",
        class_id=13,
    )

    assert assessment.decision == "rejected"
    assert assessment.mask is None
    assert assessment.repaired_pixels == 0
    assert "not painted as background" in assessment.reason or "does not meet the frame" in assessment.reason


def test_holes_stay_ignore_and_multipolygon_parts_are_both_painted():
    holed = Polygon([(0, 0), (20, 0), (20, 20), (0, 20)], [[(6, 6), (14, 6), (14, 14), (6, 14)]])
    mask = paint_polygon_parts(21, 21, holed, 13)

    assert mask[2, 2] == 13
    assert mask[10, 10] == 255
    assert set(np.unique(mask).tolist()) <= {13, 255}

    left = paint_polygon_parts(30, 12, Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]), 7)
    right = paint_polygon_parts(30, 12, Polygon([(16, 0), (26, 0), (26, 10), (16, 10)]), 7)
    combined = np.full_like(left, 255)
    combined[left != 255] = left[left != 255]
    combined[right != 255] = right[right != 255]
    assert combined[5, 5] == 7
    assert combined[5, 20] == 7
    assert combined[5, 13] == 255


def test_boundary_categories_separate_edge_clips_from_mostly_outside_rings():
    harmless = assess_boundary([(-0.4, 2), (8, 2), (8, 8), (-0.4, 8)], 30, 30)
    mostly = assess_boundary([(-20, -20), (2, -20), (2, 2), (-20, 2)], 30, 30)

    assert harmless.category == "harmless-clip"
    assert harmless.clipped_pixels > 0
    assert mostly.category == "mostly-outside"
    assert mostly.outside_fraction > 0.5


def test_audit_records_repairs_and_does_not_rewrite_source_json(tmp_path: Path):
    folder = tmp_path / "001"
    _write_frame(
        folder,
        "frame",
        [
            _polygon("plane", [[0, 0], [10, 1], [0, 4], [3, 0]]),
            _polygon("apron", [[-0.4, 2], [8, 2], [8, 8], [-0.4, 8]]),
        ],
    )
    source = folder / "frame.json"
    before = source.read_bytes()
    mapping = propose_mapping({"plane": 1, "apron": 1})
    audit = audit_polygons([folder], mapping, accept_proposed=True)

    assert source.read_bytes() == before
    assert audit["sourceModified"] is False
    assert audit["repairs"]["count"] == 1
    assert audit["repairs"]["byDecision"]
    assert audit["boundaries"]["byCategory"]["harmless-clip"] == 1
    assert audit["repairRows"][0]["sourceModified"] is False


def test_mapping_review_keeps_vehicle_and_bridge_names_unverified():
    mapping = propose_mapping(
        {"car": 4, "other car": 1, "boarding bridge": 2, "boarding bridge car": 1, "plane": 3}
    )
    inventory = {
        "labels": [
            {"normalized": name, "caseConflict": False, "written": [{"label": name, "count": count}]}
            for name, count in (
                ("boarding bridge", 2),
                ("boarding bridge car", 1),
                ("car", 4),
                ("other car", 1),
                ("plane", 3),
            )
        ]
    }
    review = mapping_review(mapping, inventory)
    ids = {row["normalizedLabel"]: row["proposedClassId"] for row in review["rows"]}

    assert len({ids["car"], ids["other car"], ids["boarding bridge"], ids["boarding bridge car"]}) == 4
    assert review["verified"] is False
    assert review["officialAvssClassIds"] is False
    assert all(row["verified"] is False and row["officialAvssClassId"] is None for row in review["rows"])
    assert any("keep-separate" in flag for row in review["rows"] if row["normalizedLabel"] == "car" for flag in row["ambiguity"])


def test_training_readiness_blocks_unverified_data_and_detects_a_bad_checksum(tmp_path: Path):
    mapping = propose_mapping({"plane": 1, "apron": 1})
    blocked = training_readiness(mapping, groups_confirmed=False)

    assert blocked["status"] == "BLOCK"
    assert blocked["trainingUse"] == "unresolved"
    assert blocked["verified"] is False
    assert blocked["measuredAccuracy"] is None
    assert {item["id"]: item["status"] for item in blocked["checks"]}["mapping-verification"] == "BLOCK"
    assert {item["id"]: item["status"] for item in blocked["checks"]}["training-license"] == "BLOCK"
    assert {item["id"]: item["status"] for item in blocked["checks"]}["group-split"] == "BLOCK"

    folder = tmp_path / "001"
    _write_frame(folder, "frame", [_polygon("plane", [[2, 2], [12, 2], [12, 10], [2, 10]])])
    destination = tmp_path / "dataset"
    export_segmentation(
        [folder],
        destination,
        dataset_id="qa-readiness",
        mapping=mapping,
        seed=4101,
        accept_proposed=True,
        created_at="2026-11-22T00:00:00Z",
    )
    ready = training_readiness(mapping, groups_confirmed=False, dataset_dir=destination)
    checksum = next(item for item in ready["checks"] if item["id"] == "checksums")
    assert checksum["status"] == "PASS"
    assert ready["status"] == "BLOCK"
    assert ready["trainingUse"] == "unresolved"

    header_path = destination / "dataset.json"
    header = json.loads(header_path.read_text(encoding="utf-8"))
    header["samplesSha256"] = "0" * 64
    header_path.write_text(json.dumps(header), encoding="utf-8")
    failed = training_readiness(mapping, groups_confirmed=False, dataset_dir=destination)
    bad = next(item for item in failed["checks"] if item["id"] == "checksums")
    assert bad["status"] == "BLOCK"


def test_readiness_command_writes_reports_without_changing_sources(tmp_path: Path):
    folder = tmp_path / "004"
    _write_frame(folder, "frame", [_polygon("plane", [[0, 0], [10, 1], [0, 4], [3, 0]])])
    source = (folder / "frame.json").read_bytes()
    mapping = propose_mapping({"plane": 1})
    mapping_path = tmp_path / "mapping.json"
    write_mapping(mapping_path, mapping)
    output = tmp_path / "qa"

    code = main(
        [
            "readiness",
            "--root",
            str(folder),
            "--mapping",
            str(mapping_path),
            "--output",
            str(output),
            "--accept-proposed",
        ]
    )

    assert code == 3
    assert (folder / "frame.json").read_bytes() == source
    report = json.loads((output / "readiness.json").read_text(encoding="utf-8"))
    review = json.loads((output / "mapping-review.json").read_text(encoding="utf-8"))
    assert report["status"] == "BLOCK"
    assert report["trainingUse"] == "unresolved"
    assert report["measuredAccuracy"] is None
    assert review["verified"] is False
    assert (output / "polygon-quality.json").is_file()
    assert (output / "leakage.json").is_file()
    assert list((output / "previews").glob("*.png"))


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
