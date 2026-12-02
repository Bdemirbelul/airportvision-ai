"""Rasterization, class maps, splits, and the blocked PyTorch dataset."""

import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from app.cli.segmentation_dataset import main
from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.export import export_segmentation
from app.research.segmentation.mapping import (
    alias_table,
    load_mapping,
    propose_mapping,
    write_mapping,
)
from app.research.segmentation.preview import class_color, colorize_mask, legend
from app.research.segmentation.raster import rasterize_polygons
from app.research.segmentation.splits import assign_sequence_splits
from app.research.segmentation.torchdata import SemanticSegmentationDataset
from app.research.segmentation.validate import validate_dataset


def test_smaller_polygon_wins_and_other_overlap_policies_are_explicit():
    shapes = [
        _polygon("plane", [[8, 8], [16, 8], [16, 16], [8, 16]]),
        _polygon("apron", [[0, 0], [39, 0], [39, 29], [0, 29]]),
    ]
    aliases = {"plane": 1, "apron": 0}
    smaller = rasterize_polygons(40, 30, shapes, aliases, overlap_policy="smaller-wins")
    assert smaller.mask[10, 10] == 1
    assert smaller.mask[2, 2] == 0
    assert smaller.mask[28, 38] == 0
    assert smaller.overlap_pixels > 0

    later = rasterize_polygons(40, 30, shapes, aliases, overlap_policy="later-wins")
    assert later.mask[10, 10] == 0

    ignored = rasterize_polygons(40, 30, shapes, aliases, overlap_policy="ignore-different")
    assert ignored.mask[10, 10] == 255
    assert ignored.mask[2, 2] == 0

    tie = rasterize_polygons(
        20,
        20,
        [
            _polygon("car", [[0, 0], [10, 0], [10, 10], [0, 10]]),
            _polygon("bus", [[0, 0], [10, 0], [10, 10], [0, 10]]),
        ],
        {"car": 3, "bus": 4},
    )
    assert tie.mask[5, 5] == 255


def test_invalid_geometry_unknown_labels_and_case_variants():
    mapping = propose_mapping({"lawn": 2, "Lawn": 3, "plane": 1})
    assert mapping.verified is False
    assert mapping.training_use == "unresolved"
    assert mapping.official_avss_class_ids is False
    lawn = next(item for item in mapping.classes if item.name == "lawn")
    assert set(lawn.proposed_from) == {"lawn", "Lawn"}
    separate = propose_mapping({"car": 4, "other car": 2, "boarding bridge": 1, "boarding bridge car": 3})
    ids = {item.name: item.id for item in separate.classes}
    assert ids["car"] != ids["other car"]
    assert ids["boarding bridge"] != ids["boarding bridge car"]
    assert any(item.kind == "possible-synonym" and item.labels == ["car", "other car"] for item in separate.conflicts)

    aliases = alias_table(mapping, accept_proposed=True)
    painted = rasterize_polygons(
        20,
        20,
        [_polygon("Lawn", [[1, 1], [8, 1], [8, 8], [1, 8]]), _polygon("helicopter", [[10, 10], [18, 10], [18, 18], [10, 18]])],
        aliases,
    )
    assert painted.mask[4, 4] == lawn.id
    assert painted.mask[12, 12] == 255
    assert painted.unmapped_polygons == 1

    refused = rasterize_polygons(20, 20, [_polygon("Lawn", [[1, 1], [8, 1], [8, 8], [1, 8]])], alias_table(mapping, accept_proposed=False))
    assert refused.mask[4, 4] == 255

    invalid = rasterize_polygons(
        20,
        20,
        [
            _polygon("plane", [[0, 0], [10, 0]]),
            _polygon("plane", [[0, 0], [10, 0], [20, 0]]),
            _polygon("plane", [[0, 0], [10, 10], [0, 10], [10, 0]]),
            {"label": "plane", "points": [[0, float("nan")], [1, 0], [0, 1]], "shape_type": "polygon"},
            {"label": "plane", "points": [[0, 0], [4, 0], [4, 4], [0, 4]], "shape_type": "rectangle"},
        ],
        {"plane": 1},
    )
    assert invalid.invalid_polygons == 5
    assert int(invalid.mask.max()) == 255
    assert set(np.unique(invalid.mask)) == {255}

    outside = rasterize_polygons(20, 20, [_polygon("plane", [[-5, -5], [10, -5], [10, 10], [-5, 10]])], {"plane": 1})
    assert outside.out_of_bounds_polygons == 1
    assert outside.mask[4, 4] == 1
    again = rasterize_polygons(20, 20, [_polygon("plane", [[-5, -5], [10, -5], [10, 10], [-5, 10]])], {"plane": 1})
    assert np.array_equal(outside.mask, again.mask)


def test_split_keeps_a_folder_together_and_reports_unconfirmed_groups(tmp_path: Path):
    first = tmp_path / "001"
    second = tmp_path / "003"
    _write_frame(first, "179_0000", [])
    _write_frame(first, "179_0001", [])
    _write_frame(second, "004_0000", [])
    _write_frame(second, "004_0001", [])
    report = assign_sequence_splits([first, second], seed=4101)
    again = assign_sequence_splits([first, second], seed=4101)
    assert report["assignments"] == again["assignments"]
    assert report["groupsConfirmed"] is False
    assert report["scoringBlocked"] is True
    assert report["assignments"]["001"] == report["assignments"]["001"]
    assert len({report["assignments"]["001"], report["assignments"]["003"]}) >= 1
    assert any("physical camera" in risk for risk in report["risks"])
    assert any("179" in risk and "004" in risk for risk in report["risks"])


def test_export_is_reproducible_blocked_and_leaves_sources_untouched(tmp_path: Path):
    root = tmp_path / "001"
    shapes = [
        _polygon("plane", [[8, 8], [16, 8], [16, 16], [8, 16]]),
        _polygon("apron", [[0, 0], [39, 0], [39, 29], [0, 29]]),
    ]
    _write_frame(root, "179_0000", shapes)
    _write_frame(root, "179_0001", shapes)
    annotation = root / "179_0000.json"
    before = sha256(annotation.read_bytes()).hexdigest()
    mapping = propose_mapping({"apron": 1, "plane": 1, "Lawn": 1, "lawn": 1})
    mapping_path = tmp_path / "map.json"
    write_mapping(mapping_path, mapping)
    loaded = load_mapping(mapping_path)
    assert loaded.verified is False
    assert loaded.training_use == "unresolved"
    assert json.loads(mapping_path.read_text(encoding="utf-8"))["officialAvssClassIds"] is False

    first = export_segmentation(
        [root],
        tmp_path / "out-a",
        dataset_id="avss-seg-test",
        mapping=loaded,
        seed=4101,
        accept_proposed=True,
        created_at="2026-11-22T00:00:00+00:00",
        chunk_size=1,
    )
    second = export_segmentation(
        [root],
        tmp_path / "out-b",
        dataset_id="avss-seg-test",
        mapping=loaded,
        seed=4101,
        accept_proposed=True,
        created_at="2026-11-22T00:00:00+00:00",
        chunk_size=1,
    )
    assert before == sha256(annotation.read_bytes()).hexdigest()
    assert first["trainingBlocked"] is True
    assert first["trainingUse"] == "unresolved"
    assert first["measuredAccuracy"] is None
    assert first["samplesSha256"] == second["samplesSha256"]
    rows = [json.loads(line) for line in (tmp_path / "out-a" / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {row["split"] for row in rows} == {rows[0]["split"]}
    mask = cv2.imread(str(tmp_path / "out-a" / rows[0]["mask"]), cv2.IMREAD_UNCHANGED)
    assert mask.ndim == 2 and mask.dtype == np.uint8
    assert set(int(value) for value in np.unique(mask)) <= {0, 1, 2, 255}
    with pytest.raises(SegmentationDataError):
        export_segmentation([root], tmp_path / "no", dataset_id="aircraft-v1", mapping=loaded, seed=1, accept_proposed=True)
    with pytest.raises(SegmentationDataError):
        export_segmentation([root], tmp_path / "no", dataset_id="avss-seg-test", mapping=loaded, seed=1, accept_proposed=False)

    summary = validate_dataset([root], loaded, accept_proposed=True)
    assert summary["frames"] == 2
    assert summary["sizeMismatches"] == 0
    assert summary["maskValueErrors"] == 0
    bad = tmp_path / "bad"
    _write_frame(bad, "frame", shapes, size=(10, 10))
    (bad / "frame.json").write_text(
        json.dumps({"shapes": shapes, "imagePath": "frame.jpg", "imageWidth": 40, "imageHeight": 30}),
        encoding="utf-8",
    )
    mismatch = validate_dataset([bad], loaded, accept_proposed=True)
    assert mismatch["sizeMismatches"] == 1


def test_torch_dataset_shapes_transform_and_blocked_training(tmp_path: Path):
    root = tmp_path / "001"
    shapes = [_polygon("plane", [[0, 0], [19, 0], [19, 29], [0, 29]])]
    _write_frame(root, "179_0000", shapes)
    _write_frame(root, "179_0001", shapes)
    mapping = propose_mapping({"plane": 1})
    export_segmentation(
        [root],
        tmp_path / "set",
        dataset_id="avss-seg-test",
        mapping=mapping,
        seed=4101,
        accept_proposed=True,
        created_at="2026-11-22T00:00:00+00:00",
    )
    with pytest.raises(SegmentationDataError):
        SemanticSegmentationDataset(tmp_path / "set")
    dataset = SemanticSegmentationDataset(tmp_path / "set", inspection_only=True)
    assert all(not isinstance(value, np.ndarray) for row in dataset.samples for value in row.values())
    image, labels = dataset[0]
    assert image.dtype == torch.float32
    assert image.shape[0] == 3
    assert labels.dtype == torch.int64
    assert image.shape[1:] == labels.shape
    assert int(labels[5, 5]) != 255
    assert int(labels[5, 30]) == 255

    flipped = SemanticSegmentationDataset(tmp_path / "set", inspection_only=True, transform=_flip)
    flipped_image, flipped_labels = flipped[0]
    assert torch.equal(flipped_image, torch.flip(image, [2]))
    assert torch.equal(flipped_labels, torch.flip(labels, [1]))
    assert flipped_image.shape[1:] == flipped_labels.shape

    broken = SemanticSegmentationDataset(tmp_path / "set", inspection_only=True, transform=_crop_image_only)
    with pytest.raises(SegmentationDataError):
        broken[0]

    loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    batch_images, batch_labels = next(iter(loader))
    assert batch_images.shape == (2, 3, 30, 40)
    assert batch_labels.shape == (2, 30, 40)
    colored = colorize_mask(labels.numpy().astype(np.uint8), mapping)
    assert tuple(colored[5, 5]) == class_color(int(labels[5, 5]))
    assert class_color(3) == class_color(3)
    assert any("Visualization color only" in row["note"] for row in legend(mapping))


def test_shipped_candidate_map_is_unverified_and_keeps_synonyms_apart():
    mapping = load_mapping(Path(__file__).resolve().parents[1] / "app" / "research" / "segmentation" / "maps" / "semantic-classes-0.1.0.json")
    assert mapping.verified is False
    assert mapping.training_use == "unresolved"
    assert mapping.official_avss_class_ids is False
    assert mapping.ignore_index == 255
    assert mapping.id_source == "airportvision-research"
    names = {item.name: item for item in mapping.classes}
    assert set(names["lawn"].proposed_from) == {"lawn", "Lawn"}
    assert names["car"].id != names["other car"].id
    assert names["plane"].status == "proposed"
    assert any(item.kind == "case" and item.status == "needs-approval" for item in mapping.conflicts)


def test_cli_inventory_and_strict_validation(tmp_path: Path):
    root = tmp_path / "002"
    _write_frame(root, "002_0000", [_polygon("Lawn", [[1, 1], [6, 1], [6, 6]]), _polygon("lawn", [[8, 8], [14, 8], [14, 14]])])
    inventory_path = tmp_path / "inventory.json"
    mapping_path = tmp_path / "mapping.json"
    assert main(["inventory", "--root", str(root), "--output", str(inventory_path)]) == 0
    document = json.loads(inventory_path.read_text(encoding="utf-8"))
    assert document["labels"][0]["caseConflict"] is True
    assert main(["propose-mapping", "--root", str(root), "--output", str(mapping_path)]) == 0
    assert main(["validate", "--root", str(root), "--mapping", str(mapping_path), "--accept-proposed", "--strict"]) == 3
    allowed = json.loads(mapping_path.read_text(encoding="utf-8"))
    allowed["verified"] = False
    allowed["trainingUse"] = "allowed"
    rejected = tmp_path / "allowed.json"
    rejected.write_text(json.dumps(allowed), encoding="utf-8")
    with pytest.raises(SegmentationDataError):
        load_mapping(rejected)


def _polygon(label: str, points: list[list[float]]) -> dict:
    return {"label": label, "points": points, "shape_type": "polygon", "group_id": None}


def _write_frame(folder: Path, stem: str, shapes: list[dict], size: tuple[int, int] = (40, 30)) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, : width // 2] = (10, 20, 30)
    image[:, width // 2 :] = (40, 50, 60)
    cv2.imwrite(str(folder / f"{stem}.jpg"), image)
    payload = {"shapes": shapes, "imagePath": f"{stem}.jpg", "imageWidth": width, "imageHeight": height}
    (folder / f"{stem}.json").write_text(json.dumps(payload), encoding="utf-8")


def _flip(image: torch.Tensor, labels: torch.Tensor):
    return torch.flip(image, [2]), torch.flip(labels, [1])


def _crop_image_only(image: torch.Tensor, labels: torch.Tensor):
    return image[:, :, :10], labels
