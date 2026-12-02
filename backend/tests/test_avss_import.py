import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.cli.avss_dataset import main
from app.config import get_settings
from app.schemas.detection_dataset import DetectionDatasetError
from app.services.avss_import import convert_airplane_mask, format_inspection, import_avss, inspect_avss
from app.services.detection_dataset import export_dataset, split_dataset


def test_conversion_separates_aircraft_and_flags_touching_merged_and_tiny():
    separate = _mask([(2, 2, 10, 10, 3), (30, 2, 10, 10, 3), (2, 24, 4, 4, 1)])
    result = convert_airplane_mask(separate, encoding="index", airplane_values=[3], airplane_colors=[], min_area=16)
    assert result.kept_components == 2
    assert len(result.boxes) == 2
    assert "touching-aircraft" not in result.reasons
    assert "merged-aircraft" not in result.reasons
    assert result.boxes[0].class_id == 0
    assert result.boxes[0].cx == pytest.approx((2 + 5) / 60, abs=1e-5)

    touching = _mask([(2, 2, 10, 10, 3), (13, 2, 10, 10, 3)])
    touched = convert_airplane_mask(touching, encoding="index", airplane_values=[3], airplane_colors=[], min_area=16)
    assert touched.kept_components == 2
    assert "touching-aircraft" in touched.reasons

    merged = _mask([(2, 2, 10, 10, 3), (12, 6, 1, 2, 3), (13, 2, 10, 10, 3)])
    joined = convert_airplane_mask(merged, encoding="index", airplane_values=[3], airplane_colors=[], min_area=16)
    assert joined.kept_components == 1
    assert "merged-aircraft" in joined.reasons

    tiny = convert_airplane_mask(_mask([(4, 4, 2, 2, 3)]), encoding="index", airplane_values=[3], airplane_colors=[], min_area=16)
    assert tiny.boxes == []
    assert tiny.tiny_components == 1

    palette = np.zeros((20, 20, 3), dtype=np.uint8)
    palette[2:12, 2:12] = (255, 0, 0)
    colored = convert_airplane_mask(
        palette, encoding="palette", airplane_values=[], airplane_colors=[(255, 0, 0)], min_area=16
    )
    assert colored.kept_components == 1

    with pytest.raises(DetectionDatasetError, match="single channel"):
        convert_airplane_mask(np.zeros((8, 8, 3), dtype=np.uint8), encoding="index", airplane_values=[1], airplane_colors=[], min_area=1)


def test_import_groups_sequences_and_keeps_masks_provisional(client, tmp_path):
    root = tmp_path / "avss"
    _write_pair(root / "S1" / "cam-a", "000", (20, 40, 90), [(4, 4, 12, 12, 7), (30, 4, 12, 12, 7)])
    _write_pair(root / "S1" / "cam-b", "000", (90, 20, 40), [(6, 6, 10, 10, 7)])
    _write_pair(root / "S2" / "cam-a", "000", (40, 90, 20), [(8, 8, 10, 14, 7)])
    _write_pair(root / "S1" / "cam-a", "001", (20, 40, 90), [(4, 4, 12, 12, 7), (30, 4, 12, 12, 7)])
    before = (root / "S1" / "cam-a" / "masks" / "000.png").read_bytes()
    mapping = _mapping(tmp_path, verified=True, airplane=7)
    settings = get_settings()
    notes = settings.annotation_path / "intervals.json"
    notes.parent.mkdir(parents=True, exist_ok=True)
    notes.write_text('{"labels":[]}', encoding="utf-8")

    result = import_avss(
        settings,
        root=root,
        dataset_id="avss-candidates",
        dataset_name="AVSS candidates",
        mapping_path=mapping,
        frame_stride=1,
        min_area=16,
        near_duplicate_distance=0,
    )

    assert (root / "S1" / "cam-a" / "masks" / "000.png").read_bytes() == before
    assert result.frames_kept == 3
    assert result.skipped_near_duplicate == 1
    assert result.provisional == 3
    assert set(result.sequences) == {"S1", "S2"}
    manifest = json.loads((settings.detection_dataset_path / "avss-candidates" / "manifest.json").read_text(encoding="utf-8"))
    groups = {sample["cameraGroup"] for sample in manifest["samples"]}
    assert groups == {"S1", "S2"}
    s1 = [sample for sample in manifest["samples"] if sample["cameraGroup"] == "S1"]
    assert len(s1) == 2
    assert all(sample["labelOrigin"] == "avss-mask-candidate" for sample in manifest["samples"])
    assert all(sample["reviewState"] == "needs-review" for sample in manifest["samples"])
    assert all(sample["sourceDatasetId"] == "avss" for sample in manifest["samples"])
    labeled = next(sample for sample in manifest["samples"] if sample["boxCount"] == 2)
    text = (settings.detection_dataset_path / "avss-candidates" / "labels" / f"{labeled['sampleId']}.txt").read_text(encoding="utf-8")
    assert text.startswith("0 ")
    assert "touching-aircraft" not in labeled["reviewReasons"]
    assert notes.read_text(encoding="utf-8") == '{"labels":[]}'

    sample_id = labeled["sampleId"]
    detail = client.get(f"/api/detection-datasets/avss-candidates/samples/{sample_id}")
    assert detail.status_code == 200
    body = detail.json()
    assert body["studioStatus"] == "needs-review"
    assert body["semanticMaskUrl"].endswith("/semantic-mask")
    semantic = client.get(body["semanticMaskUrl"])
    airplane = client.get(body["airplaneMaskUrl"])
    assert semantic.status_code == 200
    assert semantic.content.startswith(b"\x89PNG")
    assert airplane.content.startswith(b"\x89PNG")
    mask = cv2.imdecode(np.frombuffer(airplane.content, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    assert int(mask[0, 0]) == 0
    assert int(mask[8, 8]) == 255

    saved = client.put(
        f"/api/detection-datasets/avss-candidates/samples/{sample_id}/labels",
        json={
            "expectedRevision": body["labelRevision"],
            "boxes": [
                {"cx": box["cx"], "cy": box["cy"], "width": box["width"], "height": box["height"]}
                for box in body["boxes"]
            ],
        },
    )
    assert saved.status_code == 200
    assert saved.json()["labelOrigin"] == "human"
    assert saved.json()["studioStatus"] == "labeled"

    with pytest.raises(DetectionDatasetError, match="training use is unresolved"):
        export_dataset(settings, "avss-candidates", "v1")
    record_path = settings.detection_dataset_path / "avss-candidates" / "record.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["trainingUse"] = "allowed"
    record_path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(DetectionDatasetError, match="unverified boxes"):
        export_dataset(settings, "avss-candidates", "v1")
    split = split_dataset(settings, "avss-candidates", 3301)
    assigned = json.loads((settings.detection_dataset_path / "avss-candidates" / "manifest.json").read_text(encoding="utf-8"))
    s1_split = {sample["split"] for sample in assigned["samples"] if sample["cameraGroup"] == "S1"}
    assert len(s1_split) == 1
    assert split.group_assignments["S1"] == next(iter(s1_split))


def test_import_refuses_unverified_mapping_aircraft_v1_and_invalid_masks(client, tmp_path):
    del client
    root = tmp_path / "avss"
    _write_pair(root / "S1" / "cam", "000", (10, 10, 10), [(2, 2, 8, 8, 4)])
    settings = get_settings()
    unverified = _mapping(tmp_path, verified=False, airplane=4)
    with pytest.raises(DetectionDatasetError, match="not verified"):
        import_avss(settings, root=root, dataset_id="avss-raw", dataset_name=None, mapping_path=unverified, frame_stride=2, min_area=4)
    with pytest.raises(DetectionDatasetError, match="aircraft-v1"):
        import_avss(
            settings,
            root=root,
            dataset_id="aircraft-v1",
            dataset_name=None,
            mapping_path=_mapping(tmp_path, verified=True, airplane=4),
            frame_stride=2,
            min_area=4,
        )
    broken = tmp_path / "broken"
    video = broken / "S3" / "cam"
    _write_pair(video, "000", (5, 5, 5), [(1, 1, 3, 3, 4)])
    mask = np.zeros((4, 4), dtype=np.uint8)
    cv2.imwrite(str(video / "masks" / "000.png"), mask)
    before = (video / "masks" / "000.png").read_bytes()
    with pytest.raises(DetectionDatasetError, match="No frames were imported"):
        import_avss(
            settings,
            root=broken,
            dataset_id="avss-broken",
            dataset_name=None,
            mapping_path=_mapping(tmp_path, verified=True, airplane=4, name="broken.json"),
            frame_stride=1,
            min_area=1,
            near_duplicate_distance=None,
        )
    assert (video / "masks" / "000.png").read_bytes() == before
    assert not (settings.detection_dataset_path / "avss-broken").exists()
    assert not (settings.detection_dataset_path / "aircraft-v1").exists()

    inspection = inspect_avss(root)
    assert main(["inspect", "--root", str(root)]) == 0
    assert inspection.pairs
    assert "does not assign an airplane class" in format_inspection(inspection)


def _mask(rects: list[tuple[int, int, int, int, int]]) -> np.ndarray:
    mask = np.zeros((40, 60), dtype=np.uint8)
    for x, y, width, height, value in rects:
        mask[y:y + height, x:x + width] = value
    return mask


def _write_pair(video: Path, stem: str, color: tuple[int, int, int], rects: list[tuple[int, int, int, int, int]]) -> None:
    image_dir = video / "images"
    mask_dir = video / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    image[:, :] = color
    mask = np.zeros((48, 64), dtype=np.uint8)
    for x, y, width, height, value in rects:
        image[y:y + height, x:x + width] = (255, 255, 255)
        mask[y:y + height, x:x + width] = value
    if not cv2.imwrite(str(image_dir / f"{stem}.jpg"), image):
        raise RuntimeError("Could not write a fixture image")
    if not cv2.imwrite(str(mask_dir / f"{stem}.png"), mask):
        raise RuntimeError("Could not write a fixture mask")


def _mapping(root: Path, *, verified: bool, airplane: int, name: str = "mapping.json") -> Path:
    path = root / name
    path.write_text(
        json.dumps(
            {
                "verified": verified,
                "encoding": "index",
                "airplaneValues": [airplane],
                "license": "No license file was in the local fixture. Terms were not granted by the AVSS page.",
                "usageTerms": "Redistribution and training use are unresolved for this fixture.",
                "redistribution": "unresolved",
                "trainingUse": "unresolved",
            }
        ),
        encoding="utf-8",
    )
    return path
