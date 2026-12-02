"""Build an AirportVision training manifest for the official AeroScapes release.

Original images and masks are referenced, not edited. Class names follow the
order printed in Figure 2 of Nigam, Huang, and Ramanan, WACV 2018.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.research.segmentation.errors import SegmentationDataError
from app.research.segmentation.io import read_unchanged

CLASS_NAMES = [
    "background",
    "person",
    "bike",
    "car",
    "drone",
    "boat",
    "animal",
    "obstacle",
    "construction",
    "vegetation",
    "road",
    "sky",
]
SOURCE_URL = "https://github.com/ishann/aeroscapes"
DOWNLOAD_URL = "https://drive.google.com/file/d/1WmXcm0IamIA0QPpyxRfWKnicxZByA60v/view?usp=sharing"
LICENSE_NAME = "CC BY-SA 4.0"
LICENSE_URL = "https://github.com/ishann/aeroscapes/blob/master/LICENSE"


def prepare_aeroscapes(root: Path, destination: Path, *, seed: int = 4101) -> dict[str, object]:
    root = _dataset_root(root)
    images = root / "JPEGImages"
    masks = root / "SegmentationClass"
    official = _read_image_sets(root)
    if "train" not in official or not ({"test", "val"} & set(official)):
        raise SegmentationDataError("AeroScapes ImageSets need a train list and a held-out list.")
    held_name = "test" if "test" in official else "val"
    pairs = []
    for split_name, stems in official.items():
        for stem in stems:
            image = _find_image(images, stem)
            mask = _find_mask(masks, stem)
            if image is None or mask is None:
                raise SegmentationDataError(f"Missing image or mask for {stem}.")
            pairs.append({"stem": stem, "image": image, "mask": mask, "official": split_name, "sequenceId": sequence_key(stem)})
    _validate_masks(pairs)
    sequence_count = len({row["sequenceId"] for row in pairs})
    if sequence_count > len(pairs) / 2:
        sample = [row["stem"] for row in pairs[:6]]
        raise SegmentationDataError(
            f"Found {sequence_count} sequence keys for {len(pairs)} frames. "
            f"That does not match the paper's 141 video sequences. Sample stems: {sample}."
        )
    grouped = _assign_splits(pairs, held_name, seed)
    destination.mkdir(parents=True, exist_ok=True)
    lines = []
    counts = {"train": 0, "val": 0, "test": 0}
    class_ids: dict[str, set[int]] = {"train": set(), "val": set(), "test": set()}
    for row in grouped:
        record = {
            "sampleId": row["stem"],
            "status": "written",
            "split": row["split"],
            "sequenceId": row["sequenceId"],
            "image": str(row["image"]),
            "imageName": row["image"].name,
            "mask": str(row["mask"]),
            "width": row["width"],
            "height": row["height"],
        }
        lines.append(json.dumps(record, separators=(",", ":")))
        counts[row["split"]] += 1
        class_ids[row["split"]].update(row["classIds"])
    (destination / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    overlap = _overlap(grouped)
    if overlap:
        raise SegmentationDataError(f"Source sequences appear in more than one split: {overlap[:8]}.")
    header = {
        "datasetId": "aeroscapes-seg-0.1.0",
        "source": "aeroscapes",
        "sourceUrl": SOURCE_URL,
        "downloadUrl": DOWNLOAD_URL,
        "license": LICENSE_NAME,
        "licenseUrl": LICENSE_URL,
        "usageTerms": (
            "The official repository LICENSE file is Creative Commons Attribution-ShareAlike 4.0 International. "
            "That license permits reproduction and adaptation, including academic training, with attribution "
            "and ShareAlike for adaptations of the licensed material. The README asks for a citation when the dataset is used in research."
        ),
        "citation": "Ishan Nigam, Chen Huang, and Deva Ramanan. Ensemble Knowledge Transfer for Semantic Segmentation. WACV 2018.",
        "trainingUse": "allowed",
        "redistribution": "allowed",
        "commercialUse": "allowed",
        "trainingBlocked": False,
        "mappingVerified": True,
        "officialAvssClassIds": False,
        "notAvss": True,
        "groupsConfirmed": True,
        "physicalCamerasKnown": False,
        "scoringBlocked": False,
        "numClasses": len(CLASS_NAMES),
        "classNames": CLASS_NAMES,
        "classNameSource": (
            "Figure 2 of the AeroScapes paper lists Background, Person, Bike, Car, Drone, Boat, Animal, "
            "Obstacle, Construction, Vegetation, Road, Sky in that order. Mask pixel values are those class ids."
        ),
        "ignoreIndex": 255,
        "seed": seed,
        "sampleCount": len(grouped),
        "splitCounts": counts,
        "classIdsBySplit": {split: sorted(values) for split, values in class_ids.items()},
        "sequenceCount": len({row["sequenceId"] for row in grouped}),
        "officialHeldOut": held_name,
        "sourceRoots": [str(images), str(masks)],
        "originalsModified": False,
        "measuredAccuracy": None,
        "statement": "AeroScapes semantic segmentation. These are not AVSS classes and not an AVSS score.",
    }
    (destination / "dataset.json").write_text(json.dumps(header, indent=2) + "\n", encoding="utf-8")
    return header


def sequence_key(stem: str) -> str:
    """Group frames that share a video prefix. A bare id stays its own group."""

    match = re.match(r"^(.*?)[_-](\d+)$", stem)
    if match and match.group(1):
        return match.group(1)
    return stem


def _dataset_root(root: Path) -> Path:
    if (root / "JPEGImages").is_dir():
        return root
    for child in root.iterdir():
        if child.is_dir() and (child / "JPEGImages").is_dir():
            return child
    raise SegmentationDataError(f"JPEGImages was not found under {root}.")


def _read_image_sets(root: Path) -> dict[str, list[str]]:
    lists: dict[str, list[str]] = {}
    for path in root.rglob("*.txt"):
        name = path.stem.lower()
        if name not in {"train", "trn", "val", "test", "training", "validation"}:
            continue
        key = {"training": "train", "trn": "train", "validation": "val"}.get(name, name)
        stems = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            token = line.strip().split()
            if not token:
                continue
            stems.append(Path(token[0]).stem)
        if stems:
            lists[key] = stems
    return lists


def _find_image(directory: Path, stem: str) -> Path | None:
    for suffix in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        path = directory / f"{stem}{suffix}"
        if path.is_file():
            return path
    return None


def _find_mask(directory: Path, stem: str) -> Path | None:
    for suffix in (".png", ".PNG", ".tif", ".tiff"):
        path = directory / f"{stem}{suffix}"
        if path.is_file():
            return path
    return None


def _validate_masks(pairs: list[dict]) -> None:
    for row in pairs:
        mask = read_unchanged(row["mask"])
        if mask is None:
            raise SegmentationDataError(f"Unreadable mask {row['mask']}.")
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        values = {int(value) for value in np.unique(mask)}
        invalid = sorted(value for value in values if value not in set(range(len(CLASS_NAMES))))
        if invalid:
            raise SegmentationDataError(f"Mask {row['stem']} has class ids outside 0-11: {invalid[:8]}.")
        image_size = _image_size(row["image"])
        if image_size is None or image_size[0] != mask.shape[1] or image_size[1] != mask.shape[0]:
            raise SegmentationDataError(f"Image and mask sizes differ for {row['stem']}.")
        row["width"] = int(mask.shape[1])
        row["height"] = int(mask.shape[0])
        row["classIds"] = values


def _image_size(path: Path) -> tuple[int, int] | None:
    from app.research.segmentation.io import read_bgr

    image = read_bgr(path)
    if image is None:
        return None
    return int(image.shape[1]), int(image.shape[0])


def _assign_splits(pairs: list[dict], held_name: str, seed: int) -> list[dict]:
    by_sequence: dict[str, list[dict]] = defaultdict(list)
    for row in pairs:
        by_sequence[row["sequenceId"]].append(row)
    for rows in by_sequence.values():
        official = {row["official"] for row in rows}
        if len(official) > 1:
            raise SegmentationDataError(f"Sequence {rows[0]['sequenceId']} is in more than one official list.")
    held_sequences = sorted({row["sequenceId"] for row in pairs if row["official"] == held_name})
    train_sequences = sorted({row["sequenceId"] for row in pairs if row["official"] == "train"})
    if not held_sequences or not train_sequences:
        raise SegmentationDataError("The official lists did not yield both train and held-out sequences.")
    if len(train_sequences) < 3:
        raise SegmentationDataError("Not enough train sequences to hold out a validation group.")
    order = list(train_sequences)
    rng = np.random.default_rng(seed)
    rng.shuffle(order)
    val_count = max(1, round(len(order) * 0.15))
    val_sequences = set(order[:val_count])
    assigned = []
    for row in pairs:
        if row["sequenceId"] in val_sequences:
            split = "val"
        elif row["official"] == held_name:
            split = "test"
        else:
            split = "train"
        assigned.append({**row, "split": split})
    return assigned


def _overlap(rows: list[dict]) -> list[str]:
    placed: dict[str, str] = {}
    conflicts = []
    for row in rows:
        previous = placed.get(row["sequenceId"])
        if previous is not None and previous != row["split"]:
            conflicts.append(row["sequenceId"])
        placed[row["sequenceId"]] = row["split"]
    return sorted(set(conflicts))
