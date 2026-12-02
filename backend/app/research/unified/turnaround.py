"""Aircraft-turnaround COCO boxes as unified detection samples.

The export contains bounding boxes only. Empty segmentation fields are not
turned into masks. A class that the source annotates only while connected
stays a separate class, so an unlabeled unconnected vehicle is not a negative.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from app.research.unified import DATASET_VERSION, ONTOLOGY_VERSION
from app.research.unified.ontology import class_by_name, semantic_decision
from app.research.unified.splits import average_hash_bits, hamming, leakage

_VIDEO = re.compile(r"^(?P<video>.+?(?:mp4|mov|webm))_\d+_(?:jpg|png)$", re.IGNORECASE)
_SCREENSHOT = re.compile(r"^Screenshot-\d+-_png(?:_jpg)?$", re.IGNORECASE)
_F_FRAME = re.compile(r"^f\d+_(?:jpeg_)?jpg$", re.IGNORECASE)
_NUMERIC = re.compile(r"^\d+_jpg$", re.IGNORECASE)

SOURCE_URL = "https://universe.roboflow.com/rf100-vl/aircraft-turnaround-dataset-5dnjf-orrm3-hffk"
ARCHIVE_URL = "https://huggingface.co/datasets/LibreYOLO/rf100-vl/resolve/main/aircraft-turnaround-dataset.tar"
ARCHIVE_SHA256 = "fbc9c4ee8a39858fd7a6e3737a3287b1129e5ab269017c9a1d320161c1ab80b6"
LICENSE = "MIT"
KNOWN_DETECTION = (
    "aircraft",
    "connected-boarding-bridge",
    "cargo-loading-equipment",
    "connected-catering-truck",
    "connected-pushback-tug",
)


def sequence_id(file_name: str) -> str:
    """Group a Roboflow filename by its source video when the name carries one."""
    stem = file_name.split(".rf.")[0]
    video = _VIDEO.match(stem)
    if video:
        return "video:" + video.group("video")
    if _SCREENSHOT.match(stem):
        return "screenshots"
    if _F_FRAME.match(stem):
        return "f-frames"
    if _NUMERIC.match(stem):
        return "numeric-stills"
    return "still:" + stem


def normalize_coco_box(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float] | str:
    if len(bbox) != 4:
        return "A COCO box needs four values."
    left, top, box_width, box_height = (float(value) for value in bbox)
    if box_width <= 0 or box_height <= 0:
        return "The box has no positive area."
    right = min(float(width), left + box_width)
    bottom = min(float(height), top + box_height)
    left = min(max(0.0, left), float(width))
    top = min(max(0.0, top), float(height))
    clipped_width = right - left
    clipped_height = bottom - top
    if clipped_width <= 0 or clipped_height <= 0:
        return "The box lies outside the image."
    cx = ((left + right) / 2) / width
    cy = ((top + bottom) / 2) / height
    norm_width = clipped_width / width
    norm_height = clipped_height / height
    if not 0 < cx < 1 or not 0 < cy < 1 or not 0 < norm_width <= 1 or not 0 < norm_height <= 1:
        return "The normalized box is outside 0 to 1."
    return cx, cy, norm_width, norm_height


def build_package(
    root: Path,
    recall_dir: Path | None = None,
    reserved_dir: Path | None = None,
) -> dict[str, object]:
    """Validate the extracted COCO splits and write one grouped manifest.

    The Roboflow train, valid, and test folders are source folders only.
    Frames from one video are kept in one partition.
    """
    root = Path(root)
    images: list[dict[str, object]] = []
    issues: list[dict[str, str]] = []
    class_counts: Counter[str] = Counter()
    for source_split in ("train", "valid", "test"):
        folder = root / source_split
        payload = json.loads((folder / "_annotations.coco.json").read_text(encoding="utf-8"))
        categories = {int(item["id"]): str(item["name"]) for item in payload["categories"]}
        by_image: dict[int, list[dict]] = defaultdict(list)
        for annotation in payload["annotations"]:
            by_image[int(annotation["image_id"])].append(annotation)
        for record in payload["images"]:
            sample, sample_issues, counts = _sample(folder, source_split, record, by_image.get(int(record["id"]), []), categories)
            issues.extend(sample_issues)
            class_counts.update(counts)
            if sample is not None:
                images.append(sample)
    merges = _merge_near_sequences(images)
    assignments = _assign_sequences(images)
    for sample in images:
        sample["split"] = assignments.get(str(sample.get("sequence_id")), "unassigned")
    reserved = _reserve_benchmark_matches(images, recall_dir, reserved_dir)
    leak = leakage(images)
    manifest = {
        "datasetVersion": DATASET_VERSION,
        "ontologyVersion": ONTOLOGY_VERSION,
        "source": "aircraft-turnaround",
        "sourceUrl": SOURCE_URL,
        "archiveUrl": ARCHIVE_URL,
        "archiveSha256": ARCHIVE_SHA256,
        "license": LICENSE,
        "academicTraining": "MIT permits use, modification, and redistribution with the copyright notice.",
        "annotationType": "detection-boxes",
        "semanticMasks": 0,
        "instanceMasks": 0,
        "publishedSplitUsed": False,
        "publishedSplitLeaksEveryNamedVideo": True,
        "splitStatus": "grouped-by-sequence-size",
        "splitNote": (
            "Each source video stays in one split. Sequences merge only when a 32x32 thumbnail "
            "mean absolute error is below 3, which is the range of a recompressed copy. "
            "A coarser match is not treated as the same scene. Split sizes follow the image counts."
        ),
        "nearDuplicateMerges": merges,
        "knownDetectionClasses": list(KNOWN_DETECTION),
        "knownSegmentationClasses": [],
        "classCounts": dict(class_counts),
        "issues": issues,
        "leakage": leak,
        "benchmarkReservation": reserved,
        "samples": images,
    }
    manifest["counts"] = _counts(images)
    return manifest


def _sample(
    folder: Path,
    source_split: str,
    record: dict,
    annotations: list[dict],
    categories: dict[int, str],
) -> tuple[dict[str, object] | None, list[dict[str, str]], Counter[str]]:
    issues: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    file_name = str(record["file_name"])
    path = folder / file_name
    image = _decode_image(path)
    if image is None:
        issues.append({"file": file_name, "reason": "unreadable-image"})
        return None, issues, counts
    height, width = image.shape[:2]
    if int(record["width"]) != width or int(record["height"]) != height:
        issues.append({"file": file_name, "reason": "dimension-mismatch"})
        return None, issues, counts
    boxes: list[dict[str, float | int | str]] = []
    for annotation in annotations:
        segmentation = annotation.get("segmentation")
        if _has_mask(segmentation):
            issues.append({"file": file_name, "reason": "unexpected-mask"})
        name = categories.get(int(annotation["category_id"]))
        decision = semantic_decision(name or "")
        if decision is None or decision.human_approval != "approved" or not decision.detection_eligible:
            issues.append({"file": file_name, "reason": "unknown-class", "label": name or ""})
            continue
        canonical = class_by_name(decision.proposed_canonical or "")
        if canonical is None or not canonical.detection:
            issues.append({"file": file_name, "reason": "not-a-detection-class", "label": name or ""})
            continue
        normalized = normalize_coco_box(list(annotation["bbox"]), width, height)
        if isinstance(normalized, str):
            issues.append({"file": file_name, "reason": normalized, "label": name or ""})
            continue
        cx, cy, box_width, box_height = normalized
        boxes.append(
            {
                "className": canonical.name,
                "classId": canonical.class_id,
                "cx": cx,
                "cy": cy,
                "width": box_width,
                "height": box_height,
                "sourceLabel": name or "",
            }
        )
        counts[canonical.name] += 1
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sample = {
        "sample_id": f"turnaround-{digest[:16]}",
        "image": f"{folder.name}/{file_name}",
        "width": width,
        "height": height,
        "sha256": digest,
        "detection_boxes": boxes if boxes else None,
        "mask": None,
        "detection_supervision": "available" if boxes else "absent",
        "segmentation_supervision": "absent",
        "known_detection_classes": list(KNOWN_DETECTION) if boxes else [],
        "known_segmentation_classes": [],
        "source": "aircraft-turnaround",
        "camera_id": None,
        "video_id": None,
        "sequence_id": sequence_id(file_name),
        "source_split": source_split,
        "provenance": SOURCE_URL,
        "verification": "publisher-definition",
        "split": "unassigned",
        "ontology_version": ONTOLOGY_VERSION,
        "average_hash": _average_hash(image),
        "_thumb": _thumbnail(image),
        "_root": str(folder.parent),
    }
    return sample, issues, counts


def _merge_near_sequences(samples: list[dict[str, object]]) -> list[dict[str, object]]:
    """Merge two source sequences only when a coarse hash and the thumbnail agree."""
    parent = {str(sample["sequence_id"]): str(sample["sequence_id"]) for sample in samples}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    merges: list[dict[str, object]] = []
    ordered = sorted(samples, key=lambda sample: str(sample["sample_id"]))
    for index, left in enumerate(ordered):
        for right in ordered[index + 1 :]:
            if str(left["sequence_id"]) == str(right["sequence_id"]):
                continue
            if find(str(left["sequence_id"])) == find(str(right["sequence_id"])):
                continue
            if hamming(int(left["average_hash"]), int(right["average_hash"])) > 4:
                continue
            mae = float(np.mean(np.abs(left["_thumb"] - right["_thumb"])))
            if mae >= 3:
                continue
            parent[find(str(right["sequence_id"]))] = find(str(left["sequence_id"]))
            merges.append(
                {
                    "left": str(left["sequence_id"]),
                    "right": str(right["sequence_id"]),
                    "mae": round(mae, 3),
                }
            )
    for sample in samples:
        sample["sequence_id"] = find(str(sample["sequence_id"]))
        sample.pop("_thumb", None)
    return merges


def _assign_sequences(samples: list[dict[str, object]]) -> dict[str, str]:
    """Put whole sequences into train, val, and test near a 70/15/15 image split."""
    sizes: dict[str, int] = {}
    for sample in samples:
        key = str(sample["sequence_id"])
        sizes[key] = sizes.get(key, 0) + 1
    total = sum(sizes.values()) or 1
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    counts = {name: 0 for name in ratios}
    assignments: dict[str, str] = {}
    for sequence, size in sorted(sizes.items(), key=lambda item: (-item[1], item[0])):
        choice = min(ratios, key=lambda name: (counts[name] + size) / total - ratios[name])
        assignments[sequence] = choice
        counts[choice] += size
    empty = [name for name, count in counts.items() if count == 0]
    if empty:
        donor = max(counts, key=lambda name: counts[name])
        movable = [sequence for sequence, split in assignments.items() if split == donor]
        movable.sort(key=lambda sequence: sizes[sequence])
        for split, sequence in zip(empty, movable):
            assignments[sequence] = split
    return assignments


def _reserve_benchmark_matches(
    samples: list[dict[str, object]],
    recall_dir: Path | None,
    reserved_dir: Path | None,
) -> dict[str, object]:
    """Reserve a sequence only when bytes match, or a 32x32 thumbnail is actually close.

    An 8x8 hash collision is recorded and is not enough to remove a sequence.
    """
    references = _reference_images(recall_dir, reserved_dir)
    matched_sequences: set[str] = set()
    exact = 0
    near = 0
    hash_collisions = 0
    closest = None
    for sample in samples:
        digest = str(sample["sha256"])
        if digest in references["hashes"]:
            exact += 1
            matched_sequences.add(str(sample["sequence_id"]))
            continue
        bits = int(sample["average_hash"])
        candidates = [item for item in references["items"] if hamming(bits, item["hash"]) <= 4]
        if not candidates:
            continue
        image = _decode_image(Path(sample["_root"]) / str(sample["image"])) if sample.get("_root") else None
        if image is None:
            hash_collisions += 1
            continue
        thumb = _thumbnail(image)
        mae = min(float(np.mean(np.abs(thumb - item["thumb"]))) for item in candidates)
        if closest is None or mae < closest:
            closest = mae
        if mae < 3:
            near += 1
            matched_sequences.add(str(sample["sequence_id"]))
        else:
            hash_collisions += 1
    for sample in samples:
        sample.pop("_root", None)
        if str(sample["sequence_id"]) in matched_sequences:
            sample["split"] = "reserved-benchmark"
    return {
        "recallImagesHashed": references["recall"],
        "reservedSceneImagesHashed": references["reserved"],
        "exactMatches": exact,
        "nearMatches": near,
        "coarseHashCollisionsKept": hash_collisions,
        "closestThumbnailMae": closest,
        "sequencesReserved": sorted(matched_sequences),
    }


def _reference_images(recall_dir: Path | None, reserved_dir: Path | None) -> dict[str, object]:
    hashes: set[str] = set()
    items: list[dict[str, object]] = []
    counts = {"recall": 0, "reserved": 0}
    for kind, folder in (("recall", recall_dir), ("reserved", reserved_dir)):
        if folder is None or not Path(folder).is_dir():
            continue
        for path in Path(folder).glob("*.jpg"):
            counts[kind] += 1
            data = path.read_bytes()
            hashes.add(hashlib.sha256(data).hexdigest())
            image = _decode_bytes(data)
            if image is None:
                continue
            items.append({"hash": _average_hash(image), "thumb": _thumbnail(image)})
    return {"hashes": hashes, "items": items, "recall": counts["recall"], "reserved": counts["reserved"]}


def _counts(samples: list[dict[str, object]]) -> dict[str, int]:
    counts = Counter(str(sample["split"]) for sample in samples)
    detection = [sample for sample in samples if sample["detection_supervision"] == "available"]
    return {
        "images": len(samples),
        "uniqueHashes": len({sample["sha256"] for sample in samples}),
        "detection": len(detection),
        "segmentation": 0,
        "multiTask": 0,
        "train": sum(1 for sample in detection if sample["split"] == "train"),
        "val": sum(1 for sample in detection if sample["split"] == "val"),
        "test": sum(1 for sample in detection if sample["split"] == "test"),
        "unassigned": sum(1 for sample in samples if sample["split"] == "unassigned"),
        "reservedBenchmark": sum(1 for sample in samples if sample["split"] == "reserved-benchmark"),
        "sequences": len({sample["sequence_id"] for sample in samples}),
        "splitBuckets": len(counts),
    }


def _decode_image(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return _decode_bytes(path.read_bytes())


def _decode_bytes(data: bytes) -> np.ndarray | None:
    import cv2

    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        return None
    return image


def _gray(image: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _average_hash(image: np.ndarray) -> int:
    import cv2

    small = cv2.resize(_gray(image), (8, 8), interpolation=cv2.INTER_AREA)
    return average_hash_bits([int(value) for value in small.reshape(-1)])


def _thumbnail(image: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(_gray(image), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def _has_mask(segmentation: object) -> bool:
    if isinstance(segmentation, list):
        return any(isinstance(item, list) and len(item) >= 6 for item in segmentation)
    return isinstance(segmentation, dict) and bool(segmentation)


def write_previews(root: Path, manifest: dict[str, object], destination: Path, limit: int = 3) -> list[str]:
    """Draw publisher boxes on a few training images. The boxes are not model output."""
    import cv2

    destination.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    chosen = [
        sample
        for sample in manifest["samples"]
        if sample["split"] == "train" and sample["detection_supervision"] == "available"
    ][:limit]
    for sample in chosen:
        image = _decode_image(root / str(sample["image"]))
        if image is None:
            continue
        height, width = image.shape[:2]
        for box in sample["detection_boxes"] or []:
            box_width = float(box["width"]) * width
            box_height = float(box["height"]) * height
            left = int(float(box["cx"]) * width - box_width / 2)
            top = int(float(box["cy"]) * height - box_height / 2)
            cv2.rectangle(image, (left, top), (left + int(box_width), top + int(box_height)), (0, 220, 255), 2)
        name = f"{sample['sample_id']}.jpg"
        out = destination / name
        ok, encoded = cv2.imencode(".jpg", image)
        if ok:
            out.write_bytes(encoded.tobytes())
            written.append(name)
    return written


def package_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "external" / "unified" / DATASET_VERSION


def avss_reserved_dir() -> Path | None:
    record = Path(__file__).resolve().parents[3] / "data" / "segmentation-datasets" / "avss-seg-0.1.0" / "dataset.json"
    if not record.is_file():
        return None
    payload = json.loads(record.read_text(encoding="utf-8"))
    for item in payload.get("sourceRoots") or []:
        path = Path(str(item))
        if path.name == "004":
            return path
    return None


def main() -> None:
    source = Path(__file__).resolve().parents[3] / "data" / "external" / "sources" / "aircraft-turnaround" / "aircraft-turnaround-dataset"
    recall = Path(__file__).resolve().parents[3] / "data" / "detection-datasets" / "airport-recall-eval" / "images"
    manifest = build_package(source, recall if recall.is_dir() else None, avss_reserved_dir())
    destination = package_dir()
    destination.mkdir(parents=True, exist_ok=True)
    samples = manifest["samples"]
    manifest["previews"] = write_previews(source, manifest, destination / "previews")
    (destination / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    summary = {key: value for key, value in manifest.items() if key != "samples"}
    summary["sampleCount"] = len(samples)
    (destination / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["counts"], indent=2))
    print("issues", len(summary["issues"]), "leakage", summary["leakage"], "reserved", summary["benchmarkReservation"])


if __name__ == "__main__":
    main()
