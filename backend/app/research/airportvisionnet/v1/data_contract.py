"""Unified sample contract over the existing airport dataset records.

This module does not open the manifest and does not decode images. A record
already in memory can be validated. Missing supervision stays missing. It is
never rewritten into a verified negative.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SEGMENTATION_CLASSES, SOURCE_SUPERVISED_DETECTION
from app.research.unified import DATASET_VERSION, ONTOLOGY_VERSION, UNIFIED_RELEASE

FROZEN_TEST_SPLIT = "test"
FROZEN_SEQUENCES = frozenset({"ground:02"})


@dataclass(frozen=True)
class DatasetRecord:
    dataset_id: str
    manifest_fingerprint_field: str
    class_mapping_version: str
    annotation_format: str
    sources: tuple[str, ...]
    tasks: tuple[str, ...]
    splits: tuple[str, ...]
    licenses: dict[str, str]
    notes: str


def registered_datasets() -> tuple[DatasetRecord, ...]:
    """Versioned registry. The unified release is the verified detection contract."""
    return (
        DatasetRecord(
            dataset_id=UNIFIED_RELEASE,
            manifest_fingerprint_field="sha256",
            class_mapping_version=ONTOLOGY_VERSION,
            annotation_format="unified-manifest",
            sources=tuple(sorted(SOURCE_SUPERVISED_DETECTION)),
            tasks=("detection",),
            splits=("train", "val", "test"),
            licenses={
                "airport-ground-operations": "CC BY 4.0",
                "aircraft-turnaround": "MIT",
                "diploma-2": "recorded-on-sample",
            },
            notes=(
                f"Dataset version {DATASET_VERSION}. Detection classes follow DETECTION_CLASSES. "
                "Segmentation classes are the five verified names and are not implied by a detection box. "
                "The test split and ground:02 stay out of development loaders."
            ),
        ),
    )


@dataclass
class SampleContract:
    image_ref: str
    width: int
    height: int
    source: str
    camera_id: str | None
    sequence_id: str
    frame_index: int | None
    timestamp: float | None
    image_hash: str
    boxes: list[dict[str, object]]
    quarantined_boxes: list[dict[str, object]]
    mask_ref: str | None
    supervised_detection_classes: tuple[str, ...]
    supervised_segmentation_classes: tuple[str, ...]
    ignore_regions: list[dict[str, object]]
    detection: str
    segmentation: str
    temporal: str
    split: str
    license_name: str | None
    average_hash: int | None = None
    photometric_group: str | None = None
    coordinate_transform: dict[str, float] | None = None
    provenance: str = "unified-record"


def from_unified_record(sample: dict[str, object]) -> SampleContract:
    """Map one manifest row. Does not read the image file."""
    boxes = list(sample.get("detection_boxes") or [])
    quarantined = list(sample.get("quarantined_boxes") or [])
    detection_flag = sample.get("detection_supervision")
    if detection_flag is None:
        detection = "missing"
    elif detection_flag == "available" and boxes:
        detection = "available"
    elif detection_flag == "available":
        detection = "verified-empty"
    elif quarantined and not boxes:
        detection = "quarantined-only"
    else:
        detection = "missing"
    segmentation_flag = sample.get("segmentation_supervision")
    if segmentation_flag == "available" and sample.get("mask"):
        segmentation = "available"
    elif segmentation_flag == "available":
        segmentation = "partial"
    else:
        segmentation = "missing"
    sequence = str(sample.get("sequence_id") or "")
    temporal = "missing"
    if sample.get("frame_index") is not None and sequence:
        temporal = "sequence"
    source = str(sample.get("source") or "unknown")
    supervised_ids = SOURCE_SUPERVISED_DETECTION.get(source, frozenset())
    detection_names = tuple(name for class_id, name in DETECTION_CLASSES if class_id in supervised_ids)
    segmentation_names = tuple(name for _class_id, name in SEGMENTATION_CLASSES) if segmentation == "available" else ()
    return SampleContract(
        image_ref=str(sample.get("image") or ""),
        width=int(sample.get("width") or 0),
        height=int(sample.get("height") or 0),
        source=source,
        camera_id=None if sample.get("camera_id") is None else str(sample.get("camera_id")),
        sequence_id=sequence,
        frame_index=None if sample.get("frame_index") is None else int(sample["frame_index"]),  # type: ignore[arg-type]
        timestamp=None if sample.get("timestamp") is None else float(sample["timestamp"]),  # type: ignore[arg-type]
        image_hash=str(sample.get("sha256") or ""),
        boxes=boxes,
        quarantined_boxes=quarantined,
        mask_ref=None if not sample.get("mask") else str(sample.get("mask")),
        supervised_detection_classes=detection_names,
        supervised_segmentation_classes=segmentation_names,
        ignore_regions=quarantined,
        detection=detection,
        segmentation=segmentation,
        temporal=temporal,
        split=str(sample.get("split") or "unassigned"),
        license_name=None if sample.get("license") is None else str(sample.get("license")),
        average_hash=None if sample.get("average_hash") is None and sample.get("_hash_bits") is None else int(sample.get("average_hash") or sample.get("_hash_bits") or 0),
        photometric_group=None if sample.get("photometric_group") is None else str(sample.get("photometric_group")),
        provenance=str(sample.get("verification") or "unified-record"),
    )


def assign_split(sample: SampleContract, new_split: str) -> None:
    if sample.split == FROZEN_TEST_SPLIT:
        raise ValueError("The test split is immutable during development.")
    if sample.sequence_id in FROZEN_SEQUENCES:
        raise ValueError(f"{sample.sequence_id} is frozen and cannot be reassigned.")
    if new_split not in {"train", "val", "test", "unassigned"}:
        raise ValueError(f"Unknown split {new_split!r}.")
    sample.split = new_split


def _hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def validate_groups(samples: list[SampleContract], near_duplicate_bits: int = 4) -> dict[str, object]:
    """Report leakage across splits. This inspects the records it is given."""
    leaks: list[dict[str, str]] = []
    seen_hash: dict[str, str] = {}
    seen_sequence: dict[str, str] = {}
    seen_camera: dict[str, str] = {}
    seen_photo: dict[str, str] = {}
    hashes: list[tuple[str, str, int]] = []
    for sample in samples:
        split = sample.split
        if sample.image_hash:
            previous = seen_hash.get(sample.image_hash)
            if previous is not None and previous != split:
                leaks.append({"kind": "exact-duplicate", "key": sample.image_hash, "splits": f"{previous},{split}"})
            seen_hash.setdefault(sample.image_hash, split)
        if sample.sequence_id:
            previous = seen_sequence.get(sample.sequence_id)
            if previous is not None and previous != split:
                leaks.append({"kind": "sequence", "key": sample.sequence_id, "splits": f"{previous},{split}"})
            seen_sequence.setdefault(sample.sequence_id, split)
        if sample.camera_id:
            previous = seen_camera.get(sample.camera_id)
            if previous is not None and previous != split:
                leaks.append({"kind": "camera", "key": sample.camera_id, "splits": f"{previous},{split}"})
            seen_camera.setdefault(sample.camera_id, split)
        if sample.photometric_group:
            previous = seen_photo.get(sample.photometric_group)
            if previous is not None and previous != split:
                leaks.append({"kind": "photometric-copy", "key": sample.photometric_group, "splits": f"{previous},{split}"})
            seen_photo.setdefault(sample.photometric_group, split)
        if sample.average_hash is not None and split in {"train", "val", "test"}:
            hashes.append((split, sample.image_hash, sample.average_hash))
    for index, (split, image_hash, bits) in enumerate(hashes):
        for other_split, other_hash, other_bits in hashes[index + 1 :]:
            if split == other_split or image_hash == other_hash:
                continue
            if _hamming(bits, other_bits) <= near_duplicate_bits:
                leaks.append({"kind": "near-duplicate", "key": f"{image_hash}:{other_hash}", "splits": f"{split},{other_split}"})
    return {"leaks": leaks, "accepted": not leaks, "samples": len(samples)}


def registry_summary() -> dict[str, object]:
    return {"datasets": [asdict(record) for record in registered_datasets()], "scanned": False}


def refuse_full_scan() -> None:
    raise RuntimeError("Full dataset scans are disabled. Pass in-memory records to validate_groups.")
