"""Import a local AVSS directory into a detection dataset.

The official AVSS page describes 18 categories and sequences S1–S25. It does not
publish class ids, mask colors, or a training license. This module records what
is on disk and converts airplane pixels only after a verified mapping file.
Original mask files are read and copied. They are not edited.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.config import Settings
from app.schemas.detection_dataset import (
    AVSS_PAGE,
    SPLIT_RATIOS,
    AvssMaskSpec,
    DetectionDatasetError,
    DetectionDatasetRecord,
    DetectionManifest,
    DetectionSample,
    DetectionSource,
)
from app.services.datasets import VIDEO_RE
from app.services.detection_dataset import (
    _dataset_directory,
    _now,
    _require_slug,
    _sample_id,
    _write_model,
)
from app.services.detection_labels import YoloBox, format_yolo_label, parse_yolo_label

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MASK_DIR_NAMES = {
    "ann",
    "annotations",
    "ground-truth",
    "ground_truth",
    "groundtruth",
    "gt",
    "gts",
    "label",
    "labels",
    "mask",
    "masks",
    "seg",
    "segmentation",
    "semantic",
    "semantics",
}
IMAGE_DIR_NAMES = {"frame", "frames", "image", "images", "img", "imgs", "jpeg", "jpg", "rgb"}
SEQUENCE_RE = re.compile(r"^(?:s\d+|seq(?:uence)?[-_]?\d+)$", re.I)
FRAME_RE = re.compile(r"(\d+)$")
USAGE_VALUES = {"unresolved", "allowed", "forbidden"}
OFFICIAL_NOTE = (
    f"The page {AVSS_PAGE} describes 18 semantic categories, 250 videos in sequences S1 through S25, "
    "and more than 140,000 annotated frames. It does not publish class ids, mask colors, or a license "
    "for redistribution or training. This inspection does not assign an airplane class."
)


@dataclass
class FramePair:
    image: Path
    mask: Path
    key: str
    sequence_id: str | None
    video_id: str
    frame_index: int | None


@dataclass
class Inspection:
    root: str
    file_counts: dict[str, int]
    pairs: list[FramePair]
    unpaired_images: int
    unpaired_masks: int
    ambiguous_keys: int
    mask_samples: list[str]
    size_mismatches: int
    sequences: list[str]
    license_files: list[str]
    cameras_in_several_sequences: list[str]


@dataclass
class VerifiedMapping:
    encoding: str
    airplane_values: list[int]
    airplane_colors: list[tuple[int, int, int]]
    license_text: str
    usage_terms: str
    redistribution: str
    training_use: str
    note: str


@dataclass
class MaskConversion:
    boxes: list[YoloBox] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    tiny_components: int = 0
    kept_components: int = 0


@dataclass
class ImportResult:
    dataset_id: str
    frames_seen: int
    frames_kept: int
    boxes_written: int
    provisional: int
    skipped_stride: int
    skipped_near_duplicate: int
    skipped_exact_duplicate: int
    skipped_empty: int
    skipped_invalid: int
    review_reasons: dict[str, int]
    sequences: list[str]
    training_use: str
    redistribution: str


def inspect_avss(root: Path, *, image_dir: str | None = None, mask_dir: str | None = None, mask_sample_limit: int = 8) -> Inspection:
    root = _require_root(root)
    pairs, unpaired_images, unpaired_masks, ambiguous = _pair_frames(root, image_dir, mask_dir)
    counts: dict[str, int] = defaultdict(int)
    license_files: list[str] = []
    for path in _walk_files(root):
        counts[path.suffix.lower() or "(none)"] += 1
        if path.name.lower() in {"license", "license.txt", "license.md", "copying", "terms.txt"}:
            license_files.append(path.relative_to(root).as_posix())
    samples, mismatches = _sample_masks(pairs, mask_sample_limit)
    sequences = sorted({pair.sequence_id for pair in pairs if pair.sequence_id})
    return Inspection(
        root=str(root),
        file_counts=dict(sorted(counts.items())),
        pairs=pairs,
        unpaired_images=unpaired_images,
        unpaired_masks=unpaired_masks,
        ambiguous_keys=ambiguous,
        mask_samples=samples,
        size_mismatches=mismatches,
        sequences=sequences,
        license_files=license_files,
        cameras_in_several_sequences=_shared_cameras(pairs),
    )


def format_inspection(inspection: Inspection) -> str:
    lines = [
        f"AVSS inspection of {inspection.root}",
        f"Files by extension: {_format_counts(inspection.file_counts) or 'none'}",
        f"Paired image/mask frames: {len(inspection.pairs)}",
        f"Unpaired images: {inspection.unpaired_images}",
        f"Unpaired masks: {inspection.unpaired_masks}",
        f"Ambiguous stems: {inspection.ambiguous_keys}",
        f"Sequence folders: {', '.join(inspection.sequences) if inspection.sequences else 'none found'}",
        f"License files: {', '.join(inspection.license_files) if inspection.license_files else 'none'}",
        OFFICIAL_NOTE,
    ]
    if inspection.cameras_in_several_sequences:
        names = ", ".join(inspection.cameras_in_several_sequences)
        lines.append(
            f"Camera folders reused across sequences: {names}. "
            "Import groups a whole sequence together so those cameras do not split inside one sequence."
        )
    if inspection.mask_samples:
        lines.append("Sampled masks (pixel values only, not a class list):")
        lines.extend(f"  {line}" for line in inspection.mask_samples)
    else:
        lines.append("No paired masks were sampled.")
    if inspection.size_mismatches:
        lines.append(f"Sampled masks whose width or height differs from the image: {inspection.size_mismatches}.")
    lines.append(
        "Conversion requires a mapping file with \"verified\": true, the airplane class values or colors, "
        "the license text, and redistribution and training-use flags."
    )
    return "\n".join(lines) + "\n"


def import_avss(
    settings: Settings,
    *,
    root: Path,
    dataset_id: str,
    dataset_name: str | None,
    mapping_path: Path,
    frame_stride: int,
    min_area: int = 32,
    near_duplicate_distance: int | None = 4,
    image_dir: str | None = None,
    mask_dir: str | None = None,
    include_empty: bool = False,
    fps: float | None = None,
) -> ImportResult:
    if dataset_id == "aircraft-v1":
        raise DetectionDatasetError("Refusing to import into aircraft-v1. Choose a new detection dataset id.")
    _require_slug(dataset_id, "Dataset id")
    if frame_stride < 1:
        raise DetectionDatasetError("--frame-stride must be an integer of at least 1.")
    if min_area < 1:
        raise DetectionDatasetError("--min-area must be at least 1 pixel.")
    if fps is not None and fps <= 0:
        raise DetectionDatasetError("--fps must be greater than 0. Omit it when the files do not state a frame rate.")
    root = _require_root(root)
    mapping = load_mapping(mapping_path)
    directory = _dataset_directory(settings, dataset_id)
    if directory.exists() and any(directory.iterdir()):
        raise DetectionDatasetError(
            f"Detection dataset {dataset_id} already exists. Refusing to overwrite its frames, labels, or manifest."
        )
    pairs, _unpaired_images, _unpaired_masks, ambiguous = _pair_frames(root, image_dir, mask_dir)
    if ambiguous:
        raise DetectionDatasetError(
            "Several images or masks share the same frame stem. "
            "Pass --image-dir and --mask-dir so each frame pairs once."
        )
    if not pairs:
        raise DetectionDatasetError(
            "No image and mask pairs were found. Inspection can show the folders. "
            "Pass --image-dir and --mask-dir when the layout is not paired by stem."
        )
    selected, skipped_stride = _take_stride(pairs, frame_stride)
    written: list[Path] = []
    created = False
    try:
        directory.mkdir(parents=True, exist_ok=True)
        created = True
        result, samples, sources = _convert_selected(
            root=root,
            directory=directory,
            selected=selected,
            mapping=mapping,
            frame_stride=frame_stride,
            min_area=min_area,
            near_duplicate_distance=near_duplicate_distance,
            include_empty=include_empty,
            fps=fps,
            written=written,
        )
        if not samples:
            raise DetectionDatasetError("No frames were imported. The detection dataset was not kept.")
        now = _now()
        record = DetectionDatasetRecord(
            id=dataset_id,
            name=(dataset_name or dataset_id).strip(),
            created_at=now,
            updated_at=now,
            sources=sources,
            training_use=mapping.training_use,  # type: ignore[arg-type]
            redistribution=mapping.redistribution,  # type: ignore[arg-type]
            usage_terms=mapping.usage_terms,
            source_page=AVSS_PAGE,
            avss_mask=AvssMaskSpec(
                encoding=mapping.encoding,  # type: ignore[arg-type]
                airplane_values=list(mapping.airplane_values),
                airplane_colors=[list(color) for color in mapping.airplane_colors],
            ),
        )
        manifest = DetectionManifest(dataset_id=dataset_id, samples=samples, split_ratios=dict(SPLIT_RATIOS))
        directory.joinpath("labels").mkdir(parents=True, exist_ok=True)
        _write_model(directory / "record.json", record)
        _write_model(directory / "manifest.json", manifest)
        result.dataset_id = dataset_id
        result.frames_seen = len(pairs)
        result.skipped_stride = skipped_stride
        result.sequences = sorted({sample.sequence_id for sample in samples if sample.sequence_id})
        result.training_use = mapping.training_use
        result.redistribution = mapping.redistribution
        return result
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        if created and directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
        raise


def format_import(result: ImportResult) -> str:
    reason_text = ", ".join(f"{name} {count}" for name, count in sorted(result.review_reasons.items())) or "none"
    return (
        f"Imported {result.frames_kept} provisional frames into {result.dataset_id}.\n"
        f"Pairs seen: {result.frames_seen}. Skipped by stride: {result.skipped_stride}. "
        f"Skipped near-duplicates: {result.skipped_near_duplicate}. "
        f"Skipped exact duplicates: {result.skipped_exact_duplicate}. "
        f"Skipped empty masks: {result.skipped_empty}. Skipped invalid masks: {result.skipped_invalid}.\n"
        f"Candidate boxes: {result.boxes_written}. Frames marked needs-review: {result.provisional}.\n"
        f"Review reasons: {reason_text}.\n"
        f"Sequences: {', '.join(result.sequences) if result.sequences else 'none found'}.\n"
        f"Redistribution: {result.redistribution}. Training use: {result.training_use}.\n"
        "Boxes are provisional AVSS conversions. They are not verified ground truth until reviewed and saved.\n"
    )


def load_mapping(path: Path) -> VerifiedMapping:
    if not path.is_file():
        raise DetectionDatasetError(f"Class mapping file {path} was not found.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DetectionDatasetError(f"Class mapping file {path.name} is not UTF-8 JSON.") from exc
    if not isinstance(payload, dict):
        raise DetectionDatasetError("Class mapping JSON must be an object.")
    if payload.get("verified") is not True:
        raise DetectionDatasetError(
            "The class mapping is not verified. Set \"verified\": true only after checking the airplane class "
            "against the official AVSS class list. This tool does not choose a class id."
        )
    encoding = payload.get("encoding")
    if encoding not in {"index", "palette"}:
        raise DetectionDatasetError("Class mapping encoding must be \"index\" or \"palette\".")
    values = _integer_list(payload.get("airplaneValues"), "airplaneValues") if encoding == "index" else []
    colors = _color_list(payload.get("airplaneColors")) if encoding == "palette" else []
    if encoding == "index" and not values:
        raise DetectionDatasetError("An index mapping needs at least one airplaneValues entry. Do not guess the id.")
    if encoding == "palette" and not colors:
        raise DetectionDatasetError("A palette mapping needs at least one airplaneColors RGB triple. Do not guess the color.")
    license_text = _required_mapping_text(payload.get("license"), "license")
    usage_terms = _required_mapping_text(payload.get("usageTerms"), "usageTerms")
    redistribution = _usage_flag(payload.get("redistribution"), "redistribution")
    training_use = _usage_flag(payload.get("trainingUse"), "trainingUse")
    note = str(payload.get("note") or "").strip()
    return VerifiedMapping(encoding, values, colors, license_text, usage_terms, redistribution, training_use, note)


def convert_airplane_mask(
    mask: np.ndarray,
    *,
    encoding: str,
    airplane_values: list[int],
    airplane_colors: list[tuple[int, int, int]],
    min_area: int,
) -> MaskConversion:
    """Turn one airplane mask into provisional boxes. The mask array is not modified."""
    binary = _airplane_binary(mask, encoding, airplane_values, airplane_colors)
    if not np.any(binary):
        return MaskConversion(reasons=["no-airplane-pixels"])
    count, labels, stats, _centroids = cv2_components(binary)
    kept: list[tuple[int, tuple[int, int, int, int]]] = []
    tiny = 0
    for index in range(1, count):
        area = int(stats[index, 4])
        if area < min_area:
            tiny += 1
            continue
        x, y, width, height = (int(stats[index, column]) for column in range(4))
        kept.append((index, (x, y, width, height)))
    reasons = ["provisional-mask-conversion"]
    if tiny:
        reasons.append("tiny-components-ignored")
    if not kept:
        return MaskConversion(reasons=reasons, tiny_components=tiny)
    if _touches(labels, [index for index, _box in kept]):
        reasons.append("touching-aircraft")
    boxes: list[YoloBox] = []
    image_height, image_width = binary.shape
    pixel_boxes: list[tuple[int, int, int, int]] = []
    for index, (x, y, width, height) in kept:
        if _splits_when_eroded(labels == index, min_area):
            reasons.append("merged-aircraft")
        pixel_boxes.append((x, y, width, height))
        text = (
            f"0 {(x + width / 2) / image_width:.6f} {(y + height / 2) / image_height:.6f} "
            f"{width / image_width:.6f} {height / image_height:.6f}"
        )
        parsed, errors = parse_yolo_label(text, "avss-mask")
        if errors or not parsed:
            raise DetectionDatasetError(errors[0] if errors else "A mask component did not make a valid box.")
        boxes.append(parsed[0])
    if _boxes_overlap(pixel_boxes):
        reasons.append("overlapping-boxes")
    return MaskConversion(
        boxes=boxes,
        reasons=sorted(set(reasons)),
        tiny_components=tiny,
        kept_components=len(kept),
    )


def render_semantic_png(mask: np.ndarray) -> bytes:
    if mask.ndim == 2:
        preview = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        for value in np.unique(mask):
            preview[mask == value] = _preview_color(int(value))
    elif mask.ndim == 3 and mask.shape[2] >= 3:
        preview = np.ascontiguousarray(mask[:, :, :3])
    else:
        raise DetectionDatasetError("The semantic mask cannot be previewed.", 422)
    return _encode_png(preview)


def render_airplane_png(mask: np.ndarray, spec: AvssMaskSpec) -> bytes:
    binary = _airplane_binary(
        mask,
        spec.encoding,
        list(spec.airplane_values),
        [tuple(color) for color in spec.airplane_colors],  # type: ignore[misc]
    )
    preview = np.zeros((binary.shape[0], binary.shape[1], 3), dtype=np.uint8)
    preview[binary] = (255, 255, 255)
    return _encode_png(preview)


def read_mask(path: Path) -> np.ndarray:
    import cv2

    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise DetectionDatasetError(f"The mask {path.name} could not be read.", 422)
    return mask


def cv2_components(binary: np.ndarray):
    import cv2

    image = binary.astype(np.uint8)
    image[image > 0] = 255
    return cv2.connectedComponentsWithStats(image, connectivity=8)


def _convert_selected(
    *,
    root: Path,
    directory: Path,
    selected: list[FramePair],
    mapping: VerifiedMapping,
    frame_stride: int,
    min_area: int,
    near_duplicate_distance: int | None,
    include_empty: bool,
    fps: float | None,
    written: list[Path],
) -> tuple[ImportResult, list[DetectionSample], list[DetectionSource]]:
    import cv2

    image_dir = directory / "images"
    mask_dir = directory / "masks"
    label_dir = directory / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    recent: dict[str, list[np.ndarray]] = defaultdict(list)
    digests: set[str] = set()
    samples: list[DetectionSample] = []
    per_source: dict[str, list[DetectionSample]] = defaultdict(list)
    result = ImportResult(
        dataset_id="",
        frames_seen=0,
        frames_kept=0,
        boxes_written=0,
        provisional=0,
        skipped_stride=0,
        skipped_near_duplicate=0,
        skipped_exact_duplicate=0,
        skipped_empty=0,
        skipped_invalid=0,
        review_reasons={},
        sequences=[],
        training_use=mapping.training_use,
        redistribution=mapping.redistribution,
    )
    for pair in selected:
        image = cv2.imread(str(pair.image), cv2.IMREAD_COLOR)
        try:
            mask = read_mask(pair.mask)
        except DetectionDatasetError:
            result.skipped_invalid += 1
            continue
        if image is None or mask.shape[:2] != image.shape[:2]:
            result.skipped_invalid += 1
            continue
        source_mask_before = pair.mask.read_bytes()
        digest_image = _perceptual_hash(image)
        source_key = _source_id(pair)
        if near_duplicate_distance is not None and any(
            int(np.count_nonzero(digest_image != previous)) <= near_duplicate_distance
            for previous in recent[source_key]
        ):
            result.skipped_near_duplicate += 1
            _assert_unchanged(pair.mask, source_mask_before)
            continue
        try:
            converted = convert_airplane_mask(
                _mapping_view(mask, mapping),
                encoding=mapping.encoding,
                airplane_values=mapping.airplane_values,
                airplane_colors=mapping.airplane_colors,
                min_area=min_area,
            )
        except DetectionDatasetError:
            result.skipped_invalid += 1
            _assert_unchanged(pair.mask, source_mask_before)
            continue
        if not converted.boxes and not include_empty and "tiny-components-ignored" not in converted.reasons:
            result.skipped_empty += 1
            _assert_unchanged(pair.mask, source_mask_before)
            continue
        sample_id = _sample_id(source_key, pair.frame_index or 0)
        destination = image_dir / f"{sample_id}.jpg"
        mask_destination = mask_dir / f"{sample_id}.png"
        if destination.exists() or sample_id in {sample.sample_id for sample in samples}:
            raise DetectionDatasetError(
                f"Sample id {sample_id} already exists. Use sequence and video folders that stay distinct."
            )
        if not cv2.imwrite(str(destination), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise DetectionDatasetError(f"Could not write images/{sample_id}.jpg.")
        written.append(destination)
        payload = destination.read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest in digests:
            destination.unlink(missing_ok=True)
            result.skipped_exact_duplicate += 1
            _assert_unchanged(pair.mask, source_mask_before)
            continue
        digests.add(digest)
        _copy_mask(pair.mask, mask, mask_destination)
        written.append(mask_destination)
        _assert_unchanged(pair.mask, source_mask_before)
        label_text = format_yolo_label(converted.boxes)
        if converted.boxes:
            label_path = label_dir / f"{sample_id}.txt"
            temporary = label_path.with_suffix(".txt.tmp")
            temporary.write_text(label_text, encoding="utf-8")
            temporary.replace(label_path)
            written.append(label_path)
        sequence = pair.sequence_id or "avss-ungrouped"
        if not VIDEO_RE.fullmatch(sequence):
            raise DetectionDatasetError(f"Sequence id {sequence!r} cannot be used as a camera group.")
        video_id = pair.video_id if VIDEO_RE.fullmatch(pair.video_id) else source_key
        reasons = list(converted.reasons)
        sample = DetectionSample(
            sample_id=sample_id,
            image=f"images/{sample_id}.jpg",
            label=f"labels/{sample_id}.txt" if converted.boxes else None,
            source_id=source_key,
            camera_group=sequence,
            video_id=video_id,
            session_id=sequence,
            source_dataset_id="avss",
            frame_index=pair.frame_index or 0,
            timestamp_sec=(pair.frame_index or 0) / fps if fps else 0.0,
            frame_stride=frame_stride,
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            sha256=digest,
            label_status="positive" if converted.boxes else "unlabeled",
            review_state="needs-review",
            box_count=len(converted.boxes),
            provenance=_provenance(root, pair),
            license=mapping.license_text,
            source_url=AVSS_PAGE,
            label_origin="avss-mask-candidate",
            review_reasons=reasons,
            sequence_id=pair.sequence_id,
            mask_image=f"masks/{sample_id}.png",
        )
        samples.append(sample)
        per_source[source_key].append(sample)
        result.frames_kept += 1
        result.provisional += 1
        result.boxes_written += len(converted.boxes)
        for reason in reasons:
            result.review_reasons[reason] = result.review_reasons.get(reason, 0) + 1
        recent[source_key].append(digest_image)
        del recent[source_key][:-8]
        del image, mask
    sources = [
        DetectionSource(
            source_id=source_id,
            video_id=items[0].video_id,
            session_id=items[0].session_id,
            camera_group=items[0].camera_group,
            source_dataset_id="avss",
            provenance=items[0].provenance,
            license=mapping.license_text,
            source_url=AVSS_PAGE,
            frame_stride=frame_stride,
            fps=fps,
            frames_extracted=len(items),
            stored_name=source_id,
        )
        for source_id, items in sorted(per_source.items())
    ]
    return result, samples, sources


def _pair_frames(
    root: Path, image_dir: str | None, mask_dir: str | None
) -> tuple[list[FramePair], int, int, int]:
    if bool(image_dir) != bool(mask_dir):
        raise DetectionDatasetError("Pass both --image-dir and --mask-dir, or neither.")
    images: dict[str, list[Path]] = defaultdict(list)
    masks: dict[str, list[Path]] = defaultdict(list)
    if image_dir and mask_dir:
        image_root = _child_dir(root, image_dir, "--image-dir")
        mask_root = _child_dir(root, mask_dir, "--mask-dir")
        for path in _walk_files(image_root):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                images[_relative_key(image_root, path, set())].append(path)
        for path in _walk_files(mask_root):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                masks[_relative_key(mask_root, path, set())].append(path)
    else:
        for path in _walk_files(root):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            relative = path.relative_to(root)
            folders = {part.lower() for part in relative.parts[:-1]}
            if folders & MASK_DIR_NAMES:
                masks[_relative_key(root, path, MASK_DIR_NAMES)].append(path)
            else:
                images[_relative_key(root, path, IMAGE_DIR_NAMES | MASK_DIR_NAMES)].append(path)
    ambiguous = 0
    pairs: list[FramePair] = []
    unpaired_images = 0
    unpaired_masks = 0
    keys = set(images) | set(masks)
    for key in sorted(keys):
        image_paths = images.get(key, [])
        mask_paths = masks.get(key, [])
        if len(image_paths) == 1 and len(mask_paths) == 1:
            pairs.append(_describe_pair(key, image_paths[0], mask_paths[0]))
            continue
        if len(image_paths) > 1 or len(mask_paths) > 1:
            ambiguous += 1
        if image_paths and not mask_paths:
            unpaired_images += len(image_paths)
        elif mask_paths and not image_paths:
            unpaired_masks += len(mask_paths)
        else:
            unpaired_images += len(image_paths)
            unpaired_masks += len(mask_paths)
    return pairs, unpaired_images, unpaired_masks, ambiguous


def _describe_pair(key: str, image: Path, mask: Path) -> FramePair:
    parts = key.split("/")
    folders = parts[:-1]
    sequence = next((part for part in folders if SEQUENCE_RE.match(part)), None)
    video_parts = [part for part in folders if part != sequence]
    video = "-".join(video_parts) if video_parts else (sequence or "video")
    match = FRAME_RE.search(parts[-1])
    frame_index = int(match.group(1)) if match else None
    return FramePair(image, mask, key, sequence, video, frame_index)


def _take_stride(pairs: list[FramePair], frame_stride: int) -> tuple[list[FramePair], int]:
    grouped: dict[tuple[str, str], list[FramePair]] = defaultdict(list)
    for pair in pairs:
        grouped[(pair.sequence_id or "", pair.video_id)].append(pair)
    kept: list[FramePair] = []
    skipped = 0
    for group in grouped.values():
        ordered = sorted(group, key=lambda item: (item.frame_index is None, item.frame_index or 0, item.key))
        seen: set[int] = set()
        for ordinal, pair in enumerate(ordered):
            frame_index = pair.frame_index if pair.frame_index is not None else ordinal
            if frame_index in seen:
                raise DetectionDatasetError(
                    f"Video {pair.video_id} repeats frame {frame_index}. Rename the frames so each id is unique."
                )
            seen.add(frame_index)
            pair.frame_index = frame_index
            if ordinal % frame_stride == 0:
                kept.append(pair)
            else:
                skipped += 1
    return kept, skipped


def _sample_masks(pairs: list[FramePair], limit: int) -> tuple[list[str], int]:
    if not pairs or limit < 1:
        return [], 0
    indexes = sorted(set(int(position) for position in np.linspace(0, len(pairs) - 1, num=min(limit, len(pairs)))))
    lines: list[str] = []
    mismatches = 0
    import cv2

    for index in indexes:
        pair = pairs[index]
        mask = cv2.imread(str(pair.mask), cv2.IMREAD_UNCHANGED)
        image = cv2.imread(str(pair.image), cv2.IMREAD_UNCHANGED)
        if mask is None:
            lines.append(f"{pair.key}: mask could not be read")
            continue
        if image is not None and mask.shape[:2] != image.shape[:2]:
            mismatches += 1
        values = _value_summary(mask)
        lines.append(
            f"{pair.key}: shape {mask.shape[1]}x{mask.shape[0]} dtype {mask.dtype} "
            f"channels {1 if mask.ndim == 2 else mask.shape[2]} {values}"
        )
    return lines, mismatches


def _value_summary(mask: np.ndarray) -> str:
    if mask.ndim == 2:
        flat = mask.reshape(-1)
        unique = np.unique(flat)
        if unique.size > 64:
            return f"unique values more than 64 (sampled {int(unique.size)} distinct)"
        return f"unique values {unique.astype(int).tolist()}"
    return "color mask; class ids were not inferred from colors"


def _airplane_binary(mask, encoding: str, values: list[int], colors: list[tuple[int, int, int]]) -> np.ndarray:
    if encoding == "index":
        if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
            raise DetectionDatasetError("Index masks must be a single channel of integer class ids.", 422)
        return np.isin(mask, np.asarray(values, dtype=mask.dtype))
    if mask.ndim != 3 or mask.shape[2] < 3:
        raise DetectionDatasetError("Palette masks must have three color channels.", 422)
    rgb = mask[:, :, :3]
    selected = np.zeros(rgb.shape[:2], dtype=bool)
    for color in colors:
        selected |= np.all(rgb == np.asarray(color, dtype=rgb.dtype), axis=2)
    return selected


def _mapping_view(mask: np.ndarray, mapping: VerifiedMapping) -> np.ndarray:
    if mapping.encoding == "palette" and mask.ndim == 3 and mask.shape[2] >= 3:
        return np.ascontiguousarray(mask[:, :, :3][:, :, ::-1])
    return mask


def _touches(labels: np.ndarray, indexes: list[int]) -> bool:
    import cv2

    kernel = np.ones((5, 5), dtype=np.uint8)
    dilated = [cv2.dilate((labels == index).astype(np.uint8), kernel) for index in indexes]
    for left in range(len(indexes)):
        for right in range(left + 1, len(indexes)):
            if np.any((dilated[left] > 0) & (dilated[right] > 0)):
                return True
    return False


def _splits_when_eroded(component: np.ndarray, min_area: int) -> bool:
    import cv2

    eroded = cv2.erode(component.astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(eroded, connectivity=8)
    significant = sum(1 for index in range(1, count) if int(stats[index, 4]) >= min_area)
    return significant >= 2


def _boxes_overlap(boxes: list[tuple[int, int, int, int]]) -> bool:
    for left in range(len(boxes)):
        x1, y1, w1, h1 = boxes[left]
        for right in range(left + 1, len(boxes)):
            x2, y2, w2, h2 = boxes[right]
            if x1 < x2 + w2 and x2 < x1 + w1 and y1 < y2 + h2 and y2 < y1 + h1:
                return True
    return False


def _preview_color(value: int) -> tuple[int, int, int]:
    return ((37 * value) % 256, (91 * value) % 256, (17 * value) % 256)


def _encode_png(image: np.ndarray) -> bytes:
    import cv2

    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise DetectionDatasetError("The mask preview could not be encoded.", 422)
    return encoded.tobytes()


def _perceptual_hash(image: np.ndarray) -> np.ndarray:
    import cv2

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).astype(np.uint8).reshape(-1)


def _copy_mask(source: Path, mask: np.ndarray, destination: Path) -> None:
    if source.suffix.lower() == ".png":
        shutil.copyfile(source, destination)
        return
    destination.write_bytes(_encode_png(mask if mask.ndim == 2 else mask))


def _assert_unchanged(path: Path, before: bytes) -> None:
    if path.read_bytes() != before:
        raise DetectionDatasetError(f"Original mask {path.name} changed during import. The import was stopped.")


def _provenance(root: Path, pair: FramePair) -> str:
    image = pair.image.resolve().relative_to(root.resolve()).as_posix()
    mask = pair.mask.resolve().relative_to(root.resolve()).as_posix()
    sequence = pair.sequence_id or "not found in the path"
    return (
        f"AVSS local frame {image}. Sequence {sequence}, video {pair.video_id}. "
        f"Semantic mask {mask} was copied and left unchanged. "
        f"Boxes are provisional until review. Page: {AVSS_PAGE}"
    )


def _source_id(pair: FramePair) -> str:
    sequence = (pair.sequence_id or "avss").lower()
    video = pair.video_id.lower()
    slug = f"{sequence}-{video}" if video != sequence.lower() else sequence
    cleaned = re.sub(r"[^a-z0-9]+", "-", slug).strip("-")
    if not cleaned or not VIDEO_RE.fullmatch(cleaned):
        raise DetectionDatasetError(f"Frame {pair.key} does not make a safe source id.")
    return cleaned


def _shared_cameras(pairs: list[FramePair]) -> list[str]:
    found: dict[str, set[str]] = defaultdict(set)
    for pair in pairs:
        if pair.sequence_id and pair.video_id != pair.sequence_id:
            found[pair.video_id].add(pair.sequence_id)
    return sorted(name for name, sequences in found.items() if len(sequences) > 1)


def _walk_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
        current = Path(dirpath).resolve()
        if root.resolve() not in current.parents and current != root.resolve():
            dirnames.clear()
            continue
        for name in sorted(filenames):
            if name.startswith("."):
                continue
            path = (current / name).resolve()
            if root.resolve() not in path.parents:
                continue
            yield path


def _relative_key(root: Path, path: Path, ignored: set[str]) -> str:
    relative = path.resolve().relative_to(root.resolve())
    folders = [part for part in relative.parts[:-1] if part.lower() not in ignored]
    return "/".join([*folders, relative.stem])


def _require_root(root: Path) -> Path:
    resolved = root.expanduser().resolve()
    if not resolved.is_dir():
        raise DetectionDatasetError(f"AVSS directory {root} was not found. The dataset was not downloaded.")
    return resolved


def _child_dir(root: Path, relative: str, flag: str) -> Path:
    if relative.startswith(("/", "\\")) or ".." in Path(relative).parts:
        raise DetectionDatasetError(f"{flag} must stay inside the AVSS directory.")
    path = (root / relative).resolve()
    if root.resolve() not in path.parents and path != root.resolve():
        raise DetectionDatasetError(f"{flag} escapes the AVSS directory.")
    if not path.is_dir():
        raise DetectionDatasetError(f"{flag} {relative} is not a directory inside the AVSS root.")
    return path


def _integer_list(value, name: str) -> list[int]:
    if not isinstance(value, list) or not value or not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        return []
    if any(item < 0 or item > 65535 for item in value):
        raise DetectionDatasetError(f"{name} entries must be integers from 0 through 65535.")
    return list(value)


def _color_list(value) -> list[tuple[int, int, int]]:
    if not isinstance(value, list):
        return []
    colors: list[tuple[int, int, int]] = []
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not all(isinstance(channel, int) and not isinstance(channel, bool) and 0 <= channel <= 255 for channel in item)
        ):
            raise DetectionDatasetError("airplaneColors entries must be RGB triples with channels from 0 through 255.")
        colors.append((item[0], item[1], item[2]))
    return colors


def _required_mapping_text(value, name: str) -> str:
    if not isinstance(value, str) or len(value.strip()) < 2:
        raise DetectionDatasetError(
            f"Class mapping {name} must be the terms you verified. This tool does not invent a license."
        )
    return value.strip()


def _usage_flag(value, name: str) -> str:
    if value not in USAGE_VALUES:
        raise DetectionDatasetError(
            f"Class mapping {name} must be \"unresolved\", \"allowed\", or \"forbidden\"."
        )
    return value


def _format_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items())
