"""Prepare an aircraft detection dataset from stored uploads.

Frames are extracted into ``data/detection-datasets``. Provenance is copied from
an activity dataset when the video is registered there. YOLO boxes are read
only from operator-supplied label files in that dataset directory. Activity
annotations and detector jobs are not converted into boxes.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas.detection_dataset import (
    LABEL_BOUNDARY,
    SPLIT_NAMES,
    SPLIT_RATIOS,
    DetectionDatasetError,
    DetectionDatasetRecord,
    DetectionManifest,
    DetectionSample,
    DetectionSource,
    ExportResult,
    ExtractionResult,
    SplitResult,
    ValidationReport,
)
from app.schemas.evaluation import DatasetRecord
from app.services.datasets import DATASET_RE, VIDEO_RE, get_dataset, list_annotations
from app.services.detection_labels import parse_yolo_label
from app.services.detection_split import assign_splits
from app.services.uploads import UUID_RE

IMAGE_SUFFIX = ".jpg"
LABEL_SUFFIX = ".txt"
RECORD_NAME = "record.json"
MANIFEST_NAME = "manifest.json"
DATA_YAML_NAME = "data.yaml"


@dataclass(frozen=True)
class ExtractRequest:
    dataset_id: str
    dataset_name: str | None = None
    frame_stride: int | None = None
    interval_sec: float | None = None
    video_dataset_id: str | None = None
    video_id: str | None = None
    upload_id: str | None = None
    provenance: str | None = None
    license: str | None = None
    session_id: str | None = None
    camera_group: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class _ResolvedSource:
    path: Path
    source_id: str
    upload_id: str
    video_id: str | None
    session_id: str
    camera_group: str
    source_dataset_id: str | None
    provenance: str
    license: str
    source_url: str | None
    stored_name: str


def inspect_text(settings: Settings, dataset_id: str) -> str:
    _require_slug(dataset_id, "Dataset id")
    directory = _dataset_directory(settings, dataset_id)
    if (directory / RECORD_NAME).is_file():
        return _render_detection(settings, dataset_id)
    if _activity_dataset_or_none(settings, dataset_id) is not None:
        return _render_activity(settings, dataset_id)
    raise DetectionDatasetError(
        f"No detection dataset or activity dataset named {dataset_id}. "
        "Pass a registered activity dataset id to see its videos, or extract frames into a new detection dataset id."
    )


def extract_frames(settings: Settings, request: ExtractRequest) -> ExtractionResult:
    _require_slug(request.dataset_id, "Dataset id")
    stride, interval_sec = _sampling_arguments(request)
    resolved = _resolve_source(settings, request)
    directory = _dataset_directory(settings, request.dataset_id)
    record_path = directory / RECORD_NAME
    created_dataset = not record_path.is_file()
    record = _new_record(request) if created_dataset else _read_model(record_path, DetectionDatasetRecord)
    if record.id != request.dataset_id:
        raise DetectionDatasetError(f"{RECORD_NAME} id does not match the dataset directory.")
    if not created_dataset and request.dataset_name and request.dataset_name != record.name:
        raise DetectionDatasetError(
            f"Detection dataset {record.id} already exists with name {record.name!r}. "
            "Remove --name or use that name."
        )
    if any(source.source_id == resolved.source_id for source in record.sources):
        raise DetectionDatasetError(
            f"Source {resolved.source_id} is already in detection dataset {record.id}. "
            "Refusing to extract its frames again."
        )
    if any(source.upload_id == resolved.upload_id for source in record.sources):
        raise DetectionDatasetError(
            f"Upload {resolved.upload_id} is already in detection dataset {record.id}. "
            "Refusing to extract its frames again."
        )
    manifest = (
        DetectionManifest(dataset_id=record.id, split_ratios=dict(SPLIT_RATIOS))
        if created_dataset
        else _read_model(directory / MANIFEST_NAME, DetectionManifest)
    )
    written: list[Path] = []
    try:
        reserved = {sample.sample_id for sample in manifest.samples}
        samples, fps, used_stride = _sample_video(resolved, directory, stride, interval_sec, written, reserved)
        split_cleared = record.seed is not None
        if split_cleared:
            manifest = manifest.model_copy(
                update={
                    "samples": [sample.model_copy(update={"split": "unassigned"}) for sample in manifest.samples],
                    "seed": None,
                }
            )
            record = record.model_copy(update={"seed": None, "group_splits": {}})
        source = DetectionSource(
            source_id=resolved.source_id,
            upload_id=resolved.upload_id,
            video_id=resolved.video_id,
            session_id=resolved.session_id,
            camera_group=resolved.camera_group,
            source_dataset_id=resolved.source_dataset_id,
            provenance=resolved.provenance,
            license=resolved.license,
            source_url=resolved.source_url,
            frame_stride=used_stride,
            interval_sec=interval_sec,
            fps=fps,
            frames_extracted=len(samples),
            stored_name=resolved.stored_name,
        )
        now = _now()
        record = record.model_copy(
            update={
                "sources": [*record.sources, source],
                "updated_at": now,
                "seed": None if split_cleared else record.seed,
            }
        )
        manifest = manifest.model_copy(update={"samples": [*manifest.samples, *samples]})
        directory.joinpath("labels").mkdir(parents=True, exist_ok=True)
        _write_model(record_path, record)
        _write_model(directory / MANIFEST_NAME, manifest)
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        if created_dataset and directory.exists():
            shutil.rmtree(directory, ignore_errors=True)
        raise
    return ExtractionResult(
        dataset_id=record.id,
        source_id=resolved.source_id,
        camera_group=resolved.camera_group,
        frame_stride=used_stride,
        frames_extracted=len(samples),
        split_cleared=split_cleared,
    )


def validate_dataset(settings: Settings, dataset_id: str, *, require_labels: bool = False) -> ValidationReport:
    record, manifest, directory = _load_pair(settings, dataset_id)
    if record.class_names != ["aircraft"]:
        raise DetectionDatasetError("Class list must be ['aircraft'] so class 0 is aircraft.")
    errors: list[str] = []
    warnings: list[str] = []
    if not manifest.samples:
        errors.append(f"Detection dataset {dataset_id} has no samples. Extract frames before validating.")
    image_dir = directory / "images"
    label_dir = directory / "labels"
    images = _listed_files(image_dir, IMAGE_SUFFIX, errors, "images")
    labels = _listed_files(label_dir, LABEL_SUFFIX, errors, "labels") if label_dir.exists() else {}
    known_ids = {sample.sample_id for sample in manifest.samples}
    for stem in sorted(labels):
        if stem not in images:
            errors.append(
                f"labels/{stem}.txt has no matching image. Add images/{stem}.jpg or remove the label file."
            )
    for stem in sorted(images):
        if stem not in known_ids:
            errors.append(
                f"images/{stem}.jpg is not in the manifest. Extract frames again, or remove this file."
            )
    updated: list[DetectionSample] = []
    hashes: dict[str, list[str]] = defaultdict(list)
    origins: dict[tuple[str, int], list[str]] = defaultdict(list)
    status_counts = {"unlabeled": 0, "negative": 0, "positive": 0, "invalid": 0}
    box_count = 0
    for sample in manifest.samples:
        origins[(sample.source_id, sample.frame_index)].append(sample.sample_id)
        image_path = image_dir / f"{sample.sample_id}{IMAGE_SUFFIX}"
        label_rel = f"labels/{sample.sample_id}{LABEL_SUFFIX}"
        if sample.sample_id not in images:
            errors.append(
                f"Manifest sample {sample.sample_id} is missing images/{sample.sample_id}.jpg. "
                "Extract that frame again or remove the sample from the manifest."
            )
            updated.append(sample)
            continue
        digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
        hashes[digest].append(sample.sample_id)
        if digest != sample.sha256:
            errors.append(
                f"images/{sample.sample_id}.jpg changed after extraction "
                f"(stored sha256 {sample.sha256}, file is {digest}). "
                "Extract the frame again instead of editing the image in place."
            )
        label_path = label_dir / f"{sample.sample_id}{LABEL_SUFFIX}"
        status = "unlabeled"
        boxes = 0
        label_value: str | None = None
        if label_path.is_file():
            label_value = label_rel
            try:
                text = label_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"{label_rel} is not UTF-8. Save the YOLO label as UTF-8 text.")
                status = "invalid"
            else:
                parsed, label_errors = parse_yolo_label(text, label_rel)
                errors.extend(label_errors)
                if label_errors:
                    status = "invalid"
                elif parsed:
                    status = "positive"
                    boxes = len(parsed)
                    box_count += boxes
                else:
                    status = "negative"
        elif require_labels:
            errors.append(
                f"images/{sample.sample_id}.jpg has no label file. "
                f"Add {label_rel} with class 0 boxes, or an empty file for a frame with no aircraft."
            )
        else:
            warnings.append(
                f"images/{sample.sample_id}.jpg has no label file. "
                f"It is unlabeled, not a negative. Add {label_rel} with class 0 boxes, "
                "or an empty file for a frame with no aircraft."
            )
        status_counts[status] += 1
        updated.append(
            sample.model_copy(update={"label": label_value, "label_status": status, "box_count": boxes, "sha256": sample.sha256})
        )
    for (source_id, frame_index), sample_ids in sorted(origins.items()):
        if len(sample_ids) > 1:
            errors.append(
                f"Source {source_id} frame {frame_index} is stored more than once ({', '.join(sample_ids)}). "
                "Keep one sample for that frame."
            )
    for digest, sample_ids in sorted(hashes.items()):
        if len(sample_ids) > 1:
            errors.append(
                f"Duplicate image content {digest} is shared by {', '.join(sample_ids)}. "
                "Remove the extra sample so each frame is stored once."
            )
    prelabels = [sample.sample_id for sample in manifest.samples if sample.label_origin == "detector-prelabel"]
    if prelabels:
        warnings.append(
            f"{len(prelabels)} frames have unverified detector prelabels. "
            "Save and approve them before they count as ground truth."
        )
    errors.extend(_contamination_errors(updated))
    report = ValidationReport(
        dataset_id=dataset_id,
        ok=not errors,
        errors=errors,
        warnings=warnings,
        sample_count=len(manifest.samples),
        unlabeled=status_counts["unlabeled"],
        negative=status_counts["negative"],
        positive=status_counts["positive"],
        box_count=box_count,
    )
    if report.ok:
        _write_model(directory / MANIFEST_NAME, manifest.model_copy(update={"samples": updated}))
    return report


def split_dataset(settings: Settings, dataset_id: str, seed: int) -> SplitResult:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed > 2_147_483_647:
        raise DetectionDatasetError("Seed must be an integer from 0 through 2147483647.")
    record, manifest, directory = _load_pair(settings, dataset_id)
    if not manifest.samples:
        raise DetectionDatasetError(f"Detection dataset {dataset_id} has no samples. Extract frames before splitting.")
    counts_by_group: dict[str, int] = defaultdict(int)
    for sample in manifest.samples:
        counts_by_group[sample.camera_group] += 1
    assignment = assign_splits(sorted(counts_by_group.items()), seed)
    updated = [
        sample.model_copy(update={"split": assignment[sample.camera_group]})
        for sample in manifest.samples
    ]
    leak = _contamination_errors(updated)
    if leak:
        raise DetectionDatasetError(leak[0])
    sample_counts = {name: 0 for name in SPLIT_NAMES}
    for sample in updated:
        sample_counts[sample.split] += 1
    now = _now()
    _write_model(
        directory / RECORD_NAME,
        record.model_copy(update={"seed": seed, "group_splits": assignment, "updated_at": now}),
    )
    _write_model(
        directory / MANIFEST_NAME,
        manifest.model_copy(update={"samples": updated, "seed": seed}),
    )
    return SplitResult(
        dataset_id=dataset_id,
        seed=seed,
        group_count=len(assignment),
        group_assignments=assignment,
        sample_counts=sample_counts,
    )


def export_dataset(settings: Settings, dataset_id: str, version: str) -> ExportResult:
    _require_slug(version, "Export version")
    report = validate_dataset(settings, dataset_id, require_labels=True)
    if not report.ok:
        preview = "\n".join(report.errors[:20])
        extra = "" if len(report.errors) <= 20 else f"\n{len(report.errors) - 20} more errors."
        raise DetectionDatasetError(f"Export stopped because validation failed.\n{preview}{extra}")
    record, manifest, directory = _load_pair(settings, dataset_id)
    if record.training_use in {"unresolved", "forbidden"}:
        raise DetectionDatasetError(
            f"Export is blocked because training use is {record.training_use}. "
            "Resolve the dataset terms before building a training export."
        )
    provisional = [
        sample.sample_id
        for sample in manifest.samples
        if sample.label_origin in {"avss-mask-candidate", "detector-prelabel"}
    ]
    if provisional:
        preview = ", ".join(provisional[:5])
        extra = "" if len(provisional) <= 5 else f" and {len(provisional) - 5} more"
        raise DetectionDatasetError(
            f"{len(provisional)} frames still have unverified boxes ({preview}{extra}). "
            "Review and save them in Dataset Studio before export. They are not verified ground truth."
        )
    unassigned = [sample.sample_id for sample in manifest.samples if sample.split == "unassigned"]
    if unassigned:
        preview = ", ".join(unassigned[:5])
        extra = "" if len(unassigned) <= 5 else f" and {len(unassigned) - 5} more"
        raise DetectionDatasetError(
            f"{len(unassigned)} samples are still unassigned ({preview}{extra}). Run split before export."
        )
    export_root = directory / "exports"
    destination = export_root / version
    if destination.exists():
        raise DetectionDatasetError(
            f"Export version {version} already exists for detection dataset {dataset_id}. Choose a new version."
        )
    staging = export_root / f".{version}.partial"
    if staging.exists():
        shutil.rmtree(staging)
    sample_counts = {name: 0 for name in SPLIT_NAMES}
    exported: list[DetectionSample] = []
    try:
        for name in SPLIT_NAMES:
            (staging / "images" / name).mkdir(parents=True, exist_ok=True)
            (staging / "labels" / name).mkdir(parents=True, exist_ok=True)
        for sample in manifest.samples:
            split = sample.split
            image_rel = f"images/{split}/{sample.sample_id}{IMAGE_SUFFIX}"
            label_rel = f"labels/{split}/{sample.sample_id}{LABEL_SUFFIX}"
            shutil.copyfile(directory / "images" / f"{sample.sample_id}{IMAGE_SUFFIX}", staging / image_rel)
            shutil.copyfile(directory / "labels" / f"{sample.sample_id}{LABEL_SUFFIX}", staging / label_rel)
            sample_counts[split] += 1
            exported.append(sample.model_copy(update={"image": image_rel, "label": label_rel}))
        (staging / DATA_YAML_NAME).write_text(render_data_yaml(), encoding="utf-8")
        _write_model(
            staging / MANIFEST_NAME,
            DetectionManifest(
                dataset_id=dataset_id,
                samples=exported,
                seed=manifest.seed,
                split_ratios=dict(SPLIT_RATIOS),
                export_version=version,
            ),
        )
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    warnings = [
        f"The {name} split has no samples. Camera groups were kept whole, so this split was not filled by dividing a video."
        for name in SPLIT_NAMES
        if sample_counts[name] == 0
    ]
    record_path = directory / RECORD_NAME
    _write_model(record_path, record.model_copy(update={"updated_at": _now()}))
    return ExportResult(
        dataset_id=dataset_id,
        version=version,
        relative_directory=f"{dataset_id}/exports/{version}",
        sample_counts=sample_counts,
        warnings=warnings,
    )


def render_data_yaml() -> str:
    return (
        "# Aircraft detection dataset for Ultralytics YOLO.\n"
        "# Class 0 is aircraft. The dataset root is the directory that contains this file.\n"
        "# No path key is set, so the location stays with this export instead of a machine-specific directory.\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: aircraft\n"
    )


def format_extraction(result: ExtractionResult) -> str:
    cleared = ""
    if result.split_cleared:
        cleared = " A previous split was cleared because the sample set changed. Run split again.\n"
    return (
        f"Extracted {result.frames_extracted} frames from {result.source_id} "
        f"into {result.dataset_id} at stride {result.frame_stride}.\n"
        f"Camera group: {result.camera_group}.\n"
        "Labels written: 0. Add YOLO .txt files under labels/, or leave a frame unlabeled until it is reviewed.\n"
        f"{LABEL_BOUNDARY}\n"
        f"{cleared}"
    )


def format_validation(report: ValidationReport) -> str:
    state = "valid" if report.ok else "invalid"
    lines = [
        f"Detection dataset {report.dataset_id} is {state}.",
        (
            f"Samples: {report.sample_count}. Positive: {report.positive}. "
            f"Negative: {report.negative}. Unlabeled: {report.unlabeled}. Boxes: {report.box_count}."
        ),
    ]
    lines.extend(f"Error: {item}" for item in report.errors)
    lines.extend(f"Warning: {item}" for item in report.warnings)
    return "\n".join(lines) + "\n"


def format_split(result: SplitResult) -> str:
    counts = ", ".join(f"{name} {result.sample_counts.get(name, 0)}" for name in SPLIT_NAMES)
    lines = [
        f"Split {result.dataset_id} with seed {result.seed}.",
        f"Camera groups: {result.group_count}. Samples: {counts}.",
        "Each camera group is in one split. Frames from the same group were not divided.",
    ]
    for group_id in sorted(result.group_assignments):
        lines.append(f"  {group_id}: {result.group_assignments[group_id]}")
    return "\n".join(lines) + "\n"


def format_export(result: ExportResult) -> str:
    counts = ", ".join(f"{name} {result.sample_counts.get(name, 0)}" for name in SPLIT_NAMES)
    lines = [
        f"Exported {result.dataset_id} version {result.version}.",
        f"Directory: {result.relative_directory}",
        f"Samples: {counts}.",
        f"data.yaml: {result.relative_directory}/{DATA_YAML_NAME}",
        LABEL_BOUNDARY,
    ]
    lines.extend(result.warnings)
    return "\n".join(lines) + "\n"


def stride_for_interval(fps: float, interval_sec: float) -> int:
    if interval_sec <= 0:
        raise DetectionDatasetError("--interval-sec must be greater than 0.")
    if fps <= 0:
        raise DetectionDatasetError(
            "This video has no frame rate, so --interval-sec cannot be converted to a frame stride. "
            "Pass --frame-stride instead."
        )
    return max(1, int(round(interval_sec * fps)))


def _render_detection(settings: Settings, dataset_id: str) -> str:
    record, manifest, directory = _load_pair(settings, dataset_id)
    counts = {"unlabeled": 0, "negative": 0, "positive": 0, "invalid": 0}
    boxes = 0
    split_counts = {"unassigned": 0, "train": 0, "val": 0, "test": 0}
    for sample in manifest.samples:
        status, box_count = _live_label_status(directory, sample.sample_id)
        counts[status] += 1
        boxes += box_count
        split_counts[sample.split] += 1
    lines = [
        f"Detection dataset {record.id} ({record.name}).",
        "Class 0: aircraft.",
        LABEL_BOUNDARY,
        (
            f"Samples: {len(manifest.samples)}. Positive: {counts['positive']}. "
            f"Negative: {counts['negative']}. Unlabeled: {counts['unlabeled']}. "
            f"Invalid: {counts['invalid']}. Boxes: {boxes}."
        ),
        (
            "Splits: "
            + ", ".join(f"{name} {split_counts[name]}" for name in ("unassigned", *SPLIT_NAMES))
            + "."
        ),
        f"Split seed: {record.seed if record.seed is not None else 'not set'}.",
    ]
    if not record.sources:
        lines.append("Sources: none.")
    for source in record.sources:
        lines.append(
            f"Source {source.source_id}: upload {source.upload_id}, session {source.session_id}, "
            f"camera group {source.camera_group}, stride {source.frame_stride}, frames {source.frames_extracted}."
        )
        lines.append(f"  Provenance: {source.provenance}")
        lines.append(f"  License: {source.license}")
        if source.source_url:
            lines.append(f"  Source URL: {source.source_url}")
        if source.source_dataset_id:
            lines.append(f"  Activity dataset: {source.source_dataset_id}.")
            lines.append(_interval_sentence(settings, source.source_dataset_id))
    versions = _export_versions(directory)
    lines.append("Exports: " + (", ".join(versions) if versions else "none") + ".")
    lines.append("Manifest: manifest.json. Images: images/. Labels: labels/.")
    return "\n".join(lines) + "\n"


def _render_activity(settings: Settings, dataset_id: str) -> str:
    record = _activity_dataset_or_none(settings, dataset_id)
    if record is None:
        raise DetectionDatasetError(f"Activity dataset {dataset_id} was not found.")
    lines = [
        f"Activity dataset {record.id} ({record.name}), split {record.split}.",
        "This is not a detection dataset. Interval labels stay in the annotation store.",
        _interval_sentence(settings, record.id),
        "Detector predictions are not read and are not written as labels.",
    ]
    if not record.videos:
        lines.append("Videos: none.")
    for video in record.videos:
        present = _upload_is_present(settings, video.upload_id)
        location = "present in the upload directory" if present else "missing from the upload directory"
        upload = video.upload_id or "none"
        lines.append(
            f"Video {video.video_id}: upload {upload} ({location}), session {video.session_id}, "
            f"camera character {video.camera_character}."
        )
        lines.append(f"  Provenance: {video.provenance}")
        lines.append(f"  License: {video.license}")
        if present and video.upload_id:
            lines.append(
                "  Extract with an explicit stride. The command writes images only and does not write boxes:"
            )
            lines.append(
                "  python -m app.cli.detection_dataset extract "
                f"--id <detection-id> --video-dataset {record.id} --video-id {video.video_id} --frame-stride <n>"
            )
    return "\n".join(lines) + "\n"


def _live_label_status(directory: Path, sample_id: str) -> tuple[str, int]:
    path = directory / "labels" / f"{sample_id}{LABEL_SUFFIX}"
    if not path.is_file():
        return "unlabeled", 0
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return "invalid", 0
    parsed, errors = parse_yolo_label(text, f"labels/{sample_id}{LABEL_SUFFIX}")
    if errors:
        return "invalid", 0
    if not parsed:
        return "negative", 0
    return "positive", len(parsed)


def _interval_sentence(settings: Settings, dataset_id: str) -> str:
    try:
        count = len(list_annotations(settings, dataset_id).annotations)
    except HTTPException:
        return (
            f"Activity annotations for {dataset_id} could not be read. "
            "No bounding boxes were inferred from that file."
        )
    return (
        f"Activity interval labels stored for {dataset_id}: {count}. "
        "Those records are not bounding boxes and are not copied into a detection dataset."
    )


def _sampling_arguments(request: ExtractRequest) -> tuple[int | None, float | None]:
    if request.frame_stride is not None and request.interval_sec is not None:
        raise DetectionDatasetError("Pass one of --frame-stride or --interval-sec, not both.")
    if request.frame_stride is None and request.interval_sec is None:
        raise DetectionDatasetError("Pass --frame-stride or --interval-sec so sampling is explicit.")
    if request.frame_stride is not None and request.frame_stride < 1:
        raise DetectionDatasetError("--frame-stride must be an integer of at least 1.")
    if request.interval_sec is not None and request.interval_sec <= 0:
        raise DetectionDatasetError("--interval-sec must be greater than 0.")
    return request.frame_stride, request.interval_sec


def _resolve_source(settings: Settings, request: ExtractRequest) -> _ResolvedSource:
    if request.video_dataset_id and request.upload_id:
        raise DetectionDatasetError("Pass either --video-dataset with --video-id, or --upload-id. Do not pass both.")
    if request.video_dataset_id:
        return _source_from_activity_dataset(settings, request)
    if request.upload_id:
        return _source_from_upload(settings, request)
    raise DetectionDatasetError(
        "Name the source with --video-dataset and --video-id, or with --upload-id, --provenance, --license, and --session-id."
    )


def _source_from_activity_dataset(settings: Settings, request: ExtractRequest) -> _ResolvedSource:
    if not request.video_id:
        raise DetectionDatasetError("--video-id is required with --video-dataset.")
    if request.provenance or request.license or request.session_id or request.source_url:
        raise DetectionDatasetError(
            "Provenance, license, session, and source URL are taken from the activity dataset. "
            "Remove those flags, or extract with --upload-id when the video is not registered."
        )
    dataset_id = request.video_dataset_id or ""
    record = _require_activity_dataset(settings, dataset_id)
    video = next((item for item in record.videos if item.video_id == request.video_id), None)
    if video is None:
        raise DetectionDatasetError(
            f"Video {request.video_id} is not registered on activity dataset {record.id}. "
            "Register it before extracting frames."
        )
    if not video.upload_id:
        raise DetectionDatasetError(
            f"Video {video.video_id} has no upload id. Link the stored MP4 before extracting frames."
        )
    path = _upload_file(settings, video.upload_id)
    camera_group = _require_group(request.camera_group or video.session_id, "Camera group")
    return _ResolvedSource(
        path=path,
        source_id=video.video_id,
        upload_id=video.upload_id,
        video_id=video.video_id,
        session_id=video.session_id,
        camera_group=camera_group,
        source_dataset_id=record.id,
        provenance=video.provenance,
        license=video.license,
        source_url=video.source_url,
        stored_name=f"{video.upload_id}.mp4",
    )


def _source_from_upload(settings: Settings, request: ExtractRequest) -> _ResolvedSource:
    provenance = _required_text(request.provenance, "--provenance", 300)
    license_text = _required_text(request.license, "--license", 200)
    session_id = _require_group(request.session_id or "", "Session id")
    upload_id = request.upload_id or ""
    path = _upload_file(settings, upload_id)
    source_id = request.video_id or upload_id
    if not VIDEO_RE.fullmatch(source_id):
        raise DetectionDatasetError(
            "Source id must start with a letter or number and use only letters, numbers, dots, underscores, and hyphens."
        )
    source_url = request.source_url.strip() if request.source_url else None
    if source_url is not None and len(source_url) > 300:
        raise DetectionDatasetError("--source-url must be at most 300 characters.")
    return _ResolvedSource(
        path=path,
        source_id=source_id,
        upload_id=upload_id,
        video_id=request.video_id,
        session_id=session_id,
        camera_group=_require_group(request.camera_group or session_id, "Camera group"),
        source_dataset_id=None,
        provenance=provenance,
        license=license_text,
        source_url=source_url,
        stored_name=path.name,
    )


def _sample_video(
    resolved: _ResolvedSource,
    directory: Path,
    frame_stride: int | None,
    interval_sec: float | None,
    written: list[Path],
    reserved_ids: set[str],
) -> tuple[list[DetectionSample], float | None, int]:
    import cv2

    capture = cv2.VideoCapture(str(resolved.path))
    samples: list[DetectionSample] = []
    fps = 0.0
    used_stride = frame_stride or 1
    try:
        if not capture.isOpened():
            raise DetectionDatasetError(f"OpenCV could not open {resolved.stored_name}. No frames were written.")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
        if frame_stride is None:
            used_stride = stride_for_interval(fps, interval_sec or 0)
        image_dir = directory / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % used_stride == 0:
                sample_id = _sample_id(resolved.source_id, index)
                destination = image_dir / f"{sample_id}{IMAGE_SUFFIX}"
                if sample_id in reserved_ids or destination.exists():
                    raise DetectionDatasetError(
                        f"Sample id {sample_id} already exists. "
                        "Use a distinct video id so extracted frames do not overwrite an existing sample."
                    )
                if not cv2.imwrite(str(destination), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise DetectionDatasetError(f"Could not write images/{sample_id}.jpg.")
                reserved_ids.add(sample_id)
                written.append(destination)
                payload = destination.read_bytes()
                height, width = frame.shape[:2]
                samples.append(
                    DetectionSample(
                        sample_id=sample_id,
                        image=f"images/{sample_id}{IMAGE_SUFFIX}",
                        source_id=resolved.source_id,
                        camera_group=resolved.camera_group,
                        upload_id=resolved.upload_id,
                        video_id=resolved.video_id,
                        session_id=resolved.session_id,
                        source_dataset_id=resolved.source_dataset_id,
                        frame_index=index,
                        timestamp_sec=index / fps if fps > 0 else 0.0,
                        frame_stride=used_stride,
                        width=int(width),
                        height=int(height),
                        sha256=hashlib.sha256(payload).hexdigest(),
                        provenance=resolved.provenance,
                        license=resolved.license,
                        source_url=resolved.source_url,
                    )
                )
            index += 1
        if index == 0:
            raise DetectionDatasetError(f"OpenCV read no frames from {resolved.stored_name}. No frames were written.")
    finally:
        capture.release()
    fps_value = fps if fps > 0 else None
    return samples, fps_value, used_stride


def _contamination_errors(samples: list[DetectionSample]) -> list[str]:
    errors: list[str] = []
    groupings = (
        ("camera group", lambda sample: sample.camera_group),
        ("source", lambda sample: sample.source_id),
        ("upload", lambda sample: sample.upload_id),
    )
    for label, key_for in groupings:
        found: dict[str, set[str]] = defaultdict(set)
        for sample in samples:
            key = key_for(sample)
            if not key or sample.split == "unassigned":
                continue
            found[key].add(sample.split)
        for key, splits in sorted(found.items()):
            if len(splits) > 1:
                names = ", ".join(sorted(splits))
                errors.append(
                    f"{label} {key} appears in {names}. "
                    "A source video or camera group must stay in one split. Run split again."
                )
    return errors


def _listed_files(directory: Path, suffix: str, errors: list[str], folder: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not directory.exists():
        return found
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        if not path.is_file() or path.suffix.lower() != suffix:
            kind = "YOLO .txt file" if suffix == LABEL_SUFFIX else "JPEG frame"
            errors.append(f"{folder}/{path.name} is not a {kind}. Remove it or rename it to a matching sample id.")
            continue
        found[path.stem] = path
    return found


def _new_record(request: ExtractRequest) -> DetectionDatasetRecord:
    name = (request.dataset_name or request.dataset_id).strip()
    if not name or len(name) > 80:
        raise DetectionDatasetError("Dataset name must be from 1 to 80 characters.")
    now = _now()
    return DetectionDatasetRecord(id=request.dataset_id, name=name, created_at=now, updated_at=now)


def _load_pair(settings: Settings, dataset_id: str) -> tuple[DetectionDatasetRecord, DetectionManifest, Path]:
    _require_slug(dataset_id, "Dataset id")
    directory = _dataset_directory(settings, dataset_id)
    record_path = directory / RECORD_NAME
    if not record_path.is_file():
        raise DetectionDatasetError(
            f"Detection dataset {dataset_id} was not found. Extract frames before using this command."
        )
    record = _read_model(record_path, DetectionDatasetRecord)
    manifest = _read_model(directory / MANIFEST_NAME, DetectionManifest)
    if manifest.dataset_id != dataset_id or record.id != dataset_id:
        raise DetectionDatasetError("The detection dataset id does not match its manifest.")
    return record, manifest, directory


def _activity_dataset_or_none(settings: Settings, dataset_id: str) -> DatasetRecord | None:
    try:
        return get_dataset(settings, dataset_id)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        detail = exc.detail if isinstance(exc.detail, str) else "Activity dataset could not be read"
        raise DetectionDatasetError(detail) from exc


def _require_activity_dataset(settings: Settings, dataset_id: str) -> DatasetRecord:
    _require_slug(dataset_id, "Activity dataset id")
    record = _activity_dataset_or_none(settings, dataset_id)
    if record is None:
        raise DetectionDatasetError(f"Activity dataset {dataset_id} was not found.")
    return record


def _upload_file(settings: Settings, upload_id: str) -> Path:
    """Resolve a stored upload. The parent check matches the upload path rule used by analysis jobs."""
    if not UUID_RE.fullmatch(upload_id):
        raise DetectionDatasetError("Upload id must be a UUID.")
    root = settings.upload_path.resolve()
    path = (root / f"{upload_id}.mp4").resolve()
    if path.parent != root:
        raise DetectionDatasetError("Upload id escapes the upload directory.")
    if not path.is_file():
        raise DetectionDatasetError(
            f"Upload {upload_id} is not in the upload directory. The video was not downloaded."
        )
    return path


def _upload_is_present(settings: Settings, upload_id: str | None) -> bool:
    if not upload_id:
        return False
    try:
        _upload_file(settings, upload_id)
    except DetectionDatasetError:
        return False
    return True


def _export_versions(directory: Path) -> list[str]:
    root = directory / "exports"
    if not root.is_dir():
        return []
    versions: list[str] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and DATASET_RE.fullmatch(child.name) and (child / DATA_YAML_NAME).is_file():
            versions.append(child.name)
    return versions


def _dataset_directory(settings: Settings, dataset_id: str) -> Path:
    root = settings.detection_dataset_path.resolve()
    path = (root / dataset_id).resolve()
    if path.parent != root:
        raise DetectionDatasetError("Dataset id escapes the detection dataset directory.")
    return path


def _require_slug(value: str, label: str) -> None:
    if not DATASET_RE.fullmatch(value):
        raise DetectionDatasetError(
            f"{label} must be a lowercase slug of letters, numbers, and hyphens, up to 64 characters. Found {value!r}."
        )


def _require_group(value: str, label: str) -> str:
    cleaned = value.strip()
    if not VIDEO_RE.fullmatch(cleaned):
        raise DetectionDatasetError(
            f"{label} must start with a letter or number and use only letters, numbers, dots, underscores, and hyphens. "
            f"Found {value!r}."
        )
    return cleaned


def _required_text(value: str | None, flag: str, limit: int) -> str:
    cleaned = (value or "").strip()
    if len(cleaned) < 2:
        raise DetectionDatasetError(f"{flag} is required and must be at least 2 characters. The pipeline does not invent it.")
    if len(cleaned) > limit:
        raise DetectionDatasetError(f"{flag} must be at most {limit} characters.")
    return cleaned


def _sample_id(source_id: str, frame_index: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", source_id.lower()).strip("-") or "source"
    return f"{slug}-f{frame_index:06d}"


def _write_model(path: Path, model: DetectionDatasetRecord | DetectionManifest) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(model.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)


def _read_model(path: Path, model_type: type[DetectionDatasetRecord] | type[DetectionManifest]):
    try:
        return model_type.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise DetectionDatasetError(
            f"{path.name} is unreadable. Restore it from the last successful extract, split, or export."
        ) from exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
