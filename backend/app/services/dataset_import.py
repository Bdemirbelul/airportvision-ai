"""Import video metadata and human labels. Detection boxes are refused."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas.evaluation import (
    AnnotationInput,
    DatasetImport,
    DatasetVideoInput,
    ImportLedger,
    ImportReceipt,
    VideoImport,
)
from app.services.datasets import add_annotation, add_video, assert_annotation_rules, get_dataset, list_annotations


def import_videos(settings: Settings, dataset_id: str, body: DatasetImport) -> ImportLedger:
    get_dataset(settings, dataset_id)
    ledger = _ledger(settings, dataset_id)
    known = _known_hashes(settings)
    receipts = list(ledger.receipts)
    for video in body.videos:
        receipt = _import_one(settings, dataset_id, video, known)
        receipts.append(receipt)
        known.add(receipt.manifest_sha256)
        if receipt.content_sha256:
            known.add(receipt.content_sha256)
    updated = ImportLedger(dataset_id=dataset_id, receipts=receipts)
    _write_ledger(settings, updated)
    return updated


def get_ledger(settings: Settings, dataset_id: str) -> ImportLedger:
    get_dataset(settings, dataset_id)
    return _ledger(settings, dataset_id)


def manifest_sha256(video: VideoImport) -> str:
    payload = {
        "contentSha256": video.content_sha256,
        "durationSec": video.duration_sec,
        "frameRate": video.frame_rate,
        "license": video.license,
        "provenance": video.provenance,
        "sessionId": video.session_id,
        "sourceUrl": video.source_url,
        "videoId": video.video_id,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _import_one(settings: Settings, dataset_id: str, video: VideoImport, known: set[str]) -> ImportReceipt:
    digest = manifest_sha256(video)
    media_status, byte_count = _check_media(settings, video)
    if digest in known or (video.content_sha256 and video.content_sha256 in known):
        raise HTTPException(status_code=409, detail="This checksum or manifest is already imported")
    ordered = sorted(video.labels, key=lambda item: (item.start_timestamp_sec, item.end_timestamp_sec))
    staged = list(list_annotations(settings, dataset_id).annotations)
    incoming_labels = [_label_input(video.video_id, label) for label in ordered]
    for incoming in incoming_labels:
        assert_annotation_rules(staged, incoming)
        staged.append(incoming)  # type: ignore[arg-type]
    add_video(
        settings,
        dataset_id,
        DatasetVideoInput(
            video_id=video.video_id,
            upload_id=video.upload_id,
            analysis_id=video.analysis_id,
            source_url=video.source_url,
            provenance=video.provenance,
            license=video.license,
            recording_conditions=video.recording_conditions,
            camera_character=video.camera_character,
            session_id=video.session_id,
            duration_sec=video.duration_sec,
        ),
    )
    for incoming in incoming_labels:
        add_annotation(settings, dataset_id, incoming, version=video.annotation_version)
    return ImportReceipt(
        video_id=video.video_id,
        session_id=video.session_id,
        provenance=video.provenance,
        license=video.license,
        source_url=video.source_url,
        duration_sec=video.duration_sec,
        frame_rate=video.frame_rate,
        content_sha256=video.content_sha256,
        manifest_sha256=digest,
        byte_count=byte_count if byte_count is not None else video.byte_count,
        media_status=media_status,
        annotation_version=video.annotation_version,
        labels_imported=len(video.labels),
    )


def _label_input(video_id: str, label) -> AnnotationInput:
    return AnnotationInput(
        video_id=video_id,
        annotator_id=label.annotator_id,
        start_timestamp_sec=label.start_timestamp_sec,
        end_timestamp_sec=label.end_timestamp_sec,
        activity=label.activity,
        track_id=label.track_id,
        notes=label.notes,
        license=label.license,
        aircraft_identity=label.aircraft_identity,
        aircraft_visible=label.aircraft_visible,
        expected_zone=label.expected_zone,
        transition_reviewed=label.transition_reviewed,
        source=label.source,
    )


def _check_media(settings: Settings, video: VideoImport) -> tuple[str, int | None]:
    if video.media_name is None:
        return "metadata-only", None
    if video.content_sha256 is None:
        raise HTTPException(status_code=422, detail="A checksum is required when import media is present")
    path = _media_file(settings, video.media_name)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    size = path.stat().st_size
    if digest != video.content_sha256:
        raise HTTPException(status_code=422, detail="Import checksum does not match the file in the import directory")
    if video.byte_count is not None and video.byte_count != size:
        raise HTTPException(status_code=422, detail="Import byte count does not match the file in the import directory")
    return "checksum-verified", size


def _media_file(settings: Settings, name: str) -> Path:
    if name != Path(name).name or any(token in name for token in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Media name must be a file name inside the import directory")
    root = settings.import_media_path.resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise HTTPException(status_code=400, detail="Media path is outside the import directory")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Import media was not found in the import directory")
    return path


def _known_hashes(settings: Settings) -> set[str]:
    found: set[str] = set()
    directory = settings.import_path
    if not directory.is_dir():
        return found
    for path in directory.glob("*.json"):
        ledger = _read_ledger(path)
        if ledger is None:
            continue
        for receipt in ledger.receipts:
            found.add(receipt.manifest_sha256)
            if receipt.content_sha256:
                found.add(receipt.content_sha256)
    return found


def _ledger(settings: Settings, dataset_id: str) -> ImportLedger:
    path = _ledger_file(settings, dataset_id)
    if not path.is_file():
        return ImportLedger(dataset_id=dataset_id, receipts=[])
    ledger = _read_ledger(path)
    if ledger is None or ledger.dataset_id != dataset_id:
        raise HTTPException(status_code=422, detail="Import ledger is unreadable")
    return ledger


def _ledger_file(settings: Settings, dataset_id: str) -> Path:
    from app.services.datasets import DATASET_RE

    if not DATASET_RE.fullmatch(dataset_id):
        raise HTTPException(status_code=400, detail="Dataset id must be a lowercase slug")
    root = settings.import_path.resolve()
    path = (root / f"{dataset_id}.json").resolve()
    if path.parent != root:
        raise HTTPException(status_code=400, detail="Invalid storage path")
    return path


def _write_ledger(settings: Settings, ledger: ImportLedger) -> None:
    path = _ledger_file(settings, ledger.dataset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(ledger.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)


def _read_ledger(path: Path) -> ImportLedger | None:
    try:
        return ImportLedger.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None
