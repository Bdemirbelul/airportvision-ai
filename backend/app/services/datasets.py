"""Validation datasets and evaluation reports. Labels stay separate from predictions."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.research.scene_parameters import scene_threshold_snapshot
from app.schemas.analysis import AnalysisJob, TrackObservation
from app.schemas.evaluation import (
    METRIC_DEFINITIONS,
    MINIMUM_INDEPENDENT_LABELS,
    PROTOCOL_VERSION,
    AnnotationInput,
    AnnotationList,
    AnnotationPatch,
    AnnotationQueue,
    AnnotationRecord,
    CameraDiagnostic,
    DatasetCreate,
    DatasetList,
    DatasetRecord,
    DatasetVideo,
    DatasetVideoInput,
    EvaluationReport,
    EvaluationRequest,
    ExperimentComparison,
    MetricDelta,
    QueueItem,
)
from app.services.activity_jobs import activity_report
from app.services.camera_diagnostics import diagnose_upload
from app.services.evaluation_engine import (
    Span,
    accuracy_gate,
    dataset_fingerprint,
    failure_records,
    fragmentation,
    metrics_for,
    render_report_text,
    threshold_snapshot,
)
from app.services.uploads import UUID_RE

DATASET_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
VIDEO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
LIMITATION = (
    "Accuracy is not established unless a test split has at least 20 independent real-video labels. "
    "Twenty labels are a coverage milestone, not a claim of statistical significance. "
    "A small labeled set is not an operational accuracy claim. "
    "Classifier output is never stored as ground truth."
)


def list_datasets(settings: Settings) -> DatasetList:
    records = []
    directory = settings.dataset_path
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            if not DATASET_RE.fullmatch(path.stem):
                continue
            record = _read_model(path, DatasetRecord)
            if record is not None:
                records.append(record)
    return DatasetList(datasets=records)


def create_dataset(settings: Settings, body: DatasetCreate) -> DatasetRecord:
    _dataset_id(body.id)
    path = _dataset_file(settings, body.id)
    if path.exists():
        raise HTTPException(status_code=409, detail="Dataset id already exists")
    now = _now()
    record = DatasetRecord(id=body.id, name=body.name, split=body.split, created_at=now, updated_at=now)
    _write_json(path, record)
    _write_annotations(settings, body.id, [])
    return record


def get_dataset(settings: Settings, dataset_id: str) -> DatasetRecord:
    record = _read_model(_dataset_file(settings, dataset_id), DatasetRecord)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return record


def add_video(settings: Settings, dataset_id: str, body: DatasetVideoInput) -> DatasetRecord:
    record = get_dataset(settings, dataset_id)
    if not VIDEO_RE.fullmatch(body.video_id):
        raise HTTPException(status_code=400, detail="Video id contains unsupported characters")
    if body.upload_id is not None and not UUID_RE.fullmatch(body.upload_id):
        raise HTTPException(status_code=400, detail="Upload id must be a UUID")
    if body.analysis_id is not None and not UUID_RE.fullmatch(body.analysis_id):
        raise HTTPException(status_code=400, detail="Analysis id must be a UUID")
    if any(video.video_id == body.video_id for video in record.videos):
        raise HTTPException(status_code=409, detail="Video id already belongs to this dataset")
    _reject_split_leak(settings, record, body)
    video = DatasetVideo.model_validate(body.model_dump())
    updated = record.model_copy(update={"videos": [*record.videos, video], "updated_at": _now()})
    _write_json(_dataset_file(settings, dataset_id), updated)
    return updated


def list_annotations(settings: Settings, dataset_id: str) -> AnnotationList:
    get_dataset(settings, dataset_id)
    annotations = _annotations(settings, dataset_id)
    return AnnotationList(
        dataset_id=dataset_id,
        annotations=annotations,
        class_distribution=_distribution(annotations),
    )


def add_annotation(settings: Settings, dataset_id: str, body: AnnotationInput, version: int = 1) -> AnnotationRecord:
    record = get_dataset(settings, dataset_id)
    if not any(video.video_id == body.video_id for video in record.videos):
        raise HTTPException(status_code=404, detail="Video is not in this dataset")
    if body.end_timestamp_sec <= body.start_timestamp_sec:
        raise HTTPException(status_code=422, detail="Annotation end must be after its start")
    if body.source != "human":
        raise HTTPException(status_code=422, detail="Ground truth must be a human annotation")
    assert_annotation_rules(_annotations(settings, dataset_id), body)
    now = _now()
    annotation = AnnotationRecord(
        id=str(uuid4()),
        dataset_id=dataset_id,
        video_id=body.video_id,
        annotation_version=version,
        annotator_id=body.annotator_id,
        start_timestamp_sec=body.start_timestamp_sec,
        end_timestamp_sec=body.end_timestamp_sec,
        activity=body.activity,
        track_id=body.track_id,
        notes=body.notes,
        license=body.license,
        aircraft_identity=body.aircraft_identity,
        aircraft_visible=body.aircraft_visible,
        expected_zone=body.expected_zone,
        transition_reviewed=body.transition_reviewed,
        created_at=now,
        updated_at=now,
    )
    annotations = _annotations(settings, dataset_id)
    _write_annotations(settings, dataset_id, [*annotations, annotation])
    _refresh_status(settings, record, body.video_id)
    return annotation


def patch_annotation(settings: Settings, dataset_id: str, annotation_id: str, body: AnnotationPatch) -> AnnotationRecord:
    get_dataset(settings, dataset_id)
    annotations = _annotations(settings, dataset_id)
    current = next((item for item in annotations if item.id == annotation_id), None)
    if current is None:
        raise HTTPException(status_code=404, detail="Annotation not found")
    changes = body.model_dump(exclude_unset=True)
    updated = current.model_copy(
        update={
            **changes,
            "annotation_version": current.annotation_version + 1,
            "updated_at": _now(),
            "source": "human",
            "independent_label": True,
        }
    )
    if updated.end_timestamp_sec <= updated.start_timestamp_sec:
        raise HTTPException(status_code=422, detail="Annotation end must be after its start")
    others = [item for item in annotations if item.id != annotation_id]
    assert_annotation_rules(others, updated)
    _write_annotations(settings, dataset_id, [updated if item.id == annotation_id else item for item in annotations])
    return updated


def run_evaluation(
    settings: Settings,
    dataset_id: str,
    body: EvaluationRequest,
    job: AnalysisJob,
    tracks: list[TrackObservation],
    *,
    real_video: bool,
    detection_times: list[float] | None = None,
) -> EvaluationReport:
    dataset = get_dataset(settings, dataset_id)
    video = next((item for item in dataset.videos if item.video_id == body.video_id), None)
    if video is None:
        raise HTTPException(status_code=404, detail="Video is not in this dataset")
    if not UUID_RE.fullmatch(body.analysis_id):
        raise HTTPException(status_code=400, detail="Analysis id must be a UUID")
    if video.analysis_id and video.analysis_id != job.id:
        raise HTTPException(status_code=409, detail="This video is linked to a different analysis job")
    if video.upload_id and video.upload_id != job.upload_id:
        raise HTTPException(status_code=409, detail="This video is linked to a different upload")
    annotations = [item for item in _annotations(settings, dataset_id) if item.video_id == body.video_id]
    activity = activity_report(settings, job, tracks)
    truths = [
        Span(
            video.video_id,
            item.track_id,
            item.start_timestamp_sec,
            item.end_timestamp_sec,
            item.activity,
            "label",
            item.id,
            True,
            real_video,
            item.aircraft_visible,
            item.expected_zone,
        )
        for item in annotations
    ]
    predictions = [
        Span(video.video_id, item.track_id, item.start_timestamp_sec, item.end_timestamp_sec, item.activity, item.status)
        for item in activity.activities
    ]
    confirmed, _confirmed_errors = metrics_for([item for item in predictions if item.status == "confirmed"], truths)
    provisional, _provisional_errors = metrics_for([item for item in predictions if item.status == "provisional"], truths)
    combined, combined_errors = metrics_for(predictions, truths)
    revisions = [f"{item.id}:v{item.annotation_version}" for item in annotations]
    classifier_version = activity.statistics.classifier_version
    thresholds = {**threshold_snapshot(), **scene_threshold_snapshot()}
    fingerprint = dataset_fingerprint(
        {
            "protocol": PROTOCOL_VERSION,
            "classifier": classifier_version,
            "thresholds": thresholds,
            "dataset": dataset.id,
            "split": dataset.split,
            "video": video.model_dump(),
            "annotations": [item.model_dump() for item in annotations],
        }
    )
    camera = None
    if body.include_camera_diagnostics:
        camera = diagnose_upload(
            settings,
            job.upload_id,
            tracks,
            analysis_id=job.id,
            frame_width=job.frame_width or 0,
            frame_height=job.frame_height or 0,
        )
    camera_motion = bool(
        camera
        and (camera.possible_pan or camera.possible_tilt or camera.possible_zoom or camera.translation in {"moderate", "high"})
    )
    zone_hits = _zone_hits(settings, job, tracks, True)
    failures, failure_counts = failure_records(
        combined_errors,
        truths,
        detection_times=detection_times or [],
        track_times=[(item.track_id, item.timestamp_sec) for item in tracks],
        zone_hits=zone_hits,
        camera_motion=camera_motion,
    )
    report = EvaluationReport(
        id=str(uuid4()),
        dataset_id=dataset.id,
        video_id=video.video_id,
        analysis_id=job.id,
        upload_id=job.upload_id,
        fingerprint=fingerprint,
        dataset_split=dataset.split,
        annotation_revisions=revisions,
        detector_weights=job.weights,
        detector_version="yolo11n",
        tracker=job.tracker,
        tracker_configuration={
            "frameStride": job.frame_stride,
            "outputStride": job.output_stride,
            "trackBuffer": job.track_buffer,
            "confidence": job.confidence,
        },
        classifier_version=classifier_version,
        classification_thresholds=thresholds,
        protocol_version=PROTOCOL_VERSION,
        evaluated_at=_now(),
        metric_definitions=list(METRIC_DEFINITIONS),
        label_count=len(annotations),
        prediction_count=len(predictions),
        class_distribution=_distribution(annotations),
        confirmed=confirmed,
        provisional=provisional,
        combined=combined,
        fragmentation=fragmentation([(item.track_id, item.timestamp_sec) for item in tracks]),
        camera=camera,
        errors=combined_errors[:40],
        failures=failures[:200],
        failure_counts=failure_counts,
        accuracy_established=accuracy_gate(truths, dataset.split) and real_video,
        limitation=LIMITATION if annotations else "No independent labels are stored for this video. Accuracy is not established.",
    )
    _write_json(_evaluation_file(settings, report.id), report)
    return report


def get_evaluation(settings: Settings, evaluation_id: str) -> EvaluationReport:
    if not UUID_RE.fullmatch(evaluation_id):
        raise HTTPException(status_code=400, detail="Evaluation id must be a UUID")
    report = _read_model(_evaluation_file(settings, evaluation_id), EvaluationReport)
    if report is None:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    return report


def evaluation_text(settings: Settings, evaluation_id: str) -> str:
    return render_report_text(get_evaluation(settings, evaluation_id))


def annotation_queue(settings: Settings, dataset_id: str) -> AnnotationQueue:
    dataset = get_dataset(settings, dataset_id)
    annotations = _annotations(settings, dataset_id)
    items: list[QueueItem] = []
    labeled_sessions: set[str] = set()
    for video in dataset.videos:
        labels = [item for item in annotations if item.video_id == video.video_id]
        if not labels:
            reason = "No human activity labels yet. Predictions are hidden from this queue."
        elif video.annotation_status == "partial":
            reason = "Labels cover only part of the recording. The remaining time still needs a human label."
        else:
            reason = "Human labels are stored for this video."
            labeled_sessions.add(video.session_id)
        if labels and video.annotation_status != "partial":
            labeled_sessions.add(video.session_id)
        items.append(
            QueueItem(
                video_id=video.video_id,
                session_id=video.session_id,
                annotation_status=video.annotation_status,
                label_count=len(labels),
                pending_reason=reason,
            )
        )
    independent = [item for item in annotations if item.source == "human" and item.activity != "ambiguous"]
    milestone = dataset.split == "test" and len(independent) >= MINIMUM_INDEPENDENT_LABELS and len(labeled_sessions) >= 2
    return AnnotationQueue(
        dataset_id=dataset.id,
        items=items,
        labeled_videos=sum(1 for item in items if item.annotation_status == "labeled"),
        unlabeled_videos=sum(1 for item in items if item.annotation_status == "unlabeled"),
        independent_label_count=len(independent),
        session_count=len({video.session_id for video in dataset.videos}),
        milestone_met=milestone,
        class_distribution=_distribution(annotations),
    )


def compare_evaluations(settings: Settings, left_id: str, right_id: str) -> ExperimentComparison:
    left = get_evaluation(settings, left_id)
    right = get_evaluation(settings, right_id)
    support = {
        name: {"left": left.class_distribution.get(name, 0), "right": right.class_distribution.get(name, 0)}
        for name in ("parked", "taxiing", "takeoff", "landing", "unknown", "ambiguous")
    }
    return ExperimentComparison(
        left_id=left.id,
        right_id=right.id,
        same_protocol=left.protocol_version == right.protocol_version,
        same_classifier=left.classifier_version == right.classifier_version,
        same_thresholds=left.classification_thresholds == right.classification_thresholds,
        same_fingerprint=left.fingerprint == right.fingerprint,
        left_label_count=left.label_count,
        right_label_count=right.label_count,
        macro_f1=_delta(left.combined.macro_f1, right.combined.macro_f1),
        abstention_rate=_delta(left.combined.abstention_rate, right.combined.abstention_rate),
        per_class_support=support,
        note=(
            "Comparison reads stored reports. It does not change classifier thresholds and does not "
            "turn a small labeled set into a statistical claim."
        ),
    )


def assert_annotation_rules(existing: list[AnnotationRecord], body: AnnotationInput | AnnotationRecord) -> None:
    if body.activity == "ambiguous" and (not body.transition_reviewed or len(body.notes.strip()) < 8):
        raise HTTPException(status_code=422, detail="Ambiguous labels need a reviewed note before they can be stored")
    identity = body.track_id or body.aircraft_identity
    if identity is None or body.transition_reviewed:
        return
    for item in existing:
        item_identity = item.track_id or item.aircraft_identity
        if item.video_id != body.video_id or item_identity != identity or item.activity == body.activity:
            continue
        gap = body.start_timestamp_sec - item.end_timestamp_sec
        overlaps = not (body.end_timestamp_sec <= item.start_timestamp_sec or body.start_timestamp_sec >= item.end_timestamp_sec)
        if overlaps or 0 <= gap <= 1:
            raise HTTPException(status_code=422, detail="A change of activity needs transition review")


def camera_for_job(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation]) -> CameraDiagnostic:
    return diagnose_upload(
        settings,
        job.upload_id,
        tracks,
        analysis_id=job.id,
        frame_width=job.frame_width or 0,
        frame_height=job.frame_height or 0,
    )


def _reject_split_leak(settings: Settings, record: DatasetRecord, body: DatasetVideoInput) -> None:
    if record.split == "unassigned":
        return
    for other in list_datasets(settings).datasets:
        if other.id == record.id or other.split in {record.split, "unassigned"}:
            continue
        for video in other.videos:
            same_session = video.session_id == body.session_id
            same_upload = body.upload_id is not None and video.upload_id == body.upload_id
            same_source = body.source_url is not None and video.source_url == body.source_url
            if same_session or same_upload or same_source:
                raise HTTPException(
                    status_code=409,
                    detail="That recording session, upload, or source already belongs to another split",
                )


def _refresh_status(settings: Settings, record: DatasetRecord, video_id: str) -> None:
    labels = [item for item in _annotations(settings, record.id) if item.video_id == video_id]
    video = next(item for item in record.videos if item.video_id == video_id)
    covered = sum(item.end_timestamp_sec - item.start_timestamp_sec for item in labels)
    if not labels:
        status = "unlabeled"
    elif video.duration_sec is not None and covered + 0.05 < video.duration_sec:
        status = "partial"
    else:
        status = "labeled"
    videos = [
        video.model_copy(update={"annotation_status": status}) if video.video_id == video_id else video
        for video in record.videos
    ]
    _write_json(_dataset_file(settings, record.id), record.model_copy(update={"videos": videos, "updated_at": _now()}))


def _distribution(annotations: list[AnnotationRecord]) -> dict[str, int]:
    counts = {name: 0 for name in ("parked", "taxiing", "takeoff", "landing", "unknown", "ambiguous")}
    for item in annotations:
        counts[item.activity] = counts.get(item.activity, 0) + 1
    return counts


def _annotations(settings: Settings, dataset_id: str) -> list[AnnotationRecord]:
    path = _annotation_file(settings, dataset_id)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise HTTPException(status_code=422, detail="Annotation file is unreadable") from None
    items = payload.get("annotations", [])
    try:
        return [AnnotationRecord.model_validate(item) for item in items]
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Annotation file is unreadable") from exc


def _write_annotations(settings: Settings, dataset_id: str, annotations: list[AnnotationRecord]) -> None:
    path = _annotation_file(settings, dataset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    body = {
        "datasetId": dataset_id,
        "source": "human",
        "annotations": [json.loads(item.model_dump_json(by_alias=True)) for item in annotations],
    }
    temporary.write_text(json.dumps(body), encoding="utf-8")
    temporary.replace(path)


def _dataset_id(value: str) -> None:
    if not DATASET_RE.fullmatch(value):
        raise HTTPException(status_code=400, detail="Dataset id must be a lowercase slug")


def _dataset_file(settings: Settings, dataset_id: str):
    _dataset_id(dataset_id)
    return _contained(settings.dataset_path, f"{dataset_id}.json")


def _annotation_file(settings: Settings, dataset_id: str):
    _dataset_id(dataset_id)
    return _contained(settings.annotation_path, f"{dataset_id}.json")


def _evaluation_file(settings: Settings, evaluation_id: str):
    if not UUID_RE.fullmatch(evaluation_id):
        raise HTTPException(status_code=400, detail="Evaluation id must be a UUID")
    return _contained(settings.evaluation_path, f"{evaluation_id}.json")


def _contained(root, name: str):
    base = root.resolve()
    path = (base / name).resolve()
    if path.parent != base:
        raise HTTPException(status_code=400, detail="Invalid storage path")
    return path


def _write_json(path, model) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(model.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)


def _read_model(path, model_type):
    if not path.is_file():
        return None
    try:
        return model_type.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError):
        return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _delta(left: float | None, right: float | None) -> MetricDelta:
    if left is None or right is None:
        return MetricDelta(left=left, right=right, delta=None)
    return MetricDelta(left=left, right=right, delta=right - left)


def _zone_hits(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation], needed: bool):
    if not needed or not job.frame_width or not job.frame_height:
        return None
    from app.services.zones import spatial_for_job

    try:
        config, result = spatial_for_job(settings, job, tracks)
    except HTTPException:
        return None
    if not config.zones:
        return None
    return [(item.track_id, item.timestamp_sec, item.zone_id) for item in result.associations]
