"""Read and write aircraft boxes for the annotation studio.

Boxes live in the Sprint 3.1 YOLO label files. Review flags live on the same
sample manifest. Activity interval annotations are not read or written.
Detector suggestions are returned to the caller and are not stored.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.config import Settings
from app.schemas.detection_dataset import (
    LABEL_BOUNDARY,
    DetectionDatasetError,
    DetectionManifest,
    DetectionSample,
    LabelWrite,
    ReviewWrite,
    StudioBox,
    StudioDatasetDetail,
    StudioDatasetList,
    StudioDatasetCard,
    StudioProgress,
    StudioSample,
    StudioSampleDetail,
    StudioStatus,
    SuggestionBox,
    PrelabelResult,
    SuggestionResult,
    ValidationReport,
)
from app.services.datasets import DATASET_RE
from app.services.detection_dataset import (
    MANIFEST_NAME,
    RECORD_NAME,
    _load_pair,
    _write_model,
    validate_dataset,
)
from app.services.detection_labels import YoloBox, parse_yolo_label

SAMPLE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
IMAGE_SUFFIX = ".jpg"
LABEL_SUFFIX = ".txt"


def list_studio_datasets(settings: Settings) -> StudioDatasetList:
    root = settings.detection_dataset_path
    cards: list[StudioDatasetCard] = []
    if not root.is_dir():
        return StudioDatasetList(datasets=[])
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not DATASET_RE.fullmatch(path.name) or not (path / RECORD_NAME).is_file():
            continue
        try:
            detail = studio_dataset(settings, path.name)
        except DetectionDatasetError:
            continue
        cards.append(StudioDatasetCard(id=detail.id, name=detail.name, progress=detail.progress))
    return StudioDatasetList(datasets=cards)


def studio_dataset(settings: Settings, dataset_id: str) -> StudioDatasetDetail:
    record, manifest, directory = _open(settings, dataset_id)
    samples = [_summary(dataset_id, sample, directory) for sample in manifest.samples]
    return StudioDatasetDetail(
        id=record.id,
        name=record.name,
        label_boundary=LABEL_BOUNDARY,
        progress=_progress(samples),
        samples=samples,
        training_use=record.training_use,
        redistribution=record.redistribution,
        usage_terms=record.usage_terms,
    )


def studio_progress(settings: Settings, dataset_id: str) -> StudioProgress:
    return studio_dataset(settings, dataset_id).progress


def studio_sample(settings: Settings, dataset_id: str, sample_id: str) -> StudioSampleDetail:
    _manifest_sample(settings, dataset_id, sample_id)
    _, _, directory = _open(settings, dataset_id)
    sample = _find(_open(settings, dataset_id)[1], sample_id)
    return _detail(dataset_id, sample, directory)


def sample_semantic_mask(settings: Settings, dataset_id: str, sample_id: str) -> bytes:
    record, _sample, path = _mask_file(settings, dataset_id, sample_id)
    from app.services.avss_import import read_mask, render_semantic_png

    if record.avss_mask is None:
        raise DetectionDatasetError("This detection dataset has no AVSS class mapping.", 404)
    return render_semantic_png(read_mask(path))


def sample_airplane_mask(settings: Settings, dataset_id: str, sample_id: str) -> bytes:
    record, _sample, path = _mask_file(settings, dataset_id, sample_id)
    from app.services.avss_import import read_mask, render_airplane_png

    if record.avss_mask is None:
        raise DetectionDatasetError("This detection dataset has no AVSS class mapping.", 404)
    return render_airplane_png(read_mask(path), record.avss_mask)


def _mask_file(settings: Settings, dataset_id: str, sample_id: str):
    record, manifest, directory = _open(settings, dataset_id)
    sample = _find(manifest, sample_id)
    if not sample.mask_image:
        raise DetectionDatasetError(f"Sample {sample_id} has no semantic mask.", 404)
    path = _contained(directory, "masks", sample_id, ".png")
    if not path.is_file():
        raise DetectionDatasetError(f"masks/{sample_id}.png is missing from the detection dataset.", 404)
    return record, sample, path


def sample_image_path(settings: Settings, dataset_id: str, sample_id: str) -> Path:
    _, manifest, directory = _open(settings, dataset_id)
    _find(manifest, sample_id)
    path = _contained(directory, "images", sample_id, IMAGE_SUFFIX)
    if not path.is_file():
        raise DetectionDatasetError(f"images/{sample_id}.jpg is missing from the detection dataset.", 404)
    return path


def save_boxes(settings: Settings, dataset_id: str, sample_id: str, body: LabelWrite) -> StudioSampleDetail:
    if not body.boxes:
        raise DetectionDatasetError(
            "Save stores aircraft boxes. Use verified empty for a frame with no aircraft.",
            422,
        )
    label_name = f"labels/{sample_id}{LABEL_SUFFIX}"
    lines = [f"0 {box.cx:.6f} {box.cy:.6f} {box.width:.6f} {box.height:.6f}" for box in body.boxes]
    text = "\n".join(lines) + "\n"
    parsed, errors = parse_yolo_label(text, label_name)
    if errors:
        raise DetectionDatasetError(errors[0], 422)
    return _store_label(
        settings,
        dataset_id,
        sample_id,
        body.expected_revision,
        text,
        parsed,
        review_state="none",
        label_status="positive",
        metadata=[(box.occlusion, box.difficult) for box in body.boxes],
    )


def mark_verified_empty(settings: Settings, dataset_id: str, sample_id: str, body: ReviewWrite) -> StudioSampleDetail:
    return _store_label(
        settings,
        dataset_id,
        sample_id,
        body.expected_revision,
        "",
        [],
        review_state="verified-empty",
        label_status="negative",
        metadata=[],
    )


def approve_evaluation(settings: Settings, dataset_id: str, sample_id: str, body: ReviewWrite) -> StudioSampleDetail:
    """Mark a saved human label as approved for scoring. Detector suggestions cannot be approved."""
    _, manifest, directory = _open(settings, dataset_id)
    sample = _find(manifest, sample_id)
    _check_revision(sample, body.expected_revision)
    boxes, errors, exists = _boxes(directory, sample_id)
    status = _status(sample.review_state, boxes, errors, exists)
    if sample.label_origin != "human" or status not in {"labeled", "verified-empty"}:
        raise DetectionDatasetError(
            "Approve only a saved human label or a verified empty frame. Detector suggestions are not ground truth.",
            422,
        )
    updated = sample.model_copy(
        update={"evaluation_approved": True, "label_revision": sample.label_revision + 1}
    )
    _replace_sample(directory, manifest, updated)
    return _detail(dataset_id, updated, directory)


def mark_needs_review(settings: Settings, dataset_id: str, sample_id: str, body: ReviewWrite) -> StudioSampleDetail:
    _, manifest, directory = _open(settings, dataset_id)
    sample = _find(manifest, sample_id)
    _check_revision(sample, body.expected_revision)
    updated = sample.model_copy(
        update={
            "review_state": "needs-review",
            "label_revision": sample.label_revision + 1,
            "evaluation_approved": False,
        }
    )
    _replace_sample(directory, manifest, updated)
    return _detail(dataset_id, updated, directory)


def suggest_aircraft_boxes(settings: Settings, dataset_id: str, sample_id: str) -> SuggestionResult:
    """Run YOLO11n on one frame. The label file and manifest are left unchanged."""
    detail = studio_sample(settings, dataset_id, sample_id)
    path = sample_image_path(settings, dataset_id, sample_id)
    import cv2

    frame = cv2.imread(str(path))
    if frame is None:
        raise DetectionDatasetError(f"OpenCV could not read images/{sample_id}.jpg. No labels were written.", 422)
    from app.services.detector import YoloAircraftDetector

    detector = YoloAircraftDetector(
        weights=settings.yolo_weights,
        device=settings.yolo_device,
        confidence=settings.yolo_confidence,
        iou=settings.yolo_iou,
        image_size=settings.yolo_image_size,
        class_names=settings.class_name_list,
        models_dir=settings.models_path,
        categories=["aircraft"],
    )
    try:
        detections = detector.detect(frame, detail.frame_index, detail.timestamp_sec)
    except Exception as exc:
        raise DetectionDatasetError(
            f"YOLO11n could not suggest boxes. No labels were written. {exc}",
            503,
        ) from exc
    height, width = frame.shape[:2]
    boxes: list[SuggestionBox] = []
    for item in detections:
        converted = _from_pixels(item.bbox.x1, item.bbox.y1, item.bbox.x2, item.bbox.y2, width, height)
        if converted is None:
            continue
        boxes.append(
            SuggestionBox(
                cx=converted.cx,
                cy=converted.cy,
                width=converted.width,
                height=converted.height,
                confidence=item.confidence,
            )
        )
    return SuggestionResult(sample_id=sample_id, weights=settings.yolo_weights, boxes=boxes)


def prelabel_recall(settings: Settings, dataset_id: str) -> PrelabelResult:
    """Write YOLO11m full-frame boxes as unverified review labels.

    Operator-saved and approved frames are not replaced. A frame with no
    prediction stays unlabeled instead of becoming a verified empty.
    """
    from app.services.detection_quality import RECALL_DATASET_ID

    if dataset_id != RECALL_DATASET_ID:
        raise DetectionDatasetError("Prelabel is only available for the airport recall evaluation set.", 422)
    _, manifest, directory = _open(settings, dataset_id)
    import cv2

    from app.services.detector import YoloAircraftDetector

    weights = settings.airportvision_detection_model
    image_size = settings.airportvision_detection_imgsz
    detector = YoloAircraftDetector(
        weights=weights,
        device=settings.pipeline_device(),
        confidence=settings.airportvision_detection_conf,
        iou=settings.airportvision_detection_iou,
        image_size=image_size,
        class_names=settings.class_name_list,
        models_dir=settings.models_path,
        categories=["aircraft"],
        tiling="off",
        max_det=settings.airportvision_detection_max_det,
        use_amp=bool(settings.airportvision_use_amp and settings.pipeline_device() != "cpu"),
        tracking=False,
    )
    written = 0
    skipped = 0
    empty = 0
    for sample in manifest.samples:
        operator_saved = sample.label_origin == "human" and _boxes(directory, sample.sample_id)[2]
        if sample.evaluation_approved or operator_saved:
            skipped += 1
            continue
        path = sample_image_path(settings, dataset_id, sample.sample_id)
        frame = cv2.imread(str(path))
        if frame is None:
            raise DetectionDatasetError(f"OpenCV could not read {sample.image}. No further prelabels were written.", 422)
        try:
            detections = detector.detect(frame, sample.frame_index, sample.timestamp_sec)
        except Exception as exc:
            raise DetectionDatasetError(f"YOLO could not prelabel {sample.sample_id}. {exc}", 503) from exc
        height, width = frame.shape[:2]
        lines: list[str] = []
        for item in detections:
            converted = _from_pixels(item.bbox.x1, item.bbox.y1, item.bbox.x2, item.bbox.y2, width, height)
            if converted is None:
                continue
            lines.append(
                f"0 {converted.cx:.6f} {converted.cy:.6f} {converted.width:.6f} {converted.height:.6f}"
            )
        if not lines:
            empty += 1
            if sample.label_origin == "detector-prelabel":
                _clear_prelabel(directory, manifest, sample)
            continue
        text = "\n".join(lines) + "\n"
        _write_prelabel(directory, manifest, sample, text, len(lines))
        written += 1
    return PrelabelResult(
        dataset_id=dataset_id,
        weights=weights,
        image_size=image_size,
        written=written,
        skipped_operator=skipped,
        empty_predictions=empty,
    )


def _write_prelabel(
    directory: Path,
    manifest: DetectionManifest,
    sample: DetectionSample,
    text: str,
    box_count: int,
) -> None:
    label_path = _contained(directory, "labels", sample.sample_id, LABEL_SUFFIX)
    _write_text(label_path, text)
    updated = sample.model_copy(
        update={
            "label": f"labels/{sample.sample_id}{LABEL_SUFFIX}",
            "label_status": "positive",
            "review_state": "needs-review",
            "box_count": box_count,
            "label_revision": sample.label_revision + 1,
            "label_origin": "detector-prelabel",
            "review_reasons": ["unverified-prelabel"],
            "evaluation_approved": False,
        }
    )
    _replace_sample(directory, manifest, updated)
    manifest.samples = [updated if item.sample_id == sample.sample_id else item for item in manifest.samples]
    _remove_meta(directory, sample.sample_id)


def _clear_prelabel(directory: Path, manifest: DetectionManifest, sample: DetectionSample) -> None:
    label_path = _contained(directory, "labels", sample.sample_id, LABEL_SUFFIX)
    if label_path.is_file():
        label_path.unlink()
    updated = sample.model_copy(
        update={
            "label": None,
            "label_status": "unlabeled",
            "review_state": "none",
            "box_count": 0,
            "label_revision": sample.label_revision + 1,
            "label_origin": "human",
            "review_reasons": [],
            "evaluation_approved": False,
        }
    )
    _replace_sample(directory, manifest, updated)
    manifest.samples = [updated if item.sample_id == sample.sample_id else item for item in manifest.samples]
    _remove_meta(directory, sample.sample_id)


def run_studio_validation(settings: Settings, dataset_id: str) -> ValidationReport:
    try:
        return validate_dataset(settings, dataset_id)
    except DetectionDatasetError:
        raise
    except Exception as exc:
        raise DetectionDatasetError(str(exc), 422) from exc


def _store_label(
    settings: Settings,
    dataset_id: str,
    sample_id: str,
    expected_revision: int | None,
    text: str,
    boxes: list[YoloBox],
    *,
    review_state: str,
    label_status: str,
    metadata: list[tuple[str, bool]] | None = None,
) -> StudioSampleDetail:
    _, manifest, directory = _open(settings, dataset_id)
    sample = _find(manifest, sample_id)
    _check_revision(sample, expected_revision)
    label_path = _contained(directory, "labels", sample_id, LABEL_SUFFIX)
    _write_text(label_path, text)
    updated = sample.model_copy(
        update={
            "label": f"labels/{sample_id}{LABEL_SUFFIX}",
            "label_status": label_status,
            "review_state": review_state,
            "box_count": len(boxes),
            "label_revision": sample.label_revision + 1,
            "label_origin": "human",
            "review_reasons": [],
            "evaluation_approved": False,
        }
    )
    _replace_sample(directory, manifest, updated)
    if metadata is not None:
        _write_meta(directory, sample_id, metadata)
    return _detail(dataset_id, updated, directory)


def _open(settings: Settings, dataset_id: str):
    try:
        return _load_pair(settings, dataset_id)
    except DetectionDatasetError as exc:
        if "was not found" in exc.message:
            raise DetectionDatasetError(exc.message, 404) from exc
        raise


def _manifest_sample(settings: Settings, dataset_id: str, sample_id: str) -> DetectionSample:
    _, manifest, _directory = _open(settings, dataset_id)
    return _find(manifest, sample_id)


def _find(manifest: DetectionManifest, sample_id: str) -> DetectionSample:
    _require_sample_id(sample_id)
    found = next((item for item in manifest.samples if item.sample_id == sample_id), None)
    if found is None:
        raise DetectionDatasetError(f"Sample {sample_id} is not in this detection dataset.", 404)
    return found


def _summary(dataset_id: str, sample: DetectionSample, directory: Path) -> StudioSample:
    boxes, errors, exists = _boxes(directory, sample.sample_id)
    status = _status(sample.review_state, boxes, errors, exists)
    return StudioSample(
        sample_id=sample.sample_id,
        image_url=f"/api/detection-datasets/{dataset_id}/samples/{sample.sample_id}/image",
        width=sample.width,
        height=sample.height,
        frame_index=sample.frame_index,
        timestamp_sec=sample.timestamp_sec,
        frame_stride=sample.frame_stride,
        source_id=sample.source_id,
        video_id=sample.video_id,
        upload_id=sample.upload_id,
        session_id=sample.session_id,
        camera_group=sample.camera_group,
        provenance=sample.provenance,
        license=sample.license,
        source_url=sample.source_url,
        split=sample.split,
        review_state=sample.review_state,
        studio_status=status,
        box_count=0 if errors else len(boxes),
        label_revision=sample.label_revision,
        errors=errors,
        label_origin=sample.label_origin,
        review_reasons=list(sample.review_reasons),
        evaluation_approved=sample.evaluation_approved,
        sequence_id=sample.sequence_id,
        semantic_mask_url=(
            f"/api/detection-datasets/{dataset_id}/samples/{sample.sample_id}/semantic-mask"
            if sample.mask_image
            else None
        ),
        airplane_mask_url=(
            f"/api/detection-datasets/{dataset_id}/samples/{sample.sample_id}/airplane-mask"
            if sample.mask_image
            else None
        ),
    )


def _detail(dataset_id: str, sample: DetectionSample, directory: Path) -> StudioSampleDetail:
    summary = _summary(dataset_id, sample, directory)
    boxes, errors, _exists = _boxes(directory, sample.sample_id)
    meta = _read_meta(directory, sample.sample_id)
    stored = []
    if not errors:
        for index, box in enumerate(boxes):
            occlusion, difficult = meta[index] if index < len(meta) else ("none", False)
            stored.append(
                StudioBox(cx=box.cx, cy=box.cy, width=box.width, height=box.height, occlusion=occlusion, difficult=difficult)
            )
    return StudioSampleDetail(**summary.model_dump(), boxes=stored)


def _boxes(directory: Path, sample_id: str) -> tuple[list[YoloBox], list[str], bool]:
    path = _contained(directory, "labels", sample_id, LABEL_SUFFIX)
    label_name = f"labels/{sample_id}{LABEL_SUFFIX}"
    if not path.is_file():
        return [], [], False
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return [], [f"{label_name} is not UTF-8. Save the YOLO label as UTF-8 text."], True
    boxes, errors = parse_yolo_label(text, label_name)
    return boxes, errors, True


def _status(review_state: str, boxes: list[YoloBox], errors: list[str], label_exists: bool) -> StudioStatus:
    if errors:
        return "invalid"
    if review_state == "needs-review":
        return "needs-review"
    if boxes:
        return "labeled"
    if review_state == "verified-empty" or label_exists:
        return "verified-empty"
    return "unlabeled"


def _progress(samples: list[StudioSample]) -> StudioProgress:
    counts = {"unlabeled": 0, "labeled": 0, "verified-empty": 0, "needs-review": 0, "invalid": 0}
    for sample in samples:
        counts[sample.studio_status] += 1
    return StudioProgress(
        total=len(samples),
        unlabeled=counts["unlabeled"],
        labeled=counts["labeled"],
        verified_negative=counts["verified-empty"],
        needs_review=counts["needs-review"],
        invalid=counts["invalid"],
    )


def _check_revision(sample: DetectionSample, expected: int | None) -> None:
    if expected is None or expected == sample.label_revision:
        return
    raise DetectionDatasetError(
        f"Sample {sample.sample_id} changed since revision {expected}. Reload the frame before saving.",
        409,
    )


def _replace_sample(directory: Path, manifest: DetectionManifest, updated: DetectionSample) -> None:
    samples = [updated if item.sample_id == updated.sample_id else item for item in manifest.samples]
    _write_model(directory / MANIFEST_NAME, manifest.model_copy(update={"samples": samples}))


def _meta_path(directory: Path, sample_id: str) -> Path:
    return _contained(directory, "metadata", sample_id, ".json")


def _write_meta(directory: Path, sample_id: str, metadata: list[tuple[str, bool]]) -> None:
    path = _meta_path(directory, sample_id)
    if not metadata:
        if path.is_file():
            path.unlink()
        return
    payload = {
        "version": 1,
        "boxes": [{"occlusion": occlusion, "difficult": difficult} for occlusion, difficult in metadata],
    }
    _write_text(path, json.dumps(payload, indent=2) + "\n")


def _read_meta(directory: Path, sample_id: str) -> list[tuple[str, bool]]:
    path = _meta_path(directory, sample_id)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    rows: list[tuple[str, bool]] = []
    for item in payload.get("boxes") or []:
        if not isinstance(item, dict):
            continue
        occlusion = item.get("occlusion")
        if occlusion not in {"none", "partial", "heavy"}:
            occlusion = "none"
        rows.append((occlusion, bool(item.get("difficult"))))
    return rows


def _remove_meta(directory: Path, sample_id: str) -> None:
    path = _meta_path(directory, sample_id)
    if path.is_file():
        path.unlink()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _contained(directory: Path, folder: str, sample_id: str, suffix: str) -> Path:
    _require_sample_id(sample_id)
    root = (directory / folder).resolve()
    path = (root / f"{sample_id}{suffix}").resolve()
    if path.parent != root:
        raise DetectionDatasetError("Sample path escapes the dataset directory.", 400)
    return path


def _require_sample_id(sample_id: str) -> None:
    if not SAMPLE_RE.fullmatch(sample_id):
        raise DetectionDatasetError(
            "Sample id must use lowercase letters, numbers, and hyphens. Path separators are not allowed.",
            400,
        )


def _from_pixels(x1: float, y1: float, x2: float, y2: float, width: int, height: int) -> YoloBox | None:
    if width <= 0 or height <= 0:
        return None
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 0 or box_height <= 0:
        return None
    text = (
        f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
        f"{box_width / width:.6f} {box_height / height:.6f}"
    )
    parsed, errors = parse_yolo_label(text, "suggestion")
    if errors or not parsed:
        return None
    return parsed[0]
