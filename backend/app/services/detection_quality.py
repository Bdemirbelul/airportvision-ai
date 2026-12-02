"""A small aircraft-box benchmark. Empty boxes stay unreviewed until an operator saves them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

from app.config import Settings
from app.schemas.detection_quality import (
    FrameScore,
    QualityBox,
    QualityFrame,
    QualityFrameUpdate,
    QualityManifest,
    QualityScore,
)
# 24 frames from upload 2970e09d (1440x1080, 239 frames at 25 fps).
# Notes on frames 0, 60, 120, and 210 come from looking at those images.
# The other frames are spread across the clip and are not pre-labeled.
# Frames at or after index 180 are held out and are not used to choose a configuration.
RECALL_DATASET_ID = "airport-recall-eval"
AIRPORT_RECALL_FRAMES = (
    (0, "multiple-aircraft", "Start. Taxiway aircraft on the left and a partial aircraft at the right edge."),
    (10, "needs-operator-label", "Early clip. Category was not confirmed."),
    (20, "needs-operator-label", "Early clip. Category was not confirmed."),
    (30, "needs-operator-label", "Early clip. Category was not confirmed."),
    (40, "needs-operator-label", "Early clip. Category was not confirmed."),
    (50, "needs-operator-label", "Early clip. Category was not confirmed."),
    (60, "distant-aircraft", "Aircraft on the runway and one on the near taxiway."),
    (70, "needs-operator-label", "Middle of the first half. Category was not confirmed."),
    (80, "needs-operator-label", "Middle of the first half. Category was not confirmed."),
    (90, "needs-operator-label", "Middle of the clip. Category was not confirmed."),
    (100, "needs-operator-label", "Middle of the clip. Category was not confirmed."),
    (110, "needs-operator-label", "Middle of the clip. Category was not confirmed."),
    (120, "distant-aircraft", "The runway aircraft is farther along the runway."),
    (130, "needs-operator-label", "Later middle. Category was not confirmed."),
    (140, "needs-operator-label", "Later middle. Category was not confirmed."),
    (150, "needs-operator-label", "Later middle. Category was not confirmed."),
    (160, "needs-operator-label", "Later middle. Category was not confirmed."),
    (170, "needs-operator-label", "Later middle. Category was not confirmed."),
    (180, "needs-operator-label", "Held out. Near the end. Category was not confirmed."),
    (190, "needs-operator-label", "Held out. Near the end. Category was not confirmed."),
    (200, "needs-operator-label", "Held out. Near the end. Category was not confirmed."),
    (210, "occlusion", "Held out. Partial aircraft at the terminal edge and a small aircraft near the right horizon."),
    (220, "needs-operator-label", "Held out. End of the clip. Category was not confirmed."),
    (230, "needs-operator-label", "Held out. Last sampled frame. Category was not confirmed."),
)
HELD_OUT_FRAME = 180
FALLBACK_TILING_INTERVAL = 8
SMALL_SIDE_PX = 48
IOU_MIN = 0.5


def manifest_dir(settings: Settings) -> Path:
    path = settings.evaluation_path / "detection-quality"
    path.mkdir(parents=True, exist_ok=True)
    return path


def create_manifest(settings: Settings, upload_id: str) -> QualityManifest:
    video = settings.upload_path / f"{upload_id}.mp4"
    if not video.is_file():
        raise HTTPException(status_code=404, detail="Upload not found")
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=422, detail="OpenCV could not read this upload.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    if width <= 0 or height <= 0 or frame_count <= 0:
        capture.release()
        raise HTTPException(status_code=422, detail="The upload has no readable frames.")
    choices = _choices(width, height, frame_count)
    manifest_id = str(uuid4())
    directory = manifest_dir(settings) / manifest_id
    directory.mkdir(parents=True, exist_ok=True)
    frames: list[QualityFrame] = []
    for index, reason, note in choices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        if not ok:
            continue
        relative = f"{index}.jpg"
        cv2.imwrite(str(directory / relative), image)
        frames.append(
            QualityFrame(
                frame_index=index,
                timestamp_sec=index / fps if fps > 0 else 0.0,
                reason=reason,  # type: ignore[arg-type]
                note=note,
                reviewed=False,
                boxes=[],
                image=relative,
            )
        )
    capture.release()
    if not frames:
        raise HTTPException(status_code=422, detail="No benchmark frames could be read.")
    manifest = QualityManifest(
        id=manifest_id,
        upload_id=upload_id,
        video_sha256=_sha(video),
        width=width,
        height=height,
        frame_count=frame_count,
        status="unreviewed",
        frames=frames,
        note=(
            "Boxes start empty. An operator must draw aircraft and mark each frame reviewed. "
            "Detector output is not copied in and is not ground truth."
        ),
    )
    _write(settings, manifest)
    return manifest


def get_manifest(settings: Settings, manifest_id: str) -> QualityManifest:
    path = manifest_dir(settings) / f"{manifest_id}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Detection benchmark not found")
    return QualityManifest.model_validate_json(path.read_text(encoding="utf-8"))


def frame_image(settings: Settings, manifest_id: str, frame_index: int) -> Path:
    manifest = get_manifest(settings, manifest_id)
    frame = next((item for item in manifest.frames if item.frame_index == frame_index), None)
    if frame is None or not frame.image:
        raise HTTPException(status_code=404, detail="Benchmark frame not found")
    path = manifest_dir(settings) / manifest_id / frame.image
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Benchmark frame image is missing")
    return path


def update_frame(settings: Settings, manifest_id: str, frame_index: int, body: QualityFrameUpdate) -> QualityManifest:
    manifest = get_manifest(settings, manifest_id)
    found = False
    frames: list[QualityFrame] = []
    for frame in manifest.frames:
        if frame.frame_index != frame_index:
            frames.append(frame)
            continue
        found = True
        frames.append(frame.model_copy(update={"boxes": body.boxes, "reviewed": body.reviewed}))
    if not found:
        raise HTTPException(status_code=404, detail="Benchmark frame not found")
    status = "reviewed" if frames and all(frame.reviewed for frame in frames) else "unreviewed"
    updated = manifest.model_copy(update={"frames": frames, "status": status})
    _write(settings, updated)
    return updated


def score_manifest(
    manifest: QualityManifest,
    predictions: dict[int, list[QualityBox]],
) -> QualityScore:
    if manifest.status != "reviewed" or any(not frame.reviewed for frame in manifest.frames):
        return QualityScore(
            manifest_id=manifest.id,
            status="unverified",
            reason="Ground truth has not been reviewed. Accuracy is not reported.",
        )
    frame_scores: list[FrameScore] = []
    true_positives = false_positives = missed = 0
    small_truth = small_hits = 0
    for frame in manifest.frames:
        predicted = predictions.get(frame.frame_index, [])
        tp, fp, fn, small_tp, small_count = _match(frame.boxes, predicted)
        true_positives += tp
        false_positives += fp
        missed += fn
        small_truth += small_count
        small_hits += small_tp
        frame_scores.append(
            FrameScore(
                frame_index=frame.frame_index,
                truth=len(frame.boxes),
                predicted=len(predicted),
                true_positives=tp,
                false_positives=fp,
                missed=fn,
            )
        )
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else None
    recall = true_positives / (true_positives + missed) if true_positives + missed else None
    f1 = None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    small_recall = small_hits / small_truth if small_truth else None
    return QualityScore(
        manifest_id=manifest.id,
        status="scored",
        reason="Scored against operator-reviewed boxes at IoU 0.5. This is not an identity-switch metric.",
        precision=precision,
        recall=recall,
        f1=f1,
        false_positives=false_positives,
        missed=missed,
        small_aircraft_recall=small_recall,
        frames=frame_scores,
    )


def _choices(width: int, height: int, frame_count: int) -> list[tuple[int, str, str]]:
    if width == 1440 and height == 1080 and frame_count >= 231:
        return [(index, reason, note) for index, reason, note in AIRPORT_RECALL_FRAMES if index < frame_count]
    step = max(1, frame_count // 4)
    return [
        (
            min(frame_count - 1, step * offset),
            "needs-operator-label",
            "Evenly spaced frame. The aircraft category was not confirmed visually.",
        )
        for offset in range(4)
    ]


def _match(truth: list[QualityBox], predicted: list[QualityBox]) -> tuple[int, int, int, int, int]:
    candidates: list[tuple[float, int, int]] = []
    for truth_index, truth_box in enumerate(truth):
        for pred_index, pred_box in enumerate(predicted):
            overlap = _iou(truth_box, pred_box)
            if overlap >= IOU_MIN:
                candidates.append((overlap, truth_index, pred_index))
    candidates.sort(reverse=True)
    used_truth: set[int] = set()
    used_pred: set[int] = set()
    for _overlap, truth_index, pred_index in candidates:
        if truth_index in used_truth or pred_index in used_pred:
            continue
        used_truth.add(truth_index)
        used_pred.add(pred_index)
    small = [index for index, box in enumerate(truth) if min(box.x2 - box.x1, box.y2 - box.y1) < SMALL_SIDE_PX]
    return (
        len(used_truth),
        len(predicted) - len(used_pred),
        len(truth) - len(used_truth),
        sum(1 for index in small if index in used_truth),
        len(small),
    )


def _iou(left: QualityBox, right: QualityBox) -> float:
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    area_left = max(0.0, left.x2 - left.x1) * max(0.0, left.y2 - left.y1)
    area_right = max(0.0, right.x2 - right.x1) * max(0.0, right.y2 - right.y1)
    union = area_left + area_right - intersection
    return intersection / union if union > 0 else 0.0


def _write(settings: Settings, manifest: QualityManifest) -> None:
    path = manifest_dir(settings) / f"{manifest.id}.json"
    path.write_text(manifest.model_dump_json(by_alias=True, indent=2), encoding="utf-8")


def build_recall_dataset(settings: Settings, upload_id: str) -> str:
    """Write unlabeled JPEGs for Dataset Studio. No label file is created."""
    from datetime import datetime, timezone

    from app.schemas.detection_dataset import (
        LABEL_BOUNDARY,
        DetectionDatasetRecord,
        DetectionManifest,
        DetectionSample,
        DetectionSource,
    )
    from app.services.detection_dataset import MANIFEST_NAME, RECORD_NAME, _dataset_directory, _write_model

    directory = _dataset_directory(settings, RECALL_DATASET_ID)
    if (directory / RECORD_NAME).is_file():
        return RECALL_DATASET_ID
    video = settings.upload_path / f"{upload_id}.mp4"
    if not video.is_file():
        raise HTTPException(status_code=404, detail="Upload not found")
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=422, detail="OpenCV could not read this upload.")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    choices = _choices(width, height, frame_count)
    if width != 1440 or height != 1080 or frame_count < 231:
        capture.release()
        raise HTTPException(
            status_code=422,
            detail="The recall set is defined for the 1440×1080 airport upload with at least 231 frames.",
        )
    images = directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    samples: list[DetectionSample] = []
    for index, reason, note in choices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = capture.read()
        if not ok:
            continue
        sample_id = f"f{index:04d}"
        destination = images / f"{sample_id}.jpg"
        cv2.imwrite(str(destination), image)
        role = "test" if index >= HELD_OUT_FRAME else "val"
        group = "recall-held-out" if role == "test" else "recall-validation"
        samples.append(
            DetectionSample(
                sample_id=sample_id,
                image=f"images/{sample_id}.jpg",
                source_id="airport-upload",
                camera_group=group,
                upload_id=upload_id,
                session_id="airport-recall",
                frame_index=index,
                timestamp_sec=index / fps if fps > 0 else 0.0,
                frame_stride=1,
                width=width,
                height=height,
                sha256=_sha(destination),
                split=role,  # type: ignore[arg-type]
                provenance=f"{reason}. {note} Boxes are empty until an operator draws and approves them.",
                license="local-upload",
                evaluation_approved=False,
            )
        )
    capture.release()
    if len(samples) < 20:
        raise HTTPException(status_code=422, detail="Fewer than 20 recall frames could be read.")
    stamp = datetime.now(timezone.utc).isoformat()
    record = DetectionDatasetRecord(
        id=RECALL_DATASET_ID,
        name="Airport recall evaluation",
        created_at=stamp,
        updated_at=stamp,
        group_splits={"recall-validation": "val", "recall-held-out": "test"},
        sources=[
            DetectionSource(
                source_id="airport-upload",
                upload_id=upload_id,
                session_id="airport-recall",
                camera_group="recall-validation",
                provenance="Local airport upload. Detector predictions are not labels.",
                license="local-upload",
                frame_stride=1,
                frames_extracted=len(samples),
                stored_name=video.name,
            )
        ],
        label_boundary=LABEL_BOUNDARY,
        usage_terms=(
            "Validation frames may be scored after approval. Held-out frames are not used to choose a configuration. "
            "Global contrast on this clip is about 35, so no frame was marked fog from a contrast threshold."
        ),
    )
    manifest = DetectionManifest(dataset_id=RECALL_DATASET_ID, samples=samples)
    _write_model(directory / RECORD_NAME, record)
    _write_model(directory / MANIFEST_NAME, manifest)
    return RECALL_DATASET_ID


def validation_readiness(settings: Settings) -> dict[str, int | str]:
    """Count approved validation frames. Held-out frames are reported and not required."""
    try:
        from app.services.detection_dataset import _load_pair

        _record, manifest, _directory = _load_pair(settings, RECALL_DATASET_ID)
    except Exception:
        return {"status": "missing", "validationFrames": 0, "approvedValidation": 0, "heldOutFrames": 0}
    validation = [sample for sample in manifest.samples if sample.split == "val"]
    held = [sample for sample in manifest.samples if sample.split == "test"]
    approved = [sample for sample in validation if sample.evaluation_approved]
    return {
        "status": "ready" if validation and len(approved) == len(validation) else "unreviewed",
        "validationFrames": len(validation),
        "approvedValidation": len(approved),
        "heldOutFrames": len(held),
    }


def select_pipeline_tiling(settings: Settings) -> tuple[str, int]:
    """Return the automatic tiling policy and interval.

    A verified validation file may select full-frame or scheduled interval 4 or 8.
    Anything else, including a file that mentions held-out scores, leaves the
    configured policy in place. The configured default is full-frame.
    """
    policy = settings.effective_tiling
    interval = int(settings.airportvision_tiling_interval)
    path = settings.evaluation_path / "recall-strategy-selection.json"
    if not path.is_file():
        return policy, interval
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return policy, interval
    if payload.get("accuracyStatus") != "verified" or payload.get("tunedOn") != "validation":
        return policy, interval
    chosen = payload.get("selectedTiling")
    if chosen == "off":
        return "off", interval
    chosen_interval = payload.get("selectedInterval")
    if chosen == "scheduled" and chosen_interval in {4, FALLBACK_TILING_INTERVAL}:
        return "scheduled", int(chosen_interval)
    return policy, interval


def select_pipeline_interval(settings: Settings) -> int:
    """Interval used when tiling is enabled. Unverified files do not change it."""
    _policy, interval = select_pipeline_tiling(settings)
    return interval


def choose_from_validation(candidates: list[dict[str, object]]) -> dict[str, object]:
    """Pick a candidate from validation recall, small-aircraft recall, gaps, then speed.

    A testRecall field is ignored. Call this only with approved validation scores.
    """
    if not candidates:
        raise ValueError("Validation candidates are required.")

    def sort_key(item: dict[str, object]) -> tuple[float, float, int, float]:
        return (
            float(item["recall"]),  # type: ignore[arg-type]
            float(item["smallAircraftRecall"]),  # type: ignore[arg-type]
            -int(item["gapFrames"]),  # type: ignore[arg-type]
            -float(item["seconds"]),  # type: ignore[arg-type]
        )

    return max(candidates, key=sort_key)


def performance_baseline() -> dict[str, object]:
    """Full-frame choice from the measured prefix. Metrics stay null until labels are approved."""
    evidence_path = Path(__file__).resolve().parents[2] / "docs" / "sprint-5-2-strategies.json"
    prefix: dict[str, object] = {}
    if evidence_path.is_file():
        try:
            stored = json.loads(evidence_path.read_text(encoding="utf-8"))
            prefix = stored.get("consecutivePrefixTracks") or {}
        except (OSError, json.JSONDecodeError):
            prefix = {}
    full = prefix.get("yolo11m-960-full") or {}
    every_eight = prefix.get("yolo11m-960-scheduled-8") or {}
    every_four = prefix.get("yolo11m-960-scheduled-4") or {}

    def gaps(arm: object) -> int | None:
        if not isinstance(arm, dict):
            return None
        track_gaps = arm.get("trackGaps")
        if not isinstance(track_gaps, dict):
            return None
        value = track_gaps.get("gapFramesInsideSpans")
        return int(value) if isinstance(value, int) else None

    return {
        "model": "yolo11m.pt",
        "imageSize": 960,
        "confidence": 0.20,
        "iou": 0.50,
        "selectedTiling": "off",
        "selectedInterval": None,
        "accuracyStatus": "unverified",
        "tunedOn": None,
        "validationMetrics": None,
        "heldOutMetrics": None,
        "reason": (
            "Full-frame YOLO11m 960 is the performance baseline because the warm 30-frame prefix "
            f"took {full.get('seconds', 'unmeasured')} seconds with {gaps(full)} internal track gaps. "
            f"Scheduled interval 8 took {every_eight.get('seconds', 'unmeasured')} seconds with {gaps(every_eight)} gaps, "
            f"and interval 4 took {every_four.get('seconds', 'unmeasured')} seconds with {gaps(every_four)} gaps. "
            "Box counts are not precision or recall. Held-out frames were not scored."
        ),
        "evidence": {
            "fullFrameSeconds": full.get("seconds"),
            "fullFrameGaps": gaps(full),
            "interval8Seconds": every_eight.get("seconds"),
            "interval8Gaps": gaps(every_eight),
            "interval4Seconds": every_four.get("seconds"),
            "interval4Gaps": gaps(every_four),
        },
    }


def _prelabel_counts(settings: Settings) -> dict[str, int] | None:
    try:
        from app.services.detection_dataset import _load_pair

        _record, manifest, _directory = _load_pair(settings, RECALL_DATASET_ID)
    except Exception:
        return None
    return {
        "frames": len(manifest.samples),
        "unverifiedPrelabels": sum(1 for sample in manifest.samples if sample.label_origin == "detector-prelabel"),
        "approvedFrames": sum(1 for sample in manifest.samples if sample.evaluation_approved),
    }


def write_selection_report(settings: Settings) -> dict[str, object]:
    """Record the current choice. Approved validation labels are required before metrics."""
    readiness = validation_readiness(settings)
    report = performance_baseline()
    report["readiness"] = readiness
    report["prelabels"] = _prelabel_counts(settings)
    if readiness["status"] == "ready":
        report["reason"] = (
            "Validation frames are approved. Benchmark them before treating any strategy as more accurate. "
            "Held-out frames are still not used to choose the configuration."
        )
    path = settings.evaluation_path / "recall-strategy-selection.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    docs = Path(__file__).resolve().parents[2] / "docs" / "sprint-5-3-selection.json"
    docs.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def recommended_tiling(settings: Settings) -> dict[str, int | str | bool | None]:
    """Report the configured policy. Unverified accuracy does not override it."""
    policy, interval = select_pipeline_tiling(settings)
    readiness = validation_readiness(settings)
    baseline = performance_baseline()
    return {
        "policy": policy,
        "interval": interval,
        "tileBatch": False,
        "accuracyStatus": "unverified" if readiness["status"] != "ready" else "pending-benchmark",
        "reason": str(baseline["reason"]),
    }


def summarize_track_gaps(frame_indexes_by_track: dict[str, list[int]]) -> dict[str, int | str | None]:
    """Count holes inside each track span. This is not an identity-switch score."""
    if not frame_indexes_by_track:
        return {
            "trackCount": 0,
            "gapFramesInsideSpans": 0,
            "tracksStartingAfterFrameZero": 0,
            "medianSpanFrames": None,
            "note": "No tracks. Gaps are not identity switches.",
        }
    gaps = 0
    late = 0
    spans: list[int] = []
    for indexes in frame_indexes_by_track.values():
        ordered = sorted(set(indexes))
        spans.append(ordered[-1] - ordered[0] + 1)
        gaps += spans[-1] - len(ordered)
        if ordered[0] > 0:
            late += 1
    ordered_spans = sorted(spans)
    middle = ordered_spans[len(ordered_spans) // 2]
    return {
        "trackCount": len(frame_indexes_by_track),
        "gapFramesInsideSpans": gaps,
        "tracksStartingAfterFrameZero": late,
        "medianSpanFrames": middle,
        "note": "Missing frames inside a track span are gaps. They are not identity switches.",
    }


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
