"""Camera-to-reference homography. Estimation never verifies itself."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from uuid import uuid4

import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError

from app.config import Settings
from app.schemas.analysis import AnalysisJob, TrackObservation
from app.schemas.homography import (
    AnalysisConfiguration,
    CorrespondenceRecord,
    EligibilityInput,
    EligibilityOverride,
    HomographyDiagnostics,
    HomographyInput,
    HomographySession,
    HomographySettings,
    InvalidateInput,
    PlanePoint,
    PointResidual,
    ProjectedObservation,
    ProjectedTrackList,
    ProjectionStatusReport,
)
from app.schemas.zones import NormPoint
from app.services.geometry import orient
from app.services.reference_maps import get_map
from app.services.uploads import UUID_RE

POINT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MIN_FIT = 4
MIN_AREA = 0.01
DISTINCT_EPS = 1e-3
INDEPENDENT_EPS = 0.02
MAX_CONDITION = 1_000_000.0
SUPPORT_MARGIN_PX = 1.0
DISCLAIMER = (
    "A homography maps the camera image onto the reference image. "
    "It is applied only after explicit verification and only to observations "
    "with a manual ground-contact approval. It is not a geographic position."
)


@dataclass
class Pair:
    id: str
    image_x: float
    image_y: float
    map_x: float
    map_y: float
    role: str


@dataclass
class EstimateOutcome:
    state: str
    reason: str
    matrix: list[list[float]] | None
    inliers: list[tuple[float, float]]
    diagnostics: HomographyDiagnostics


def estimate_homography(
    pairs: list[Pair],
    *,
    camera_width: int,
    camera_height: int,
    map_width: int,
    map_height: int,
    ransac_reproj_threshold_px: float,
    max_validation_error_px: float,
    min_inlier_ratio: float,
    min_span: float,
) -> EstimateOutcome:
    fit = [pair for pair in pairs if pair.role == "fit"]
    validation = [pair for pair in pairs if pair.role == "validation"]
    if camera_width < 1 or camera_height < 1 or map_width < 1 or map_height < 1:
        return _rejected("insufficient_points", "Camera and reference dimensions must be positive.", fit, validation)
    invalid = [pair for pair in pairs if not _unit(pair)]
    if invalid:
        return _rejected("insufficient_points", "A correspondence is outside the normalized frame.", fit, validation)
    if len(fit) < MIN_FIT:
        return _rejected(
            "insufficient_points",
            f"{len(fit)} fit pair{'s' if len(fit) != 1 else ''} stored. At least 4 distinct pairs are required.",
            fit,
            validation,
        )
    if _duplicates(fit) or _nearly_collinear(fit, "image") or _nearly_collinear(fit, "map"):
        return _rejected(
            "insufficient_points",
            "Fit points are duplicate, collinear, or too close to one line to define a plane.",
            fit,
            validation,
        )
    src = _pixels(fit, camera_width, camera_height, "image")
    dst = _pixels(fit, map_width, map_height, "map")
    try:
        cv2.setRNGSeed(0)
        raw, mask = cv2.findHomography(
            src.reshape(-1, 1, 2).astype(np.float32),
            dst.reshape(-1, 1, 2).astype(np.float32),
            method=cv2.RANSAC,
            ransacReprojThreshold=float(ransac_reproj_threshold_px),
            maxIters=2000,
            confidence=0.995,
        )
    except cv2.error:
        raw, mask = None, None
    if raw is None or np.asarray(raw).shape != (3, 3) or not np.all(np.isfinite(raw)):
        return _rejected("validation_failed", "Homography estimation failed.", fit, validation)
    matrix = np.asarray(raw, dtype=np.float64)
    if abs(float(matrix[2, 2])) < 1e-12:
        return _rejected("validation_failed", "The estimated matrix is singular.", fit, validation)
    matrix = matrix / float(matrix[2, 2])
    flags = np.ones(len(fit), dtype=bool) if mask is None else np.asarray(mask).reshape(-1).astype(bool)
    if flags.shape[0] != len(fit):
        flags = np.ones(len(fit), dtype=bool)
    inlier_src = src[flags]
    inlier_dst = dst[flags]
    fit_xy = _reproject(matrix, inlier_src)
    all_fit_xy = _reproject(matrix, src)
    if fit_xy is None or all_fit_xy is None or len(inlier_src) < MIN_FIT:
        return _rejected("validation_failed", "The estimated matrix does not reproject to finite points.", fit, validation)
    fit_error = np.linalg.norm(all_fit_xy - dst, axis=1)
    inlier_error = np.linalg.norm(fit_xy - inlier_dst, axis=1)
    independent = [
        pair
        for pair in validation
        if min(math.hypot(pair.image_x - item.image_x, pair.image_y - item.image_y) for item in fit) >= INDEPENDENT_EPS
    ]
    validation_error = _validation_error(matrix, independent, camera_width, camera_height, map_width, map_height)
    condition = float(np.linalg.cond(matrix))
    stable = math.isfinite(condition) and condition <= MAX_CONDITION
    image_span_x, image_span_y = _spans(fit, flags, "image")
    map_span_x, map_span_y = _spans(fit, flags, "map")
    distribution_ok = image_span_x >= min_span and image_span_y >= min_span
    inlier_count = int(flags.sum())
    inlier_ratio = inlier_count / len(fit)
    validation_max = None if validation_error is None else float(np.max(validation_error))
    validation_rms = None if validation_error is None else float(np.sqrt(np.mean(validation_error**2)))
    blocks: list[str] = []
    if not stable:
        blocks.append("The matrix is numerically unstable.")
    if inlier_count < MIN_FIT:
        blocks.append("Fewer than 4 inliers support the matrix.")
    if inlier_ratio < min_inlier_ratio:
        blocks.append("The inlier ratio is below the configured threshold.")
    if not distribution_ok:
        blocks.append("Calibration points do not span enough of the camera frame.")
    if not independent:
        blocks.append("Independent validation points are required before verification.")
    elif validation_max is not None and validation_max > max_validation_error_px:
        blocks.append("Independent validation error exceeds the configured threshold.")
    failed = any(
        text != "Independent validation points are required before verification."
        for text in blocks
    )
    state = "validation_failed" if failed else "estimated"
    reason = (
        "Estimation succeeded. Review the diagnostics, then verify explicitly."
        if state == "estimated"
        else "Estimation did not pass validation. " + " ".join(blocks)
    )
    residuals = _residuals(
        fit,
        validation,
        flags,
        fit_error,
        matrix,
        camera_width,
        camera_height,
        map_width,
        map_height,
    )
    diagnostics = HomographyDiagnostics(
        fit_count=len(fit),
        validation_count=len(validation),
        independent_validation_count=len(independent),
        inlier_count=inlier_count,
        inlier_ratio=inlier_ratio,
        rms_reprojection_px=float(np.sqrt(np.mean(inlier_error**2))),
        max_reprojection_px=float(np.max(inlier_error)),
        validation_rms_px=validation_rms,
        validation_max_px=validation_max,
        condition_number=condition,
        image_span_x=image_span_x,
        image_span_y=image_span_y,
        map_span_x=map_span_x,
        map_span_y=map_span_y,
        distribution_ok=distribution_ok,
        stable=stable,
        blocks_verification=blocks,
        residuals=residuals,
    )
    inliers = [(fit[index].image_x, fit[index].image_y) for index, kept in enumerate(flags) if kept]
    stored = [[float(value) for value in row] for row in matrix.tolist()]
    return EstimateOutcome(state, reason, stored, inliers, diagnostics)


def classify_projected_point(
    matrix: list[list[float]],
    camera_x: float,
    camera_y: float,
    *,
    camera_width: int,
    camera_height: int,
    map_width: int,
    map_height: int,
    support: list[tuple[float, float]],
) -> tuple[str, tuple[float, float] | None, str]:
    if map_width < 1 or map_height < 1:
        return "unavailable", None, "Reference map dimensions are missing."
    if not math.isfinite(camera_x) or not math.isfinite(camera_y) or not (0 <= camera_x <= 1 and 0 <= camera_y <= 1):
        return "unavailable", None, "The camera point is outside the frame."
    raw = np.asarray(matrix, dtype=np.float64)
    projected = _reproject(raw, np.asarray([[camera_x * camera_width, camera_y * camera_height]], dtype=np.float64))
    if projected is None:
        return "unavailable", None, "The projected point is not finite."
    map_x = float(projected[0, 0]) / map_width
    map_y = float(projected[0, 1]) / map_height
    if not math.isfinite(map_x) or not math.isfinite(map_y):
        return "unavailable", None, "The projected point is not finite."
    if not (0 <= map_x <= 1 and 0 <= map_y <= 1):
        return "unavailable", None, "The projected point is outside the reference map."
    pixels = [(point[0] * camera_width, point[1] * camera_height) for point in support]
    if not _inside_support(camera_x * camera_width, camera_y * camera_height, pixels):
        return "unavailable", None, "The camera point is outside the calibrated support region."
    return "projected", (map_x, map_y), ""


def load_session(settings: Settings, upload_id: str) -> HomographySession:
    _require_upload(settings, upload_id)
    path = _session_path(settings, upload_id)
    if not path.is_file():
        return _empty(upload_id)
    try:
        stored = HomographySession.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Homography file is unreadable") from exc
    if stored.upload_id != upload_id:
        raise HTTPException(status_code=422, detail="Homography file is unreadable")
    return _reconcile(settings, stored)


def save_session(settings: Settings, upload_id: str, body: HomographyInput) -> HomographySession:
    previous = load_session(settings, upload_id)
    record = get_map(settings, body.reference_map_id)
    points = _accept_points(body.points)
    proposed = previous.model_copy(
        update={
            "reference_map_id": record.id,
            "reference_map_revision": record.revision,
            "reference_map_width": record.width,
            "reference_map_height": record.height,
            "camera_width": body.camera_width,
            "camera_height": body.camera_height,
            "points": points,
            "settings": HomographySettings(
                ransac_reproj_threshold_px=body.ransac_reproj_threshold_px,
                max_validation_error_px=body.max_validation_error_px,
                min_inlier_ratio=body.min_inlier_ratio,
                min_span=body.min_span,
            ),
        }
    )
    if _signature(previous) != _signature(proposed) and _has_estimate(previous):
        proposed = proposed.model_copy(
            update={
                "state": "invalidated",
                "state_reason": "Verification was cleared because correspondence points, the reference map, camera geometry, or calibration settings changed.",
                "revision": previous.revision + 1,
                "verified_revision": None,
                "projection_enabled": False,
                "matrix": None,
                "diagnostics": None,
                "analysis": None,
                "inlier_image_points": [],
            }
        )
    elif not _has_estimate(previous):
        state, reason = _draft_state(proposed)
        proposed = proposed.model_copy(update={"state": state, "state_reason": reason, "projection_enabled": False})
    return _persist(settings, _seal(proposed))


def estimate_session(settings: Settings, upload_id: str) -> HomographySession:
    session = load_session(settings, upload_id)
    if not session.reference_map_id or not session.camera_width or not session.camera_height:
        raise HTTPException(status_code=409, detail="Select a reference map and camera frame size before estimating.")
    if not session.reference_map_width or not session.reference_map_height or not session.reference_map_revision:
        raise HTTPException(status_code=409, detail="The reference map is not available for estimation.")
    outcome = estimate_homography(
        [
            Pair(point.id, point.image.x, point.image.y, point.map.x, point.map.y, point.role)
            for point in session.points
        ],
        camera_width=session.camera_width,
        camera_height=session.camera_height,
        map_width=session.reference_map_width,
        map_height=session.reference_map_height,
        ransac_reproj_threshold_px=session.settings.ransac_reproj_threshold_px,
        max_validation_error_px=session.settings.max_validation_error_px,
        min_inlier_ratio=session.settings.min_inlier_ratio,
        min_span=session.settings.min_span,
    )
    fit_ids = [point.id for point in session.points if point.role == "fit"]
    validation_ids = [point.id for point in session.points if point.role == "validation"]
    analysis = None
    if outcome.matrix is not None:
        analysis = AnalysisConfiguration(
            revision=session.revision + 1,
            reference_map_id=session.reference_map_id,
            reference_map_revision=session.reference_map_revision,
            reference_map_width=session.reference_map_width,
            reference_map_height=session.reference_map_height,
            camera_width=session.camera_width,
            camera_height=session.camera_height,
            ransac_reproj_threshold_px=session.settings.ransac_reproj_threshold_px,
            max_validation_error_px=session.settings.max_validation_error_px,
            min_inlier_ratio=session.settings.min_inlier_ratio,
            min_span=session.settings.min_span,
            fit_point_ids=fit_ids,
            validation_point_ids=validation_ids,
        )
    updated = session.model_copy(
        update={
            "state": outcome.state,
            "state_reason": outcome.reason,
            "revision": session.revision + 1,
            "verified_revision": None,
            "projection_enabled": False,
            "matrix": outcome.matrix,
            "diagnostics": outcome.diagnostics,
            "analysis": analysis,
            "inlier_image_points": [NormPoint(x=x, y=y) for x, y in outcome.inliers],
        }
    )
    return _persist(settings, _seal(updated))


def verify_session(settings: Settings, upload_id: str) -> HomographySession:
    session = load_session(settings, upload_id)
    if session.state != "estimated" or session.matrix is None or session.diagnostics is None:
        raise HTTPException(status_code=409, detail="Estimate a homography and review it before verification.")
    if session.diagnostics.blocks_verification:
        raise HTTPException(status_code=409, detail=" ".join(session.diagnostics.blocks_verification))
    updated = session.model_copy(
        update={
            "state": "verified",
            "state_reason": "An operator verified this calibration after reviewing the diagnostics.",
            "verified_revision": session.revision,
            "projection_enabled": True,
        }
    )
    return _persist(settings, _seal(updated))


def invalidate_session(settings: Settings, upload_id: str, body: InvalidateInput) -> HomographySession:
    session = load_session(settings, upload_id)
    if session.state == "unconfigured":
        return session
    updated = session.model_copy(
        update={
            "state": "invalidated",
            "state_reason": body.reason,
            "revision": session.revision + 1,
            "verified_revision": None,
            "projection_enabled": False,
            "matrix": None,
            "diagnostics": None,
            "analysis": None,
            "inlier_image_points": [],
        }
    )
    return _persist(settings, _seal(updated))


def add_override(settings: Settings, upload_id: str, body: EligibilityInput) -> HomographySession:
    session = load_session(settings, upload_id)
    from app.services.analysis_jobs import now_iso

    override = EligibilityOverride(
        id=uuid4().hex[:12],
        track_id=body.track_id.strip(),
        frame_index=body.frame_index,
        reason=body.reason.strip(),
        approved_at=now_iso(),
    )
    updated = session.model_copy(update={"overrides": [*session.overrides, override]})
    return _persist(settings, updated)


def delete_override(settings: Settings, upload_id: str, override_id: str) -> HomographySession:
    session = load_session(settings, upload_id)
    kept = [item for item in session.overrides if item.id != override_id]
    if len(kept) == len(session.overrides):
        raise HTTPException(status_code=404, detail="Eligibility override not found")
    return _persist(settings, session.model_copy(update={"overrides": kept}))


def project_tracks(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation]) -> ProjectedTrackList:
    session = load_session(settings, job.upload_id)
    observations = [project_observation(session, job, track) for track in tracks if track.source == "tracker"]
    return ProjectedTrackList(
        analysis_id=job.id,
        upload_id=job.upload_id,
        state=session.state,
        calibration_revision=session.revision,
        verified_revision=session.verified_revision,
        projection_enabled=session.projection_enabled,
        observations=observations,
        disclaimer=DISCLAIMER,
    )


def projection_status(settings: Settings, job: AnalysisJob, tracks: list[TrackObservation]) -> ProjectionStatusReport:
    session = load_session(settings, job.upload_id)
    listed = project_tracks(settings, job, tracks)
    projected = sum(item.projection_status == "projected" for item in listed.observations)
    compatible = bool(
        session.state == "verified"
        and session.projection_enabled
        and session.verified_revision == session.revision
        and job.frame_width
        and job.frame_height
        and job.frame_width == session.camera_width
        and job.frame_height == session.camera_height
    )
    if session.state != "verified":
        reason = session.state_reason
    elif not compatible:
        reason = "Camera geometry does not match the verified calibration."
    elif projected == 0:
        reason = "Calibration is verified. Ground contact is not established, so aircraft are not projected."
    else:
        reason = "Eligible observations are projected on the reference image. This is not a geographic position."
    return ProjectionStatusReport(
        analysis_id=job.id,
        upload_id=job.upload_id,
        state=session.state,
        calibration_revision=session.revision,
        verified_revision=session.verified_revision,
        projection_enabled=session.projection_enabled,
        reference_map_id=session.reference_map_id,
        compatible=compatible,
        observation_count=len(listed.observations),
        projected_count=projected,
        unavailable_count=len(listed.observations) - projected,
        reason=reason,
    )


def project_observation(session: HomographySession, job: AnalysisJob, track: TrackObservation) -> ProjectedObservation:
    width = job.frame_width or 0
    height = job.frame_height or 0
    raw_x = ((track.bbox.x1 + track.bbox.x2) / 2) / width if width else math.nan
    raw_y = track.bbox.y2 / height if height else math.nan
    finite_anchor = math.isfinite(raw_x) and math.isfinite(raw_y)
    camera_point = PlanePoint(x=raw_x if finite_anchor else 0, y=raw_y if finite_anchor else 0)
    base = dict(
        analysis_id=job.id,
        track_id=track.track_id,
        frame_index=track.frame_index,
        timestamp_sec=track.timestamp_sec,
        camera_point=camera_point,
        calibration_revision=session.revision,
    )
    if not finite_anchor or not _finite_unit(raw_x, raw_y):
        return _unavailable(base, "The camera anchor is outside the frame.")
    if session.state != "verified" or not session.projection_enabled or session.verified_revision != session.revision:
        return _unavailable(base, "Calibration is not verified for this revision.")
    if session.matrix is None or not session.camera_width or not session.camera_height:
        return _unavailable(base, "Calibration is not verified for this revision.")
    if job.frame_width != session.camera_width or job.frame_height != session.camera_height:
        return _unavailable(base, "Camera geometry does not match the verified calibration.")
    if session.analysis and (
        session.analysis.reference_map_revision != session.reference_map_revision
        or session.analysis.camera_width != session.camera_width
        or session.analysis.camera_height != session.camera_height
    ):
        return _unavailable(base, "The calibration revision does not match its analysis configuration.")
    override = _matching_override(session, track.track_id, track.frame_index)
    if override is None:
        return _unavailable(
            base,
            "Ground contact is not established. A planar homography is not applied to an unclassified aircraft.",
        )
    status, mapped, reason = classify_projected_point(
        session.matrix,
        raw_x,
        raw_y,
        camera_width=session.camera_width,
        camera_height=session.camera_height,
        map_width=session.reference_map_width or 0,
        map_height=session.reference_map_height or 0,
        support=[(point.x, point.y) for point in session.inlier_image_points],
    )
    if status != "projected" or mapped is None:
        return _unavailable(base, reason or "The projected point was rejected.")
    return ProjectedObservation(
        **base,
        map_point=NormPoint(x=mapped[0], y=mapped[1]),
        projection_status="projected",
        eligibility="manual-ground-contact",
        eligibility_override_id=override.id,
        eligibility_reason=override.reason,
        eligibility_approved_at=override.approved_at,
    )


def _unavailable(base: dict, reason: str) -> ProjectedObservation:
    return ProjectedObservation(**base, projection_status="unavailable", unavailable_reason=reason)


def _matching_override(session: HomographySession, track_id: str, frame_index: int) -> EligibilityOverride | None:
    specific = [
        item for item in session.overrides if item.track_id == track_id and item.frame_index == frame_index
    ]
    if specific:
        return specific[-1]
    general = [item for item in session.overrides if item.track_id == track_id and item.frame_index is None]
    return general[-1] if general else None


def _rejected(state: str, reason: str, fit: list[Pair], validation: list[Pair]) -> EstimateOutcome:
    diagnostics = HomographyDiagnostics(
        fit_count=len(fit),
        validation_count=len(validation),
        independent_validation_count=0,
        inlier_count=0,
        distribution_ok=False,
        stable=False,
        blocks_verification=[reason],
    )
    return EstimateOutcome(state, reason, None, [], diagnostics)


def _unit(pair: Pair) -> bool:
    return all(
        math.isfinite(value) and 0 <= value <= 1
        for value in (pair.image_x, pair.image_y, pair.map_x, pair.map_y)
    )


def _finite_unit(x: float, y: float) -> bool:
    return math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1


def _duplicates(pairs: list[Pair]) -> bool:
    for index, left in enumerate(pairs):
        for right in pairs[index + 1 :]:
            if math.hypot(left.image_x - right.image_x, left.image_y - right.image_y) < DISTINCT_EPS:
                return True
            if math.hypot(left.map_x - right.map_x, left.map_y - right.map_y) < DISTINCT_EPS:
                return True
    return False


def _nearly_collinear(pairs: list[Pair], space: str) -> bool:
    points = [
        NormPoint(
            x=pair.image_x if space == "image" else pair.map_x,
            y=pair.image_y if space == "image" else pair.map_y,
        )
        for pair in pairs
    ]
    if len(points) < 3:
        return True
    origin = points[0]
    largest = 0.0
    for index in range(1, len(points)):
        for follow in range(index + 1, len(points)):
            largest = max(largest, abs(orient(origin, points[index], points[follow])) / 2)
    return largest <= MIN_AREA


def _pixels(pairs: list[Pair], width: int, height: int, space: str) -> np.ndarray:
    if space == "image":
        rows = [[pair.image_x * width, pair.image_y * height] for pair in pairs]
    else:
        rows = [[pair.map_x * width, pair.map_y * height] for pair in pairs]
    return np.asarray(rows, dtype=np.float64)


def _reproject(matrix: np.ndarray, pixels: np.ndarray) -> np.ndarray | None:
    if len(pixels) == 0:
        return np.zeros((0, 2))
    homogeneous = np.concatenate([pixels, np.ones((len(pixels), 1))], axis=1)
    projected = homogeneous @ matrix.T
    weight = projected[:, 2]
    if not np.all(np.isfinite(projected)) or np.any(np.abs(weight) < 1e-8):
        return None
    xy = projected[:, :2] / weight[:, None]
    if not np.all(np.isfinite(xy)):
        return None
    return xy


def _validation_error(
    matrix: np.ndarray,
    pairs: list[Pair],
    camera_width: int,
    camera_height: int,
    map_width: int,
    map_height: int,
) -> np.ndarray | None:
    if not pairs:
        return None
    projected = _reproject(matrix, _pixels(pairs, camera_width, camera_height, "image"))
    if projected is None:
        return np.asarray([math.inf])
    return np.linalg.norm(projected - _pixels(pairs, map_width, map_height, "map"), axis=1)


def _spans(pairs: list[Pair], flags: np.ndarray, space: str) -> tuple[float, float]:
    chosen = [pair for pair, kept in zip(pairs, flags, strict=True) if kept] or pairs
    xs = [pair.image_x if space == "image" else pair.map_x for pair in chosen]
    ys = [pair.image_y if space == "image" else pair.map_y for pair in chosen]
    return max(xs) - min(xs), max(ys) - min(ys)


def _residuals(
    fit: list[Pair],
    validation: list[Pair],
    flags: np.ndarray,
    fit_error: np.ndarray,
    matrix: np.ndarray,
    camera_width: int,
    camera_height: int,
    map_width: int,
    map_height: int,
) -> list[PointResidual]:
    rows: list[PointResidual] = []
    for index, pair in enumerate(fit):
        rows.append(_residual(pair, bool(flags[index]), float(fit_error[index]), matrix, camera_width, camera_height, map_width, map_height))
    validation_error = _validation_error(matrix, validation, camera_width, camera_height, map_width, map_height)
    for index, pair in enumerate(validation):
        error = None if validation_error is None else float(validation_error[index])
        rows.append(_residual(pair, None, error, matrix, camera_width, camera_height, map_width, map_height))
    return rows


def _residual(
    pair: Pair,
    inlier: bool | None,
    error: float | None,
    matrix: np.ndarray,
    camera_width: int,
    camera_height: int,
    map_width: int,
    map_height: int,
) -> PointResidual:
    projected = _reproject(matrix, _pixels([pair], camera_width, camera_height, "image"))
    px = py = None
    if projected is not None:
        px = float(projected[0, 0]) / map_width
        py = float(projected[0, 1]) / map_height
        if not math.isfinite(px) or not math.isfinite(py):
            px = py = None
    finite_error = error if error is not None and math.isfinite(error) else None
    return PointResidual(id=pair.id, role=pair.role, error_px=finite_error, inlier=inlier, projected_x=px, projected_y=py)


def _inside_support(x: float, y: float, pixels: list[tuple[float, float]]) -> bool:
    if len(pixels) < 3:
        return False
    contour = np.asarray(pixels, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(contour)
    if hull is None or len(hull) < 3:
        return False
    return float(cv2.pointPolygonTest(hull, (float(x), float(y)), True)) >= -SUPPORT_MARGIN_PX


def _empty(upload_id: str) -> HomographySession:
    return HomographySession(
        upload_id=upload_id,
        state="unconfigured",
        state_reason="No reference map is selected. Nothing is verified.",
        disclaimer=DISCLAIMER,
    )


def _draft_state(session: HomographySession) -> tuple[str, str]:
    if not session.reference_map_id or not session.camera_width or not session.camera_height:
        return "unconfigured", "Select a reference map and a camera frame size. Nothing is verified."
    fit = [point for point in session.points if point.role == "fit"]
    pairs = [Pair(point.id, point.image.x, point.image.y, point.map.x, point.map.y, point.role) for point in fit]
    if len(fit) < MIN_FIT:
        return "insufficient_points", f"{len(fit)} fit pair{'s' if len(fit) != 1 else ''} stored. At least 4 distinct pairs are required."
    if _duplicates(pairs) or _nearly_collinear(pairs, "image") or _nearly_collinear(pairs, "map"):
        return "insufficient_points", "Fit points are duplicate, collinear, or too close to one line."
    return "unconfigured", "Enough correspondences are stored. Estimate a homography. Estimation does not verify it."


def _has_estimate(session: HomographySession) -> bool:
    return session.state in {"estimated", "verified", "validation_failed", "invalidated"} or session.matrix is not None


def _signature(session: HomographySession) -> str:
    points = [
        (point.id, point.role, round(point.image.x, 6), round(point.image.y, 6), round(point.map.x, 6), round(point.map.y, 6))
        for point in session.points
    ]
    settings = session.settings.model_dump()
    return repr(
        (
            session.reference_map_id,
            session.reference_map_revision,
            session.reference_map_width,
            session.reference_map_height,
            session.camera_width,
            session.camera_height,
            settings,
            points,
        )
    )


def _accept_points(points: list) -> list[CorrespondenceRecord]:
    existing: set[str] = set()
    stored: list[CorrespondenceRecord] = []
    for item in points:
        point_id = item.id.strip() if item.id else ""
        if not point_id:
            point_id = uuid4().hex[:12]
            while point_id in existing:
                point_id = uuid4().hex[:12]
        elif not POINT_ID_RE.fullmatch(point_id) or point_id in existing:
            raise HTTPException(status_code=422, detail="Correspondence ids must be unique and use letters, numbers, '_' or '-'.")
        existing.add(point_id)
        stored.append(CorrespondenceRecord(id=point_id, image=item.image, map=item.map, role=item.role))
    return stored


def _seal(session: HomographySession) -> HomographySession:
    consistent = (
        session.state == "verified"
        and session.matrix is not None
        and session.verified_revision == session.revision
        and session.diagnostics is not None
        and not session.diagnostics.blocks_verification
    )
    if session.state == "verified" and not consistent:
        return session.model_copy(
            update={
                "state": "invalidated",
                "projection_enabled": False,
                "verified_revision": None,
                "state_reason": "The stored verification did not match its revision and diagnostics.",
            }
        )
    if session.projection_enabled == consistent:
        return session
    return session.model_copy(update={"projection_enabled": consistent})


def _reconcile(settings: Settings, session: HomographySession) -> HomographySession:
    sealed = _seal(session)
    if sealed.state not in {"estimated", "verified", "validation_failed"} or not sealed.reference_map_id:
        if sealed.model_dump() != session.model_dump():
            return _persist(settings, sealed)
        return sealed
    try:
        record = get_map(settings, sealed.reference_map_id)
    except HTTPException:
        return _invalidate_stored(settings, sealed, "The reference map is no longer available.")
    if (
        record.revision != sealed.reference_map_revision
        or record.width != sealed.reference_map_width
        or record.height != sealed.reference_map_height
    ):
        return _invalidate_stored(settings, sealed, "The reference map revision or dimensions changed.")
    if sealed.model_dump() != session.model_dump():
        return _persist(settings, sealed)
    return sealed


def _invalidate_stored(settings: Settings, session: HomographySession, reason: str) -> HomographySession:
    updated = session.model_copy(
        update={
            "state": "invalidated",
            "state_reason": reason,
            "revision": session.revision + 1,
            "verified_revision": None,
            "projection_enabled": False,
            "matrix": None,
            "diagnostics": None,
            "analysis": None,
            "inlier_image_points": [],
        }
    )
    return _persist(settings, _seal(updated))


def _persist(settings: Settings, session: HomographySession) -> HomographySession:
    from app.services.analysis_jobs import now_iso

    stored = session.model_copy(update={"updated_at": now_iso(), "disclaimer": DISCLAIMER})
    path = _session_path(settings, stored.upload_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(stored.model_dump_json(by_alias=True), encoding="utf-8")
    temporary.replace(path)
    return stored


def _session_path(settings: Settings, upload_id: str):
    if not UUID_RE.fullmatch(upload_id):
        raise HTTPException(status_code=400, detail="Upload id must be a UUID")
    base = settings.calibration_path.resolve()
    path = (base / f"homography-{upload_id}.json").resolve()
    if path.parent != base:
        raise HTTPException(status_code=400, detail="Invalid calibration path")
    return path


def _require_upload(settings: Settings, upload_id: str) -> None:
    from app.services.analysis_jobs import upload_video_path

    upload_video_path(settings, upload_id)
