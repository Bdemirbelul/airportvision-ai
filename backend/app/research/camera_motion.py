"""Camera motion from static background features.

Aircraft boxes are masked before features are detected, so a tracked aircraft
does not vote for the background transform. The estimate is an image-to-image
homography. It is not a metric calibration and it is not a ground speed.

A transform is ``estimated`` only when the inlier count, inlier ratio, RMS
residual, support span, condition number, and calibration reliability all pass.
Otherwise the status is ``invalid`` when a model was fit and rejected, or
``unavailable`` when there were not enough correspondences to fit one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from app.research.formulas import DEFAULT_PARAMETERS, FormulaParameters, calibration_reliability
from app.research.observation import CameraMotion
from app.research.scene_parameters import DEFAULT_SCENE_PARAMETERS, SceneParameters


def estimate_camera_motion(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
    previous_boxes: list[tuple[float, float, float, float]] | None = None,
    current_boxes: list[tuple[float, float, float, float]] | None = None,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
) -> CameraMotion:
    """Estimate the homography that maps the previous image into the current image."""

    if previous_bgr is None or current_bgr is None or previous_bgr.size == 0 or current_bgr.size == 0:
        return _unavailable("frame is empty")
    if previous_bgr.shape[:2] != current_bgr.shape[:2]:
        return _invalid("the two frames do not share a size")
    full_height, full_width = previous_bgr.shape[:2]
    if full_width < 16 or full_height < 16:
        return _unavailable("frame is too small for background features")
    previous_gray, previous_mask, scale = _prepare(previous_bgr, previous_boxes or [], parameters.max_track_side)
    current_gray, current_mask, _scale = _prepare(current_bgr, current_boxes or [], parameters.max_track_side)
    points = cv2.goodFeaturesToTrack(
        previous_gray,
        maxCorners=parameters.max_features,
        qualityLevel=0.01,
        minDistance=7,
        blockSize=7,
        mask=previous_mask,
    )
    if points is None or len(points) < parameters.min_correspondences:
        return _unavailable("not enough static background features")
    current_points, status, errors = cv2.calcOpticalFlowPyrLK(
        previous_gray,
        current_gray,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )
    if current_points is None or status is None:
        return _unavailable("optical flow did not return correspondences")
    keep = status.reshape(-1).astype(bool)
    if errors is not None:
        keep &= errors.reshape(-1) <= parameters.lk_max_error
    source = points.reshape(-1, 2)[keep]
    destination = current_points.reshape(-1, 2)[keep]
    finite = np.isfinite(source).all(axis=1) & np.isfinite(destination).all(axis=1)
    source = source[finite]
    destination = destination[finite]
    if len(source) < parameters.min_correspondences:
        return _unavailable("not enough finite optical-flow correspondences")
    inside = _inside_frame(destination, current_gray.shape[1], current_gray.shape[0])
    source = source[inside]
    destination = destination[inside]
    unmasked = _outside_boxes(destination, current_boxes or [], scale)
    source = source[unmasked]
    destination = destination[unmasked]
    if len(source) < parameters.min_correspondences:
        return _unavailable("background correspondences were removed with the aircraft mask")
    return _fit_background(source, destination, scale, full_width, full_height, parameters, formula)


def estimate_from_paths(
    previous_path: str,
    current_path: str,
    previous_boxes: list[tuple[float, float, float, float]] | None = None,
    current_boxes: list[tuple[float, float, float, float]] | None = None,
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> CameraMotion:
    previous = cv2.imread(previous_path)
    current = cv2.imread(current_path)
    if previous is None or current is None:
        return _unavailable("image could not be read")
    return estimate_camera_motion(previous, current, previous_boxes, current_boxes, parameters)


@dataclass(frozen=True)
class CameraSampling:
    """Which tracked frames are sent to background-motion estimation."""

    requested_frames: int
    sampled_frames: int
    pair_cap: int
    capped: bool
    note: str
    frame_indices: tuple[int, ...]


def plan_camera_samples(
    frame_indices: list[int],
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> CameraSampling:
    """Stride the frame list when it exceeds the correspondence cap.

    The cap does not invent transforms for the frames that are left out, and it
    does not drop only the tail. A stride keeps samples across the whole clip.
    """

    ordered = tuple(sorted({index for index in frame_indices if index >= 0}))
    cap = parameters.max_camera_pairs
    capped = len(ordered) > cap + 1
    sampled = ordered
    if capped:
        stride = math.ceil(len(ordered) / (cap + 1))
        sampled = ordered[::stride]
    if capped:
        note = (
            f"Background-motion estimation sampled {len(sampled)} of {len(ordered)} tracked frames "
            f"because the correspondence cap is {cap} pairs. Frames between samples were not given an invented transform."
        )
    elif not ordered:
        note = "Background-motion estimation had no tracked frames."
    else:
        note = (
            f"Background-motion estimation used {len(sampled)} tracked frames. "
            f"The correspondence cap is {cap} pairs and was not reached."
        )
    return CameraSampling(
        requested_frames=len(ordered),
        sampled_frames=len(sampled),
        pair_cap=cap,
        capped=capped,
        note=note,
        frame_indices=sampled,
    )


def estimate_video_motion(
    video_path: Path | str,
    frame_indices: list[int],
    boxes_by_frame: dict[int, list[tuple[float, float, float, float]]],
    parameters: SceneParameters = DEFAULT_SCENE_PARAMETERS,
) -> dict[int, CameraMotion]:
    """Homography into each sampled frame from the previous sampled frame.

    The first sampled frame has no predecessor and stays ``unavailable``. Frames
    that cannot be decoded stay ``unavailable``. When the tracked frames exceed
    ``max_camera_pairs``, the sample is strided. Omitted frames are not filled
    with an invented transform.
    """

    ordered = list(plan_camera_samples(frame_indices, parameters).frame_indices)
    path = Path(video_path)
    if not path.is_file():
        return {index: _unavailable("video file is missing") for index in ordered}
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return {index: _unavailable("video could not be opened") for index in ordered}
    motions: dict[int, CameraMotion] = {}
    previous_frame: np.ndarray | None = None
    previous_index: int | None = None
    try:
        for index in ordered:
            frame = _read_frame(capture, index)
            if frame is None:
                motions[index] = _unavailable("frame could not be decoded")
                previous_frame = None
                previous_index = None
                continue
            if previous_frame is None or previous_index is None:
                motions[index] = _unavailable("no previous frame for camera motion")
                previous_frame = frame
                previous_index = index
                continue
            motions[index] = estimate_camera_motion(
                previous_frame,
                frame,
                boxes_by_frame.get(previous_index, []),
                boxes_by_frame.get(index, []),
                parameters,
            )
            previous_frame = frame
            previous_index = index
    finally:
        capture.release()
    return motions


def _fit_background(
    source: np.ndarray,
    destination: np.ndarray,
    scale: float,
    full_width: int,
    full_height: int,
    parameters: SceneParameters,
    formula: FormulaParameters,
) -> CameraMotion:
    diagonal = math.hypot(full_width, full_height)
    shift = np.linalg.norm(destination - source, axis=1)
    median_shift = float(np.median(shift))
    if median_shift > parameters.max_median_shift_fraction * diagonal * scale:
        return _invalid("median background shift is too large for one inter-frame homography")
    identity = _identity_motion(source, destination, scale, full_width, full_height, parameters, formula)
    affine = _affine_motion(source, destination, scale, full_width, full_height, parameters, formula)
    homography = _homography_motion(source, destination, scale, full_width, full_height, parameters, formula)
    candidates = [item for item in (identity, affine, homography) if item is not None and item.status == "estimated"]
    if candidates:
        best_rms = min(item.rms_residual_px if item.rms_residual_px is not None else 1e9 for item in candidates)
        identity_fit = next((item for item in candidates if item.note.startswith("identity")), None)
        if identity_fit is not None and (identity_fit.rms_residual_px or 1e9) <= best_rms + 0.5:
            return identity_fit
        return min(candidates, key=lambda item: item.rms_residual_px if item.rms_residual_px is not None else 1e9)
    rejected = [item for item in (affine, homography, identity) if item is not None]
    if not rejected:
        return _unavailable("no background model could be fit")
    return rejected[0]


def _identity_motion(
    source: np.ndarray,
    destination: np.ndarray,
    scale: float,
    full_width: int,
    full_height: int,
    parameters: SceneParameters,
    formula: FormulaParameters,
) -> CameraMotion | None:
    residual = np.linalg.norm(destination - source, axis=1)
    close = residual <= parameters.identity_inlier_px
    if int(close.sum()) < parameters.min_inliers or float(np.median(residual)) > parameters.identity_median_px:
        return None
    if float(close.mean()) < parameters.min_inlier_ratio:
        return None
    matrix = np.eye(3, dtype=np.float64)
    return _from_inliers(
        source[close],
        destination[close],
        source,
        matrix,
        scale,
        full_width,
        full_height,
        "identity",
        parameters,
        formula,
    )


def _affine_motion(
    source: np.ndarray,
    destination: np.ndarray,
    scale: float,
    full_width: int,
    full_height: int,
    parameters: SceneParameters,
    formula: FormulaParameters,
) -> CameraMotion | None:
    cv2.setRNGSeed(0)
    try:
        raw, mask = cv2.estimateAffinePartial2D(
            source.reshape(-1, 1, 2),
            destination.reshape(-1, 1, 2),
            method=cv2.RANSAC,
            ransacReprojThreshold=parameters.ransac_threshold_px,
            maxIters=2000,
            confidence=0.995,
            refineIters=10,
        )
    except cv2.error:
        return _invalid("affine estimation failed")
    if raw is None or mask is None:
        return _invalid("affine estimation failed")
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :] = np.asarray(raw, dtype=np.float64)
    inliers = np.asarray(mask).reshape(-1).astype(bool)
    if inliers.shape[0] != len(source):
        return _invalid("affine inlier mask does not match the correspondences")
    return _from_inliers(
        source[inliers],
        destination[inliers],
        source,
        matrix,
        scale,
        full_width,
        full_height,
        "partial-affine",
        parameters,
        formula,
    )


def _homography_motion(
    source: np.ndarray,
    destination: np.ndarray,
    scale: float,
    full_width: int,
    full_height: int,
    parameters: SceneParameters,
    formula: FormulaParameters,
) -> CameraMotion | None:
    if len(source) < 8:
        return None
    cv2.setRNGSeed(0)
    try:
        raw, mask = cv2.findHomography(
            source.reshape(-1, 1, 2),
            destination.reshape(-1, 1, 2),
            method=cv2.RANSAC,
            ransacReprojThreshold=parameters.ransac_threshold_px,
            maxIters=2000,
            confidence=0.995,
        )
    except cv2.error:
        return _invalid("homography estimation failed")
    if raw is None or mask is None or np.asarray(raw).shape != (3, 3):
        return _invalid("homography estimation failed")
    matrix = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(matrix)) or abs(float(matrix[2, 2])) < 1e-12:
        return _invalid("homography is singular")
    matrix = matrix / float(matrix[2, 2])
    inliers = np.asarray(mask).reshape(-1).astype(bool)
    if inliers.shape[0] != len(source):
        return _invalid("homography inlier mask does not match the correspondences")
    return _from_inliers(
        source[inliers],
        destination[inliers],
        source,
        matrix,
        scale,
        full_width,
        full_height,
        "homography",
        parameters,
        formula,
    )


def _from_inliers(
    inlier_source: np.ndarray,
    inlier_destination: np.ndarray,
    all_source: np.ndarray,
    matrix_small: np.ndarray,
    scale: float,
    full_width: int,
    full_height: int,
    model: str,
    parameters: SceneParameters,
    formula: FormulaParameters,
) -> CameraMotion:
    count = len(all_source)
    inlier_count = len(inlier_source)
    if inlier_count < parameters.min_inliers or count <= 0:
        return _invalid(f"{model} has too few inliers")
    inlier_ratio = inlier_count / count
    full = _lift_homography(matrix_small, scale)
    projected = _project(full, inlier_source / scale)
    if projected is None:
        return _invalid(f"{model} does not reproject to finite points")
    residual = np.linalg.norm(projected - (inlier_destination / scale), axis=1)
    rms = float(np.sqrt(np.mean(residual**2)))
    span = _support_span(inlier_source / scale, full_width, full_height)
    condition = _normalized_condition(full, full_width, full_height)
    camera = CameraMotion(
        status="estimated",
        homography=full.tolist(),
        inlier_ratio=float(inlier_ratio),
        rms_residual_px=rms,
        condition_number=condition,
        support_span=span,
        note=f"{model} background motion",
    )
    reliability, reliability_reason = calibration_reliability(camera, formula)
    reasons: list[str] = []
    if inlier_ratio < parameters.min_inlier_ratio:
        reasons.append("inlier ratio is below the gate")
    if rms > parameters.max_rms_px:
        reasons.append("RMS residual is above the gate")
    if span is None or span < parameters.min_support_span:
        reasons.append("inliers do not span the frame")
    if condition is None or condition > parameters.max_condition:
        reasons.append("normalized condition number is above the gate")
    if reliability is None or reliability < parameters.min_camera_reliability:
        reasons.append(reliability_reason or "calibration reliability is below the gate")
    if reasons:
        return camera.model_copy(update={"status": "invalid", "note": f"{model} rejected: {'; '.join(reasons)}"})
    return camera.model_copy(update={"note": f"{model} background motion; reliability {reliability:.3f}"})


def _lift_homography(matrix_small: np.ndarray, scale: float) -> np.ndarray:
    """Map a homography in downscaled pixels back to the original frame."""

    if scale == 1.0:
        return matrix_small.astype(np.float64)
    scaling = np.diag([scale, scale, 1.0])
    lifted = np.linalg.inv(scaling) @ matrix_small @ scaling
    if abs(float(lifted[2, 2])) > 1e-12:
        lifted = lifted / float(lifted[2, 2])
    return lifted


def _project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    if len(points) == 0:
        return None
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    mapped = homogeneous @ matrix.T
    denominator = mapped[:, 2]
    if np.any(np.abs(denominator) <= 1e-12) or not np.all(np.isfinite(mapped)):
        return None
    image = mapped[:, :2] / denominator[:, None]
    if not np.all(np.isfinite(image)):
        return None
    return image


def _normalized_condition(matrix: np.ndarray, width: int, height: int) -> float | None:
    """Condition number after mapping pixel coordinates into roughly [-1, 1]."""

    if width < 1 or height < 1 or not np.all(np.isfinite(matrix)):
        return None
    normalizing = np.array(
        [[2.0 / width, 0.0, -1.0], [0.0, 2.0 / height, -1.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    try:
        normalized = normalizing @ matrix @ np.linalg.inv(normalizing)
    except np.linalg.LinAlgError:
        return None
    if abs(float(normalized[2, 2])) <= 1e-12 or not np.all(np.isfinite(normalized)):
        return None
    normalized = normalized / float(normalized[2, 2])
    condition = float(np.linalg.cond(normalized))
    if not math.isfinite(condition) or condition <= 0:
        return None
    return max(1.0, condition)


def _support_span(points: np.ndarray, width: int, height: int) -> float | None:
    if len(points) == 0 or width < 1 or height < 1:
        return None
    span_x = float(points[:, 0].max() - points[:, 0].min()) / width
    span_y = float(points[:, 1].max() - points[:, 1].min()) / height
    return max(0.0, min(1.0, min(span_x, span_y)))


def _prepare(
    image: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    max_side: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    height, width = image.shape[:2]
    scale = 1.0
    working = image
    if max(height, width) > max_side:
        scale = max_side / float(max(height, width))
        working = cv2.resize(
            image,
            (max(16, int(round(width * scale))), max(16, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY) if working.ndim == 3 else working
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    for box in boxes:
        x1, y1, x2, y2 = box
        left = int(math.floor(min(x1, x2) * scale)) - 8
        top = int(math.floor(min(y1, y2) * scale)) - 8
        right = int(math.ceil(max(x1, x2) * scale)) + 8
        bottom = int(math.ceil(max(y1, y2) * scale)) + 8
        cv2.rectangle(mask, (left, top), (right, bottom), 0, thickness=-1)
    return gray, mask, scale


def _inside_frame(points: np.ndarray, width: int, height: int) -> np.ndarray:
    return (
        (points[:, 0] >= 0)
        & (points[:, 0] < width)
        & (points[:, 1] >= 0)
        & (points[:, 1] < height)
    )


def _outside_boxes(
    points: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
    scale: float,
) -> np.ndarray:
    keep = np.ones(len(points), dtype=bool)
    for box in boxes:
        x1, y1, x2, y2 = box
        left = min(x1, x2) * scale - 8
        right = max(x1, x2) * scale + 8
        top = min(y1, y2) * scale - 8
        bottom = max(y1, y2) * scale + 8
        inside = (points[:, 0] >= left) & (points[:, 0] <= right) & (points[:, 1] >= top) & (points[:, 1] <= bottom)
        keep &= ~inside
    return keep


def _read_frame(capture: cv2.VideoCapture, index: int) -> np.ndarray | None:
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok or frame is None:
        return None
    return frame


def _unavailable(note: str) -> CameraMotion:
    return CameraMotion(status="unavailable", note=note)


def _invalid(note: str) -> CameraMotion:
    return CameraMotion(status="invalid", note=note)
