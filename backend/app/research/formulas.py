"""Proposed formulas. Synthetic tests check the arithmetic. They do not validate the method on airport video.

Each function returns ``None`` or an invalid status when a required input is missing.
None of these outputs are ground speed, a runway number, or a calibrated probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.research.evidence import (
    ActivityDecision,
    EvidenceTerm,
    Hypothesis,
    HypothesisScore,
    MotionStepEvidence,
)
from app.research.observation import CameraMotion, SemanticRegion


@dataclass(frozen=True)
class FormulaParameters:
    """Tunable constants. A published experiment must record the values it used."""

    min_steps: int = 3
    speed_epsilon_px_s: float = 1e-6
    cv_ref: float = 0.25
    cv_scale: float = 0.5
    conflict_weight: float = 1.0
    activity_threshold: float = 0.6
    rho_ref_px: float = 5.0
    condition_ref: float = 2.0
    span_min: float = 0.2
    area_epsilon: float = 1e-6
    homography_epsilon: float = 1e-12


DEFAULT_PARAMETERS = FormulaParameters()

FORMULA_IDS = (
    "camera-compensated-motion",
    "motion-consistency",
    "scene-zone-association",
    "evidence-activity-confidence",
    "calibration-reliability",
    "abstention",
    "background-camera-motion",
    "trajectory-features",
    "runway-axis-alignment",
    "temporal-transitions",
)


def compensate_motion(
    previous: tuple[float, float],
    current: tuple[float, float],
    camera: CameraMotion | None,
    dt_sec: float,
    width: int,
    height: int,
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> MotionStepEvidence:
    """Camera-compensated object motion in the image.

    Inputs: previous and current image points in pixels, a homography that maps the
    previous image into the current image, ``dt_sec``, and the frame size.
    Output: raw velocity, compensated velocity in pixels per second, and that speed
    divided by the image diagonal (diagonal-lengths per second).
    Assumption: one homography describes the background between the two frames, and
    the supplied point is the point being tracked. A box center is not a ground-contact
    point. The result is not meters and not knots.
    """

    raw = _raw_velocity(previous, current, dt_sec)
    if raw is None:
        return MotionStepEvidence(timestamp_sec=0, dt_sec=None, status="invalid", reason="dt or point is invalid")
    if camera is None or camera.homography is None or camera.status != "estimated":
        return MotionStepEvidence(
            timestamp_sec=0,
            dt_sec=dt_sec,
            status="uncompensated",
            raw_velocity_px_s=raw,
            reason="no homography was supplied, so object motion is not separated from camera motion",
        )
    mapped = _apply_homography(camera.homography, previous, parameters.homography_epsilon)
    if mapped is None:
        return MotionStepEvidence(
            timestamp_sec=0,
            dt_sec=dt_sec,
            status="invalid",
            raw_velocity_px_s=raw,
            reason="homography is singular or the mapped point is not finite",
        )
    compensated = ((current[0] - mapped[0]) / dt_sec, (current[1] - mapped[1]) / dt_sec)
    if width <= 0 or height <= 0:
        normalized = None
        reason = "frame size is invalid, so the diagonal normalization was omitted"
    else:
        normalized = math.hypot(*compensated) / math.hypot(width, height)
        reason = ""
    return MotionStepEvidence(
        timestamp_sec=0,
        dt_sec=dt_sec,
        status="compensated",
        raw_velocity_px_s=raw,
        compensated_velocity_px_s=compensated,
        compensated_speed_diagonals_per_sec=normalized,
        reason=reason,
    )


def motion_consistency(
    velocities: list[tuple[float, float] | None],
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> tuple[float | None, float | None, float | None, str]:
    """Direction resultant times a speed-variation penalty.

    Output: ``(consistency, resultant, speed_cv, reason)``. Consistency is in 0..1.
    Speeds at or below ``speed_epsilon_px_s`` are ignored. Fewer than ``min_steps``
    usable vectors returns None. The standard deviation divides by the count, not
    by count minus one. ``cv_ref`` and ``cv_scale`` are untuned defaults.
    """

    usable = [vector for vector in velocities if vector is not None and _speed(vector) > parameters.speed_epsilon_px_s]
    if len(usable) < parameters.min_steps:
        return None, None, None, f"fewer than {parameters.min_steps} usable velocities"
    units = []
    speeds = []
    for vector in usable:
        speed = _speed(vector)
        units.append((vector[0] / speed, vector[1] / speed))
        speeds.append(speed)
    resultant = math.hypot(sum(item[0] for item in units), sum(item[1] for item in units)) / len(units)
    mean = sum(speeds) / len(speeds)
    variance = sum((speed - mean) ** 2 for speed in speeds) / len(speeds)
    cv = math.sqrt(variance) / mean if mean > 0 else 0.0
    if parameters.cv_scale <= 0:
        return None, resultant, cv, "cv_scale must be positive"
    penalty = math.exp(-max(0.0, cv - parameters.cv_ref) / parameters.cv_scale)
    return _clamp(resultant * penalty), resultant, cv, ""


def associate_zone(
    point: tuple[float, float],
    regions: list[SemanticRegion],
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> tuple[str | None, str]:
    """The smallest-area polygon that contains the point.

    Degenerate polygons are ignored. A point on an edge is not treated as a reliable
    hit. Equal area and different labels abstain. Labels are annotator text.
    """

    if not math.isfinite(point[0]) or not math.isfinite(point[1]):
        return None, "point is not finite"
    candidates: list[tuple[float, int, str]] = []
    for index, region in enumerate(regions):
        area = polygon_area(region.polygon)
        if area <= parameters.area_epsilon:
            continue
        if _contains(point, region.polygon):
            candidates.append((area, index, region.label))
    if not candidates:
        return None, "point is outside every usable region"
    candidates.sort()
    best_area = candidates[0][0]
    same_area = [item for item in candidates if abs(item[0] - best_area) <= parameters.area_epsilon]
    labels = {item[2] for item in same_area}
    if len(labels) > 1:
        return None, "regions of equal area and different labels contain the point"
    return same_area[0][2], "smallest containing region"


def score_hypothesis(
    terms: list[EvidenceTerm],
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> tuple[float | None, str]:
    """``clamp(weighted support - conflict_weight * weighted conflict, 0, 1)``.

    A required term with support None abstains the whole hypothesis. Weights are
    normalized by their sum. Conflict is not evidence for another class.
    """

    if any(term.required and term.support is None for term in terms):
        return None, "a required evidence channel is missing"
    total = sum(term.weight for term in terms)
    if total <= 0:
        return None, "hypothesis has no positive weight"
    support = sum(term.weight * (0.0 if term.support is None else term.support) for term in terms) / total
    conflict = sum(term.weight * term.conflict for term in terms) / total
    value = _clamp(support - parameters.conflict_weight * conflict)
    return value, ""


def decide_activity(
    hypotheses: list[Hypothesis],
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> ActivityDecision:
    """Pick the highest-scoring complete hypothesis, or abstain.

    Abstain when every hypothesis is incomplete, when the best score is below
    ``activity_threshold``, or when two different names tie for the best score.
    The activity field stays empty on abstention.
    """

    scores: list[HypothesisScore] = []
    for hypothesis in hypotheses:
        value, reason = score_hypothesis(hypothesis.terms, parameters)
        scores.append(
            HypothesisScore(
                name=hypothesis.name,
                confidence=value,
                abstained=value is None,
                reason=reason or "scored",
            )
        )
    if not hypotheses:
        return ActivityDecision(abstained=True, reasons=["no activity hypothesis was supplied"], hypotheses=scores)
    available = [item for item in scores if item.confidence is not None]
    if not available:
        return ActivityDecision(abstained=True, reasons=["every hypothesis is missing required evidence"], hypotheses=scores)
    best = max(item.confidence for item in available)
    leaders = [item for item in available if item.confidence == best]
    if len({item.name for item in leaders}) > 1:
        return ActivityDecision(abstained=True, reasons=["two hypotheses tie"], hypotheses=scores)
    if best < parameters.activity_threshold:
        return ActivityDecision(
            abstained=True,
            reasons=[f"best confidence {best:.3f} is below {parameters.activity_threshold:.3f}"],
            hypotheses=scores,
        )
    winner = leaders[0]
    return ActivityDecision(activity=winner.name, confidence=winner.confidence, abstained=False, hypotheses=scores)


def calibration_reliability(
    camera: CameraMotion | None,
    parameters: FormulaParameters = DEFAULT_PARAMETERS,
) -> tuple[float | None, str]:
    """Combine supplied homography quality numbers. This does not estimate a new homography.

    ``reliability = clamp(inlier_ratio * exp(-rms / rho_ref) * condition_term * span_term, 0, 1)``.
    ``condition_term = 1 / (1 + log10(condition) / condition_ref)`` for condition >= 1.
    ``span_term = min(1, span / span_min)``. Any missing or non-finite input returns None.
    The output is not a world-coordinate accuracy.
    """

    if camera is None:
        return None, "camera motion is missing"
    values = (camera.inlier_ratio, camera.rms_residual_px, camera.condition_number, camera.support_span)
    if any(value is None or not math.isfinite(value) for value in values):
        return None, "calibration reliability is missing an input, so world-frame claims abstain"
    inlier, rms, condition, span = values
    assert inlier is not None and rms is not None and condition is not None and span is not None
    if condition < 1 or parameters.rho_ref_px <= 0 or parameters.condition_ref <= 0 or parameters.span_min <= 0:
        return None, "calibration parameters are outside the formula domain"
    residual_term = math.exp(-rms / parameters.rho_ref_px)
    condition_term = 1.0 / (1.0 + math.log10(condition) / parameters.condition_ref)
    span_term = min(1.0, span / parameters.span_min)
    return _clamp(inlier * residual_term * condition_term * span_term), ""


def ols_slope(times: list[float], values: list[float]) -> float | None:
    """Ordinary least-squares slope of ``values`` against ``times``.

    The slope is ``cov(t, v) / var(t)`` with the population moments (divide by
    ``n``, which cancels). Fewer than three finite pairs, or a time variance at
    or below 1e-12, returns None. The unit is the unit of ``values`` per unit of
    ``times``. This is not a world-frame acceleration.
    """

    if len(times) < 3 or len(times) != len(values):
        return None
    if not all(math.isfinite(time) and math.isfinite(value) for time, value in zip(times, values)):
        return None
    mean_t = sum(times) / len(times)
    mean_v = sum(values) / len(values)
    variance = sum((time - mean_t) ** 2 for time in times)
    if variance <= 1e-12:
        return None
    covariance = sum((time - mean_t) * (value - mean_v) for time, value in zip(times, values))
    return covariance / variance


def exponential_decay(magnitude: float, reference: float) -> float | None:
    """``exp(-magnitude / reference)`` for a non-negative magnitude and a positive reference."""

    if reference <= 0 or not math.isfinite(magnitude) or not math.isfinite(reference) or magnitude < 0:
        return None
    return math.exp(-magnitude / reference)


def band_support(value: float, low: float, high: float) -> float | None:
    """1 inside ``[low, high]``, linear below ``low``, and exponential above ``high``.

    The result is in 0..1. A non-positive ``low`` or a ``high`` that is not above
    ``low`` returns None.
    """

    if not math.isfinite(value) or not math.isfinite(low) or not math.isfinite(high):
        return None
    if low <= 0 or high <= low:
        return None
    if low <= value <= high:
        return 1.0
    if value < low:
        return _clamp(value / low)
    return _clamp(math.exp(-(value - high) / high))


def scale_stability(areas: list[float], log_ref: float | None = None) -> float | None:
    """How steady a box area is, in 0..1.

    Endpoint term: ``exp(-|log(last/first)| / log(1.25))``. Spread term:
    ``exp(-CV / 0.15)`` with the population coefficient of variation. The result
    is the smaller of the two. Fewer than two positive finite areas returns None.
    """

    reference = math.log(1.25) if log_ref is None else log_ref
    positive = [area for area in areas if math.isfinite(area) and area > 1e-8]
    if len(positive) < 2 or reference <= 0:
        return None
    ratio = positive[-1] / positive[0]
    if ratio <= 0:
        return None
    endpoint = math.exp(-abs(math.log(ratio)) / reference)
    mean = sum(positive) / len(positive)
    variance = sum((area - mean) ** 2 for area in positive) / len(positive)
    cv = math.sqrt(variance) / mean if mean > 0 else 0.0
    spread = math.exp(-cv / 0.15)
    return _clamp(min(endpoint, spread))


def trajectory_smoothness(
    velocities: list[tuple[float, float] | None],
    turn_ref_rad: float,
    speed_epsilon: float,
) -> float | None:
    """``exp(-mean turning angle / turn_ref)`` along successive non-zero steps.

    The turning angle is ``acos`` of the dot product of neighboring unit
    velocities, in radians. Fewer than two usable steps returns None.
    """

    if turn_ref_rad <= 0:
        return None
    units: list[tuple[float, float]] = []
    for vector in velocities:
        if vector is None:
            continue
        speed = math.hypot(vector[0], vector[1])
        if speed <= speed_epsilon or not math.isfinite(speed):
            continue
        units.append((vector[0] / speed, vector[1] / speed))
    if len(units) < 2:
        return None
    turns: list[float] = []
    for previous, current in zip(units, units[1:]):
        dot = previous[0] * current[0] + previous[1] * current[1]
        turns.append(math.acos(max(-1.0, min(1.0, dot))))
    mean_turn = sum(turns) / len(turns)
    return _clamp(math.exp(-mean_turn / turn_ref_rad))


def axis_alignment(heading_rad: float | None, axis_rad: float | None) -> float | None:
    """``|cos(heading - axis)|``. A runway axis is undirected, so the absolute cosine is the alignment.

    Either missing angle returns None. The value is in 0..1. It is an image-plane
    angle, not a compass heading.
    """

    if heading_rad is None or axis_rad is None:
        return None
    if not math.isfinite(heading_rad) or not math.isfinite(axis_rad):
        return None
    return _clamp(abs(math.cos(heading_rad - axis_rad)))


def polygon_axis(points: list[tuple[float, float]]) -> tuple[float | None, float | None]:
    """Principal-axis angle and eigenvalue ratio of a polygon.

    The angle is ``0.5 * atan2(2 cov_xy, cov_xx - cov_yy)``, in radians, from the
    vertex coordinates as given. The ratio is the larger variance over the smaller
    one along that axis pair. Fewer than three finite points, or a longer-axis
    variance at or below 1e-8, returns ``(None, None)``. A ratio below 2 means the
    polygon is too round for a direction.
    """

    usable = [(x_coord, y_coord) for x_coord, y_coord in points if math.isfinite(x_coord) and math.isfinite(y_coord)]
    if len(usable) < 3:
        return None, None
    mean_x = sum(point[0] for point in usable) / len(usable)
    mean_y = sum(point[1] for point in usable) / len(usable)
    cov_xx = sum((point[0] - mean_x) ** 2 for point in usable) / len(usable)
    cov_yy = sum((point[1] - mean_y) ** 2 for point in usable) / len(usable)
    cov_xy = sum((point[0] - mean_x) * (point[1] - mean_y) for point in usable) / len(usable)
    trace = cov_xx + cov_yy
    det = cov_xx * cov_yy - cov_xy * cov_xy
    root = math.sqrt(max(0.0, trace * trace / 4.0 - det))
    major = trace / 2.0 + root
    minor = trace / 2.0 - root
    if major <= 1e-8:
        return None, None
    ratio = major / minor if minor > 1e-12 else math.inf
    angle = 0.5 * math.atan2(2.0 * cov_xy, cov_xx - cov_yy)
    return angle, ratio


def polygon_area(points: list[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index, (x_coord, y_coord) in enumerate(points):
        next_x, next_y = points[(index + 1) % len(points)]
        total += x_coord * next_y - next_x * y_coord
    return abs(total) / 2.0


def _raw_velocity(
    previous: tuple[float, float], current: tuple[float, float], dt_sec: float
) -> tuple[float, float] | None:
    if dt_sec <= 0 or not math.isfinite(dt_sec):
        return None
    if not all(math.isfinite(value) for value in (*previous, *current)):
        return None
    return ((current[0] - previous[0]) / dt_sec, (current[1] - previous[1]) / dt_sec)


def _apply_homography(
    matrix: list[list[float]], point: tuple[float, float], epsilon: float
) -> tuple[float, float] | None:
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        return None
    if not all(math.isfinite(value) for row in matrix for value in row):
        return None
    x_coord, y_coord = point
    denominator = matrix[2][0] * x_coord + matrix[2][1] * y_coord + matrix[2][2]
    if abs(denominator) <= epsilon:
        return None
    mapped_x = (matrix[0][0] * x_coord + matrix[0][1] * y_coord + matrix[0][2]) / denominator
    mapped_y = (matrix[1][0] * x_coord + matrix[1][1] * y_coord + matrix[1][2]) / denominator
    if not math.isfinite(mapped_x) or not math.isfinite(mapped_y):
        return None
    return mapped_x, mapped_y


def _contains(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    """Even-odd rule. A point exactly on an edge is not a guaranteed hit."""

    x_coord, y_coord = point
    inside = False
    previous_index = len(polygon) - 1
    for index, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[previous_index]
        crosses = (yi > y_coord) != (yj > y_coord)
        if crosses:
            edge = (xj - xi) * (y_coord - yi) / (yj - yi) + xi
            if x_coord < edge:
                inside = not inside
        previous_index = index
    return inside


def _speed(vector: tuple[float, float]) -> float:
    return math.hypot(vector[0], vector[1])


def _clamp(value: float) -> float:
    if value < 0:
        return 0.0
    if value > 1:
        return 1.0
    return value
