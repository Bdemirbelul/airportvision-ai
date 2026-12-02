"""Robust trajectory estimates inside one uninterrupted track segment.

The original samples and the per-step compensated velocities stay untouched.
Each method writes a separate velocity series. Nothing here interpolates across
a time gap, a rejected camera step, or another ByteTrack id. The caller has
already split ids and gaps longer than the scene gap.

Activity thresholds are not in this module. A heading is withheld when the
steps sit at the noise scale, the path cancels itself, or the camera was not
estimated. Savitzky-Golay is reported only on a chain whose timestamps are
uniform and at least seven samples long. It is not the production default:
short windows and irregular timestamps do not support it. Local Theil-Sen
slopes use the measured timestamps and do not need even spacing.

The windows and gates below are fixed analysis choices. They were not fitted
to a landing score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.research.formulas import (
    DEFAULT_PARAMETERS,
    FormulaParameters,
    motion_consistency,
    ols_slope,
    trajectory_smoothness,
)

PRODUCTION_ESTIMATOR = "theil-sen"
ESTIMATORS = ("raw", "median", "savgol", "theil-sen")

MEDIAN_RADIUS = 2
SAVGOL_WINDOW = 7
SAVGOL_DEGREE = 2
THEIL_RADIUS = 3
THEIL_MIN_POINTS = 4
CHAIN_GAP_MULTIPLE = 2.0
UNIFORM_DT_RATIO = 1.5
NOISE_PATH_MULTIPLE = 3.0
MIN_DIRECTION_RESULTANT = 1.0 / 3.0
MAD_SCALE = 1.4826


@dataclass
class MethodEstimate:
    name: str
    velocities: list[tuple[float, float] | None]
    heading_rad: float | None
    heading_stability: float | None
    direction_score: float | None
    heading_reliability: float | None
    smoothness: float | None
    median_speed_px_s: float | None
    acceleration_frame_widths_per_s2: float | None
    position_noise_px: float | None
    meaningful_steps: int
    velocity_count: int
    reason: str
    filtered_positions: list[tuple[float, float] | None] = field(default_factory=list)
    displacement_px: tuple[float, float] | None = None
    path_px: float | None = None


@dataclass
class _Direction:
    heading_rad: float | None = None
    score: float | None = None
    resultant: float | None = None
    robust_cv: float | None = None
    meaningful_steps: int = 0
    reason: str = ""


def estimate_methods(
    steps: list,
    camera_status: str,
    *,
    frame_width: int,
    camera_reliability: float | None,
    continuity: float | None,
    turn_ref_rad: float,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
) -> dict[str, MethodEstimate]:
    """The raw series uses the existing heading formula. The other three filter positions or slopes."""

    return {
        name: estimate_method(
            name,
            steps,
            camera_status,
            frame_width=frame_width,
            camera_reliability=camera_reliability,
            continuity=continuity,
            turn_ref_rad=turn_ref_rad,
            formula=formula,
        )
        for name in ESTIMATORS
    }


def estimate_method(
    name: str,
    steps: list,
    camera_status: str,
    *,
    frame_width: int,
    camera_reliability: float | None,
    continuity: float | None,
    turn_ref_rad: float,
    formula: FormulaParameters = DEFAULT_PARAMETERS,
) -> MethodEstimate:
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown trajectory estimator {name!r}.")
    measured = [_measured_vector(step, camera_status) for step in steps]
    displacements = [_displacement(vector, _dt(step)) for step, vector in zip(steps, measured)]
    chains = _chains(steps, displacements)
    noise = _noise_in_chains(displacements, chains)
    if name == "raw":
        return _package(
            "raw",
            measured,
            steps,
            displacements,
            noise,
            frame_width,
            camera_reliability,
            continuity,
            turn_ref_rad,
            formula,
            legacy_heading=True,
            reason="",
            positions=[None] * (len(steps) + 1),
            claim_heading=True,
        )
    positions: list[tuple[float, float] | None] = [None] * (len(steps) + 1)
    velocities: list[tuple[float, float] | None] = [None] * len(steps)
    notes: list[str] = []
    if name == "median":
        _apply_median(steps, displacements, chains, positions, velocities, notes)
    elif name == "savgol":
        _apply_savgol(steps, displacements, chains, positions, velocities, notes)
    else:
        _apply_theil(steps, displacements, chains, positions, velocities, notes)
    filtered = [_displacement(vector, _dt(step)) for step, vector in zip(steps, velocities)]
    reason = " ".join(dict.fromkeys(note for note in notes if note))
    claim = camera_status == "estimated"
    if not claim:
        reason = " ".join(
            part
            for part in ("Camera motion was not estimated, so a heading is not claimed.", reason)
            if part
        )
    vote_noise = max(noise, _residual_noise(displacements, filtered))
    return _package(
        name,
        velocities,
        steps,
        filtered,
        vote_noise,
        frame_width,
        camera_reliability,
        continuity,
        turn_ref_rad,
        formula,
        legacy_heading=False,
        reason=reason,
        positions=positions,
        claim_heading=claim,
    )


def path_diagnostics(displacements: list[tuple[float, float] | None]) -> dict[str, float | int | None]:
    """Noise, path length, and heading resultants. This does not choose an activity."""

    finite = [item for item in displacements if item is not None]
    noise = _noise_breaking_on_gaps(displacements)
    path = sum(math.hypot(*item) for item in finite)
    net = math.hypot(sum(item[0] for item in finite), sum(item[1] for item in finite))
    voters = [item for item in finite if _votes(item, noise)]
    vote_path = sum(math.hypot(*item) for item in voters)
    return {
        "steps": len(finite),
        "position_noise_px": noise,
        "path_px": path,
        "net_px": net,
        "path_over_net": None if net <= 1e-6 else path / net,
        "unweighted_resultant": _unweighted_resultant(finite),
        "voting_resultant": None
        if vote_path <= 1e-6
        else math.hypot(sum(item[0] for item in voters), sum(item[1] for item in voters)) / vote_path,
        "voting_steps": len(voters),
    }


def _package(
    name: str,
    velocities: list[tuple[float, float] | None],
    steps: list,
    displacements: list[tuple[float, float] | None],
    noise: float,
    frame_width: int,
    camera_reliability: float | None,
    continuity: float | None,
    turn_ref_rad: float,
    formula: FormulaParameters,
    *,
    legacy_heading: bool,
    reason: str,
    positions: list[tuple[float, float] | None],
    claim_heading: bool,
) -> MethodEstimate:
    speeds = [math.hypot(*vector) for vector in velocities if vector is not None]
    width = float(frame_width) if frame_width > 0 else None
    times: list[float] = []
    series: list[float] = []
    for step, vector in zip(steps, velocities):
        if vector is None or _dt(step) is None or width is None:
            continue
        times.append(float(step.timestamp_sec))
        series.append(math.hypot(*vector) / width)
    direction = _direction(displacements, steps, noise, formula)
    if legacy_heading:
        stability, _resultant, _cv, legacy_reason = motion_consistency(velocities, formula)
        heading = _vector_heading(velocities)
        smoothness = trajectory_smoothness(velocities, turn_ref_rad, formula.speed_epsilon_px_s)
        if legacy_reason and stability is None:
            reason = legacy_reason
    else:
        heading = direction.heading_rad if claim_heading else None
        stability = direction.score if claim_heading else None
        smoothness = trajectory_smoothness(_gated(velocities, displacements, noise), turn_ref_rad, formula.speed_epsilon_px_s)
        if direction.reason and stability is None:
            reason = " ".join(part for part in (reason, direction.reason) if part)
    reliability = None
    if claim_heading and direction.score is not None and camera_reliability is not None and continuity is not None:
        reliability = _clamp(direction.score * camera_reliability * continuity)
    finite = [item for item in displacements if item is not None]
    net = None if not finite else (sum(item[0] for item in finite), sum(item[1] for item in finite))
    path_px = sum(math.hypot(*item) for item in finite) if finite else None
    return MethodEstimate(
        name=name,
        velocities=list(velocities),
        heading_rad=heading,
        heading_stability=stability,
        direction_score=direction.score if claim_heading else None,
        heading_reliability=reliability,
        smoothness=smoothness,
        median_speed_px_s=_median(speeds),
        acceleration_frame_widths_per_s2=None if width is None else ols_slope(times, series),
        position_noise_px=noise,
        meaningful_steps=direction.meaningful_steps if claim_heading else 0,
        velocity_count=sum(vector is not None for vector in velocities),
        reason=reason,
        filtered_positions=positions,
        displacement_px=net,
        path_px=path_px,
    )


def _direction(
    displacements: list[tuple[float, float] | None],
    steps: list,
    noise: float,
    formula: FormulaParameters,
) -> _Direction:
    """Weighted resultant of steps longer than the segment's own jitter, times a robust speed penalty.

    The penalty uses the existing ``cv_ref`` and ``cv_scale``. The speed scale is
    ``1.4826`` times the median absolute deviation, divided by the median speed.
    A heading is undefined when fewer than ``min_steps`` votes exist, the net
    displacement is within three noise scales of a random walk of that many
    steps, or the resultant is at or below one third. One third means the
    cancelled path is at least twice the net path.
    """

    voters: list[tuple[float, float, float]] = []
    for displacement, step in zip(displacements, steps):
        step_dt = _dt(step)
        if displacement is None or step_dt is None or not _votes(displacement, noise):
            continue
        length = math.hypot(*displacement)
        voters.append((displacement[0], displacement[1], length / step_dt))
    if len(voters) < formula.min_steps:
        return _Direction(
            meaningful_steps=len(voters),
            reason=f"fewer than {formula.min_steps} steps exceed the position-noise scale",
        )
    path = sum(math.hypot(item[0], item[1]) for item in voters)
    net_x = sum(item[0] for item in voters)
    net_y = sum(item[1] for item in voters)
    net = math.hypot(net_x, net_y)
    if noise > 0 and net < NOISE_PATH_MULTIPLE * noise * math.sqrt(len(voters)):
        return _Direction(
            meaningful_steps=len(voters),
            reason="net displacement is consistent with the position-noise scale",
        )
    resultant = net / path if path > 0 else 0.0
    if resultant <= MIN_DIRECTION_RESULTANT:
        return _Direction(
            resultant=resultant,
            meaningful_steps=len(voters),
            reason="direction dispersion is too large to report a heading",
        )
    center = _median([item[2] for item in voters])
    if center is None or center <= formula.speed_epsilon_px_s or formula.cv_scale <= 0:
        return _Direction(resultant=resultant, meaningful_steps=len(voters), reason="speed scale is not usable")
    robust_cv = MAD_SCALE * (_mad([item[2] for item in voters]) or 0.0) / center
    penalty = math.exp(-max(0.0, robust_cv - formula.cv_ref) / formula.cv_scale)
    return _Direction(
        heading_rad=math.atan2(net_y, net_x),
        score=_clamp(resultant * penalty),
        resultant=resultant,
        robust_cv=robust_cv,
        meaningful_steps=len(voters),
    )


def _apply_median(steps, displacements, chains, positions, velocities, notes) -> None:
    supported = False
    for chain in chains:
        times, points = _integrate(steps, displacements, chain)
        if len(points) < MEDIAN_RADIUS * 2 + 1:
            for offset, index in enumerate(chain):
                velocities[index] = _measured_vector_from_displacement(displacements[index], _dt(steps[index]))
            notes.append("A median window of 5 does not fit this chain, so the measured steps were kept.")
            _store_positions(positions, steps, chain, points)
            continue
        supported = True
        filtered = _median_positions(points)
        _store_positions(positions, steps, chain, filtered)
        _difference_into(velocities, steps, chain, times, filtered)
    if supported:
        notes.append("Median filter of 5 compensated positions, differenced with the measured timestamps.")


def _apply_savgol(steps, displacements, chains, positions, velocities, notes) -> None:
    applied = False
    for chain in chains:
        times, points = _integrate(steps, displacements, chain)
        _store_positions(positions, steps, chain, points)
        if len(points) < SAVGOL_WINDOW or not _uniform(times):
            notes.append("Savitzky-Golay was not applied. The chain is shorter than 7 samples or the timestamps are not uniform.")
            continue
        applied = True
        radius = SAVGOL_WINDOW // 2
        for offset, index in enumerate(chain):
            center = offset + 1
            if center < radius or center + radius >= len(points):
                continue
            window_t = times[center - radius : center + radius + 1]
            slope_x = _poly_derivative([point[0] for point in points[center - radius : center + radius + 1]], window_t, SAVGOL_DEGREE)
            slope_y = _poly_derivative([point[1] for point in points[center - radius : center + radius + 1]], window_t, SAVGOL_DEGREE)
            if slope_x is None or slope_y is None:
                continue
            velocities[index] = (slope_x, slope_y)
    if applied:
        notes.append("Savitzky-Golay quadratic derivative on uniform 7-sample windows.")


def _apply_theil(steps, displacements, chains, positions, velocities, notes) -> None:
    applied = False
    for chain in chains:
        times, points = _integrate(steps, displacements, chain)
        _store_positions(positions, steps, chain, points)
        if len(points) < THEIL_MIN_POINTS:
            notes.append("Theil-Sen needs 4 positions in a chain and was not applied there.")
            continue
        applied = True
        slopes = [_theil_slope(times, [point[0] for point in points], [point[1] for point in points], index) for index in range(len(points))]
        for offset, index in enumerate(chain):
            slope = slopes[offset + 1]
            if slope is None:
                continue
            velocities[index] = slope
    if applied:
        notes.append("Theil-Sen local slope on measured timestamps, window up to 7 positions.")


def _integrate(steps, displacements, chain: list[int]) -> tuple[list[float], list[tuple[float, float]]]:
    first = chain[0]
    start = float(steps[first].timestamp_sec) - float(_dt(steps[first]))
    times = [start]
    points = [(0.0, 0.0)]
    for index in chain:
        displacement = displacements[index]
        times.append(float(steps[index].timestamp_sec))
        points.append((points[-1][0] + displacement[0], points[-1][1] + displacement[1]))
    return times, points


def _store_positions(positions, steps, chain: list[int], points: list[tuple[float, float]]) -> None:
    del steps
    if not chain:
        return
    positions[chain[0]] = points[0]
    for offset, index in enumerate(chain):
        positions[index + 1] = points[offset + 1]


def _difference_into(velocities, steps, chain, times, points) -> None:
    for offset, index in enumerate(chain):
        step_dt = times[offset + 1] - times[offset]
        if step_dt <= 1e-9:
            continue
        velocities[index] = (
            (points[offset + 1][0] - points[offset][0]) / step_dt,
            (points[offset + 1][1] - points[offset][1]) / step_dt,
        )


def _median_positions(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    radius = MEDIAN_RADIUS
    filtered = list(points)
    for index in range(radius, len(points) - radius):
        window = points[index - radius : index + radius + 1]
        filtered[index] = (_median([point[0] for point in window]) or 0.0, _median([point[1] for point in window]) or 0.0)
    return filtered


def _theil_slope(times, xs, ys, index: int) -> tuple[float, float] | None:
    lo = max(0, index - THEIL_RADIUS)
    hi = min(len(times), index + THEIL_RADIUS + 1)
    if hi - lo < THEIL_MIN_POINTS:
        return None
    slopes_x: list[float] = []
    slopes_y: list[float] = []
    for left in range(lo, hi):
        for right in range(left + 1, hi):
            step_dt = times[right] - times[left]
            if abs(step_dt) <= 1e-9:
                continue
            slopes_x.append((xs[right] - xs[left]) / step_dt)
            slopes_y.append((ys[right] - ys[left]) / step_dt)
    slope_x = _median(slopes_x)
    slope_y = _median(slopes_y)
    if slope_x is None or slope_y is None:
        return None
    return slope_x, slope_y


def _poly_derivative(values: list[float], times: list[float], degree: int) -> float | None:
    center = times[len(times) // 2]
    relative = [time - center for time in times]
    mean_value = sum(values) / len(values)
    centered = [value - mean_value for value in values]
    width = degree + 1
    matrix = [[0.0 for _ in range(width)] for _ in range(width)]
    target = [0.0 for _ in range(width)]
    for time, value in zip(relative, centered):
        powers = [1.0]
        for _ in range(degree):
            powers.append(powers[-1] * time)
        for row in range(width):
            target[row] += powers[row] * value
            for col in range(width):
                matrix[row][col] += powers[row] * powers[col]
    beta = _solve(matrix, target)
    if beta is None or len(beta) < 2:
        return None
    return beta[1]


def _solve(matrix: list[list[float]], target: list[float]) -> list[float] | None:
    rows = [row[:] + [value] for row, value in zip(matrix, target)]
    size = len(target)
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(rows[row][col]))
        if abs(rows[pivot][col]) < 1e-12:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        for column in range(col, size + 1):
            rows[col][column] /= scale
        for row in range(size):
            if row == col:
                continue
            factor = rows[row][col]
            for column in range(col, size + 1):
                rows[row][column] -= factor * rows[col][column]
    return [rows[index][size] for index in range(size)]


def _uniform(times: list[float]) -> bool:
    deltas = [right - left for left, right in zip(times, times[1:]) if right > left]
    if len(deltas) < 2:
        return False
    low = min(deltas)
    high = max(deltas)
    return low > 1e-9 and high / low <= UNIFORM_DT_RATIO


def _chains(steps: list, displacements: list[tuple[float, float] | None]) -> list[list[int]]:
    """Consecutive measured steps. A missing step or a dt above twice the median starts a new chain.

    The long step itself is left out of both chains, so a fit cannot bridge the hole.
    """

    usable = [_dt(step) for step, displacement in zip(steps, displacements) if displacement is not None and _dt(step) is not None]
    median_dt = _median(usable) or 0.0
    chains: list[list[int]] = []
    current: list[int] = []
    for index, (step, displacement) in enumerate(zip(steps, displacements)):
        step_dt = _dt(step)
        gap = step_dt is None or displacement is None or (median_dt > 0 and step_dt > CHAIN_GAP_MULTIPLE * median_dt)
        if gap:
            if current:
                chains.append(current)
                current = []
            continue
        current.append(index)
    if current:
        chains.append(current)
    return chains


def _noise_in_chains(displacements: list[tuple[float, float] | None], chains: list[list[int]]) -> float:
    """Typical length of the step-to-step change inside a chain.

    The value is the median second-difference length, not the spread around that
    median. Constant velocity stays at zero. Constant acceleration stays at its
    own increment, which is smaller than the steps once the aircraft is moving.
    A jittering stationary track sits near the step length, so those steps do
    not clear the gate.
    """

    seconds: list[float] = []
    for chain in chains:
        previous = None
        for index in chain:
            displacement = displacements[index]
            if displacement is None:
                previous = None
                continue
            if previous is not None:
                seconds.append(math.hypot(displacement[0] - previous[0], displacement[1] - previous[1]))
            previous = displacement
    scale = _median(seconds)
    return 0.0 if scale is None else scale


def _residual_noise(
    measured: list[tuple[float, float] | None],
    filtered: list[tuple[float, float] | None],
) -> float:
    """Typical residual between the measured step and the fitted step.

    The scale is the median residual length. A perfect line is zero. A stationary
    cloud leaves a residual about as large as the fitted drift, so the drift
    does not become a heading.
    """

    residuals = []
    for left, right in zip(measured, filtered):
        if left is None or right is None:
            continue
        residuals.append(math.hypot(left[0] - right[0], left[1] - right[1]))
    scale = _median(residuals)
    return 0.0 if scale is None else scale


def _noise_breaking_on_gaps(displacements: list[tuple[float, float] | None]) -> float:
    seconds: list[float] = []
    previous = None
    for displacement in displacements:
        if displacement is None:
            previous = None
            continue
        if previous is not None:
            seconds.append(math.hypot(displacement[0] - previous[0], displacement[1] - previous[1]))
        previous = displacement
    scale = _median(seconds)
    return 0.0 if scale is None else scale


def _measured_vector(step, camera_status: str) -> tuple[float, float] | None:
    if _dt(step) is None or getattr(step, "raw_velocity_px_s", None) is None:
        return None
    if camera_status == "invalid":
        return None
    if camera_status == "estimated":
        if getattr(step, "camera_status", None) != "estimated":
            return None
        return step.compensated_velocity_px_s
    return step.raw_velocity_px_s


def _displacement(vector: tuple[float, float] | None, step_dt: float | None) -> tuple[float, float] | None:
    if vector is None or step_dt is None or step_dt <= 1e-9:
        return None
    return (vector[0] * step_dt, vector[1] * step_dt)


def _measured_vector_from_displacement(displacement, step_dt) -> tuple[float, float] | None:
    if displacement is None or step_dt is None or step_dt <= 1e-9:
        return None
    return (displacement[0] / step_dt, displacement[1] / step_dt)


def _votes(displacement: tuple[float, float], noise: float) -> bool:
    length = math.hypot(*displacement)
    if noise <= 0:
        return length > 1e-6
    return length > noise


def _gated(velocities, displacements, noise):
    gated = []
    for vector, displacement in zip(velocities, displacements):
        if vector is None or displacement is None or not _votes(displacement, noise):
            gated.append(None)
        else:
            gated.append(vector)
    return gated


def _vector_heading(velocities: list[tuple[float, float] | None]) -> float | None:
    usable = [vector for vector in velocities if vector is not None and math.hypot(*vector) > 1e-6]
    if len(usable) < 3:
        return None
    total_x = sum(vector[0] for vector in usable)
    total_y = sum(vector[1] for vector in usable)
    if math.hypot(total_x, total_y) <= 1e-6:
        return None
    return math.atan2(total_y, total_x)


def _unweighted_resultant(displacements: list[tuple[float, float]]) -> float | None:
    units = []
    for displacement in displacements:
        length = math.hypot(*displacement)
        if length <= 1e-6:
            continue
        units.append((displacement[0] / length, displacement[1] / length))
    if len(units) < 3:
        return None
    return math.hypot(sum(item[0] for item in units), sum(item[1] for item in units)) / len(units)


def _dt(step) -> float | None:
    value = getattr(step, "dt_sec", None)
    if value is None or not math.isfinite(value) or value <= 1e-9:
        return None
    return float(value)


def _median(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def _mad(values: list[float]) -> float | None:
    center = _median(values)
    if center is None:
        return None
    return _median([abs(value - center) for value in values])


def _clamp(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, value))
