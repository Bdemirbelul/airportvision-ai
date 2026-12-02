"""Robust trajectory checks. Synthetic tracks are not an accuracy claim.

The activity thresholds stay at 0.62 and 0.78. These tests check that a heading
is recovered when the path is real, and withheld when the track is stationary,
reversing, or missing a camera estimate.
"""

import math
import random

import pytest

from app.research.formulas import motion_consistency
from app.research.observation import CameraMotion
from app.research.robust_trajectory import (
    ESTIMATORS,
    MIN_DIRECTION_RESULTANT,
    PRODUCTION_ESTIMATOR,
    estimate_method,
    path_diagnostics,
)
from app.research.scene_engine import SceneActivityEngine
from app.research.scene_parameters import DEFAULT_SCENE_PARAMETERS
from app.research.trajectory import Step
from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import BoundingBox
from app.schemas.zones import NormPoint, ZoneRecord

WIDTH = 640
HEIGHT = 480


def test_uniform_motion_keeps_one_displacement_and_a_spike_keeps_both_names():
    line = _steps([(40.0, 0.0)] * 16, 0.1)
    raw = _estimate("raw", line)
    theil = _estimate("theil-sen", line)
    assert raw.displacement_px is not None and theil.displacement_px is not None
    assert theil.displacement_px[0] == pytest.approx(raw.displacement_px[0], abs=1e-6)
    assert theil.displacement_px[1] == pytest.approx(0.0, abs=1e-6)
    assert theil.path_px == pytest.approx(raw.path_px, rel=0.02)

    spiked = _steps([(40.0, 0.0)] * 8 + [(400.0, 0.0)] + [(40.0, 0.0)] * 8, 0.1)
    raw_spike = _estimate("raw", spiked)
    theil_spike = _estimate("theil-sen", spiked)
    assert raw_spike.displacement_px is not None and theil_spike.displacement_px is not None
    assert abs(raw_spike.displacement_px[0] - theil_spike.displacement_px[0]) > 1.0


def test_summary_names_raw_and_filtered_quantities_and_keeps_heading_reliability_out_of_fusion():
    from app.research.scene_engine import _motion_lines, activity_hypotheses
    from app.research.trajectory import Sample, summarize_segment

    xs = [10, 20, 30, 40, 50, 200, 70, 80, 90, 100, 110, 120]
    samples = [Sample(index, index * 0.1, x, 40, x, 80, 100, 0.9, None, None) for index, x in enumerate(xs)]
    summary = summarize_segment(
        "t",
        "airplane",
        samples,
        {},
        [],
        frame_width=WIDTH,
        frame_height=HEIGHT,
        metric_calibration=False,
    )
    assert summary.trajectory_estimator == "theil-sen"
    assert summary.raw_displacement_px is not None and summary.displacement_px is not None
    assert summary.estimator_path_px is not None and summary.estimator_path_px > 0
    assert summary.path_frame_widths > 0
    lines = " ".join(_motion_lines(summary))
    assert "Raw displacement" in lines
    assert "Observed center path" in lines
    assert "uncompensated box-center path" in lines
    assert "heading-stability" in lines
    assert "not a separate fusion weight" in lines
    assert "timestamp-gap score" in lines
    summary.heading_stability = 0.42
    summary.heading_reliability = 0.11
    taxi = next(item for item in activity_hypotheses(summary) if item.name == "taxiing")
    term = next(item for item in taxi.terms if item.name == "heading-stability")
    assert term.support == pytest.approx(0.42)
    assert term.weight == pytest.approx(1.5)


def test_camera_pair_cap_is_reported_when_the_frame_list_is_strided():
    from app.research.camera_motion import plan_camera_samples
    from app.research.scene_parameters import DEFAULT_SCENE_PARAMETERS

    plan = plan_camera_samples(list(range(1000)))
    assert plan.pair_cap == DEFAULT_SCENE_PARAMETERS.max_camera_pairs
    assert plan.capped is True
    assert plan.requested_frames == 1000
    assert plan.sampled_frames <= plan.pair_cap + 1
    assert "correspondence cap" in plan.note
    short = plan_camera_samples([0, 1, 2])
    assert short.capped is False
    assert "was not reached" in short.note


def test_a_committed_window_keeps_the_segment_raw_and_estimator_displacement():
    from app.research.scene_engine import _slice_summary_time
    from app.research.trajectory import Sample, TrajectorySummary

    summary = TrajectorySummary(
        track_id="t",
        class_name="airplane",
        aircraft=True,
        frame_width=WIDTH,
        frame_height=HEIGHT,
        start_sec=0,
        end_sec=2,
        duration_sec=2,
        samples=[
            Sample(0, 0, 0, 0, 0, 10, 10, 0.9, None, None),
            Sample(1, 1, 10, 0, 10, 10, 10, 0.9, None, None),
            Sample(2, 2, 20, 0, 20, 10, 10, 0.9, None, None),
        ],
        steps=[],
        camera_status="estimated",
        camera_reliability=0.8,
        displacement_px=(20.0, 0.0),
        median_speed_px_s=10,
        median_speed_frame_widths_per_sec=0.01,
        acceleration_frame_widths_per_s2=0,
        heading_rad=0,
        heading_stability=0.5,
        smoothness=0.5,
        stationary_likelihood=0.1,
        moving_likelihood=0.9,
        taxi_band=0.2,
        scale_stability=1,
        continuity=1,
        observation_reliability=0.9,
        invalid_timestamp_ratio=0,
        path_frame_widths=0.03,
        raw_displacement_px=(21.0, 1.0),
        estimator_path_px=22.0,
    )
    sliced = _slice_summary_time(summary, 0.0, 1.0)
    assert sliced.displacement_px == (20.0, 0.0)
    assert sliced.raw_displacement_px == (21.0, 1.0)
    assert sliced.estimator_path_px == 22.0


def test_thresholds_and_production_choice_are_unchanged_by_this_module():
    assert DEFAULT_SCENE_PARAMETERS.parked_threshold == 0.62
    assert DEFAULT_SCENE_PARAMETERS.taxi_threshold == 0.62
    assert DEFAULT_SCENE_PARAMETERS.runway_threshold == 0.78
    assert PRODUCTION_ESTIMATOR == "theil-sen"
    assert MIN_DIRECTION_RESULTANT == pytest.approx(1 / 3)
    assert ESTIMATORS == ("raw", "median", "savgol", "theil-sen")


def test_uniform_line_agrees_across_methods_and_savgol_matches_a_quadratic():
    line = _steps([(40.0, 0.0)] * 16, 0.1)
    estimates = {name: _estimate(name, line) for name in ESTIMATORS}
    for name, estimate in estimates.items():
        assert estimate.median_speed_px_s == pytest.approx(40.0, rel=0.02), name
        assert estimate.heading_rad == pytest.approx(0.0, abs=0.05), name
        assert estimate.heading_stability is not None and estimate.heading_stability > 0.9, name
    assert estimates["savgol"].velocity_count > 0
    assert estimates["raw"].heading_stability == pytest.approx(motion_consistency([(40.0, 0.0)] * 16)[0])

    quadratic = []
    dt = 0.05
    for index in range(1, 21):
        time = index * dt
        previous = (index - 1) * dt
        speed = (3 * time * time - 3 * previous * previous) / dt
        quadratic.append(Step(time, dt, "estimated", (speed, 0.0), (speed, 0.0), (speed, 0.0), None, None))
    savgol = _estimate("savgol", quadratic)
    middle = savgol.velocities[10]
    assert middle is not None
    assert middle[0] == pytest.approx(6 * 11 * dt, abs=1e-3)
    assert savgol.acceleration_frame_widths_per_s2 is not None
    assert savgol.acceleration_frame_widths_per_s2 > 0


def test_irregular_timestamps_keep_theil_sen_and_skip_savgol():
    dts = [0.05, 0.05, 0.08, 0.05, 0.06, 0.04, 0.07, 0.05, 0.06, 0.05, 0.055, 0.045]
    assert max(dts) / min(dts) > 1.5
    clock = 0.0
    steps = []
    for dt in dts:
        clock += dt
        steps.append(Step(clock, dt, "estimated", (50.0, 0.0), (50.0, 0.0), (50.0, 0.0), None, None))
    theil = _estimate("theil-sen", steps)
    savgol = _estimate("savgol", steps)
    assert theil.median_speed_px_s == pytest.approx(50.0, abs=1.0)
    assert theil.heading_rad == pytest.approx(0.0, abs=0.05)
    assert savgol.velocity_count == 0
    assert "Savitzky-Golay" in savgol.reason


def test_a_gap_is_not_bridged_and_chains_keep_their_own_direction():
    steps = []
    clock = 0.0
    for _ in range(8):
        clock += 0.1
        steps.append(Step(clock, 0.1, "estimated", (100.0, 0.0), (100.0, 0.0), (100.0, 0.0), None, None))
    clock += 0.8
    steps.append(Step(clock, 0.8, "estimated", (100.0, 0.0), (100.0, 0.0), (100.0, 0.0), None, None))
    gap_index = len(steps) - 1
    for _ in range(8):
        clock += 0.1
        steps.append(Step(clock, 0.1, "estimated", (0.0, 100.0), (0.0, 100.0), (0.0, 100.0), None, None))
    theil = _estimate("theil-sen", steps)
    assert theil.velocities[gap_index] is None
    assert theil.filtered_positions[gap_index + 1] == (0.0, 0.0)
    later = theil.velocities[gap_index + 3]
    assert later is not None
    assert later[0] == pytest.approx(0.0, abs=1.0)
    assert later[1] == pytest.approx(100.0, abs=1.0)


def test_jitter_heading_improves_without_inventing_one_for_noise_or_reversal():
    rng = random.Random(7)
    jittered = []
    clock = 0.0
    for index in range(36):
        clock += 0.1
        if index % 4 == 0:
            velocity = (rng.uniform(-20, 20), rng.uniform(-90, 90))
        else:
            velocity = (80.0 + rng.uniform(-12, 12), rng.uniform(-12, 12))
        jittered.append(Step(clock, 0.1, "estimated", velocity, velocity, velocity, None, None))
    raw = _estimate("raw", jittered)
    theil = _estimate("theil-sen", jittered)
    median = _estimate("median", jittered)
    assert theil.heading_stability is not None
    assert raw.heading_stability is not None
    assert theil.heading_stability > raw.heading_stability
    assert median.heading_stability is not None and median.heading_stability > raw.heading_stability
    assert theil.heading_rad is not None and abs(theil.heading_rad) < 0.4

    stationary = []
    clock = 0.0
    for _ in range(30):
        clock += 0.1
        velocity = (rng.uniform(-25, 25), rng.uniform(-25, 25))
        stationary.append(Step(clock, 0.1, "estimated", velocity, velocity, velocity, None, None))
    held = _estimate("theil-sen", stationary)
    assert held.heading_stability is None
    assert held.heading_reliability is None

    reversing = []
    clock = 0.0
    for index in range(20):
        clock += 0.1
        velocity = (120.0 if index % 2 == 0 else -120.0, 0.0)
        reversing.append(Step(clock, 0.1, "estimated", velocity, velocity, velocity, None, None))
    ambiguous = _estimate("theil-sen", reversing)
    assert ambiguous.heading_stability is None
    assert "dispersion" in ambiguous.reason or "position-noise" in ambiguous.reason


def test_acceleration_sign_missing_frames_and_unverified_camera():
    speeding = []
    slowing = []
    clock = 0.0
    for index in range(1, 18):
        clock += 0.1
        speeding.append(Step(clock, 0.1, "estimated", (20.0 + index * 8, 0.0), (20.0 + index * 8, 0.0), None, None, None))
        slowing.append(Step(clock, 0.1, "estimated", (180.0 - index * 6, 0.0), (180.0 - index * 6, 0.0), None, None, None))
    assert _estimate("theil-sen", speeding).acceleration_frame_widths_per_s2 > 0
    assert _estimate("theil-sen", slowing).acceleration_frame_widths_per_s2 < 0

    shaken = []
    clock = 0.0
    for index in range(1, 20):
        clock += 0.1
        raw = (70.0 + 180.0 * math.sin(index), 180.0 * math.cos(index))
        compensated = (70.0, 2.0)
        shaken.append(Step(clock, 0.1, "estimated", raw, compensated, compensated, None, None))
    followed = _estimate("theil-sen", shaken, camera_status="estimated")
    assert followed.heading_rad == pytest.approx(math.atan2(2.0, 70.0), abs=0.05)
    assert followed.median_speed_px_s == pytest.approx(math.hypot(70.0, 2.0), rel=0.05)

    unavailable = _estimate("theil-sen", _steps([(40.0, 0.0)] * 12, 0.1), camera_status="unavailable")
    assert unavailable.heading_stability is None
    assert unavailable.heading_reliability is None
    assert unavailable.median_speed_px_s == pytest.approx(40.0, abs=1.0)
    assert "not estimated" in unavailable.reason

    invalid = _estimate("theil-sen", _steps([(40.0, 0.0)] * 12, 0.1), camera_status="invalid")
    assert invalid.heading_stability is None
    assert invalid.velocity_count == 0


def test_position_noise_grows_with_anchor_jitter_and_originals_stay_separate():
    smooth = [(8.0, 0.1) for _ in range(20)]
    rng = random.Random(1)
    noisy = [(8.0 + rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(20)]
    assert path_diagnostics(smooth)["position_noise_px"] < path_diagnostics(noisy)["position_noise_px"]
    steps = _steps([(30.0, 0.0)] * 10, 0.1)
    original = [step.compensated_velocity_px_s for step in steps]
    _estimate("median", steps)
    assert [step.compensated_velocity_px_s for step in steps] == original


def test_activity_stays_unknown_when_heading_evidence_is_ambiguous():
    engine = SceneActivityEngine()
    taxiway = [_zone("taxi", "TAXIWAY", 0.0, 0.2, 1.0, 0.9)]
    rows = []
    x_position = 80.0
    for index in range(16):
        rows.extend(
            _track(
                "flip",
                1,
                0.2,
                lambda _index, x_position=x_position: (x_position, 220, x_position + 60, 280),
                start=index * 0.2,
                frame=index,
            )
        )
        x_position += 24 if index % 2 == 0 else -24
    labels, _events = engine.classify(
        rows,
        taxiway,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras=_identity(rows),
    )
    assert {item.activity for item in labels} == {"unknown"}

    bare = _track("glide", 12, 0.2, lambda index: (40 + index * 16, 220, 100 + index * 16, 280))
    without_camera, _events = engine.classify(
        bare,
        taxiway,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras={},
    )
    assert without_camera[0].activity == "unknown"
    assert without_camera[0].metric_speed_mps is None

    rng = random.Random(3)
    jitter = _track(
        "stand",
        16,
        0.2,
        lambda index: (
            120 + rng.uniform(-4, 4),
            200 + rng.uniform(-4, 4),
            200 + rng.uniform(-4, 4),
            280 + rng.uniform(-4, 4),
        ),
    )
    parked, _events = engine.classify(
        jitter,
        [_zone("stand", "STAND", 0.0, 0.2, 0.8, 0.9)],
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras=_identity(jitter),
    )
    assert parked[0].activity in {"parked", "unknown"}
    assert parked[0].activity not in {"taxiing", "takeoff", "landing"}


def _estimate(name: str, steps: list[Step], camera_status: str = "estimated"):
    return estimate_method(
        name,
        steps,
        camera_status,
        frame_width=WIDTH,
        camera_reliability=0.9,
        continuity=1.0,
        turn_ref_rad=DEFAULT_SCENE_PARAMETERS.turn_ref_rad,
    )


def _steps(velocities: list[tuple[float, float]], dt: float) -> list[Step]:
    steps = []
    for index, velocity in enumerate(velocities, start=1):
        steps.append(Step(index * dt, dt, "estimated", velocity, velocity, velocity, None, None))
    return steps


def _identity(tracks: list[TrackObservation]) -> dict[int, CameraMotion]:
    camera = CameraMotion(
        status="estimated",
        homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        inlier_ratio=1,
        rms_residual_px=0.2,
        condition_number=1,
        support_span=0.8,
        note="identity background motion",
    )
    return {item.frame_index: camera for item in tracks}


def _zone(zone_id: str, zone_type: str, x1: float, y1: float, x2: float, y2: float) -> ZoneRecord:
    return ZoneRecord(
        id=zone_id,
        name=zone_id,
        zone_type=zone_type,
        visible=True,
        vertices=[
            NormPoint(x=x1, y=y1),
            NormPoint(x=x2, y=y1),
            NormPoint(x=x2, y=y2),
            NormPoint(x=x1, y=y2),
        ],
    )


def _track(track_id: str, count: int, dt: float, box, start: float = 0.0, frame: int = 0) -> list[TrackObservation]:
    rows = []
    for index in range(count):
        x1, y1, x2, y2 = box(index)
        rows.append(
            TrackObservation(
                frame_index=frame + index,
                timestamp_sec=start + index * dt,
                track_id=track_id,
                class_name="airplane",
                confidence=0.9,
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                source="tracker",
            )
        )
    return rows
