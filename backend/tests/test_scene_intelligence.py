"""Scene intelligence checks. Synthetic tracks are not an accuracy claim."""

import math

import cv2
import numpy as np
import pytest

from app.research.camera_motion import estimate_camera_motion
from app.research.formulas import axis_alignment, ols_slope, polygon_axis, scale_stability
from app.research.observation import CameraMotion
from app.research.scene_engine import (
    SceneActivityEngine,
    commit_activities,
    evaluate_against_annotations,
    run_ablations,
)
from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import BoundingBox
from app.schemas.zones import NormPoint, ZoneRecord

WIDTH = 640
HEIGHT = 480
ENGINE = SceneActivityEngine()


def test_static_camera_keeps_object_motion_and_a_pan_is_removed():
    still = _texture(0)
    same = _texture(0)
    static = estimate_camera_motion(still, same)
    assert static.status == "estimated"
    assert static.homography is not None
    assert static.homography[0][2] == pytest.approx(0, abs=1.0)
    assert static.homography[1][2] == pytest.approx(0, abs=1.0)

    shifted = _texture(8)
    pan = estimate_camera_motion(still, shifted)
    assert pan.status == "estimated"
    assert pan.homography is not None
    assert pan.homography[0][2] == pytest.approx(8, abs=1.5)
    assert pan.inlier_ratio is not None and pan.inlier_ratio >= 0.45
    assert pan.rms_residual_px is not None and pan.rms_residual_px <= 6

    exact_pan = pan.model_copy(update={"homography": [[1, 0, 8], [0, 1, 0], [0, 0, 1]], "rms_residual_px": 0.2, "inlier_ratio": 1, "support_span": 0.8, "condition_number": 1})
    moved_with_camera = _track("plane", 12, 0.2, lambda index: (20 + index * 8, 40, 60 + index * 8, 80))
    intervals, _events = ENGINE.classify(
        moved_with_camera,
        [_zone("stand", "STAND", 0.0, 0.0, 1.0, 1.0)],
        "job",
        frame_width=160,
        frame_height=120,
        cameras={item.frame_index: exact_pan for item in moved_with_camera},
    )
    assert intervals[0].activity == "parked"
    assert intervals[0].metric_speed_mps is None
    assert any("not ground speed" in line.lower() or "metric" in line.lower() for line in intervals[0].motion_features)


def test_camera_compensation_failure_and_noise_do_not_invent_motion():
    rng = np.random.default_rng(1)
    previous = rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)
    current = rng.integers(0, 255, (90, 120, 3), dtype=np.uint8)
    failed = estimate_camera_motion(previous, current)
    assert failed.status in {"unavailable", "invalid"}

    rejected = CameraMotion(status="invalid", note="affine rejected: RMS residual is above the gate")
    tracks = _track("plane", 10, 0.25, lambda index: (40 + index * 12, 200, 100 + index * 12, 260))
    intervals, _events = ENGINE.classify(
        tracks,
        [_zone("taxi", "TAXIWAY", 0.0, 0.2, 1.0, 0.9)],
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras={item.frame_index: rejected for item in tracks},
    )
    assert intervals[0].activity == "unknown"
    assert intervals[0].camera_motion_status == "invalid"
    assert intervals[0].unknown_reason is not None
    assert "rejected" in intervals[0].unknown_reason.lower()


def test_stationary_aircraft_on_a_stand_is_parked_and_an_empty_zone_abstains():
    parked = _track("plane", 11, 0.25, lambda index: (100, 200, 180, 280))
    stand = [_zone("stand", "STAND", 0.0, 0.2, 0.6, 0.9)]
    intervals, events = ENGINE.classify(parked, stand, "job", frame_width=WIDTH, frame_height=HEIGHT, cameras={})
    assert intervals[0].activity == "parked"
    assert intervals[0].status == "confirmed"
    assert intervals[0].track_id == "plane"
    assert intervals[0].evidence_score >= 0.62
    assert intervals[0].reliability is not None
    assert intervals[0].motion_features
    assert events[0].event_type == "PARKING_OBSERVED"
    assert events[0].counts_as_operation is False

    bare, _events = ENGINE.classify(parked, [], "job", frame_width=WIDTH, frame_height=HEIGHT, cameras={})
    assert bare[0].activity == "unknown"
    assert bare[0].unknown_reason is not None
    assert "zone" in bare[0].unknown_reason.lower()


def test_constant_taxi_acceleration_and_ambiguous_runway_motion():
    taxiway = [_zone("taxi", "TAXIWAY", 0.0, 0.2, 1.0, 0.9)]
    taxi = _track("taxi", 10, 0.25, lambda index: (30 + index * 28, 220, 90 + index * 28, 280))
    cameras = _identity(taxi)
    taxi_labels, _events = ENGINE.classify(taxi, taxiway, "job", frame_width=WIDTH, frame_height=HEIGHT, cameras=cameras)
    assert taxi_labels[0].activity == "taxiing"
    assert taxi_labels[0].status == "confirmed"

    runway = [_zone("runway", "RUNWAY", 0.0, 0.35, 1.0, 0.7)]
    takeoff = _track("off", 14, 0.2, lambda index: (40 + index * index * 2, 200, 90 + index * index * 2, 250))
    takeoff_labels, takeoff_events = ENGINE.classify(
        takeoff,
        runway,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras=_identity(takeoff),
    )
    assert takeoff_labels[0].activity == "takeoff"
    assert takeoff_events[0].event_type == "TAKEOFF_CANDIDATE"
    assert takeoff_labels[0].ground_contact_evidence == "insufficient"

    landing = _track("land", 14, 0.2, lambda index: (40 + (28 * index - 0.9 * index * index), 180, 110 + (28 * index - 0.9 * index * index), 250))
    landing_labels, landing_events = ENGINE.classify(
        landing,
        runway,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras=_identity(landing),
    )
    assert landing_labels[0].activity == "landing"
    assert landing_events[0].event_type == "LANDING_CANDIDATE"

    coasting = _track("coast", 12, 0.2, lambda index: (40 + index * 16, 200, 100 + index * 16, 250))
    ambiguous, _events = ENGINE.classify(
        coasting,
        runway,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras=_identity(coasting),
    )
    assert ambiguous[0].activity == "unknown"
    assert ambiguous[0].metric_speed_mps is None


def test_missing_detections_timestamps_and_identities_stay_separate():
    gap = _track("gap", 4, 0.25, lambda index: (100, 200, 160, 260))
    gap += _track("gap", 4, 0.25, lambda index: (100, 200, 160, 260), start=4.0, frame=20)
    pieces, _events = ENGINE.classify(gap, [_zone("stand", "STAND", 0.0, 0.0, 1.0, 1.0)], "job", frame_width=WIDTH, frame_height=HEIGHT)
    assert len(pieces) == 2
    assert pieces[0].end_timestamp_sec < pieces[1].start_timestamp_sec
    assert {item.activity for item in pieces} == {"unknown"}
    assert all(item.track_id == "gap" for item in pieces)

    left = _track("left", 10, 0.25, lambda index: (20 + index * 20, 80, 70 + index * 20, 130))
    right = _track("right", 10, 0.25, lambda index: (20 + index * 20, 300, 70 + index * 20, 350))
    separate, _events = ENGINE.classify(left + right, [_zone("taxi", "TAXIWAY", 0.0, 0.0, 1.0, 1.0)], "job", frame_width=WIDTH, frame_height=HEIGHT, cameras=_identity(left + right))
    assert {item.track_id for item in separate} == {"left", "right"}

    repeated = _track("bad", 8, 0.25, lambda index: (40 + index * 10, 200, 90 + index * 10, 250))
    for item in repeated[3:]:
        item.timestamp_sec = repeated[2].timestamp_sec
    invalid, _events = ENGINE.classify(repeated, [_zone("taxi", "TAXIWAY", 0.0, 0.0, 1.0, 1.0)], "job", frame_width=WIDTH, frame_height=HEIGHT)
    assert invalid[0].activity == "unknown"
    assert invalid[0].unknown_reason is not None
    assert "timestamp" in invalid[0].unknown_reason.lower()

    short, _events = ENGINE.classify(
        _track("short", 3, 0.1, lambda index: (100, 200, 150, 250)),
        [_zone("stand", "STAND", 0.0, 0.0, 1.0, 1.0)],
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
    )
    assert short[0].activity == "unknown"


def test_transition_constraints_block_a_single_frame_and_an_illegal_jump():
    parked = ["parked"] * 4
    flicker = commit_activities(
        parked + ["takeoff"] + parked,
        [0.9] * 9,
        [index * 0.5 for index in range(9)],
        [2 + index * 0.5 for index in range(9)],
    )
    assert "takeoff" not in flicker

    illegal = commit_activities(
        ["parked"] * 4 + ["landing"] * 4,
        [0.9] * 8,
        [index * 0.5 for index in range(8)],
        [2 + index * 0.5 for index in range(8)],
    )
    assert "landing" not in illegal

    allowed = commit_activities(
        ["taxiing"] * 3 + ["takeoff"] * 4,
        [0.9] * 7,
        [index * 0.5 for index in range(7)],
        [2 + index * 0.5 for index in range(7)],
    )
    assert allowed[-1] == "takeoff"


def test_unverified_homography_never_reports_metric_speed_and_ablations_share_inputs():
    tracks = _track("plane", 11, 0.25, lambda index: (100, 200, 180, 280))
    zones = [_zone("stand", "STAND", 0.0, 0.2, 0.6, 0.9)]
    intervals, _events = ENGINE.classify(
        tracks,
        zones,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras={},
        metric_calibration=False,
    )
    assert intervals[0].metric_speed_mps is None
    assert any("not a surveyed" in line for line in intervals[0].motion_features)

    verified_flag, _events = ENGINE.classify(
        tracks,
        zones,
        "job",
        frame_width=WIDTH,
        frame_height=HEIGHT,
        cameras={},
        metric_calibration=True,
    )
    assert verified_flag[0].metric_speed_mps is None

    ablations = run_ablations(tracks, zones, {}, analysis_id="job", frame_width=WIDTH, frame_height=HEIGHT)
    assert set(ablations) == {"A", "B", "C", "D"}
    assert ablations["A"][0].activity == "parked"
    assert ablations["D"][0].activity == "parked"
    report = evaluate_against_annotations(
        ablations,
        [
            {
                "start_timestamp_sec": 0.0,
                "end_timestamp_sec": 2.5,
                "activity": "parked",
                "track_id": "plane",
                "annotator_id": "one",
            }
        ],
    )
    assert report["accuracy_established"] is False
    assert "not a validated accuracy" in report["ground_truth_note"]
    assert report["methods"]["D"]["per_class"]["parked"]["precision"] == 1
    assert report["methods"]["D"]["abstention_rate"] == 0
    assert report["methods"]["D"]["transition_stability"]["illegal"] == 0
    empty = evaluate_against_annotations(ablations, [])
    assert empty["accuracy_established"] is False
    assert "No activity annotations" in empty["ground_truth_note"]


def test_trajectory_formulas_cover_acceleration_alignment_and_scale():
    assert ols_slope([0, 1, 2, 3], [0, 2, 4, 6]) == pytest.approx(2)
    assert ols_slope([0, 0, 0], [1, 2, 3]) is None
    assert axis_alignment(0.0, math.pi) == pytest.approx(1)
    assert axis_alignment(0.0, math.pi / 2) == pytest.approx(0)
    assert axis_alignment(None, 0.0) is None
    angle, ratio = polygon_axis([(0, 0), (100, 0), (100, 10), (0, 10)])
    assert angle == pytest.approx(0, abs=1e-6)
    assert ratio is not None and ratio >= 2
    assert scale_stability([10, 10, 10, 10]) == pytest.approx(1)
    assert scale_stability([10]) is None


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


def _texture(shift: int) -> np.ndarray:
    image = np.zeros((120, 160), dtype=np.uint8)
    for y in range(120):
        for x in range(160):
            image[y, x] = 220 if ((x // 8) + (y // 8)) % 2 == 0 else 25
    moved = np.zeros_like(image)
    if shift <= 0:
        moved[:] = image
    else:
        moved[:, shift:] = image[:, :-shift]
        moved[:, :shift] = image[:, :shift]
    return cv2.cvtColor(moved, cv2.COLOR_GRAY2BGR)


def _zone(zone_id: str, zone_type: str, x1: float, y1: float, x2: float, y2: float) -> ZoneRecord:
    return ZoneRecord(
        id=zone_id,
        name=zone_id,
        zone_type=zone_type,  # type: ignore[arg-type]
        vertices=[NormPoint(x=x1, y=y1), NormPoint(x=x2, y=y1), NormPoint(x=x2, y=y2), NormPoint(x=x1, y=y2)],
    )


def _track(track_id: str, count: int, step: float, box_at, *, start: float = 0.0, frame: int = 0) -> list[TrackObservation]:
    return [
        TrackObservation(
            track_id=track_id,
            frame_index=frame + index,
            timestamp_sec=start + index * step,
            bbox=BoundingBox(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
            confidence=0.9,
            class_name="airplane",
            source="tracker",
            status="tracked",
        )
        for index, box in ((index, box_at(index)) for index in range(count))
    ]
