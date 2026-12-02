"""Synthetic checks for the proposed formulas and the unchanged baseline adapter."""

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.cli.research_data import main
from app.research.evidence import EvidenceTerm, Hypothesis
from app.research.experiment import (
    build_record,
    formula_parameters_from_mapping,
    parameter_mapping,
    read_experiment,
    write_experiment,
)
from app.research.experiment import ExperimentConfig
from app.research.formulas import (
    DEFAULT_PARAMETERS,
    FORMULA_IDS,
    associate_zone,
    calibration_reliability,
    compensate_motion,
    decide_activity,
    motion_consistency,
)
from app.research.interfaces import (
    ActivityInference,
    CameraMotionEstimator,
    FlowAnalyzer,
    ReliabilityModel,
    ScenePerception,
    TrajectoryFeatures,
)
from app.research.labelme import inspect_labelme, write_segmentation_index
from app.research.observation import Box, CameraMotion, FrameObservation, ObjectObservation, SemanticRegion
from app.research.pipeline import ResearchPipeline, evidence_from_frames, run_baseline
from app.schemas.analysis import TrackObservation
from app.schemas.pipeline import BoundingBox
from app.services.activity_features import extract_motions


IDENTITY = CameraMotion(
    status="estimated",
    homography=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    inlier_ratio=1,
    rms_residual_px=0,
    condition_number=1,
    support_span=1,
)
TRANSLATION = CameraMotion(
    status="estimated",
    homography=[[1, 0, 10], [0, 1, 0], [0, 0, 1]],
    inlier_ratio=1,
    rms_residual_px=0,
    condition_number=1,
    support_span=1,
)


def test_camera_compensation_removes_a_known_translation_and_keeps_raw_motion():
    identity = compensate_motion((0, 0), (10, 0), IDENTITY, 1, 100, 100)
    assert identity.status == "compensated"
    assert identity.raw_velocity_px_s == pytest.approx((10, 0))
    assert identity.compensated_velocity_px_s == pytest.approx((10, 0))
    assert identity.compensated_speed_diagonals_per_sec == pytest.approx(10 / (100**2 + 100**2) ** 0.5)

    removed = compensate_motion((0, 0), (10, 0), TRANSLATION, 1, 100, 100)
    assert removed.compensated_velocity_px_s == pytest.approx((0, 0))
    assert removed.raw_velocity_px_s == pytest.approx((10, 0))

    extra = compensate_motion((0, 0), (25, 4), TRANSLATION, 2, 100, 50)
    assert extra.compensated_velocity_px_s == pytest.approx((7.5, 2))

    missing = compensate_motion((0, 0), (10, 0), None, 1, 100, 100)
    assert missing.status == "uncompensated"
    assert missing.compensated_velocity_px_s is None
    assert missing.raw_velocity_px_s == pytest.approx((10, 0))

    ignored = compensate_motion((0, 0), (10, 0), IDENTITY.model_copy(update={"status": "unavailable"}), 1, 100, 100)
    assert ignored.status == "uncompensated"

    singular = compensate_motion((0, 0), (10, 0), IDENTITY.model_copy(update={"homography": [[1, 0, 0], [0, 1, 0], [1, 0, 0]]}), 1, 100, 100)
    assert singular.status == "invalid"
    assert singular.compensated_velocity_px_s is None
    assert singular.raw_velocity_px_s == pytest.approx((10, 0))

    assert compensate_motion((0, 0), (10, 0), IDENTITY, 0, 100, 100).status == "invalid"
    assert compensate_motion((0, 0), (float("nan"), 0), IDENTITY, 1, 100, 100).status == "invalid"
    bad_size = compensate_motion((0, 0), (10, 0), IDENTITY, 1, 0, 100)
    assert bad_size.status == "compensated"
    assert bad_size.compensated_speed_diagonals_per_sec is None


def test_motion_consistency_accepts_a_steady_direction_and_abstains_when_short():
    steady, resultant, cv, reason = motion_consistency([(1, 0), (1, 0), (1, 0)])
    assert steady == pytest.approx(1)
    assert resultant == pytest.approx(1)
    assert cv == pytest.approx(0)
    assert reason == ""

    opposed, opposed_resultant, _cv, _reason = motion_consistency([(1, 0), (1, 0), (-1, 0), (-1, 0)])
    assert opposed == pytest.approx(0)
    assert opposed_resultant == pytest.approx(0)

    varied, varied_resultant, varied_cv, _reason = motion_consistency([(1, 0), (2, 0), (3, 0)])
    assert varied_resultant == pytest.approx(1)
    mean = 2
    std = ((1 + 0 + 1) / 3) ** 0.5
    expected_cv = std / mean
    penalty = math.exp(-(expected_cv - 0.25) / 0.5)
    assert varied_cv == pytest.approx(expected_cv)
    assert varied == pytest.approx(penalty)

    score, _resultant, _cv, short_reason = motion_consistency([(1, 0), (1, 0)])
    assert score is None
    assert "fewer than 3" in short_reason
    stopped, _a, _b, stopped_reason = motion_consistency([(0, 0), (0, 0), (0, 0), (0, 0)])
    assert stopped is None
    assert "fewer than 3" in stopped_reason


def test_zone_association_picks_the_smallest_polygon_and_abstains_on_ties():
    large = _region("apron", [(0, 0), (100, 0), (100, 100), (0, 100)])
    small = _region("lawn", [(40, 40), (60, 40), (60, 60), (40, 60)])
    label, reason = associate_zone((50, 50), [large, small])
    assert label == "lawn"
    assert reason == "smallest containing region"
    assert associate_zone((5, 5), [large, small])[0] == "apron"
    assert associate_zone((200, 200), [large, small])[0] is None

    same = _region("other", [(40, 40), (60, 40), (60, 60), (40, 60)])
    tied, tied_reason = associate_zone((50, 50), [small, same])
    assert tied is None
    assert "equal area" in tied_reason

    degenerate = _region("line", [(0, 0), (10, 0), (20, 0)])
    assert associate_zone((5, 0), [degenerate, large])[0] == "apron"
    assert associate_zone((float("nan"), 0), [large])[0] is None


def test_activity_confidence_abstains_without_required_evidence_and_does_not_fill_a_default():
    ready = Hypothesis(
        name="move",
        terms=[
            EvidenceTerm(name="motion", support=1, conflict=0, required=True),
            EvidenceTerm(name="zone", support=0.5, conflict=0, weight=1),
        ],
    )
    missing = Hypothesis(
        name="move",
        terms=[EvidenceTerm(name="motion", support=None, required=True)],
    )
    conflicted = Hypothesis(
        name="hold",
        terms=[EvidenceTerm(name="motion", support=1, conflict=1, required=True)],
    )
    weak = Hypothesis(name="hold", terms=[EvidenceTerm(name="motion", support=0.2, required=True)])
    other = Hypothesis(name="move", terms=[EvidenceTerm(name="motion", support=0.2, required=True)])

    chosen = decide_activity([ready])
    assert chosen.abstained is False
    assert chosen.activity == "move"
    assert chosen.confidence == pytest.approx(0.75)

    refused = decide_activity([missing])
    assert refused.abstained is True
    assert refused.activity is None
    assert refused.confidence is None

    blocked = decide_activity([conflicted])
    assert blocked.abstained is True
    assert blocked.hypotheses[0].confidence == pytest.approx(0)

    below = decide_activity([weak])
    assert below.activity is None
    assert any("below" in reason for reason in below.reasons)

    tie = decide_activity([weak, other])
    assert tie.activity is None
    assert any("tie" in reason for reason in tie.reasons)
    assert decide_activity([]).activity is None

    optional = Hypothesis(
        name="move",
        terms=[
            EvidenceTerm(name="motion", support=1, required=True),
            EvidenceTerm(name="zone", support=None, required=False),
        ],
    )
    filled = decide_activity([optional])
    assert filled.abstained is True
    assert filled.activity is None
    assert filled.hypotheses[0].confidence == pytest.approx(0.5)


def test_calibration_reliability_uses_supplied_numbers_and_abstains_when_one_is_missing():
    value, reason = calibration_reliability(IDENTITY)
    assert value == pytest.approx(1)
    assert reason == ""

    poor = IDENTITY.model_copy(update={"rms_residual_px": 50, "inlier_ratio": 0.5, "condition_number": 100, "support_span": 0.1})
    lowered, _reason = calibration_reliability(poor)
    assert lowered is not None
    assert lowered < 0.05

    missing, missing_reason = calibration_reliability(IDENTITY.model_copy(update={"rms_residual_px": None}))
    assert missing is None
    assert "missing" in missing_reason
    assert calibration_reliability(None)[0] is None


def test_baseline_adapter_matches_extract_motions_and_proposed_evidence_does_not_change_it():
    tracks = [
        _track(0, 0),
        _track(1, 10),
        _track(2, 20),
        _track(3, 30),
    ]
    first = extract_motions(tracks, [], frame_width=100, frame_height=50)
    assert run_baseline(tracks, [], frame_width=100, frame_height=50)[0].steps[0].pixel_speed == pytest.approx(10)
    evidence_from_frames(_frames_for_tracks(), "t1")
    second = extract_motions(tracks, [], frame_width=100, frame_height=50)
    assert asdict(first[0]) == asdict(second[0])
    assert first[0].steps[0].norm_speed == pytest.approx(0.1)
    assert first[0].camera_motion is False


def test_pipeline_builds_separate_evidence_and_abstains_without_a_hypothesis():
    pipeline = ResearchPipeline()
    assert isinstance(pipeline, ScenePerception)
    assert isinstance(pipeline, CameraMotionEstimator)
    assert isinstance(pipeline, FlowAnalyzer)
    assert isinstance(pipeline, TrajectoryFeatures)
    assert isinstance(pipeline, ActivityInference)
    assert isinstance(pipeline, ReliabilityModel)

    frames = _moving_frames(IDENTITY)
    evidence = pipeline.extract(frames, "plane-1")
    assert evidence.abstained is False
    assert evidence.motion_consistency == pytest.approx(1)
    assert evidence.zone_label == "apron"
    assert evidence.calibration_reliability == pytest.approx(1)
    assert evidence.uncertainty == pytest.approx(0)
    assert evidence.steps[0].compensated_velocity_px_s == pytest.approx((10, 0))
    assert any("not ground speed" in note for note in evidence.notes)

    decision = pipeline.infer(evidence)
    assert decision.abstained is True
    assert decision.activity is None

    stopped = pipeline.extract(_moving_frames(IDENTITY, step=0), "plane-1")
    assert stopped.abstained is True
    assert stopped.motion_consistency is None

    bare = pipeline.extract(_moving_frames(CameraMotion()), "plane-1")
    assert bare.abstained is True
    assert any("compensation unavailable" in reason for reason in bare.reasons)
    assert bare.calibration_reliability is None
    assert bare.uncertainty is None
    assert pipeline.assess(CameraMotion(), bare) is None
    assert pipeline.estimate(frames[0], frames[1]).homography == IDENTITY.homography


def test_experiment_record_is_provenance_and_not_a_measurement(tmp_path: Path):
    parameters = parameter_mapping(DEFAULT_PARAMETERS)
    config = ExperimentConfig(
        experiment_id="proposed-synthetic-1",
        method="proposed-evidence",
        seed=4101,
        parameters=parameters,
        dataset_ids=["labelme-local"],
        formula_ids=list(FORMULA_IDS),
        notes="Synthetic specification check.",
    )
    record = build_record(config, created_at="2026-11-22T00:00:00+00:00", code_revision="abc")
    assert record.measured is False
    assert "not a measured accuracy" in record.statement
    path = write_experiment(tmp_path, record)
    loaded = read_experiment(path)
    assert loaded == record
    assert not list(tmp_path.glob("*.tmp"))
    again = build_record(config, created_at="2026-11-22T00:00:00+00:00", code_revision="abc")
    assert again.input_hashes["config"] == record.input_hashes["config"]
    restored = formula_parameters_from_mapping(loaded.config.parameters)
    assert restored == DEFAULT_PARAMETERS

    with pytest.raises(ValidationError):
        ExperimentConfig(experiment_id="Proposed", method="baseline-temporal-rules", seed=1, formula_ids=["abstention"])
    with pytest.raises(ValidationError):
        ExperimentConfig(experiment_id="proposed-empty", method="proposed-evidence", seed=1, formula_ids=[])
    with pytest.raises(ValueError):
        formula_parameters_from_mapping({"min_steps": 3.5})


def test_labelme_inspection_keeps_case_track_gaps_and_blocks_training(tmp_path: Path):
    folder = tmp_path / "003"
    folder.mkdir()
    _write_labelme(folder / "004_0000.json", "Lawn", width=1440, height=1080)
    _write_labelme(folder / "004_0001.json", "lawn", width=1440, height=1080)
    (folder / "004_0000.jpg").write_bytes(b"jpg")

    inspection = inspect_labelme([folder])
    assert inspection.frames == 2
    assert inspection.paired == 1
    assert inspection.group_id_present == 0
    assert inspection.non_polygon == 0
    assert inspection.raw_labels["Lawn"] == 1
    assert inspection.raw_labels["lawn"] == 1
    assert inspection.casefolded_labels["lawn"] == 2
    assert inspection.folders[0].filename_prefixes == {"004": 2}
    assert inspection.folders[0].sizes == {"1440x1080": 2}
    assert any("no activity" in note.lower() or "activity key" in note.lower() for note in inspection.notes)

    destination = tmp_path / "index" / "segmentation.jsonl"
    counts = write_segmentation_index([folder], destination)
    assert counts == {"frames": 2, "polygons": 2}
    rows = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["sequence_id"] == "003"
    assert rows[0]["image_name"] == "004_0000.jpg"
    assert rows[0]["track_id"] is None
    assert rows[0]["activity"] is None
    assert rows[0]["suitable_for_training"] is False
    assert rows[0]["polygons"][0]["group_id"] is None
    assert "normalized" in rows[0]["reason"]

    assert main(["inspect-labelme", "--root", str(folder)]) == 0
    assert main(["inspect-labelme", "--root", str(tmp_path / "missing")]) == 2


def _region(label: str, points: list[tuple[float, float]]) -> SemanticRegion:
    return SemanticRegion(label=label, polygon=points)


def _track(index: int, x_coord: float) -> TrackObservation:
    return TrackObservation(
        track_id="t1",
        frame_index=index,
        timestamp_sec=float(index),
        bbox=BoundingBox(x1=x_coord, y1=10, x2=x_coord + 20, y2=30),
        confidence=0.5,
        class_name="airplane",
    )


def _frames_for_tracks() -> list[FrameObservation]:
    return [
        FrameObservation(
            frame_index=index,
            timestamp_sec=float(index),
            width=100,
            height=50,
            objects=[
                ObjectObservation(
                    local_id="t1",
                    label="airplane",
                    box=Box(x1=float(index * 10), y1=10, x2=float(index * 10 + 20), y2=30),
                    source="tracker",
                )
            ],
        )
        for index in range(4)
    ]


def _moving_frames(camera: CameraMotion, step: float = 10) -> list[FrameObservation]:
    region = [_region("apron", [(0, 0), (400, 0), (400, 300), (0, 300)])]
    frames = []
    for index in range(4):
        origin = index * step
        frames.append(
            FrameObservation(
                frame_index=index,
                timestamp_sec=float(index),
                width=400,
                height=300,
                objects=[
                    ObjectObservation(
                        local_id="plane-1",
                        label="plane",
                        box=Box(x1=origin, y1=40, x2=origin + 20, y2=80),
                        confidence=0.4,
                        source="tracker",
                    )
                ],
                regions=region,
                camera=camera,
            )
        )
    return frames


def _write_labelme(path: Path, label: str, width: int, height: int) -> None:
    path.write_text(
        json.dumps(
            {
                "version": "0.3.3",
                "flags": {},
                "shapes": [
                    {
                        "label": label,
                        "points": [[0, 0], [10, 0], [10, 10]],
                        "group_id": None,
                        "shape_type": "polygon",
                        "flags": {},
                    }
                ],
                "imagePath": path.with_suffix(".jpg").name,
                "imageData": None,
                "imageHeight": height,
                "imageWidth": width,
            }
        ),
        encoding="utf-8",
    )
