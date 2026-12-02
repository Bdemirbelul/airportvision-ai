import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app.schemas.analysis import TrackObservation
from app.schemas.detection_benchmark import (
    ConfidenceSummary,
    DiagnosticBox,
    ExperimentRecord,
    GapSummary,
    LocalizationSummary,
    RawFrameShift,
    RuntimeSummary,
    StabilitySummary,
)
from app.schemas.pipeline import BoundingBox, Detection
from app.services.detector import FrameObservation
from app.services.detection_benchmark import (
    ExperimentSpec,
    assert_consistent_settings,
    build_recommendation,
    chain_primary,
    diagnostic_score,
    fingerprint_weights,
    format_comparison_table,
    gap_summary,
    localization_summary,
    nearest_frame_index,
    percentile,
    render_montage,
    run_benchmark_frames,
    select_review_frames,
    stability_summary,
)
from app.services.tracker import DetectionBatch

MIG_FPS = 29.97002997002997


def test_mig_priority_times_land_on_the_stored_frame_clock():
    assert nearest_frame_index(3.5, MIG_FPS, 302) == 105
    assert nearest_frame_index(4.6, MIG_FPS, 302) == 138
    assert nearest_frame_index(6.6, MIG_FPS, 302) == 198


def test_confidence_percentile_and_internal_gaps():
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    flags = [False, False, True, True, False, False, True, False]
    summary = gap_summary(flags, [index / 10 for index in range(len(flags))])
    assert summary.leading_empty_frames == 2
    assert summary.internal_gap_frames == 2
    assert summary.internal_gap_runs[0].start_frame == 4
    assert summary.internal_gap_runs[0].length == 2
    assert summary.longest_run_frames == 2
    assert summary.trailing_empty_frames == 1


def test_chain_follows_the_overlapping_box_instead_of_a_brighter_distractor():
    aircraft = _box(0, 0, 10, 10, 0.9)
    moved = _box(1, 1, 11, 11, 0.4)
    distractor = _box(40, 40, 50, 50, 0.99)
    chain = chain_primary([[aircraft], [moved, distractor]])
    assert chain[0] is not None and chain[1] is not None
    assert chain[0].x1 == 0
    assert chain[1].x1 == 1
    stability = stability_summary(chain)
    assert stability.linked_steps == 1
    assert stability.median_link_iou is not None
    assert stability.median_link_iou > 0.5


def test_full_width_and_nested_boxes_stay_review_candidates():
    tight = _box(10, 10, 30, 30, 0.8)
    wide = _box(0, 0, 90, 40, 0.3)
    isolated = _box(70, 70, 80, 80, 0.2)
    summary = localization_summary([[tight, wide], [tight, isolated]], frame_width=100, frame_height=100)
    assert summary.full_width_detections == 1
    assert summary.overlapping_or_nested_frames == 1
    assert summary.isolated_extra_detections == 1
    assert "confirmed false positives" in summary.note


def test_review_frames_keep_priority_times_gaps_and_overlap():
    frame_count = 220
    first = [[_box(0, 0, 8, 8, 0.4)] if index in {40, 80} else [] for index in range(frame_count)]
    first[80] = [_box(0, 0, 8, 8, 0.4), _box(0, 0, 90, 40, 0.3)]
    second = [list(items) for items in first]
    second[10] = [_box(1, 1, 9, 9, 0.6)]
    selected = select_review_frames(
        frame_count,
        30,
        {"yolo11n-640": first, "yolo11s-640": second},
        frame_width=100,
    )
    indexes = {item.frame_index: item.reasons for item in selected}
    assert 105 in indexes
    assert 138 in indexes
    assert 198 in indexes
    assert any(label.startswith("priority-3.5") for label in indexes[105])
    assert 40 in indexes and "detection-disappears" in indexes[40]
    assert 41 in indexes and "detection-disappears" in indexes[41]
    assert "full-width-box" in indexes[80]
    assert "overlapping-or-nested-boxes" in indexes[80]
    assert "model-disagreement" in indexes[10]


def test_experiments_share_frames_and_leave_protected_files_unchanged(tmp_path):
    protected = tmp_path / "analyses"
    protected.mkdir()
    sentinel = protected / "job.json"
    sentinel.write_text("original-analysis", encoding="utf-8")
    digest = hashlib.sha256(b"original-analysis").hexdigest()
    frames = [_pattern(index) for index in range(4)]
    seen: list[tuple[int, int]] = []
    output = tmp_path / "diagnostics" / "run"
    manifest = run_benchmark_frames(
        frames,
        10,
        [
            (_spec("yolo11n", 640), lambda: _Scripted(seen, tracks=_tracks())),
            (_spec("yolo11s", 640), lambda: _Scripted(seen)),
        ],
        output,
        upload_id="upload-1",
        video_file="clip.mp4",
        video_sha256="video-sha",
        protected_dirs=[protected],
        preserved_files={"analysis": sentinel},
        preserved_analysis_id="job-1",
        write_video=True,
    )
    assert sentinel.read_text(encoding="utf-8") == "original-analysis"
    assert manifest.preserved_files["analysis"] == digest
    assert manifest.recommendation.deploy is False
    assert manifest.metrics_not_established == ["precision", "recall", "mAP"]
    assert [item[0] for item in seen] == [0, 1, 2, 3, 0, 1, 2, 3]
    assert seen[0][1] == seen[4][1]
    summary = json.loads((output / "experiments" / "yolo11n-640" / "summary.json").read_text(encoding="utf-8"))
    frame_file = json.loads((output / "experiments" / "yolo11n-640" / "frames.json").read_text(encoding="utf-8"))
    assert summary["videoSha256"] == "video-sha"
    assert summary["confidence"] == 0.25
    assert summary["iou"] == 0.45
    assert summary["frameStride"] == 1
    assert summary["trackerSettings"]["trackBuffer"] == 12
    assert summary["source"] == "detection-benchmark"
    assert [frame["frameIndex"] for frame in frame_file["frames"]] == [0, 1, 2, 3]
    assert summary["tracks"]["fragmentation"]["fragmentedTracks"] == 1
    assert summary["tracks"]["shortTracks"] == 1
    stored = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    _assert_no_accuracy_keys(stored)
    assert stored["recommendation"]["deploy"] is False
    assert stored["preservedAnalysisId"] == "job-1"
    review = next(output.glob("review/*.png"))
    image = _read_image(review)
    assert image is not None and image.size > 0
    assert int(image.max()) > 200
    assert "yolo11n-640" in format_comparison_table(manifest.comparison)


def test_below_threshold_boxes_stay_out_of_the_production_count(tmp_path):
    batch = DetectionBatch(
        np.array([[1, 1, 12, 12], [2, 2, 8, 8]], dtype=np.float32),
        np.array([0.42, 0.12], dtype=np.float32),
        np.array([4, 4], dtype=np.float32),
    )
    manifest = run_benchmark_frames(
        [_pattern(0)],
        10,
        [(_spec("yolo11n", 640), lambda: _Scripted([], batch=batch, production_confidence=0.42))],
        tmp_path / "diagnostics",
        upload_id="upload-1",
        video_file="clip.mp4",
        video_sha256="video-sha",
        protected_dirs=[],
        write_video=False,
    )
    row = manifest.comparison[0]
    assert row.detection_count == 1
    assert row.below_threshold_count == 1
    assert row.maximum_confidence == pytest.approx(0.42)
    probe = next(item for item in manifest.comparison)
    assert probe.below_threshold_count == 1


def test_benchmark_refuses_to_write_into_an_analysis_directory(tmp_path):
    protected = tmp_path / "analyses"
    protected.mkdir()
    sentinel = protected / "job.json"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(RuntimeError, match="outside"):
        run_benchmark_frames(
            [_pattern(0)],
            10,
            [(_spec("yolo11n", 640), lambda: _Scripted([]))],
            protected / "sneaky",
            upload_id="upload-1",
            video_file="clip.mp4",
            video_sha256="video-sha",
            protected_dirs=[protected],
        )
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (protected / "sneaky").exists()


def test_confidence_and_iou_stay_consistent_across_experiments():
    with pytest.raises(ValueError, match="IoU"):
        assert_consistent_settings([_spec("yolo11n", 640), _spec("yolo11s", 640, iou=0.7)])


def test_a_failed_model_does_not_replace_a_finished_one(tmp_path):
    protected = tmp_path / "analyses"
    protected.mkdir()
    sentinel = protected / "job.json"
    sentinel.write_text("keep", encoding="utf-8")
    manifest = run_benchmark_frames(
        [_pattern(index) for index in range(2)],
        10,
        [
            (_spec("yolo11n", 640), lambda: _Broken()),
            (_spec("yolo11s", 640), lambda: _Scripted([])),
        ],
        tmp_path / "diagnostics",
        upload_id="upload-1",
        video_file="clip.mp4",
        video_sha256="video-sha",
        protected_dirs=[protected],
        preserved_files={"analysis": sentinel},
        write_video=False,
    )
    assert "yolo11n-640" in manifest.failed_experiments
    assert [row.experiment_id for row in manifest.comparison] == ["yolo11s-640"]
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_recommendation_does_not_rank_by_detection_count():
    crowded = _finished(
        "yolo11n-640",
        "yolo11n",
        640,
        internal_gaps=50,
        detections=100,
        full_width=40,
        link_iou=0.2,
    )
    stable = _finished(
        "yolo11m-960",
        "yolo11m",
        960,
        internal_gaps=10,
        detections=30,
        full_width=0,
        link_iou=0.8,
    )
    assert diagnostic_score(crowded) > diagnostic_score(stable)
    recommendation = build_recommendation([crowded, stable], RawFrameShift(translation="low", frame_samples=8))
    assert recommendation.deploy is False
    assert recommendation.next_experiment == "yolo11m-960"
    assert any("Occlusion" in item for item in recommendation.hypotheses)
    assert "precision" not in recommendation.selection_rule


def test_close_scores_keep_the_smaller_input():
    smaller = _finished("yolo11n-640", "yolo11n", 640, internal_gaps=10, detections=10, full_width=0, link_iou=0.6)
    larger = _finished("yolo11m-960", "yolo11m", 960, internal_gaps=9, detections=10, full_width=0, link_iou=0.62)
    assert diagnostic_score(smaller) == pytest.approx(0.30)
    assert diagnostic_score(larger) == pytest.approx(0.28)
    recommendation = build_recommendation([larger, smaller], RawFrameShift(translation="uncertain", frame_samples=0))
    assert recommendation.next_experiment == "yolo11n-640"


def test_weights_fingerprint_uses_the_loaded_file(tmp_path):
    weights = tmp_path / "yolo11s.pt"
    weights.write_bytes(b"official-weights")

    class Dummy:
        _model = type("Model", (), {"ckpt_path": str(weights)})()

    name, digest = fingerprint_weights(Dummy(), tmp_path, "yolo11s.pt")
    assert name == "yolo11s.pt"
    assert digest == hashlib.sha256(b"official-weights").hexdigest()


def test_montage_draws_the_model_name_and_confidence():
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    from app.services.detection_benchmark import Panel

    image = render_montage(
        frame,
        [
            Panel(
                model_name="yolo11n",
                title="yolo11n 640  det=1  low=0  1.0ms",
                color=(40, 140, 255),
                detections=[_box(4, 4, 20, 16, 0.42)],
                below=[],
            )
        ],
        ["yolo11n review", "frame 0  t=0.000s"],
        panel_width=96,
    )
    assert image.shape[0] > 24
    assert int(image.max()) > 200
    assert np.any(np.all(image == np.array([40, 140, 255], dtype=np.uint8), axis=2))


def _box(x1: float, y1: float, x2: float, y2: float, confidence: float) -> DiagnosticBox:
    return DiagnosticBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence, class_name="airplane", class_id=4)


def _spec(model: str, image_size: int, iou: float = 0.45) -> ExperimentSpec:
    return ExperimentSpec(
        model_name=model,
        weights=f"{model}.pt",
        image_size=image_size,
        confidence=0.25,
        iou=iou,
        class_names=("airplane", "aircraft", "plane"),
        tracker_buffer=12,
    )


def _pattern(index: int) -> np.ndarray:
    frame = np.zeros((24, 32, 3), dtype=np.uint8)
    frame[:, index : index + 4, 1] = 220
    return frame


def _tracks() -> list[TrackObservation]:
    return [
        TrackObservation(
            track_id="7",
            frame_index=0,
            timestamp_sec=0.0,
            bbox=BoundingBox(x1=1, y1=1, x2=8, y2=8),
            confidence=0.4,
            class_name="airplane",
            class_id=4,
            source="tracker",
            status="new",
        ),
        TrackObservation(
            track_id="7",
            frame_index=3,
            timestamp_sec=3.0,
            bbox=BoundingBox(x1=2, y1=2, x2=9, y2=9),
            confidence=0.5,
            class_name="airplane",
            class_id=4,
            source="tracker",
            status="tracked",
        ),
    ]


class _Scripted:
    def __init__(self, sink: list[tuple[int, int]], batch: DetectionBatch | None = None, production_confidence: float | None = None, tracks: list[TrackObservation] | None = None):
        self.sink = sink
        self.batch = batch
        self.production_confidence = production_confidence
        self.tracks = tracks or []
        self.device = "cpu"
        self._last_batch = None
        self._last_names = {4: "airplane"}

    def observe(self, frame, frame_index: int, timestamp: float):
        self.sink.append((frame_index, id(frame)))
        self._last_batch = self.batch
        detections = []
        if self.production_confidence is not None:
            detections.append(
                Detection(
                    frame_index=frame_index,
                    timestamp_sec=timestamp,
                    bbox=BoundingBox(x1=1, y1=1, x2=12, y2=12),
                    confidence=self.production_confidence,
                    class_name="airplane",
                    class_id=4,
                    source="detector",
                )
            )
        tracks = [item for item in self.tracks if item.frame_index == frame_index]
        return FrameObservation(detections=detections, tracks=tracks)


class _Broken:
    device = "cpu"

    def observe(self, frame, frame_index: int, timestamp: float):
        raise RuntimeError("weights missing")


def _finished(
    experiment_id: str,
    model: str,
    image_size: int,
    *,
    internal_gaps: int,
    detections: int,
    full_width: int,
    link_iou: float,
) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=experiment_id,
        model_name=model,
        weights=f"{model}.pt",
        video_sha256="video-sha",
        video_file="clip.mp4",
        upload_id="upload-1",
        image_size=image_size,
        confidence=0.25,
        iou=0.45,
        runtime=RuntimeSummary(frames=100, total_processing_sec=1, mean_processing_ms=10, median_processing_ms=10, p95_processing_ms=12),
        confidence_summary=ConfidenceSummary(count=detections, median=0.32, maximum=0.7),
        gaps=GapSummary(
            frames_processed=100,
            frames_with_aircraft=100 - internal_gaps,
            first_detection_frame=0,
            last_detection_frame=99,
            internal_gap_frames=internal_gaps,
            longest_run_frames=20,
        ),
        stability=StabilitySummary(linked_steps=10, median_link_iou=link_iou),
        localization=LocalizationSummary(full_width_detections=full_width, overlapping_or_nested_frames=6),
        priority_probes=[],
    )


def _assert_no_accuracy_keys(node: object) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            assert key.lower() not in {"precision", "recall", "map", "map50"}
            assert key != "mAP"
            _assert_no_accuracy_keys(value)
    elif isinstance(node, list):
        for item in node:
            _assert_no_accuracy_keys(item)


def _read_image(path: Path):
    import cv2

    return cv2.imread(str(path))
