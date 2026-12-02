"""Diagnostic benchmark records. These are not analysis jobs and they are not accuracy scores."""

from typing import Literal

from pydantic import Field

from app.schemas.analysis import TrackObservation
from app.schemas.common import ApiModel
from app.schemas.evaluation import CameraDiagnostic, FragmentationReport


class DiagnosticBox(ApiModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = Field(ge=0, le=1)
    class_name: str
    class_id: int | None = None


class HistogramBin(ApiModel):
    start: float
    end: float
    count: int = Field(ge=0)


class ConfidenceSummary(ApiModel):
    count: int = Field(default=0, ge=0)
    minimum: float | None = None
    p25: float | None = None
    median: float | None = None
    p75: float | None = None
    p95: float | None = None
    maximum: float | None = None
    mean: float | None = None
    histogram: list[HistogramBin] = Field(default_factory=list)


class GapRun(ApiModel):
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    length: int = Field(ge=1)
    start_timestamp_sec: float = Field(ge=0)


class GapSummary(ApiModel):
    frames_processed: int = Field(default=0, ge=0)
    frames_with_aircraft: int = Field(default=0, ge=0)
    frames_without_aircraft: int = Field(default=0, ge=0)
    first_detection_frame: int | None = None
    last_detection_frame: int | None = None
    leading_empty_frames: int = Field(default=0, ge=0)
    trailing_empty_frames: int = Field(default=0, ge=0)
    internal_gap_frames: int = Field(default=0, ge=0)
    internal_gap_runs: list[GapRun] = Field(default_factory=list)
    longest_run_frames: int = Field(default=0, ge=0)


class StabilitySummary(ApiModel):
    linked_steps: int = Field(default=0, ge=0)
    median_link_iou: float | None = None
    p05_link_iou: float | None = None
    median_center_shift_px: float | None = None
    p95_center_shift_px: float | None = None
    median_scale_ratio: float | None = None
    low_iou_links: int = Field(default=0, ge=0)


class LocalizationSummary(ApiModel):
    full_width_detections: int = Field(default=0, ge=0)
    overlapping_or_nested_frames: int = Field(default=0, ge=0)
    isolated_extra_detections: int = Field(default=0, ge=0)
    median_width_px: float | None = None
    median_height_px: float | None = None
    median_center_x: float | None = None
    median_center_y: float | None = None
    note: str = (
        "A full-width box has a width of at least 85% of the frame. "
        "Overlapping or nested boxes share IoU of at least 0.15 or contain each other's center. "
        "An isolated extra box misses both of those relationships with the highest-confidence box. "
        "These are review candidates, not confirmed false positives."
    )


class TrackDiagnostic(ApiModel):
    observation_count: int = Field(default=0, ge=0)
    track_count: int = Field(default=0, ge=0)
    frames_with_tracks: int = Field(default=0, ge=0)
    longest_track_observations: int = Field(default=0, ge=0)
    short_tracks: int = Field(default=0, ge=0)
    max_simultaneous_tracks: int = Field(default=0, ge=0)
    short_track_limit: int = Field(default=5, ge=1)
    fragmentation: FragmentationReport = Field(
        default_factory=lambda: FragmentationReport(track_count=0, fragmented_tracks=0, gap_count=0)
    )


class RuntimeSummary(ApiModel):
    frames: int = Field(default=0, ge=0)
    total_processing_sec: float = Field(default=0, ge=0)
    mean_processing_ms: float = Field(default=0, ge=0)
    median_processing_ms: float = Field(default=0, ge=0)
    p95_processing_ms: float = Field(default=0, ge=0)
    first_frame_ms: float | None = None
    steady_mean_processing_ms: float | None = None
    timing_note: str = (
        "Each time covers one sequential frame of YOLO predict and ByteTrack. "
        "Video decode is excluded. CUDA runs wait for the device before the clock stops."
    )


class GpuSummary(ApiModel):
    available: bool = False
    name: str | None = None
    peak_allocated_bytes: int | None = Field(default=None, ge=0)
    peak_reserved_bytes: int | None = Field(default=None, ge=0)


class TrackerSettingsSnapshot(ApiModel):
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True


class PriorityProbe(ApiModel):
    label: str
    timestamp_sec: float = Field(ge=0)
    frame_index: int = Field(ge=0)
    frame_timestamp_sec: float = Field(ge=0)
    production_detections: int = Field(ge=0)
    max_confidence: float | None = None
    below_threshold: int = Field(default=0, ge=0)
    max_below_confidence: float | None = None


class FrameRecord(ApiModel):
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    processing_ms: float = Field(ge=0)
    detections: list[DiagnosticBox] = Field(default_factory=list)
    below_threshold: list[DiagnosticBox] = Field(default_factory=list)
    tracks: list[TrackObservation] = Field(default_factory=list)


class ExperimentFrames(ApiModel):
    experiment_id: str
    source: Literal["detection-benchmark"] = "detection-benchmark"
    frames: list[FrameRecord]


class ExperimentRecord(ApiModel):
    experiment_id: str
    source: Literal["detection-benchmark"] = "detection-benchmark"
    model_name: str
    weights: str
    weights_sha256: str = ""
    weights_file: str = ""
    video_sha256: str
    video_file: str
    upload_id: str
    image_size: int = Field(ge=32)
    confidence: float = Field(ge=0, le=1)
    iou: float = Field(ge=0, le=1)
    frame_stride: Literal[1] = 1
    class_names: list[str] = Field(default_factory=list)
    device_requested: str = "auto"
    device: str = "cpu"
    frame_width: int = Field(default=0, ge=0)
    frame_height: int = Field(default=0, ge=0)
    tracker_settings: TrackerSettingsSnapshot = Field(default_factory=TrackerSettingsSnapshot)
    runtime: RuntimeSummary = Field(default_factory=RuntimeSummary)
    gpu: GpuSummary = Field(default_factory=GpuSummary)
    confidence_summary: ConfidenceSummary = Field(default_factory=ConfidenceSummary)
    below_threshold_summary: ConfidenceSummary = Field(default_factory=ConfidenceSummary)
    gaps: GapSummary = Field(default_factory=GapSummary)
    stability: StabilitySummary = Field(default_factory=StabilitySummary)
    localization: LocalizationSummary = Field(default_factory=LocalizationSummary)
    tracks: TrackDiagnostic = Field(default_factory=TrackDiagnostic)
    priority_probes: list[PriorityProbe] = Field(default_factory=list)
    error: str | None = None


class ReviewFrame(ApiModel):
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    reasons: list[str]
    image: str


class ComparisonRow(ApiModel):
    experiment_id: str
    model_name: str
    image_size: int
    frames_processed: int
    frames_with_aircraft: int
    leading_empty_frames: int
    internal_gap_frames: int
    longest_run_frames: int
    detection_count: int
    median_confidence: float | None = None
    maximum_confidence: float | None = None
    below_threshold_count: int
    median_link_iou: float | None = None
    full_width_detections: int
    overlapping_or_nested_frames: int
    isolated_extra_detections: int
    track_count: int
    short_tracks: int
    fragmented_tracks: int
    max_simultaneous_tracks: int
    mean_processing_ms: float
    p95_processing_ms: float
    peak_gpu_megabytes: float | None = None
    diagnostic_score: float | None = None


class RawFrameShift(ApiModel):
    translation: Literal["low", "moderate", "high", "uncertain"] = "uncertain"
    possible_pan: bool = False
    possible_tilt: bool = False
    possible_zoom: bool = False
    frame_samples: int = Field(default=0, ge=0)
    note: str = (
        "Image phase correlation only. A shift is not proof of camera motion, and no correction is applied."
    )


class LibraryVersions(ApiModel):
    torch: str | None = None
    cuda: str | None = None
    ultralytics: str | None = None
    opencv: str | None = None


class Recommendation(ApiModel):
    deploy: Literal[False] = False
    next_experiment: str = ""
    rationale: str
    selection_rule: str
    observed_evidence: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)


class BenchmarkManifest(ApiModel):
    source: Literal["detection-benchmark"] = "detection-benchmark"
    task: Literal["sprint-3.0.1-aircraft-detection"] = "sprint-3.0.1-aircraft-detection"
    created_at: str
    upload_id: str
    video_file: str
    video_sha256: str
    video_fps: float
    frame_width: int
    frame_height: int
    frames_decoded: int
    reported_frame_count: int | None = None
    decode_sec: float = Field(ge=0)
    preserved_analysis_id: str = ""
    preserved_files: dict[str, str] = Field(default_factory=dict)
    confidence: float
    iou: float
    input_note: str = (
        "Every experiment receives the same decoded frames in index order. "
        "Letterboxing is the production YOLO predict path. "
        "Weights and inference size are the only detection settings that change."
    )
    metrics_not_established: list[str] = Field(
        default_factory=lambda: ["precision", "recall", "mAP"]
    )
    count_note: str = "Detection counts are recorded for continuity. They are not an accuracy score."
    camera: CameraDiagnostic
    frame_shift: RawFrameShift
    libraries: LibraryVersions = Field(default_factory=LibraryVersions)
    experiments: list[str]
    failed_experiments: list[str] = Field(default_factory=list)
    comparison: list[ComparisonRow]
    review_frames: list[ReviewFrame]
    comparison_video: str | None = None
    recommendation: Recommendation
