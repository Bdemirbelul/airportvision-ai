from typing import Literal

from pydantic import Field, field_validator

from app.schemas.common import ApiModel
from app.schemas.pipeline import BoundingBox, Detection


DetectorWeights = Literal["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]
DetectorImageSize = Literal[640, 960]


class AnalysisRequest(ApiModel):
    """Optional overrides. Omitted fields keep the resolved server configuration."""

    weights: DetectorWeights | None = None
    confidence: float | None = Field(default=None, ge=0.15, le=0.5)
    image_size: DetectorImageSize | None = None
    frame_stride: int | None = Field(default=None, ge=1, le=120)
    output_stride: int | None = Field(default=None, ge=1, le=120)
    device: Literal["auto", "cpu", "cuda"] | None = None
    tracker: Literal["bytetrack"] | None = None
    categories: list[Literal["aircraft", "ground_vehicle", "person"]] | None = None
    tiling: Literal["off", "2x2", "scheduled", "roi", "adaptive"] | None = None
    iou: float | None = Field(default=None, ge=0.1, le=0.95)
    analysis_mode: Literal["detection", "segmentation", "combined"] | None = None
    segmentation_stride: int | None = Field(default=None, ge=1, le=60)
    segmentation_batch_size: int | None = Field(default=None, ge=1, le=4)
    force: bool = False

    @field_validator("categories")
    @classmethod
    def categories_not_empty(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(value) == 0:
            raise ValueError("Select at least one detection category")
        return value


class TrackObservation(ApiModel):
    """One ByteTrack observation. The id is local to this analysis job."""

    track_id: str
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    bbox: BoundingBox
    confidence: float = Field(ge=0, le=1)
    class_name: str
    class_id: int | None = None
    source: Literal["tracker"] = "tracker"
    status: Literal["new", "tracked", "lost"] | None = None


JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]


class AnalysisJob(ApiModel):
    id: str
    upload_id: str
    status: JobStatus
    progress: float = Field(ge=0, le=1)
    processed_frames: int = 0
    total_frames: int | None = None
    frames_read: int = 0
    fps: float | None = None
    frame_width: int | None = None
    frame_height: int | None = None
    error: str | None = None
    requested_device: str
    device: str | None = None
    weights: str
    confidence: float
    iou: float = 0.45
    image_size: int
    frame_stride: int
    output_stride: int = 1
    track_buffer: int = 30
    tracker: Literal["bytetrack"] = "bytetrack"
    categories: list[str] | None = None
    tiling: Literal["off", "2x2", "scheduled", "roi", "adaptive"] = "off"
    tiling_interval: int = 8
    tiling_contrast_max: float = 28.0
    tiling_roi: str = ""
    profile: bool = False
    max_det: int = 300
    use_amp: bool = False
    frame_batch_size: int = 1
    enable_tracking: bool = True
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    track_new_thresh: float = 0.25
    track_match_thresh: float = 0.8
    stage: str = "queued"
    export_status: Literal["skipped", "queued", "running", "completed", "failed"] | None = None
    export_id: str | None = None
    export_error: str | None = None
    config_fingerprint: str | None = None
    recovered: bool = False
    device_note: str | None = None
    activity_ran: bool = False
    activity_state: Literal["not_computed", "completed", "failed"] = "not_computed"
    activity_engine: str | None = None
    activity_estimator: str | None = None
    activity_interval_count: int = 0
    activity_abstention_rate: float | None = None
    activity_error: str | None = None
    diagnostics: "AnalysisDiagnostics | None" = None
    unsupported_categories: list[str] = Field(default_factory=list)
    tracker_warning: str | None = None
    analysis_mode: Literal["detection", "segmentation", "combined"] = "detection"
    segmentation_stride: int = 4
    segmentation_batch_size: int = 2
    segmentation_checkpoint: str | None = None
    segmentation_classes: list[str] = Field(default_factory=list)
    segmentation_frames: int = 0
    segmentation_mean_confidence: float | None = None
    segmentation_seconds: float | None = None
    segmentation_frames_per_second: float | None = None
    gpu_peak_mb: float | None = None
    segmentation_note: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    source: Literal["detector"] = "detector"


class TileEvent(ApiModel):
    frame_index: int = Field(ge=0)
    reason: str
    windows: int = Field(ge=1)


class AnalysisDiagnostics(ApiModel):
    """Measured run counters. These are not a detection or identity-switch score."""

    detection_count: int = 0
    small_object_count: int = 0
    small_object_max_side_px: int = 48
    confidence_histogram: dict[str, int] = Field(default_factory=dict)
    sampled_frame_indexes: list[int] = Field(default_factory=list)
    sampled_detection_counts: list[int] = Field(default_factory=list)
    tracks_initiated: int = 0
    tracks_ended_before_last_frame: int = 0
    fragmented_tracks: int = 0
    fragmentation_gaps: int = 0
    tiled_frames: int = 0
    enhanced_frames: int = 0
    enhanced_frames_kept: int = 0
    inference_seconds: float | None = None
    inference_fps: float | None = None
    gpu_peak_mb: float | None = None
    tile_events: list[TileEvent] = Field(default_factory=list)
    stage_seconds: dict[str, float] = Field(default_factory=dict)
    stage_calls: dict[str, int] = Field(default_factory=dict)
    gpu_util_mean_pct: float | None = None
    gpu_util_max_pct: float | None = None
    note: str = (
        "Detection counts, small-box counts, confidence bins, and track lifetimes are diagnostics. "
        "They are not a measured accuracy or identity-switch score."
    )


AnalysisJob.model_rebuild()


class DetectionList(ApiModel):
    job_id: str
    upload_id: str
    status: JobStatus
    source: Literal["detector"] = "detector"
    detections: list[Detection]


class DetectionStatistics(ApiModel):
    job_id: str
    upload_id: str
    status: JobStatus
    source: Literal["detector"] = "detector"
    detection_count: int
    frames_with_aircraft: int
    frames_processed: int
    frames_read: int
    max_confidence: float | None = None
    mean_confidence: float | None = None
    class_counts: dict[str, int]


class ContinuityReport(ApiModel):
    """Continuity proxies for one stored job. These are not a detection score."""

    job_id: str
    upload_id: str
    status: JobStatus
    weights: str
    image_size: int
    confidence: float
    iou: float
    tracker: Literal["bytetrack"] = "bytetrack"
    source: Literal["detection-continuity"] = "detection-continuity"
    accuracy_established: Literal[False] = False
    frames_processed: int = 0
    frames_with_aircraft: int = 0
    leading_empty_frames: int = 0
    internal_gap_frames: int = 0
    internal_gap_runs: int = 0
    longest_run_frames: int = 0
    full_width_detections: int = 0
    overlapping_or_nested_frames: int = 0
    isolated_extra_detections: int = 0
    track_count: int = 0
    fragmented_tracks: int = 0
    fragmentation_gaps: int = 0
    max_simultaneous_tracks: int = 0
    processing_sec: float | None = None
    note: str = (
        "Frames with aircraft, gaps, full-width boxes, overlapping boxes, and track fragmentation "
        "are continuity proxies. They are not a validated accuracy score. An extra box is not another aircraft."
    )


class TrackList(ApiModel):
    job_id: str
    upload_id: str
    status: JobStatus
    source: Literal["tracker"] = "tracker"
    tracks: list[TrackObservation]


class TrackTrajectory(ApiModel):
    track_id: str
    class_name: str
    source: Literal["tracker"] = "tracker"
    observations: list[TrackObservation]
    segment_starts: list[int]


class TrackHistory(ApiModel):
    job_id: str
    upload_id: str
    status: JobStatus
    source: Literal["tracker"] = "tracker"
    track_count: int
    tracks: list[TrackTrajectory]


class TrackStatistics(ApiModel):
    job_id: str
    upload_id: str
    status: JobStatus
    source: Literal["tracker"] = "tracker"
    observation_count: int
    track_count: int
    frames_with_tracks: int
    frames_processed: int
    frames_read: int
    longest_track_observations: int
    mean_observations_per_track: float | None = None
    class_counts: dict[str, int]


class StoredAnalysis(ApiModel):
    job: AnalysisJob
    detections: list[Detection]
    tracks: list[TrackObservation] = Field(default_factory=list)


class AnalysisCatalog(ApiModel):
    """Stored jobs only. This list does not include detections or tracks."""

    source: Literal["detector"] = "detector"
    jobs: list[AnalysisJob]
