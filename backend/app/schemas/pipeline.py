from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel


class BoundingBox(ApiModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(ApiModel):
    """One detector hit in original frame coordinates. This is not a track."""

    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    bbox: BoundingBox
    confidence: float = Field(ge=0, le=1)
    class_name: str
    class_id: int | None = None
    source: Literal["simulation", "detector"]
    origin: Literal["frame", "tile", "enhanced"] = "frame"
    tile_index: int | None = None


class TrackSample(ApiModel):
    track_id: str
    timestamp_sec: float = Field(ge=0)
    bbox: BoundingBox
    confidence: float = Field(ge=0, le=1)
    state: Literal["new", "tracked", "lost"]
    age_frames: int = Field(ge=0)
    hits: int = Field(ge=0)


class DetectorConfig(ApiModel):
    family: Literal["ultralytics_yolo"] = "ultralytics_yolo"
    model_name: str = "yolo11n.pt"
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.45, ge=0, le=1)
    image_size: int = Field(default=640, ge=32)
    classes: list[str] = Field(default_factory=lambda: ["airplane", "aircraft", "plane"])
    device: str = "auto"


class TrackerConfig(ApiModel):
    algorithm: Literal["bytetrack"] = "bytetrack"
    track_high_thresh: float = Field(default=0.25, ge=0, le=1)
    track_low_thresh: float = Field(default=0.1, ge=0, le=1)
    new_track_thresh: float = Field(default=0.25, ge=0, le=1)
    track_buffer: int = Field(default=30, ge=1)
    match_thresh: float = Field(default=0.8, ge=0, le=1)
    fuse_score: bool = True


class ActivityClassifierConfig(ApiModel):
    """The activity engine that automatic analysis actually runs.

    Speeds are frame-widths per second. Knot thresholds are not applied.
    ``temporal-rules-1`` remains the historical ablation baseline and is not this config.
    """

    engine: str
    trajectory_estimator: str
    baseline_engine: str
    window_sec: float = Field(gt=0)
    parked_threshold: float = Field(ge=0, le=1)
    taxi_threshold: float = Field(ge=0, le=1)
    runway_threshold: float = Field(ge=0, le=1)
    speed_unit: Literal["frame-widths-per-second"] = "frame-widths-per-second"


class CameraCalibration(ApiModel):
    camera_id: str
    method: Literal["homography", "pnp", "unset"] = "unset"
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    matrix: list[list[float]] | None = None
    rms_reprojection_error: float | None = None


class RuntimeConfig(ApiModel):
    """Resolved automatic-analysis configuration. Health and the contract use this object."""

    pipeline_implemented: Literal[True] = True
    simulation_available: Literal[True] = True
    auto_analyze: bool
    auto_export: bool
    export_format: str
    analysis_mode: str
    detection_model: str
    image_size: int
    confidence: float
    iou: float
    max_det: int
    device: str
    class_names: list[str]
    tracker: Literal["bytetrack"] = "bytetrack"
    track_buffer: int
    track_high_thresh: float
    track_low_thresh: float
    track_new_thresh: float
    track_match_thresh: float
    track_fuse_score: bool
    tiling_policy: str
    tiling_interval: int = 8
    segmentation_model: str
    segmentation_classes: list[str]
    segmentation_stride: int
    segmentation_opacity: float
    activity_inference: bool
    activity_engine: str
    trajectory_estimator: str
    baseline_activity_engine: str
    activity_window_sec: float
    parked_threshold: float
    taxi_threshold: float
    runway_threshold: float
    camera_pair_cap: int
    frame_batch_size: int
    use_cuda: bool
    use_amp: bool


class PipelineContract(ApiModel):
    version: str
    implemented: Literal[True] = True
    simulation_available: Literal[True] = True
    detector_implemented: Literal[True] = True
    tracker_implemented: Literal[True] = True
    zones_implemented: Literal[True] = True
    activity_implemented: Literal[True] = True
    stages: list[str]
    detector: DetectorConfig
    tracker: TrackerConfig
    activity: ActivityClassifierConfig
    segmentation_model: str
    segmentation_classes: list[str]
    calibration: CameraCalibration
    note: str


def build_contract(settings: object | None = None) -> PipelineContract:
    from app.services.runtime_report import build_contract as build_resolved_contract

    return build_resolved_contract(settings)
