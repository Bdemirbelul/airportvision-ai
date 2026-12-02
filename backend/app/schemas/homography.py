"""Reference maps and verified homography. A matrix is not a real-world location."""

import math
from typing import Literal

from pydantic import Field, field_validator

from app.schemas.common import ApiModel
from app.schemas.zones import NormPoint

CalibrationState = Literal[
    "unconfigured",
    "insufficient_points",
    "estimated",
    "validation_failed",
    "verified",
    "invalidated",
]
PointRole = Literal["fit", "validation"]
ProjectionStatus = Literal["projected", "unavailable"]
EligibilityLabel = Literal["manual-ground-contact", "unavailable"]


class PlanePoint(ApiModel):
    """A camera or map location that may fall outside the unit square."""

    x: float
    y: float

    @field_validator("x", "y")
    @classmethod
    def finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Coordinate must be finite")
        return value


class ReferenceMap(ApiModel):
    id: str
    name: str
    kind: Literal["synthetic", "uploaded"]
    media_type: Literal["image/png", "image/jpeg", "image/svg+xml"]
    width: int
    height: int
    coordinate_system: Literal["reference-image-normalized"] = "reference-image-normalized"
    origin: Literal["top-left"] = "top-left"
    x_axis: Literal["right"] = "right"
    y_axis: Literal["down"] = "down"
    meters_per_pixel: float | None = None
    revision: str
    geographic: Literal[False] = False
    surveyed: Literal[False] = False
    disclaimer: str
    source: Literal["reference-map"] = "reference-map"


class ReferenceMapList(ApiModel):
    maps: list[ReferenceMap]
    source: Literal["reference-map"] = "reference-map"


class CorrespondenceWrite(ApiModel):
    id: str | None = None
    image: NormPoint
    map: NormPoint
    role: PointRole = "fit"


class CorrespondenceRecord(ApiModel):
    id: str
    image: NormPoint
    map: NormPoint
    role: PointRole


class HomographySettings(ApiModel):
    ransac_reproj_threshold_px: float = Field(default=3, gt=0, le=50)
    max_validation_error_px: float = Field(default=5, gt=0, le=50)
    min_inlier_ratio: float = Field(default=0.75, ge=0.5, le=1)
    min_span: float = Field(default=0.15, ge=0.05, le=1)


class PointResidual(ApiModel):
    id: str
    role: PointRole
    error_px: float | None = None
    inlier: bool | None = None
    projected_x: float | None = None
    projected_y: float | None = None


class HomographyDiagnostics(ApiModel):
    fit_count: int
    validation_count: int
    independent_validation_count: int
    inlier_count: int
    inlier_ratio: float | None = None
    rms_reprojection_px: float | None = None
    max_reprojection_px: float | None = None
    validation_rms_px: float | None = None
    validation_max_px: float | None = None
    condition_number: float | None = None
    image_span_x: float | None = None
    image_span_y: float | None = None
    map_span_x: float | None = None
    map_span_y: float | None = None
    distribution_ok: bool
    stable: bool
    blocks_verification: list[str]
    residuals: list[PointResidual] = Field(default_factory=list)


class AnalysisConfiguration(ApiModel):
    revision: int
    reference_map_id: str
    reference_map_revision: str
    reference_map_width: int
    reference_map_height: int
    camera_width: int
    camera_height: int
    ransac_reproj_threshold_px: float
    max_validation_error_px: float
    min_inlier_ratio: float
    min_span: float
    fit_point_ids: list[str]
    validation_point_ids: list[str]


class EligibilityOverride(ApiModel):
    id: str
    track_id: str
    frame_index: int | None = None
    reason: str
    label: Literal["manual-ground-contact"] = "manual-ground-contact"
    approved_at: str


class EligibilityInput(ApiModel):
    track_id: str = Field(min_length=1, max_length=64)
    frame_index: int | None = Field(default=None, ge=0)
    reason: str = Field(min_length=8, max_length=240)


class HomographyInput(ApiModel):
    reference_map_id: str = Field(min_length=1, max_length=64)
    camera_width: int = Field(ge=1, le=10000)
    camera_height: int = Field(ge=1, le=10000)
    points: list[CorrespondenceWrite] = Field(default_factory=list, max_length=32)
    ransac_reproj_threshold_px: float = Field(default=3, gt=0, le=50)
    max_validation_error_px: float = Field(default=5, gt=0, le=50)
    min_inlier_ratio: float = Field(default=0.75, ge=0.5, le=1)
    min_span: float = Field(default=0.15, ge=0.05, le=1)


class VerifyInput(ApiModel):
    acknowledge_diagnostics: Literal[True]


class InvalidateInput(ApiModel):
    reason: str = Field(default="Rejected by the operator.", min_length=3, max_length=200)


class HomographySession(ApiModel):
    upload_id: str
    reference_map_id: str | None = None
    reference_map_revision: str | None = None
    reference_map_width: int | None = None
    reference_map_height: int | None = None
    camera_width: int | None = None
    camera_height: int | None = None
    state: CalibrationState
    state_reason: str
    revision: int = 0
    verified_revision: int | None = None
    projection_enabled: bool = False
    points: list[CorrespondenceRecord] = Field(default_factory=list)
    settings: HomographySettings = Field(default_factory=HomographySettings)
    matrix: list[list[float]] | None = None
    inlier_image_points: list[NormPoint] = Field(default_factory=list)
    diagnostics: HomographyDiagnostics | None = None
    analysis: AnalysisConfiguration | None = None
    overrides: list[EligibilityOverride] = Field(default_factory=list)
    updated_at: str | None = None
    geographic: Literal[False] = False
    surveyed: Literal[False] = False
    disclaimer: str = (
        "A homography maps the camera image onto the reference image. "
        "It is applied only after explicit verification and only to observations "
        "with a manual ground-contact approval. It is not a geographic position."
    )
    source: Literal["homography"] = "homography"


class ProjectedObservation(ApiModel):
    analysis_id: str
    track_id: str
    frame_index: int
    timestamp_sec: float
    source: Literal["homography"] = "homography"
    camera_point: PlanePoint
    map_point: NormPoint | None = None
    calibration_revision: int | None = None
    projection_status: ProjectionStatus
    unavailable_reason: str | None = None
    eligibility: EligibilityLabel = "unavailable"
    eligibility_override_id: str | None = None
    eligibility_reason: str | None = None
    eligibility_approved_at: str | None = None
    geographic: Literal[False] = False
    surveyed: Literal[False] = False


class ProjectedTrackList(ApiModel):
    analysis_id: str
    upload_id: str
    state: CalibrationState
    calibration_revision: int | None = None
    verified_revision: int | None = None
    projection_enabled: bool
    source: Literal["homography"] = "homography"
    observations: list[ProjectedObservation]
    disclaimer: str


class ProjectionStatusReport(ApiModel):
    analysis_id: str
    upload_id: str
    state: CalibrationState
    calibration_revision: int | None = None
    verified_revision: int | None = None
    projection_enabled: bool
    reference_map_id: str | None = None
    compatible: bool
    observation_count: int
    projected_count: int
    unavailable_count: int
    reason: str
    geographic: Literal[False] = False
    surveyed: Literal[False] = False
    source: Literal["homography"] = "homography"
