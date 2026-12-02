"""Camera-space zones and the calibration draft. Nothing here is a schematic projection."""

from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

ZoneType = Literal["RUNWAY", "TAXIWAY", "APRON", "STAND", "OTHER"]
OccupancyStatus = Literal["occupied", "clear", "unknown"]
MotionKind = Literal["moving", "static", "unknown"]
CalibrationStatus = Literal["unset", "insufficient", "invalid", "ready_for_estimation"]
OccupancyEvidence = Literal[
    "moving-track",
    "static-track",
    "single-observation",
    "tracking-gap",
    "no-track",
    "no-coverage",
]

TYPE_PRIORITY: dict[str, int] = {
    "RUNWAY": 50,
    "TAXIWAY": 40,
    "STAND": 30,
    "APRON": 20,
    "OTHER": 10,
}


class NormPoint(ApiModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class ZoneInput(ApiModel):
    id: str | None = None
    name: str = Field(min_length=1, max_length=80)
    zone_type: ZoneType
    vertices: list[NormPoint] = Field(min_length=3, max_length=64)
    visible: bool = True
    priority: int | None = Field(default=None, ge=0, le=1000)


class ZoneRecord(ApiModel):
    id: str
    name: str
    zone_type: ZoneType
    vertices: list[NormPoint]
    visible: bool = True
    priority: int | None = None


class ZoneConfigurationInput(ApiModel):
    zones: list[ZoneInput] = Field(default_factory=list, max_length=100)
    hysteresis_hits: int = Field(default=3, ge=1, le=30)
    static_motion_threshold: float = Field(default=0.02, gt=0, le=1)


class ZoneConfiguration(ApiModel):
    upload_id: str
    zones: list[ZoneRecord] = Field(default_factory=list)
    hysteresis_hits: int = 3
    static_motion_threshold: float = 0.02
    updated_at: str | None = None
    source: Literal["camera-zone"] = "camera-zone"


class ZonePatch(ApiModel):
    name: str | None = Field(default=None, min_length=1, max_length=80)
    zone_type: ZoneType | None = None
    vertices: list[NormPoint] | None = Field(default=None, min_length=3, max_length=64)
    visible: bool | None = None
    priority: int | None = Field(default=None, ge=0, le=1000)


class CorrespondenceInput(ApiModel):
    id: str | None = None
    image: NormPoint
    schematic: NormPoint


class CorrespondencePoint(ApiModel):
    id: str
    image: NormPoint
    schematic: NormPoint


class CalibrationInput(ApiModel):
    camera_id: str | None = Field(default=None, max_length=80)
    points: list[CorrespondenceInput] = Field(default_factory=list, max_length=32)


class CalibrationDraft(ApiModel):
    upload_id: str
    camera_id: str
    status: CalibrationStatus
    status_reason: str
    point_count: int
    minimum_points: Literal[4] = 4
    points: list[CorrespondencePoint]
    projection_active: Literal[False] = False
    homography_verified: Literal[False] = False
    matrix: None = None
    updated_at: str | None = None
    source: Literal["calibration-draft"] = "calibration-draft"


class ZoneAssociation(ApiModel):
    track_id: str
    frame_index: int
    timestamp_sec: float
    anchor_x: float
    anchor_y: float
    raw_zone_id: str | None = None
    zone_id: str | None = None
    zone_name: str | None = None
    zone_type: ZoneType | None = None
    transition: bool = False
    motion: MotionKind
    source: Literal["camera-zone"] = "camera-zone"


class ZoneTransition(ApiModel):
    track_id: str
    from_zone_id: str | None = None
    to_zone_id: str | None = None
    from_zone_name: str | None = None
    to_zone_name: str | None = None
    frame_index: int
    timestamp_sec: float
    source: Literal["camera-zone"] = "camera-zone"


class ZoneTimelineEntry(ApiModel):
    zone_id: str
    zone_name: str
    zone_type: ZoneType
    track_id: str
    motion: MotionKind
    start_sec: float
    end_sec: float
    observation_count: int
    counts_as_aircraft: bool
    source: Literal["camera-zone"] = "camera-zone"


class ZoneAssociationList(ApiModel):
    job_id: str
    upload_id: str
    status: str
    source: Literal["camera-zone"] = "camera-zone"
    hysteresis_hits: int
    static_motion_threshold: float
    associations: list[ZoneAssociation]


class ZoneTransitionList(ApiModel):
    job_id: str
    upload_id: str
    status: str
    source: Literal["camera-zone"] = "camera-zone"
    transitions: list[ZoneTransition]


class ZoneOccupancy(ApiModel):
    zone_id: str
    zone_name: str
    zone_type: ZoneType
    status: OccupancyStatus
    occupying_track_ids: list[str]
    uncertain_track_ids: list[str]
    first_entry_sec: float | None = None
    last_observed_sec: float | None = None
    evidence: OccupancyEvidence
    note: str
    source: Literal["camera-zone"] = "camera-zone"


class OccupancyReport(ApiModel):
    job_id: str
    upload_id: str
    status: str
    source: Literal["camera-zone"] = "camera-zone"
    at_sec: float
    covered: bool
    zones: list[ZoneOccupancy]
    limitation: str


class OccupancyTimeline(ApiModel):
    job_id: str
    upload_id: str
    status: str
    source: Literal["camera-zone"] = "camera-zone"
    entries: list[ZoneTimelineEntry]
    limitation: str


LIMITATION = (
    "The anchor is the bottom-center of the bounding box, not a surveyed ground point. "
    "A low-motion track is not treated as an aircraft. "
    "A time with no inferred frame stays unknown and is not marked clear. "
    "Track ids belong to this analysis job. A new id is not the same aircraft."
)
