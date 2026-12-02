"""Activity estimates from stored tracks. Scores are evidence, not probabilities."""

from typing import Literal

from pydantic import Field

from app.research.scene_parameters import SCENE_VERSION
from app.schemas.common import ApiModel

ActivityName = Literal["parked", "taxiing", "takeoff", "landing", "unknown"]
ActivityStatus = Literal["provisional", "confirmed", "unknown"]
GroundContactEvidence = Literal["supporting", "insufficient"]
EventType = Literal[
    "PARKING_OBSERVED",
    "TAXIING_OBSERVED",
    "TAKEOFF_CANDIDATE",
    "LANDING_CANDIDATE",
    "ACTIVITY_UNKNOWN",
]

BASELINE_CLASSIFIER_VERSION = "temporal-rules-1"
PRODUCTION_ACTIVITY_ENGINE = SCENE_VERSION
# Historical rule baseline only. Production reports use PRODUCTION_ACTIVITY_ENGINE.
CLASSIFIER_VERSION = BASELINE_CLASSIFIER_VERSION
LIMITATION = (
    "Activity labels are evidence-scored estimates from camera-compensated image motion and operator zones. "
    "Image speed is not ground speed. A rejected camera-motion estimate, a missing zone, or a weak cue stays unknown. "
    "These labels are not aviation operational facts or ground-contact approval. "
    "Takeoff and landing remain candidates and require stronger evidence than taxiing or parked. "
    "Incomplete or contradictory cues stay unknown."
)


class TrailPoint(ApiModel):
    timestamp_sec: float
    x: float
    y: float


class ActivityInterval(ApiModel):
    analysis_id: str
    track_id: str
    start_timestamp_sec: float
    end_timestamp_sec: float
    activity: ActivityName
    evidence_score: float = Field(ge=0, le=1)
    evidence_kind: Literal["evidence-score"] = "evidence-score"
    evidence: list[str]
    warnings: list[str]
    status: ActivityStatus
    source: Literal["activity-classifier"] = "activity-classifier"
    classifier_version: str
    ground_contact_evidence: GroundContactEvidence
    trail: list[TrailPoint] = Field(default_factory=list)
    reliability: float | None = Field(default=None, ge=0, le=1)
    unknown_reason: str | None = None
    motion_features: list[str] = Field(default_factory=list)
    camera_motion_status: Literal["unavailable", "estimated", "invalid"] | None = None
    metric_speed_mps: None = None


class ActivityEvent(ApiModel):
    analysis_id: str
    track_id: str
    event_type: EventType
    timestamp_sec: float
    end_timestamp_sec: float
    activity: ActivityName
    status: ActivityStatus
    evidence: list[str]
    warnings: list[str]
    source: Literal["activity-classifier"] = "activity-classifier"
    classifier_version: str
    counts_as_operation: Literal[False] = False


class ActivityStatistics(ApiModel):
    analysis_id: str
    upload_id: str
    source: Literal["activity-classifier"] = "activity-classifier"
    classifier_version: str
    track_count: int
    interval_count: int
    confirmed_count: int
    provisional_count: int
    unknown_count: int
    abstention_rate: float | None = None
    activity_counts: dict[str, int]
    classification_ms: float
    inference_wall_ms: float | None = None
    accuracy_established: Literal[False] = False
    trajectory_estimator: str | None = None
    activity_state: Literal["completed"] = "completed"
    camera_frames_requested: int | None = None
    camera_frames_sampled: int | None = None
    camera_pair_cap: int | None = None
    camera_sampling_capped: bool = False
    camera_sampling_note: str | None = None
    limitation: str


class ActivityList(ApiModel):
    analysis_id: str
    upload_id: str
    source: Literal["activity-classifier"] = "activity-classifier"
    classifier_version: str
    classification_ms: float
    trajectory_estimator: str | None = None
    activity_state: Literal["completed"] = "completed"
    camera_sampling_note: str | None = None
    camera_sampling_capped: bool = False
    activities: list[ActivityInterval]
    limitation: str


class ActivityTimeline(ApiModel):
    analysis_id: str
    upload_id: str
    source: Literal["activity-classifier"] = "activity-classifier"
    classifier_version: str
    entries: list[ActivityInterval]


class ActivityEventList(ApiModel):
    analysis_id: str
    upload_id: str
    source: Literal["activity-classifier"] = "activity-classifier"
    classifier_version: str
    events: list[ActivityEvent]
    limitation: str


class ActivityReport(ApiModel):
    analysis_id: str
    upload_id: str
    fingerprint: str
    classification_ms: float
    inference_wall_ms: float | None = None
    activities: list[ActivityInterval]
    events: list[ActivityEvent]
    statistics: ActivityStatistics
    limitation: str = LIMITATION
