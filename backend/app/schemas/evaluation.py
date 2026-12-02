"""Independent activity labels and evaluation reports. Predictions are not labels."""

from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import ApiModel

LabelName = Literal["parked", "taxiing", "takeoff", "landing", "unknown", "ambiguous"]
SplitName = Literal["train", "development", "test", "unassigned"]
AnnotationStatus = Literal["unlabeled", "partial", "labeled"]
CameraCharacter = Literal["unspecified", "static", "pan", "tilt", "zoom", "mixed", "unknown"]
PROTOCOL_VERSION = "activity-eval-1"
MATCH_IOU = 0.3
MINIMUM_INDEPENDENT_LABELS = 20
METRIC_DEFINITIONS = [
    "Temporal IoU is the overlap of a prediction interval and a label interval divided by the union of their durations.",
    "A match requires IoU of at least 0.3, the same video, and the same track when both sides name a track.",
    "Each label and each prediction is matched at most once. Pairs are taken in descending IoU.",
    "Confirmed, provisional, and unknown predictions are scored in separate sections.",
    "An unknown prediction is abstention. It is not a true positive for parked, taxiing, takeoff, or landing.",
    "Ambiguous labels are withheld from the confusion matrix.",
    "A class with no labeled support has null precision, recall, and F1.",
    "Macro F1 averages named classes that have both support and a defined F1. Unknown is excluded.",
    "Event timing error is the median absolute start-time difference for matched named labels.",
    "False-positive event rate is unmatched named predictions divided by named predictions.",
    "Prediction coverage is the share of scored labels that overlap any prediction.",
    "Accuracy is not established below 20 independent real labels on the test split.",
    "Twenty labels are a coverage milestone across recordings. They are not statistical significance.",
    "Detection and tracking failures are recorded separately from activity errors, and only when the human label says whether an aircraft is visible or names a zone.",
    "Ambiguous labels stay out of precision and recall until a person reviews the transition.",
]


class DatasetVideoInput(ApiModel):
    video_id: str = Field(min_length=1, max_length=64)
    upload_id: str | None = None
    analysis_id: str | None = None
    source_url: str | None = Field(default=None, max_length=300)
    provenance: str = Field(min_length=2, max_length=300)
    license: str = Field(min_length=2, max_length=200)
    annotation_status: AnnotationStatus = "unlabeled"
    recording_conditions: str = Field(default="", max_length=300)
    camera_character: CameraCharacter = "unspecified"
    session_id: str = Field(min_length=1, max_length=64)
    duration_sec: float | None = Field(default=None, ge=0)
    notes: str = Field(default="", max_length=500)


class DatasetVideo(DatasetVideoInput):
    pass


class DatasetCreate(ApiModel):
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=80)
    split: SplitName = "unassigned"


class DatasetRecord(ApiModel):
    id: str
    name: str
    split: SplitName
    videos: list[DatasetVideo] = Field(default_factory=list)
    created_at: str
    updated_at: str
    source: Literal["validation-dataset"] = "validation-dataset"


class DatasetList(ApiModel):
    datasets: list[DatasetRecord]


class AnnotationInput(ApiModel):
    video_id: str = Field(min_length=1, max_length=64)
    annotator_id: str = Field(min_length=2, max_length=64)
    start_timestamp_sec: float = Field(ge=0)
    end_timestamp_sec: float = Field(gt=0)
    activity: LabelName
    track_id: str | None = Field(default=None, max_length=64)
    notes: str = Field(default="", max_length=500)
    license: str = Field(min_length=2, max_length=200)
    aircraft_identity: str | None = Field(default=None, max_length=64)
    aircraft_visible: bool | None = None
    expected_zone: str | None = Field(default=None, max_length=64)
    transition_reviewed: bool = False
    source: Literal["human"] = "human"


class AnnotationPatch(ApiModel):
    annotator_id: str | None = Field(default=None, min_length=2, max_length=64)
    start_timestamp_sec: float | None = Field(default=None, ge=0)
    end_timestamp_sec: float | None = Field(default=None, gt=0)
    activity: LabelName | None = None
    track_id: str | None = Field(default=None, max_length=64)
    notes: str | None = Field(default=None, max_length=500)
    license: str | None = Field(default=None, min_length=2, max_length=200)
    aircraft_identity: str | None = Field(default=None, max_length=64)
    aircraft_visible: bool | None = None
    expected_zone: str | None = Field(default=None, max_length=64)
    transition_reviewed: bool | None = None


class AnnotationRecord(ApiModel):
    id: str
    dataset_id: str
    video_id: str
    annotation_version: int = Field(ge=1)
    annotator_id: str
    start_timestamp_sec: float
    end_timestamp_sec: float
    activity: LabelName
    track_id: str | None = None
    notes: str = ""
    license: str
    aircraft_identity: str | None = None
    aircraft_visible: bool | None = None
    expected_zone: str | None = None
    transition_reviewed: bool = False
    source: Literal["human"] = "human"
    independent_label: Literal[True] = True
    created_at: str
    updated_at: str


class AnnotationList(ApiModel):
    dataset_id: str
    source: Literal["human"] = "human"
    annotations: list[AnnotationRecord]
    class_distribution: dict[str, int]
    includes_predictions: Literal[False] = False


class ClassMetric(ApiModel):
    support: int
    predicted_count: int
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None


class StatusMetrics(ApiModel):
    count: int
    confusion: dict[str, dict[str, int]]
    per_class: dict[str, ClassMetric]
    macro_f1: float | None = None
    abstention_rate: float | None = None
    prediction_coverage: float | None = None
    false_positive_event_rate: float | None = None
    median_start_error_sec: float | None = None
    matched_count: int
    withheld_ambiguous: int


class FragmentationReport(ApiModel):
    track_count: int
    fragmented_tracks: int
    gap_count: int
    mean_gaps_per_track: float | None = None


FailureCategory = Literal[
    "missed-detection",
    "false-positive-detection",
    "track-fragmentation",
    "incorrect-zone",
    "camera-motion",
    "insufficient-evidence",
    "incorrect-activity",
    "ambiguous-ground-truth",
]


class EvaluationError(ApiModel):
    video_id: str
    track_id: str | None = None
    kind: Literal["false-positive", "miss", "label-mismatch", "abstention"]
    category: FailureCategory | None = None
    truth: str | None = None
    predicted: str | None = None
    start_timestamp_sec: float
    end_timestamp_sec: float


class FailureRecord(ApiModel):
    """One reviewable error. Detection records are separate from activity records."""

    video_id: str
    track_id: str | None = None
    category: FailureCategory
    truth: str | None = None
    predicted: str | None = None
    start_timestamp_sec: float
    end_timestamp_sec: float
    evidence: str
    annotation_id: str | None = None
    track_observations: int | None = None
    associated_zone: str | None = None


class CameraDiagnostic(ApiModel):
    analysis_id: str | None = None
    upload_id: str | None = None
    translation: Literal["low", "moderate", "high", "uncertain"]
    possible_pan: bool
    possible_tilt: bool
    possible_zoom: bool
    cross_track_consistency: float | None = None
    frame_samples: int
    estimate: Literal["uncertain"] = "uncertain"
    compensation_applied: Literal[False] = False
    source: Literal["camera-diagnostic"] = "camera-diagnostic"
    note: str


class EvaluationRequest(ApiModel):
    analysis_id: str
    video_id: str
    include_camera_diagnostics: bool = False


class EvaluationReport(ApiModel):
    id: str
    dataset_id: str
    video_id: str
    analysis_id: str
    upload_id: str
    fingerprint: str
    dataset_split: SplitName
    annotation_revisions: list[str]
    detector_weights: str
    detector_version: str
    tracker: str
    tracker_configuration: dict[str, float | int | bool | str]
    classifier_version: str
    classification_thresholds: dict[str, float | int]
    protocol_version: str
    evaluated_at: str
    metric_definitions: list[str]
    label_count: int
    prediction_count: int
    class_distribution: dict[str, int]
    confirmed: StatusMetrics
    provisional: StatusMetrics
    combined: StatusMetrics
    fragmentation: FragmentationReport
    camera: CameraDiagnostic | None = None
    errors: list[EvaluationError]
    failures: list[FailureRecord] = Field(default_factory=list)
    failure_counts: dict[str, int] = Field(default_factory=dict)
    accuracy_established: bool = False
    statistically_meaningful: Literal[False] = False
    limitation: str
    source: Literal["activity-evaluation"] = "activity-evaluation"


class EvaluationCreated(ApiModel):
    report: EvaluationReport


class ActivityLabelImport(ApiModel):
    annotator_id: str = Field(min_length=2, max_length=64)
    start_timestamp_sec: float = Field(ge=0)
    end_timestamp_sec: float = Field(gt=0)
    activity: LabelName
    track_id: str | None = Field(default=None, max_length=64)
    aircraft_identity: str | None = Field(default=None, max_length=64)
    aircraft_visible: bool | None = None
    expected_zone: str | None = Field(default=None, max_length=64)
    transition_reviewed: bool = False
    notes: str = Field(default="", max_length=500)
    license: str = Field(min_length=2, max_length=200)
    source: Literal["human"] = "human"


class VideoImport(ApiModel):
    video_id: str = Field(min_length=1, max_length=64)
    session_id: str = Field(min_length=1, max_length=64)
    provenance: str = Field(min_length=2, max_length=300)
    license: str = Field(min_length=2, max_length=200)
    source_url: str | None = Field(default=None, max_length=300)
    duration_sec: float | None = Field(default=None, ge=0)
    frame_rate: float | None = Field(default=None, gt=0, le=240)
    recording_conditions: str = Field(default="", max_length=300)
    camera_character: CameraCharacter = "unspecified"
    content_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    byte_count: int | None = Field(default=None, ge=0)
    media_name: str | None = Field(default=None, max_length=180)
    upload_id: str | None = None
    analysis_id: str | None = None
    annotation_version: int = Field(default=1, ge=1)
    labels: list[ActivityLabelImport] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def reject_detection_payload(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        blocked = {"detectionboxes", "bboxes", "boundingboxes", "boxes"}
        if blocked & {str(key).lower() for key in value}:
            raise ValueError("Detection annotations are not activity labels")
        labels = value.get("labels", [])
        if isinstance(labels, list):
            for item in labels:
                if isinstance(item, dict) and {"x1", "y1", "x2", "y2"} <= {str(key).lower() for key in item}:
                    raise ValueError("Detection annotations are not activity labels")
        return value


class DatasetImport(ApiModel):
    videos: list[VideoImport] = Field(min_length=1, max_length=50)


class ImportReceipt(ApiModel):
    video_id: str
    session_id: str
    provenance: str
    license: str
    source_url: str | None = None
    duration_sec: float | None = None
    frame_rate: float | None = None
    content_sha256: str | None = None
    manifest_sha256: str
    byte_count: int | None = None
    media_status: Literal["checksum-verified", "metadata-only"]
    annotation_version: int
    labels_imported: int
    source: Literal["dataset-import"] = "dataset-import"


class ImportLedger(ApiModel):
    dataset_id: str
    receipts: list[ImportReceipt]
    predictions_written: Literal[False] = False


class QueueItem(ApiModel):
    video_id: str
    session_id: str
    annotation_status: AnnotationStatus
    label_count: int
    pending_reason: str
    predictions_included: Literal[False] = False


class AnnotationQueue(ApiModel):
    dataset_id: str
    items: list[QueueItem]
    labeled_videos: int
    unlabeled_videos: int
    independent_label_count: int
    session_count: int
    coverage_milestone: int = MINIMUM_INDEPENDENT_LABELS
    milestone_met: bool
    statistically_meaningful: Literal[False] = False
    class_distribution: dict[str, int]
    predictions_included: Literal[False] = False


class MetricDelta(ApiModel):
    left: float | None = None
    right: float | None = None
    delta: float | None = None


class ExperimentComparison(ApiModel):
    left_id: str
    right_id: str
    same_protocol: bool
    same_classifier: bool
    same_thresholds: bool
    same_fingerprint: bool
    left_label_count: int
    right_label_count: int
    macro_f1: MetricDelta
    abstention_rate: MetricDelta
    per_class_support: dict[str, dict[str, int]]
    note: str
    statistically_meaningful: Literal[False] = False


class DatasetSourceFile(ApiModel):
    name: str
    byte_count: int | None = None
    sha256: str | None = None


class DatasetSource(ApiModel):
    id: str
    name: str
    official_url: str
    license: str
    access: str
    size_note: str
    viewpoint: str
    annotations: str
    suitability: str
    downloaded: Literal[False] = False
    files: list[DatasetSourceFile] = Field(default_factory=list)


class DatasetSourceList(ApiModel):
    sources: list[DatasetSource]
    retrieved_on: str
    imported_media: Literal[False] = False
