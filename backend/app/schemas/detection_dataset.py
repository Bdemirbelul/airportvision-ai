"""Aircraft detection samples, manifests, and YOLO export records.

Activity interval labels stay in the annotation store. Detector predictions stay
in analysis jobs. This schema does not accept either of those as boxes.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import ApiModel

AIRCRAFT_CLASS_ID = 0
AIRCRAFT_CLASS_NAME = "aircraft"
CLASS_NAMES = [AIRCRAFT_CLASS_NAME]
SPLIT_NAMES = ("train", "val", "test")
SPLIT_PARTS = {"train": 70, "val": 15, "test": 15}
SPLIT_RATIOS = {name: parts / 100 for name, parts in SPLIT_PARTS.items()}
LABEL_BOUNDARY = (
    "Bounding boxes that count as ground truth come only from operator-saved YOLO label files. "
    "Activity interval labels are not copied. Detector prelabels stay unverified until they are saved and approved."
)
SplitValue = Literal["unassigned", "train", "val", "test"]
LabelStatus = Literal["unlabeled", "negative", "positive", "invalid"]
LabelOrigin = Literal["human", "avss-mask-candidate", "detector-prelabel"]
UsageFlag = Literal["not-applicable", "unresolved", "allowed", "forbidden"]
AVSS_PAGE = "http://www.agvs-caac.com/avss/avss.html"


class DetectionDatasetError(Exception):
    """A preparation step cannot continue. The message is for the operator."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class DetectionSample(ApiModel):
    sample_id: str
    image: str
    label: str | None = None
    source_id: str
    camera_group: str
    upload_id: str | None = None
    video_id: str | None = None
    session_id: str
    source_dataset_id: str | None = None
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    frame_stride: int = Field(ge=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    split: SplitValue = "unassigned"
    label_status: LabelStatus = "unlabeled"
    review_state: Literal["none", "needs-review", "verified-empty"] = "none"
    label_revision: int = Field(default=0, ge=0)
    box_count: int = Field(default=0, ge=0)
    provenance: str = Field(min_length=2)
    license: str = Field(min_length=2)
    source_url: str | None = None
    label_origin: LabelOrigin = "human"
    review_reasons: list[str] = Field(default_factory=list)
    sequence_id: str | None = None
    mask_image: str | None = None
    evaluation_approved: bool = False


class DetectionSource(ApiModel):
    source_id: str
    upload_id: str | None = None
    video_id: str | None = None
    session_id: str
    camera_group: str
    source_dataset_id: str | None = None
    provenance: str = Field(min_length=2)
    license: str = Field(min_length=2)
    source_url: str | None = None
    frame_stride: int = Field(ge=1)
    interval_sec: float | None = Field(default=None, gt=0)
    fps: float | None = Field(default=None, gt=0)
    frames_extracted: int = Field(ge=0)
    stored_name: str


class AvssMaskSpec(ApiModel):
    """How to read airplane pixels from a copied semantic mask. This is not a class-id guess."""

    encoding: Literal["index", "palette"]
    airplane_values: list[int] = Field(default_factory=list)
    airplane_colors: list[list[int]] = Field(default_factory=list)


class DetectionDatasetRecord(ApiModel):
    id: str
    name: str
    created_at: str
    updated_at: str
    class_names: list[str] = Field(default_factory=lambda: list(CLASS_NAMES))
    seed: int | None = None
    split_ratios: dict[str, float] = Field(default_factory=lambda: dict(SPLIT_RATIOS))
    group_splits: dict[str, str] = Field(default_factory=dict)
    sources: list[DetectionSource] = Field(default_factory=list)
    copied_from_activity_annotations: Literal[False] = False
    copied_from_detector: Literal[False] = False
    label_boundary: str = LABEL_BOUNDARY
    training_use: UsageFlag = "not-applicable"
    redistribution: UsageFlag = "not-applicable"
    usage_terms: str = ""
    source_page: str | None = None
    avss_mask: AvssMaskSpec | None = None

    @model_validator(mode="after")
    def aircraft_is_class_zero(self) -> DetectionDatasetRecord:
        if self.class_names != CLASS_NAMES:
            raise ValueError("Class list must be ['aircraft'] so class 0 is aircraft.")
        return self


class DetectionManifest(ApiModel):
    dataset_id: str
    samples: list[DetectionSample] = Field(default_factory=list)
    seed: int | None = None
    split_ratios: dict[str, float] = Field(default_factory=lambda: dict(SPLIT_RATIOS))
    export_version: str | None = None
    copied_from_activity_annotations: Literal[False] = False
    copied_from_detector: Literal[False] = False
    label_boundary: str = LABEL_BOUNDARY


class ExtractionResult(ApiModel):
    dataset_id: str
    source_id: str
    camera_group: str
    frame_stride: int
    frames_extracted: int
    labels_written: Literal[0] = 0
    split_cleared: bool = False


class ValidationReport(ApiModel):
    dataset_id: str
    ok: bool
    errors: list[str]
    warnings: list[str]
    sample_count: int
    unlabeled: int
    negative: int
    positive: int
    box_count: int


class SplitResult(ApiModel):
    dataset_id: str
    seed: int
    group_count: int
    group_assignments: dict[str, str]
    sample_counts: dict[str, int]


class ExportResult(ApiModel):
    dataset_id: str
    version: str
    relative_directory: str
    sample_counts: dict[str, int]
    warnings: list[str] = Field(default_factory=list)


StudioStatus = Literal["unlabeled", "labeled", "verified-empty", "needs-review", "invalid"]
ReviewState = Literal["none", "needs-review", "verified-empty"]


class StudioProgress(ApiModel):
    total: int = 0
    unlabeled: int = 0
    labeled: int = 0
    verified_negative: int = 0
    needs_review: int = 0
    invalid: int = 0


OcclusionValue = Literal["none", "partial", "heavy"]


class StudioBox(ApiModel):
    class_id: Literal[0] = AIRCRAFT_CLASS_ID
    class_name: Literal["aircraft"] = AIRCRAFT_CLASS_NAME
    cx: float
    cy: float
    width: float
    height: float
    source: Literal["human"] = "human"
    occlusion: OcclusionValue = "none"
    difficult: bool = False


class BoxWrite(ApiModel):
    class_id: Literal[0] = AIRCRAFT_CLASS_ID
    cx: float
    cy: float
    width: float
    height: float
    occlusion: OcclusionValue = "none"
    difficult: bool = False


class LabelWrite(ApiModel):
    boxes: list[BoxWrite] = Field(default_factory=list)
    expected_revision: int | None = Field(default=None, ge=0)


class ReviewWrite(ApiModel):
    expected_revision: int | None = Field(default=None, ge=0)


class StudioSample(ApiModel):
    sample_id: str
    image_url: str
    width: int
    height: int
    frame_index: int
    timestamp_sec: float
    frame_stride: int
    source_id: str
    video_id: str | None = None
    upload_id: str | None = None
    session_id: str
    camera_group: str
    provenance: str
    license: str
    source_url: str | None = None
    split: SplitValue
    review_state: ReviewState
    studio_status: StudioStatus
    box_count: int
    label_revision: int
    errors: list[str] = Field(default_factory=list)
    label_origin: LabelOrigin = "human"
    review_reasons: list[str] = Field(default_factory=list)
    sequence_id: str | None = None
    semantic_mask_url: str | None = None
    airplane_mask_url: str | None = None
    evaluation_approved: bool = False


class StudioSampleDetail(StudioSample):
    boxes: list[StudioBox] = Field(default_factory=list)


class StudioDatasetDetail(ApiModel):
    id: str
    name: str
    label_boundary: str = LABEL_BOUNDARY
    progress: StudioProgress
    samples: list[StudioSample]
    training_use: UsageFlag = "not-applicable"
    redistribution: UsageFlag = "not-applicable"
    usage_terms: str = ""


class StudioDatasetCard(ApiModel):
    id: str
    name: str
    progress: StudioProgress


class StudioDatasetList(ApiModel):
    datasets: list[StudioDatasetCard]


class SuggestionBox(ApiModel):
    class_id: Literal[0] = AIRCRAFT_CLASS_ID
    class_name: Literal["aircraft"] = AIRCRAFT_CLASS_NAME
    cx: float
    cy: float
    width: float
    height: float
    confidence: float = Field(ge=0, le=1)
    source: Literal["detector"] = "detector"


class SuggestionResult(ApiModel):
    sample_id: str
    weights: str
    saved: Literal[False] = False
    boxes: list[SuggestionBox]
    note: str = (
        "These boxes are YOLO predictions. They are not ground truth until an operator accepts them and saves."
    )


class PrelabelResult(ApiModel):
    dataset_id: str
    weights: str
    image_size: int
    written: int = 0
    skipped_operator: int = 0
    empty_predictions: int = 0
    unverified: Literal[True] = True
    evaluation_approved: Literal[False] = False
    note: str = "Prelabels are unverified detector boxes. Save and approve a frame before it is ground truth."
