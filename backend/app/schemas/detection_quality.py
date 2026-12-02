"""Operator-reviewed aircraft boxes. Unreviewed frames are not a score."""

from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

QualityReason = Literal[
    "distant-aircraft",
    "fog",
    "multiple-aircraft",
    "close-aircraft",
    "occlusion",
    "needs-operator-label",
]


class QualityBox(ApiModel):
    x1: float
    y1: float
    x2: float
    y2: float
    label: Literal["aircraft"] = "aircraft"


class QualityFrame(ApiModel):
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    reason: QualityReason
    note: str
    reviewed: bool = False
    boxes: list[QualityBox] = Field(default_factory=list)
    image: str = ""


class QualityManifest(ApiModel):
    id: str
    upload_id: str
    video_sha256: str
    width: int = Field(ge=0)
    height: int = Field(ge=0)
    frame_count: int = Field(ge=0)
    status: Literal["unreviewed", "reviewed"] = "unreviewed"
    frames: list[QualityFrame]
    note: str


class QualityFrameUpdate(ApiModel):
    boxes: list[QualityBox]
    reviewed: bool = False


class FrameScore(ApiModel):
    frame_index: int
    truth: int = Field(ge=0)
    predicted: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    missed: int = Field(ge=0)


class QualityScore(ApiModel):
    manifest_id: str
    status: Literal["unverified", "scored"]
    reason: str
    precision: float | None = None
    recall: float | None = None
    f1: float | None = None
    false_positives: int = 0
    missed: int = 0
    small_aircraft_recall: float | None = None
    frames: list[FrameScore] = Field(default_factory=list)
