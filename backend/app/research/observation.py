"""One frame of scene evidence. Detector hits are observations, not ground truth."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import ApiModel

ObservationSource = Literal["detector", "tracker", "annotation", "unspecified"]
CameraMotionStatus = Literal["unavailable", "estimated", "invalid"]


class Box(ApiModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @model_validator(mode="after")
    def ordered(self) -> Box:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("A box must have x2 >= x1 and y2 >= y1.")
        return self


class ObjectObservation(ApiModel):
    """An object in one frame. A missing local id means it is not a track."""

    local_id: str | None = None
    label: str = Field(min_length=1)
    box: Box | None = None
    polygon: list[tuple[float, float]] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    source: ObservationSource = "unspecified"


class SemanticRegion(ApiModel):
    """A polygon region. The label is the annotator's text, not a world coordinate."""

    label: str = Field(min_length=1)
    polygon: list[tuple[float, float]] = Field(min_length=3)
    source: ObservationSource = "annotation"


class CameraMotion(ApiModel):
    """Image motion of the camera. A matrix is pixels to pixels, not meters."""

    status: CameraMotionStatus = "unavailable"
    homography: list[list[float]] | None = None
    inlier_ratio: float | None = Field(default=None, ge=0, le=1)
    rms_residual_px: float | None = Field(default=None, ge=0)
    condition_number: float | None = Field(default=None, ge=0)
    support_span: float | None = Field(default=None, ge=0, le=1)
    note: str = "No camera motion has been estimated for this frame."


class FrameObservation(ApiModel):
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image_path: str | None = None
    sequence_id: str | None = None
    objects: list[ObjectObservation] = Field(default_factory=list)
    regions: list[SemanticRegion] = Field(default_factory=list)
    camera: CameraMotion = Field(default_factory=CameraMotion)
    notes: list[str] = Field(default_factory=list)
