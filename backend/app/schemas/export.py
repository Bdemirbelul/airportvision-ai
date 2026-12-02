"""Annotated-video export records. The source analysis is not changed."""

from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

ExportMode = Literal["detections", "tracks", "segmentation", "combined"]
ExportStatus = Literal["queued", "running", "completed", "failed"]


class ExportRequest(ApiModel):
    mode: ExportMode = "tracks"
    include_zones: bool = False
    opacity: float = Field(default=0.45, ge=0.05, le=0.9)


class ExportJob(ApiModel):
    id: str
    analysis_id: str
    upload_id: str
    mode: ExportMode
    status: ExportStatus
    progress: float = Field(ge=0, le=1)
    frames_written: int = 0
    frame_count: int | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    weights: str
    filename: str | None = None
    include_zones: bool = False
    opacity: float = 0.45
    error: str | None = None
    stage_seconds: dict[str, float] = Field(default_factory=dict)
    source: Literal["stored-analysis"] = "stored-analysis"
