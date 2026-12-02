from typing import Literal

from app.schemas.common import ApiModel
from app.schemas.pipeline import RuntimeConfig


class VideoProbe(ApiModel):
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float | None = None


class UploadResponse(ApiModel):
    id: str
    filename: str
    size_bytes: int
    content_type: str
    created_at: str
    is_simulated: Literal[False] = False
    analyzed: Literal[False] = False
    message: str
    probe: VideoProbe | None = None
    probe_warning: str | None = None
    analysis_id: str | None = None
    analysis_status: str | None = None


class HealthResponse(ApiModel):
    status: Literal["ok"]
    service: str
    version: str
    mode: Literal["analysis"]
    pipeline_implemented: Literal[True] = True
    simulation_available: Literal[True] = True
    detector_implemented: Literal[True] = True
    tracker_implemented: Literal[True] = True
    zones_implemented: Literal[True] = True
    max_upload_bytes: int
    time: str
    runtime: RuntimeConfig
