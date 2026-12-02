"""Scene-understanding records. Region support is explicit and masks are not invented."""

from typing import Literal

from pydantic import Field

from app.schemas.common import ApiModel

RegionSupport = Literal["unsupported", "operator-defined"]
EvidenceStatus = Literal["operator-defined", "unknown", "model-class"]


class SceneRegion(ApiModel):
    region_id: str
    label: str
    support: RegionSupport
    reason: str


class SceneCapabilities(ApiModel):
    source: Literal["scene-capabilities"] = "scene-capabilities"
    segmentation_implemented: Literal[False] = False
    masks_fabricated: Literal[False] = False
    object_categories: list[str]
    regions: list[SceneRegion]
    note: str
    aerial_checkpoint: str | None = None
    aerial_classes: list[str] = Field(default_factory=list)


class SceneLink(ApiModel):
    track_id: str
    class_name: str
    category: str
    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0)
    bbox: dict[str, float]
    region_id: str | None = None
    region_name: str | None = None
    region_kind: Literal["operator-zone", "unknown"]
    source: Literal["camera-zone", "unassigned"]
    evidence: EvidenceStatus
    confidence: float = Field(ge=0, le=1)


class InventoryEntry(ApiModel):
    track_id: str
    class_name: str
    category: str
    category_provenance: Literal["coco-class-name"] = "coco-class-name"
    detection_source: Literal["detector"] = "detector"
    max_confidence: float = Field(ge=0, le=1)
    first_timestamp_sec: float = Field(ge=0)
    latest_timestamp_sec: float = Field(ge=0)
    region_id: str | None = None
    region_name: str | None = None
    region_source: Literal["camera-zone", "unassigned"]
    evidence: EvidenceStatus
    physical_count_verified: Literal[False] = False


class SceneReport(ApiModel):
    job_id: str
    upload_id: str
    source: Literal["scene-inventory"] = "scene-inventory"
    physical_count_verified: Literal[False] = False
    track_count: int = 0
    inventory: list[InventoryEntry]
    links: list[SceneLink]
    capabilities: SceneCapabilities
    note: str
