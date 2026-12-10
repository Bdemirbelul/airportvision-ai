"""Versioned research-inspection payloads.

These records describe a synthetic fixture or a readiness flag. They are not
production analysis and they are not measurements from an untrained network.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ResearchBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float
    source: str


class ResearchTrack(BaseModel):
    track_id: int
    class_name: str
    points: list[list[float]]
    activity: str
    uncertainty: float


class ResearchEventRecord(BaseModel):
    event_type: str
    object_ids: list[int]
    start_timestamp: float
    end_timestamp: float
    uncertainty: float
    rule: str
    coordinate_system: str
    certified_alert: bool = False


class ResearchReadiness(BaseModel):
    schema_version: str = "airportvisionnet-research-v1"
    detector_trained: bool = False
    segmentation_trained: bool = False
    validated_inference: bool = False
    production_connected: bool = False
    training_authorized: bool = False


class ResearchFixture(BaseModel):
    schema_version: str = "airportvisionnet-research-v1"
    kind: str = "synthetic-fixture"
    disclaimer: str = "Synthetic research fixture. Not an airport analysis and not a model prediction."
    coordinate_system: str = "fixture-image"
    boxes: list[ResearchBox] = Field(default_factory=list)
    tracks: list[ResearchTrack] = Field(default_factory=list)
    zones: list[str] = Field(default_factory=list)
    occupancy: dict[str, str] = Field(default_factory=dict)
    events: list[ResearchEventRecord] = Field(default_factory=list)
    readiness: ResearchReadiness = Field(default_factory=ResearchReadiness)


class ResearchArchitecture(BaseModel):
    schema_version: str = "airportvisionnet-research-v1"
    readiness: str = "architecture-only"
    training_authorized: bool = False
    training_control: str = "disabled"
    disclaimer: str = "Architecture-only research description. Not a trained model and not an airport analysis."
    rgb_parameters: dict[str, int] = Field(default_factory=lambda: {"base": 14358116, "large": 23449904, "xl": 40880624})
    complete_parameters: dict[str, int] = Field(default_factory=lambda: {"base": 14955189, "large": 24168385, "xl": 41740993})
    branches: list[str] = Field(
        default_factory=lambda: ["detection", "segmentation", "spatial-evidence", "temporal-fusion", "tracking", "scene-graph"]
    )


def research_architecture() -> ResearchArchitecture:
    return ResearchArchitecture()


def research_fixture() -> ResearchFixture:
    return ResearchFixture(
        boxes=[ResearchBox(x1=8, y1=8, x2=20, y2=16, class_name="aircraft", confidence=0.0, source="synthetic-fixture")],
        tracks=[ResearchTrack(track_id=1, class_name="aircraft", points=[[8, 8], [10, 8]], activity="unknown", uncertainty=1.0)],
        zones=["fixture-stand"],
        occupancy={"fixture-stand": "unknown"},
        events=[
            ResearchEventRecord(
                event_type="track_disappearance",
                object_ids=[1],
                start_timestamp=0.0,
                end_timestamp=0.0,
                uncertainty=1.0,
                rule="fixture",
                coordinate_system="fixture-image",
                certified_alert=False,
            )
        ],
    )
