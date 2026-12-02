from typing import Literal

from pydantic import Field, model_validator

from app.schemas.common import ApiModel

Activity = Literal["parked", "taxiing", "taking_off", "landing", "unknown"]
ZoneKind = Literal["runway", "taxiway", "stand", "apron", "hold_short", "threshold"]
CoordinateSpace = Literal["schematic", "image", "world_meters"]


class RectFeature(ApiModel):
    name: str
    x: float
    y: float
    width: float
    height: float


class RunwayGeometry(ApiModel):
    id: str
    name: str
    x: float
    y: float
    width: float
    height: float
    ends: tuple[str, str]
    heading: float = Field(ge=0, le=360)


class TaxiwayGeometry(ApiModel):
    id: str
    name: str
    width: float
    points: list[tuple[float, float]]


class StandGeometry(ApiModel):
    id: str
    name: str
    cx: float
    cy: float
    width: float
    height: float
    heading: float = Field(ge=0, le=360)


class Zone(ApiModel):
    id: str
    name: str
    kind: ZoneKind
    coordinate_space: CoordinateSpace
    polygon: list[tuple[float, float]]


class AirportLayout(ApiModel):
    view_box: tuple[float, float, float, float]
    terminal: RectFeature
    apron: RectFeature
    runways: list[RunwayGeometry]
    taxiways: list[TaxiwayGeometry]
    stands: list[StandGeometry]
    zones: list[Zone]


class Keyframe(ApiModel):
    t: float = Field(ge=0)
    x: float
    y: float
    heading: float = Field(ge=0, le=360)
    speed_kts: float = Field(ge=0)
    activity: Activity
    visible: bool = True
    stand_id: str | None = None
    location_label: str


class AircraftDefinition(ApiModel):
    id: str
    callsign: str
    registration: str
    aircraft_type: str
    keyframes: list[Keyframe]

    @model_validator(mode="after")
    def check_frames(self) -> "AircraftDefinition":
        times = [frame.t for frame in self.keyframes]
        if len(self.keyframes) < 2:
            raise ValueError(f"{self.callsign} needs at least two keyframes")
        if times != sorted(times):
            raise ValueError(f"{self.callsign} keyframes must be sorted by time")
        return self


class SimEvent(ApiModel):
    id: str
    t: float = Field(ge=0)
    severity: Literal["info", "caution"]
    aircraft_id: str | None = None
    runway_id: str | None = None
    activity: Activity | None = None
    title: str
    message: str
    is_simulated: Literal[True] = True
    source: Literal["simulation"] = "simulation"


class Scenario(ApiModel):
    id: str
    name: str
    airport_code: str
    disclaimer: str
    is_simulated: Literal[True]
    source: Literal["simulation"]
    duration_sec: float = Field(gt=0)
    airport: AirportLayout
    aircraft: list[AircraftDefinition]
    events: list[SimEvent]

    @model_validator(mode="after")
    def check_scenario(self) -> "Scenario":
        lowered = self.disclaimer.lower()
        if "not" not in lowered or "detect" not in lowered:
            raise ValueError("disclaimer must state these are not detections")
        ids = {item.id for item in self.aircraft}
        for item in self.aircraft:
            for frame in item.keyframes:
                if frame.t > self.duration_sec:
                    raise ValueError(f"{item.callsign} keyframe {frame.t} is outside the scenario")
        for event in self.events:
            if event.t > self.duration_sec:
                raise ValueError(f"{event.id} is outside the scenario")
            if event.aircraft_id and event.aircraft_id not in ids:
                raise ValueError(f"{event.id} references an unknown aircraft")
            if not event.message.lower().startswith("simulated"):
                raise ValueError(f"{event.id} must start with an explicit simulated label")
        return self


class AircraftState(ApiModel):
    id: str
    callsign: str
    registration: str
    aircraft_type: str
    t: float
    x: float
    y: float
    heading: float
    speed_kts: float
    activity: Activity
    visible: bool
    stand_id: str | None = None
    location_label: str
    is_simulated: Literal[True] = True
    source: Literal["simulation"] = "simulation"


class RunwayOccupancy(ApiModel):
    runway_id: str
    name: str
    occupied: bool
    aircraft_ids: list[str]
    callsigns: list[str]
    is_simulated: Literal[True] = True


class SimulationState(ApiModel):
    scenario_id: str
    scenario_name: str
    airport_code: str
    is_simulated: Literal[True] = True
    source: Literal["simulation"] = "simulation"
    disclaimer: str
    time_sec: float
    duration_sec: float
    aircraft: list[AircraftState]
    runways: list[RunwayOccupancy]
    events: list[SimEvent]


class SimulationEvents(ApiModel):
    scenario_id: str
    is_simulated: Literal[True] = True
    source: Literal["simulation"] = "simulation"
    disclaimer: str
    time_sec: float
    duration_sec: float
    events: list[SimEvent]
