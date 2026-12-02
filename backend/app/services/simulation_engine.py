import math

from app.schemas.simulation import (
    AircraftDefinition,
    AircraftState,
    Keyframe,
    RunwayOccupancy,
    Scenario,
    SimulationEvents,
    SimulationState,
)


def lerp(start: float, end: float, amount: float) -> float:
    return start + (end - start) * amount


def lerp_heading(start: float, end: float, amount: float) -> float:
    delta = (end - start + 180.0) % 360.0 - 180.0
    return (start + delta * amount) % 360.0


def _segment(frames: list[Keyframe], time: float) -> tuple[Keyframe, Keyframe, float]:
    if time <= frames[0].t:
        return frames[0], frames[0], 0.0
    if time >= frames[-1].t:
        return frames[-1], frames[-1], 0.0
    for frame in frames:
        if frame.t == time:
            return frame, frame, 0.0
    for index in range(len(frames) - 1):
        left = frames[index]
        right = frames[index + 1]
        if left.t < time < right.t:
            span = right.t - left.t
            amount = 0.0 if span == 0 else (time - left.t) / span
            return left, right, amount
    last = frames[-1]
    return last, last, 0.0


def sample_aircraft(aircraft: AircraftDefinition, time: float) -> AircraftState:
    left, right, amount = _segment(aircraft.keyframes, time)
    same = left is right or left.t == right.t
    return AircraftState(
        id=aircraft.id,
        callsign=aircraft.callsign,
        registration=aircraft.registration,
        aircraft_type=aircraft.aircraft_type,
        t=time,
        x=left.x if same else lerp(left.x, right.x, amount),
        y=left.y if same else lerp(left.y, right.y, amount),
        heading=left.heading if same else lerp_heading(left.heading, right.heading, amount),
        speed_kts=left.speed_kts if same else lerp(left.speed_kts, right.speed_kts, amount),
        activity=left.activity,
        visible=left.visible,
        stand_id=left.stand_id,
        location_label=left.location_label,
    )


def _contains(x: float, y: float, runway_x: float, runway_y: float, width: float, height: float) -> bool:
    return runway_x <= x <= runway_x + width and runway_y <= y <= runway_y + height


def runway_occupancy(scenario: Scenario, aircraft: list[AircraftState]) -> list[RunwayOccupancy]:
    rows: list[RunwayOccupancy] = []
    for runway in scenario.airport.runways:
        occupants = [
            item
            for item in aircraft
            if item.visible and _contains(item.x, item.y, runway.x, runway.y, runway.width, runway.height)
        ]
        occupants.sort(key=lambda item: item.callsign)
        rows.append(
            RunwayOccupancy(
                runway_id=runway.id,
                name=runway.name,
                occupied=bool(occupants),
                aircraft_ids=[item.id for item in occupants],
                callsigns=[item.callsign for item in occupants],
            )
        )
    return rows


def clamp_time(time: float, duration: float) -> float:
    if math.isnan(time) or math.isinf(time):
        raise ValueError("Time must be a finite number")
    return min(max(time, 0.0), duration)


def events_until(scenario: Scenario, time: float) -> list:
    selected = [event for event in scenario.events if event.t <= time]
    return sorted(selected, key=lambda event: (event.t, event.id))


def build_state(scenario: Scenario, time: float) -> SimulationState:
    current = clamp_time(time, scenario.duration_sec)
    aircraft = [sample_aircraft(item, current) for item in scenario.aircraft]
    return SimulationState(
        scenario_id=scenario.id,
        scenario_name=scenario.name,
        airport_code=scenario.airport_code,
        disclaimer=scenario.disclaimer,
        time_sec=current,
        duration_sec=scenario.duration_sec,
        aircraft=aircraft,
        runways=runway_occupancy(scenario, aircraft),
        events=events_until(scenario, current),
    )


def build_events(scenario: Scenario, time: float) -> SimulationEvents:
    current = clamp_time(time, scenario.duration_sec)
    return SimulationEvents(
        scenario_id=scenario.id,
        disclaimer=scenario.disclaimer,
        time_sec=current,
        duration_sec=scenario.duration_sec,
        events=events_until(scenario, current),
    )
