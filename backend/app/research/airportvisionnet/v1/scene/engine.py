"""Stateful activity, stand occupancy, and research event candidates.

Runway direction by itself stays ``runway_movement``. Landing needs entry plus
deceleration. Takeoff needs acceleration and a later exit. Neither is promoted
from one frame. An empty detection list does not mark a stand vacant.
Events are analytical candidates, not operational alerts.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ActivityObservation:
    speed_px: float | None
    acceleration_px: float | None
    zone_kind: str | None
    visible: bool
    entered_runway: bool = False
    exited_runway: bool = False
    frames: int = 1


@dataclass
class ActivityStatus:
    state: str
    uncertainty: float
    evidence: tuple[str, ...]
    dwell_steps: int


@dataclass
class _TrackActivity:
    state: str = "unknown"
    pending: str = "unknown"
    pending_count: int = 0
    dwell: int = 0
    uncertainty: float = 1.0


class ActivityEngine:
    def __init__(self, hysteresis: int = 3, min_duration: int = 3) -> None:
        if hysteresis < 1 or min_duration < 1:
            raise ValueError("Hysteresis and minimum duration must be positive.")
        self.hysteresis = hysteresis
        self.min_duration = min_duration
        self.tracks: dict[int, _TrackActivity] = {}

    def update(self, track_id: int, observation: ActivityObservation) -> ActivityStatus:
        slot = self.tracks.setdefault(track_id, _TrackActivity())
        if not observation.visible:
            slot.uncertainty = min(1.0, slot.uncertainty + 0.2)
            slot.dwell += 1
            return ActivityStatus(slot.state, slot.uncertainty, ("occluded; previous state held",), slot.dwell)
        proposed = _propose(observation)
        if proposed == slot.pending:
            slot.pending_count += 1
        else:
            slot.pending = proposed
            slot.pending_count = 1
        can_leave = slot.dwell >= self.min_duration or slot.state == "unknown"
        if slot.pending_count >= self.hysteresis and proposed != slot.state and can_leave:
            slot.state = proposed
            slot.dwell = 0
            slot.uncertainty = 0.35 if proposed.startswith("potential") else 0.25
        else:
            slot.dwell += 1
            if proposed != slot.state:
                slot.uncertainty = min(1.0, 0.45 + 0.1 * (self.hysteresis - slot.pending_count))
        evidence = _evidence(observation, proposed)
        return ActivityStatus(slot.state, slot.uncertainty, evidence, slot.dwell)


def _propose(observation: ActivityObservation) -> str:
    if observation.speed_px is None:
        return "unknown"
    if observation.zone_kind == "stand" and observation.speed_px <= 0.5:
        return "parked"
    if observation.zone_kind == "taxiway" and observation.speed_px >= 1.5:
        return "taxiing"
    if observation.zone_kind == "runway" and observation.speed_px >= 1.5:
        if observation.frames >= 5 and observation.entered_runway and observation.acceleration_px is not None and observation.acceleration_px < -0.2:
            return "potential_landing"
        if observation.frames >= 5 and observation.exited_runway and observation.acceleration_px is not None and observation.acceleration_px > 0.2:
            return "potential_takeoff"
        return "runway_movement"
    if observation.speed_px <= 0.5:
        return "stationary"
    if observation.speed_px >= 1.5:
        return "moving"
    return "unknown"


def _evidence(observation: ActivityObservation, proposed: str) -> tuple[str, ...]:
    items = [f"candidate {proposed}"]
    if observation.zone_kind:
        items.append(f"zone {observation.zone_kind}")
    if observation.zone_kind == "runway" and proposed == "runway_movement":
        items.append("direction alone does not select landing or takeoff")
    if proposed == "potential_landing":
        items.append("runway entry and deceleration")
    if proposed == "potential_takeoff":
        items.append("acceleration and runway exit")
    return tuple(items)


@dataclass
class StandStatus:
    name: str
    state: str
    duration_s: float
    track_ids: tuple[int, ...]
    uncertainty: float
    evidence: tuple[str, ...]
    arrival_candidate: bool = False
    departure_candidate: bool = False


@dataclass
class _Stand:
    state: str = "unknown"
    since: float | None = None
    empty_steps: int = 0
    tracks: tuple[int, ...] = ()


class StandBook:
    def __init__(self, vacant_after: int = 3) -> None:
        self.vacant_after = vacant_after
        self.stands: dict[str, _Stand] = {}

    def update(self, name: str, track_ids: list[int], timestamp: float, visible: bool) -> StandStatus:
        slot = self.stands.setdefault(name, _Stand())
        if not visible:
            slot.empty_steps = 0
            return StandStatus(name, "unknown", 0.0, slot.tracks, 0.8, ("visibility is insufficient; vacancy is not inferred",))
        if track_ids:
            arrival = slot.state not in {"occupied", "conflict"}
            if arrival:
                slot.since = timestamp
            state = "conflict" if len(track_ids) > 1 else "occupied"
            slot.state = state
            slot.tracks = tuple(track_ids)
            slot.empty_steps = 0
            duration = 0.0 if slot.since is None else timestamp - slot.since
            evidence = ("multiple tracks intersect the stand",) if state == "conflict" else ("track intersection persisted while visible",)
            uncertainty = 0.55 if state == "conflict" else 0.3
            return StandStatus(name, state, duration, slot.tracks, uncertainty, evidence, arrival_candidate=arrival)
        slot.empty_steps += 1
        if slot.state in {"occupied", "conflict"} and slot.empty_steps < self.vacant_after:
            return StandStatus(name, "unknown", 0.0, (), 0.6, ("tracks disappeared before the vacancy persistence elapsed",))
        if slot.empty_steps >= self.vacant_after:
            departure = slot.state in {"occupied", "conflict"}
            slot.state = "vacant"
            slot.tracks = ()
            slot.since = timestamp
            return StandStatus(name, "vacant", 0.0, (), 0.4, ("visible and empty for the configured persistence",), departure_candidate=departure)
        slot.state = "unknown"
        return StandStatus(name, "unknown", 0.0, (), 0.7, ("no reliable occupant yet",))


@dataclass
class ResearchEvent:
    event_type: str
    object_ids: tuple[int, ...]
    start_timestamp: float
    end_timestamp: float
    evidence: tuple[str, ...]
    uncertainty: float
    rule: str
    coordinate_system: str
    certified_alert: bool = False


@dataclass
class EventRules:
    stop_speed: float = 0.4
    prior_speed: float = 2.0
    occupancy_limit_s: float = 30.0
    restricted_zones: tuple[str, ...] = ()
    expected_axis: tuple[float, float] | None = None
    disappearance_misses: int = 5


class EventEngine:
    def __init__(self, rules: EventRules | None = None, coordinate_system: str = "image") -> None:
        self.rules = rules or EventRules()
        self.coordinate_system = coordinate_system
        self.events: list[ResearchEvent] = []
        self._speed: dict[int, float] = {}
        self._zone_entry: dict[tuple[int, str], float] = {}

    def observe_speed(self, track_id: int, speed: float, timestamp: float) -> None:
        previous = self._speed.get(track_id)
        if previous is not None and previous >= self.rules.prior_speed and speed <= self.rules.stop_speed:
            self.events.append(
                ResearchEvent(
                    "unusual_stopping",
                    (track_id,),
                    timestamp,
                    timestamp,
                    ("image speed fell below the configured stop threshold",),
                    0.55,
                    f"stop_speed={self.rules.stop_speed}",
                    self.coordinate_system,
                )
            )
        self._speed[track_id] = speed

    def observe_presence(self, track_id: int, zone_name: str, present: bool, timestamp: float) -> None:
        key = (track_id, zone_name)
        if present and key not in self._zone_entry:
            self._zone_entry[key] = timestamp
            self.observe_entry(track_id, zone_name, timestamp)
            self.events.append(
                ResearchEvent(
                    "zone_entry",
                    (track_id,),
                    timestamp,
                    timestamp,
                    (f"entered {zone_name}",),
                    0.4,
                    "geometric membership",
                    self.coordinate_system,
                )
            )
            return
        if not present and key in self._zone_entry:
            started = self._zone_entry.pop(key)
            self.events.append(
                ResearchEvent(
                    "zone_exit",
                    (track_id,),
                    started,
                    timestamp,
                    (f"left {zone_name} after {timestamp - started:.3f} s",),
                    0.4,
                    "geometric membership",
                    self.coordinate_system,
                )
            )

    def observe_entry(self, track_id: int, zone_name: str, timestamp: float) -> None:
        if zone_name in self.rules.restricted_zones:
            self.events.append(
                ResearchEvent(
                    "unexpected_zone_entry",
                    (track_id,),
                    timestamp,
                    timestamp,
                    (f"entered configured restricted zone {zone_name}",),
                    0.5,
                    "restricted_zones",
                    self.coordinate_system,
                )
            )

    def observe_occupancy(self, stand: str, duration_s: float, track_ids: tuple[int, ...], timestamp: float) -> None:
        if duration_s >= self.rules.occupancy_limit_s and track_ids:
            self.events.append(
                ResearchEvent(
                    "prolonged_occupancy",
                    track_ids,
                    timestamp - duration_s,
                    timestamp,
                    (f"{stand} exceeded the configured dwell",),
                    0.45,
                    f"occupancy_limit_s={self.rules.occupancy_limit_s}",
                    self.coordinate_system,
                )
            )

    def observe_direction(self, track_id: int, alignment: float, timestamp: float) -> None:
        if self.rules.expected_axis is not None and alignment < -0.5:
            self.events.append(
                ResearchEvent(
                    "unexpected_direction",
                    (track_id,),
                    timestamp,
                    timestamp,
                    ("image velocity opposes the configured axis",),
                    0.5,
                    "expected_axis",
                    self.coordinate_system,
                )
            )

    def observe_approach(self, left_id: int, right_id: int, distance_px: float, timestamp: float) -> None:
        self.events.append(
            ResearchEvent(
                "potential_trajectory_intersection",
                (left_id, right_id),
                timestamp,
                timestamp,
                (f"image-plane approach at {distance_px:.1f} px",),
                0.6,
                "moving_toward and near_object",
                self.coordinate_system,
            )
        )

    def observe_miss(self, track_id: int, misses: int, timestamp: float) -> None:
        if misses >= self.rules.disappearance_misses:
            self.events.append(
                ResearchEvent(
                    "track_disappearance",
                    (track_id,),
                    timestamp,
                    timestamp,
                    ("track exceeded the configured miss count",),
                    0.5,
                    f"disappearance_misses={self.rules.disappearance_misses}",
                    self.coordinate_system,
                )
            )

    def observe_abnormal(self, track_id: int, zone_kind: str, timestamp: float) -> None:
        self.events.append(
            ResearchEvent(
                "abnormal_movement",
                (track_id,),
                timestamp,
                timestamp,
                (f"motion inside configured {zone_kind} contradicts the stationary rule",),
                0.55,
                "stand motion rule",
                self.coordinate_system,
            )
        )
