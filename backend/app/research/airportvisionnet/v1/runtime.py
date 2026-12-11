"""Research video orchestration. This is not the production analysis job.

Each stream owns its classical pipeline, tracker, activity engine, stand book,
and event engine. Resetting one stream leaves the others in place. An
untrained or unvalidated network is never reported as a validated detector.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

import math

import torch

from app.research.airportvisionnet.v1.geometry import aligned_iou
from app.research.airportvisionnet.v1.motion.camera import CameraMotion
from app.research.airportvisionnet.v1.multitask import MultiTaskModel, TaskRequest
from app.research.airportvisionnet.v1.pipeline import VisionPipeline
from app.research.airportvisionnet.v1.scene.engine import ActivityEngine, ActivityObservation, EventEngine, EventRules, StandBook
from app.research.airportvisionnet.v1.scene.graph import SceneNode, build_scene_graph
from app.research.airportvisionnet.v1.scene.zones import Zone
from app.research.airportvisionnet.v1.tracking.tracker import ResearchTracker
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES

CLASS_INDEX = {name: index for index, (_canonical, name) in enumerate(DETECTION_CLASSES)}
CLASS_NAME = {index: name for name, index in CLASS_INDEX.items()}


class OperatingMode(Enum):
    RGB_ONLY = "rgb_only"
    CLASSICAL = "classical"
    DETECTION_SEGMENTATION = "detection_segmentation"
    TEMPORAL_DETECTION = "temporal_detection"
    FULL = "full"


@dataclass
class ExternalDetection:
    track_id: int
    class_name: str
    confidence: float
    box: tuple[float, float, float, float]
    source: str = "external"


@dataclass
class InferenceProvider:
    """Readiness gate for a future checkpoint. This object does not run the network."""

    readiness: str
    source: str = "checkpoint"

    def status(self) -> dict[str, object]:
        if self.readiness in {"architecture-only", "initialized"}:
            return {"validated": False, "source": "untrained-refused", "executed": False}
        if self.readiness == "trained-unvalidated":
            return {"validated": False, "source": "unvalidated-checkpoint", "executed": False}
        if self.readiness == "evaluated":
            return {"validated": False, "source": "evaluated-research", "executed": False}
        if self.readiness == "research-approved":
            return {"validated": True, "source": "research-approved", "executed": False}
        raise ValueError(f"Unknown readiness {self.readiness!r}.")


@dataclass
class RuntimeResult:
    mode: str
    stream_id: str
    timestamp: float
    validated: bool
    source: str
    neural_status: str
    detections: list[dict[str, object]] = field(default_factory=list)
    segmentation_ran: bool = False
    temporal_ran: bool = False
    motion_uncertain: bool | None = None
    activity: dict[str, str] = field(default_factory=dict)
    occupancy: dict[str, str] = field(default_factory=dict)
    events: list[dict[str, object]] = field(default_factory=list)
    coordinate_system: str = "image"
    detection_input: str = "missing"
    tracks: list[dict[str, object]] = field(default_factory=list)
    relations: list[dict[str, object]] = field(default_factory=list)
    provenance: str = "unspecified"
    motion_ran: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class _Stream:
    pipeline: VisionPipeline
    tracker: ResearchTracker
    activity: ActivityEngine
    stands: StandBook
    events: EventEngine
    speeds: dict[int, float]
    zones_seen: dict[int, str | None]


class VideoRuntime:
    def __init__(self, model: MultiTaskModel | None = None, validated_checkpoint: bool = False, max_streams: int = 8, provider: InferenceProvider | None = None) -> None:
        if validated_checkpoint:
            raise ValueError("This package has no validated checkpoint. Refusing to mark an untrained model as validated.")
        if max_streams < 1:
            raise ValueError("At least one stream slot is required.")
        self.model = model
        self.provider = provider
        self.validated_checkpoint = False
        self.max_streams = max_streams
        self.streams: dict[str, _Stream] = {}
        self._order: list[str] = []

    def reset(self, stream_id: str | None = None) -> None:
        if stream_id is None:
            self.streams.clear()
            self._order.clear()
            if self.model is not None and self.model.temporal is not None:
                self.model.temporal.reset()
            return
        self.streams.pop(stream_id, None)
        self._order = [name for name in self._order if name != stream_id]
        if self.model is not None and self.model.temporal is not None:
            self.model.temporal.reset(stream_id)

    def step(
        self,
        frame: torch.Tensor | None,
        timestamp: float,
        *,
        mode: OperatingMode,
        stream_id: str = "default",
        external: list[ExternalDetection] | None = None,
        zones: list[Zone] | None = None,
        stand_names: tuple[str, ...] = (),
        stand_visible: bool = False,
        camera_mode: str = "unregistered",
        camera: CameraMotion | None = None,
    ) -> RuntimeResult:
        if not math.isfinite(timestamp):
            raise ValueError("A runtime step requires a finite timestamp.")
        state = self._open(stream_id)
        result = RuntimeResult(
            mode=mode.value,
            stream_id=stream_id,
            timestamp=timestamp,
            validated=False,
            source="untrained-refused",
            neural_status="untrained",
            provenance="untrained-refused",
        )
        if self.provider is not None and hasattr(self.provider, "predict"):
            if frame is None:
                raise ValueError("Checkpoint inference needs a frame.")
            evidence = None
            if mode is not OperatingMode.RGB_ONLY:
                observation = state.pipeline.observe(frame, timestamp, camera=_camera(camera_mode, camera))
                result.motion_uncertain = observation.motion_uncertain
                result.motion_ran = True
                evidence = _evidence_payload(observation)
            image = frame.unsqueeze(0) if frame.ndim == 3 else frame
            prediction = self.provider.predict(
                image,
                evidence=evidence,
                stream_id=stream_id,
                timestamp=timestamp,
                temporal=mode in {OperatingMode.TEMPORAL_DETECTION, OperatingMode.FULL},
                spatial=mode in {OperatingMode.DETECTION_SEGMENTATION, OperatingMode.FULL},
            )
            result.validated = bool(prediction["validated"])
            result.source = str(prediction["provenance"])
            result.provenance = str(prediction["provenance"])
            result.neural_status = str(prediction["provenance"])
            result.segmentation_ran = prediction.get("segmentation") is not None
            result.temporal_ran = bool(prediction.get("temporal_ran"))
            detections = prediction.get("detections")
            if not detections:
                result.detection_input = "withheld" if detections is None else "empty"
                result.detections = []
                return result
            external_items = [
                ExternalDetection(0, str(item["class_name"]), float(item["confidence"]), tuple(item["box"]), source=str(item.get("source", result.source)))
                for item in detections
            ]
            result.detection_input = "checkpoint"
            result.detections = [
                {"trackId": item.track_id, "className": item.class_name, "confidence": item.confidence, "box": list(item.box), "source": item.source, "validated": result.validated}
                for item in external_items
            ]
            self._track(state, result, external_items, zones or [], stand_names, stand_visible, timestamp)
            return result
        if self.provider is not None:
            status = self.provider.status()
            result.validated = bool(status["validated"])
            result.source = str(status["source"])
            result.neural_status = str(status["source"])
            result.provenance = str(status["source"])
            result.detection_input = "withheld"
            result.detections = []
            return result
        if mode is OperatingMode.CLASSICAL:
            if frame is None:
                raise ValueError("Classical mode needs a frame.")
            observation = state.pipeline.observe(frame, timestamp, camera=_camera(camera_mode, camera))
            result.source = "classical"
            result.neural_status = "not-requested"
            result.provenance = "classical"
            result.motion_uncertain = observation.motion_uncertain
            result.detection_input = "not-requested"
            return result
        if external is not None:
            result.source = "external"
            result.neural_status = "external-detections"
            result.provenance = "external"
            result.detection_input = "empty" if len(external) == 0 else "external"
            result.detections = [
                {
                    "trackId": item.track_id,
                    "className": item.class_name,
                    "confidence": item.confidence,
                    "box": list(item.box),
                    "source": item.source,
                    "validated": False,
                }
                for item in external
            ]
            self._track(state, result, external, zones or [], stand_names, stand_visible, timestamp)
            return result
        result.neural_status = "untrained-withheld"
        result.detection_input = "missing"
        result.segmentation_ran = False
        result.temporal_ran = False
        return result

    def diagnostic_forward(self, frame: torch.Tensor, mode: OperatingMode, stream_id: str = "diagnostic") -> dict[str, object]:
        """Shape check for a configured model. The return value is not an analysis."""
        if self.model is None:
            raise RuntimeError("No research model is attached.")
        request = TaskRequest(
            detection=mode in {OperatingMode.RGB_ONLY, OperatingMode.DETECTION_SEGMENTATION, OperatingMode.TEMPORAL_DETECTION, OperatingMode.FULL},
            segmentation=mode in {OperatingMode.DETECTION_SEGMENTATION, OperatingMode.FULL} and self.model.segmentation is not None,
            temporal=mode in {OperatingMode.TEMPORAL_DETECTION, OperatingMode.FULL} and self.model.temporal is not None,
        )
        outputs = self.model.forward_tasks(frame, request, stream_id=stream_id, temporal_valid=False, timestamp=0.0)
        return {"validated": False, "source": "synthetic-diagnostic", "segmentation": outputs["segmentation"] is not None, "detections": outputs["detections"] is not None}

    def _open(self, stream_id: str) -> _Stream:
        if stream_id not in self.streams:
            if len(self.streams) >= self.max_streams:
                oldest = self._order.pop(0)
                self.streams.pop(oldest, None)
                temporal = None if self.model is None else getattr(self.model, "temporal", None)
                if temporal is not None:
                    temporal.reset(oldest)
            self.streams[stream_id] = _Stream(
                VisionPipeline(),
                ResearchTracker(),
                ActivityEngine(),
                StandBook(),
                EventEngine(EventRules(restricted_zones=("restricted",))),
                {},
                {},
            )
            self._order.append(stream_id)
        return self.streams[stream_id]

    def _track(
        self,
        state: _Stream,
        result: RuntimeResult,
        external: list[ExternalDetection],
        zones: list[Zone],
        stand_names: tuple[str, ...],
        stand_visible: bool,
        timestamp: float,
    ) -> None:
        if external:
            boxes = torch.tensor([item.box for item in external], dtype=torch.float32)
            scores = torch.tensor([item.confidence for item in external], dtype=torch.float32)
            labels = torch.tensor([CLASS_INDEX.get(item.class_name, -1) for item in external], dtype=torch.long)
        else:
            boxes = torch.zeros((0, 4))
            scores = torch.zeros(0)
            labels = torch.zeros(0, dtype=torch.long)
        tracks = state.tracker.update(boxes, scores, labels, timestamp)
        nodes = []
        for track in tracks:
            name = _match_name(track.box, external)
            if name == "unknown" and int(track.label) in CLASS_NAME:
                name = CLASS_NAME[int(track.label)]
            position = torch.stack(((track.box[0] + track.box[2]) * 0.5, (track.box[1] + track.box[3]) * 0.5))
            velocity = None if track.hits < 2 else track.image_velocity.detach().float()
            nodes.append(
                SceneNode(track.track_id, name, track.score, track.box.detach().float(), position, velocity, 0.5, track.missed == 0, (), "unknown", timestamp, ("external detection", "kalman"))
            )
        graph = build_scene_graph(nodes, zones, timestamp=timestamp)
        result.relations = [
            {"kind": relation.kind, "source": relation.source_id, "target": relation.target, "distancePx": relation.distance_px, "coordinateSystem": relation.coordinate_system}
            for relation in graph.relations
        ]
        for node in nodes:
            zone_kind = None
            zone_name = None
            for relation in graph.relations:
                if relation.source_id == node.track_id and relation.kind == "inside_zone":
                    match = next((zone for zone in zones if zone.name == relation.target), None)
                    zone_kind = None if match is None else match.kind
                    zone_name = None if match is None else match.name
            previous_zone = state.zones_seen.get(node.track_id)
            entered = previous_zone != "runway" and zone_kind == "runway"
            exited = previous_zone == "runway" and zone_kind != "runway"
            state.zones_seen[node.track_id] = zone_kind
            speed = None if node.velocity_xy is None else float(node.velocity_xy.norm())
            previous_speed = state.speeds.get(node.track_id)
            acceleration = None if speed is None or previous_speed is None else speed - previous_speed
            if speed is not None:
                state.speeds[node.track_id] = speed
            observation = ActivityObservation(speed, acceleration, zone_kind, node.visible, entered_runway=entered, exited_runway=exited, frames=max(1, next(track.hits for track in tracks if track.track_id == node.track_id)))
            status = state.activity.update(node.track_id, observation)
            result.activity[str(node.track_id)] = status.state
            result.tracks.append(
                {
                    "trackId": node.track_id,
                    "className": node.class_name,
                    "box": [float(value) for value in node.box.tolist()],
                    "velocity": None if node.velocity_xy is None else [float(value) for value in node.velocity_xy.tolist()],
                    "activity": status.state,
                    "uncertainty": status.uncertainty,
                    "zone": zone_name,
                }
            )
        for name in stand_names:
            occupants = [node.track_id for node in nodes for relation in graph.relations if relation.source_id == node.track_id and relation.kind == "associated_stand" and relation.target == name]
            status = state.stands.update(name, occupants, timestamp, stand_visible)
            result.occupancy[name] = status.state
            state.events.observe_occupancy(name, status.duration_s, status.track_ids, timestamp)
        result.events = [event.__dict__ for event in state.events.events]


def _evidence_payload(observation: object) -> dict[str, torch.Tensor]:
    evidence = observation.evidence
    payload = {
        "gray": evidence.gray,
        "edge_magnitude": evidence.edge_magnitude,
        "edge_orientation": evidence.edge_orientation,
        "local_contrast": evidence.local_contrast,
        "texture": evidence.texture,
    }
    if evidence.motion_confidence is not None:
        payload["motion_confidence"] = evidence.motion_confidence
    if evidence.motion_magnitude is not None:
        payload["flow_magnitude"] = evidence.motion_magnitude
    if evidence.motion_direction is not None:
        payload["flow_direction"] = evidence.motion_direction
    return payload


def _camera(mode: str, supplied: CameraMotion | None) -> CameraMotion:
    if mode == "stationary":
        return CameraMotion(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), 1.0, True, 0, 0, "stationary", False)
    if mode == "estimated":
        if supplied is None or not supplied.accepted or supplied.uncertain:
            return CameraMotion(None, 0.0, False, 0, 0, "estimated-unavailable", True)
        return supplied
    if mode != "unregistered":
        raise ValueError(f"Unknown camera mode {mode!r}.")
    return CameraMotion(None, 0.0, False, 0, 0, "unregistered", True)


def _match_name(box: torch.Tensor, external: list[ExternalDetection]) -> str:
    best_name = "unknown"
    best = 0.0
    for item in external:
        candidate = torch.tensor(item.box, dtype=torch.float32)
        score = float(aligned_iou(box.view(1, 4), candidate.view(1, 4))[0])
        if score > best:
            best = score
            best_name = item.class_name
    return best_name
