"""Research video orchestration. This is not the production analysis job.

Modes select which stages run. An untrained network is never reported as a
validated detector. External detections are labelled as external. Synthetic
fixtures are labelled as fixtures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum

import torch

from app.research.airportvisionnet.v1.multitask import MultiTaskModel, TaskRequest
from app.research.airportvisionnet.v1.pipeline import VisionPipeline
from app.research.airportvisionnet.v1.scene.engine import ActivityEngine, ActivityObservation, EventEngine, EventRules, StandBook
from app.research.airportvisionnet.v1.scene.graph import SceneNode, build_scene_graph
from app.research.airportvisionnet.v1.scene.zones import Zone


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

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class VideoRuntime:
    def __init__(self, model: MultiTaskModel | None = None, validated_checkpoint: bool = False) -> None:
        if validated_checkpoint:
            raise ValueError("This package has no validated checkpoint. Refusing to mark an untrained model as validated.")
        self.model = model
        self.validated_checkpoint = False
        self.pipeline = VisionPipeline()
        self.activity = ActivityEngine()
        self.stands = StandBook()
        self.events = EventEngine(EventRules(restricted_zones=("restricted",)))
        self._streams: set[str] = set()

    def reset(self, stream_id: str | None = None) -> None:
        self.pipeline.reset()
        if self.model is not None and self.model.temporal is not None:
            self.model.temporal.reset(stream_id)
        if stream_id is None:
            self._streams.clear()
        else:
            self._streams.discard(stream_id)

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
    ) -> RuntimeResult:
        self._streams.add(stream_id)
        result = RuntimeResult(
            mode=mode.value,
            stream_id=stream_id,
            timestamp=timestamp,
            validated=False,
            source="untrained-refused",
            neural_status="untrained",
        )
        if mode is OperatingMode.CLASSICAL:
            if frame is None:
                raise ValueError("Classical mode needs a frame.")
            observation = self.pipeline.observe(frame, timestamp)
            result.source = "classical"
            result.neural_status = "not-requested"
            result.motion_uncertain = observation.motion_uncertain
            return result
        if external:
            result.source = "external"
            result.neural_status = "external-detections"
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
            self._associate(result, external, zones or [], stand_names, stand_visible, timestamp)
            return result
        if mode is OperatingMode.RGB_ONLY and self.model is not None and frame is not None:
            result.source = "untrained-refused"
            result.neural_status = "untrained-rgb-forward-withheld"
            result.detections = []
            return result
        result.neural_status = "untrained-withheld"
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

    def _associate(self, result: RuntimeResult, external: list[ExternalDetection], zones: list[Zone], stand_names: tuple[str, ...], stand_visible: bool, timestamp: float) -> None:
        nodes = []
        for item in external:
            box = torch.tensor(item.box, dtype=torch.float32)
            position = torch.stack(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5))
            nodes.append(
                SceneNode(item.track_id, item.class_name, item.confidence, box, position, None, 0.5, True, (), "unknown", timestamp, ("external detection",))
            )
        graph = build_scene_graph(nodes, zones, timestamp=timestamp)
        for node in nodes:
            zone_kind = None
            for relation in graph.relations:
                if relation.source_id == node.track_id and relation.kind == "inside_zone":
                    match = next((zone for zone in zones if zone.name == relation.target), None)
                    zone_kind = None if match is None else match.kind
            status = self.activity.update(node.track_id, ActivityObservation(speed_px=0.0, acceleration_px=0.0, zone_kind=zone_kind, visible=True))
            result.activity[str(node.track_id)] = status.state
        for name in stand_names:
            occupants = [node.track_id for node in nodes for relation in graph.relations if relation.source_id == node.track_id and relation.kind == "associated_stand" and relation.target == name]
            status = self.stands.update(name, occupants, timestamp, stand_visible)
            result.occupancy[name] = status.state
            self.events.observe_occupancy(name, status.duration_s, status.track_ids, timestamp)
        result.events = [event.__dict__ for event in self.events.events]
