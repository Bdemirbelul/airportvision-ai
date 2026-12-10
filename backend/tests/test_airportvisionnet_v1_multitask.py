"""Synthetic checks for the v1 multi-task runtime. No optimizer and no dataset."""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.adapters import EvidenceAdapter
from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.motion.camera import CameraMotion
from app.research.airportvisionnet.v1.motion.compensate import compensated_difference
from app.research.airportvisionnet.v1.motion.coordinates import FlowConvention, letterbox_flow, resize_flow, to_backward_sample
from app.research.airportvisionnet.v1.multitask import MultiTaskModel, TaskRequest
from app.research.airportvisionnet.v1.objectives import TaskAvailability, TaskWeights, multitask_loss
from app.research.airportvisionnet.v1.preprocessing import letterbox_params
from app.research.airportvisionnet.v1.registry import toy_config
from app.research.airportvisionnet.v1.runtime import ExternalDetection, OperatingMode, VideoRuntime
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized
from app.research.airportvisionnet.v1.scene.engine import ActivityEngine, ActivityObservation, EventEngine, EventRules, StandBook
from app.research.airportvisionnet.v1.scene.graph import SceneNode, build_scene_graph
from app.research.airportvisionnet.v1.scene.zones import Zone
from app.research.airportvisionnet.v1.segmentation import IGNORE_INDEX, SegmentationDecoder, segmentation_loss
from app.research.airportvisionnet.v1.temporal_runtime import MultiScaleTemporal
from app.research.airportvisionnet.v1.training_contract import FutureTrainerConfig, accept_future_trainer
from app.schemas.research_v1 import research_fixture


def test_shared_backbone_and_segmentation_contract() -> None:
    detector = AirportVisionNetV1(toy_config())
    before = parameter_count(detector)
    decoder = SegmentationDecoder(detector.config.fused_channels, width=16, depth=1)
    wrapper = MultiTaskModel(detector, decoder)
    calls: list[int] = []
    detector.backbone.register_forward_hook(lambda *_args: calls.append(1))
    image = torch.rand(1, 3, 64, 64)
    outputs = wrapper.forward_tasks(image, TaskRequest(detection=True, segmentation=True))
    assert calls == [1]
    assert parameter_count(detector) == before
    segmentation = outputs["segmentation"]
    assert segmentation["logits"].shape == (1, 5, 64, 64)
    target = torch.full((1, 64, 64), IGNORE_INDEX)
    ignored = segmentation_loss(segmentation, target)
    assert ignored["valid_pixels"] == 0 and torch.isfinite(ignored["total"])
    target[0, 16:24, 16:24] = 0
    supervised = segmentation_loss(segmentation, target)
    assert supervised["valid_pixels"] == 64
    missing = multitask_loss(
        availability=TaskAvailability(detection=False, segmentation=True, temporal=False),
        weights=TaskWeights(),
        segmentation_outputs=segmentation,
        segmentation_target=target,
    )
    assert "detection" not in missing and torch.isfinite(missing["total"])
    levels, _report = assign_image(
        torch.tensor([[12.0, 16.0, 40.0, 36.0]]),
        torch.zeros(1, dtype=torch.long),
        torch.zeros((0, 4)),
        torch.ones(1, dtype=torch.bool),
        (64, 64),
        detector.config,
    )
    combined = multitask_loss(
        availability=TaskAvailability(True, True, False),
        weights=TaskWeights(),
        detection_outputs=outputs["detections"],
        detection_targets=[levels],
        detection_config=detector.config,
        segmentation_outputs=segmentation,
        segmentation_target=target,
    )
    combined["total"].backward()
    assert detector.backbone.stem[0].conv.weight.grad is not None
    assert detection_loss(outputs["detections"], [levels], detector.config)["total"] is not None


def test_evidence_adapter_camera_and_flow_coordinates() -> None:
    adapter = EvidenceAdapter(8, ("gray", "edge_magnitude"))
    features = torch.randn(1, 8, 4, 4)
    enhanced = adapter(features, {"gray": torch.rand(8, 8), "edge_magnitude": torch.rand(8, 8)})
    assert torch.equal(enhanced, features)
    flow = torch.zeros(2, 8, 8)
    flow[0] = 2
    resized = resize_flow(flow, (16, 16), FlowConvention.FORWARD)
    assert abs(float(resized[0].mean()) - 4.0) < 1.0e-4
    backward = to_backward_sample(flow, FlowConvention.FORWARD)
    assert float(backward[0, 0, 0]) == -2.0
    frame = letterbox_params(32, 64, 64)
    source = torch.zeros(2, 64, 32)
    source[0] = 2
    canvas, valid = letterbox_flow(source, frame)
    assert not bool(valid[:, : frame.pad_x].any())
    assert abs(float(canvas[0, frame.pad_y + 4, frame.pad_x + 4]) - 2.0) < 1.0e-3
    previous = torch.zeros(24, 24)
    current = torch.zeros(24, 24)
    previous[8:12, 4:8] = 1
    current[8:12, 8:12] = 1
    accepted = CameraMotion(torch.tensor([[1.0, 0.0, 4.0], [0.0, 1.0, 0.0]]), 1.0, True, 4, 4, "translation", False)
    compensated = compensated_difference(current, previous, accepted, timestamp=1.0, threshold=0.2)
    assert compensated.reliable and compensated.difference is not None
    assert float(compensated.difference[10, 10]) < 0.2
    rejected = CameraMotion(None, 0.0, False, 0, 0, "rejected", True)
    failed = compensated_difference(current, previous, rejected, timestamp=1.0)
    assert not failed.reliable and failed.difference is None


def test_temporal_streams_scene_and_runtime() -> None:
    memory = MultiScaleTemporal(4, max_streams=2, max_gap_s=1.0)
    flow = (torch.zeros(1, 2, 8, 8),)
    ones = (torch.ones(1, 4, 8, 8),)
    zeros = (torch.zeros(1, 4, 8, 8),)
    memory.step("alpha", ones, 0.0, flows=flow, valid=True)
    memory.step("beta", zeros, 0.0, flows=flow, valid=True)
    assert float(memory.streams["alpha"][0].features.mean()) == 1.0
    assert float(memory.streams["beta"][0].features.mean()) == 0.0
    memory.step("gamma", ones, 0.0, flows=flow, valid=True)
    assert "alpha" not in memory.streams
    assert memory.memory_frames("beta") == 1
    gated = MultiScaleTemporal(4, max_gap_s=2.0)
    gated.min_confidence = 0.5
    calls: list[int] = []
    gated.fusion.register_forward_hook(lambda *_args: calls.append(1))
    gated.step("gate", ones, 0.0, flows=flow, valid=True)
    gated.step("gate", ones, 0.1, flows=flow, confidence=(torch.zeros(1, 1, 8, 8),), valid=True)
    assert calls == []
    gated.step("gate", ones, 0.2, flows=flow, confidence=(torch.ones(1, 1, 8, 8),), valid=True)
    assert calls == [1]
    memory.step("beta", ones, 5.0, flows=flow, valid=True)
    assert memory.streams["beta"][0].timestamp == 5.0
    memory.reset("beta")
    assert "beta" not in memory.streams
    zone = Zone("stand-a", "stand", torch.tensor([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]]))
    left = SceneNode(1, "aircraft", 0.4, torch.tensor([2.0, 2.0, 10.0, 10.0]), torch.tensor([6.0, 6.0]), torch.tensor([1.0, 0.0]), 0.4, True, (), "unknown", 0.0, ("external",))
    right = SceneNode(2, "tug", 0.4, torch.tensor([12.0, 2.0, 20.0, 10.0]), torch.tensor([16.0, 6.0]), torch.tensor([-1.0, 0.0]), 0.4, True, (), "unknown", 0.0, ("external",))
    graph = build_scene_graph([left, right], [zone], near_px=20.0)
    kinds = {relation.kind for relation in graph.relations}
    assert "inside_zone" in kinds and "near_object" in kinds and "associated_stand" in kinds
    engine = ActivityEngine(hysteresis=2, min_duration=1)
    runway = ActivityObservation(4.0, 0.0, "runway", True, frames=8)
    engine.update(7, runway)
    held = engine.update(7, runway)
    assert held.state == "runway_movement"
    landing = ActivityObservation(4.0, -1.0, "runway", True, entered_runway=True, frames=8)
    engine.update(8, landing)
    landed = engine.update(8, landing)
    assert landed.state == "potential_landing" and landed.uncertainty >= 0.35
    takeoff = ActivityObservation(4.0, 1.0, "runway", True, exited_runway=True, frames=8)
    engine.update(9, takeoff)
    departed = engine.update(9, takeoff)
    assert departed.state == "potential_takeoff"
    book = StandBook(vacant_after=2)
    assert book.update("stand-a", [], 0.0, visible=False).state == "unknown"
    assert book.update("stand-a", [1], 1.0, visible=True).state == "occupied"
    assert book.update("stand-a", [], 2.0, visible=False).state == "unknown"
    assert book.update("stand-a", [], 3.0, visible=True).state == "unknown"
    assert book.update("stand-a", [], 4.0, visible=True).state == "vacant"
    events = EventEngine(EventRules(prior_speed=2.0, stop_speed=0.4, restricted_zones=("restricted",)))
    events.observe_speed(1, 3.0, 0.0)
    events.observe_speed(1, 0.1, 1.0)
    events.observe_entry(1, "restricted", 1.0)
    assert events.events[0].event_type == "unusual_stopping"
    assert events.events[0].certified_alert is False
    assert events.events[1].coordinate_system == "image"
    conflict = book.update("stand-b", [1, 2], 5.0, visible=True)
    assert conflict.state == "conflict" and conflict.arrival_candidate
    events.observe_presence(3, "apron-edge", True, 2.0)
    events.observe_presence(3, "apron-edge", False, 6.0)
    assert events.events[-1].event_type == "zone_exit"
    runtime = VideoRuntime()
    classical = runtime.step(torch.rand(3, 32, 32), 0.0, mode=OperatingMode.CLASSICAL)
    assert classical.source == "classical" and classical.validated is False and classical.detections == []
    refused = runtime.step(torch.rand(1, 3, 64, 64), 1.0, mode=OperatingMode.FULL)
    assert refused.validated is False and refused.detections == [] and refused.neural_status.startswith("untrained")
    external = runtime.step(
        None,
        2.0,
        mode=OperatingMode.FULL,
        external=[ExternalDetection(1, "aircraft", 0.2, (2, 2, 10, 10))],
        zones=[zone],
        stand_names=("stand-a",),
        stand_visible=True,
    )
    assert external.source == "external" and external.validated is False
    assert external.occupancy["stand-a"] == "occupied"
    try:
        VideoRuntime(validated_checkpoint=True)
    except ValueError:
        pass
    else:
        raise AssertionError("An untrained runtime was marked validated.")
    payload = research_fixture().model_dump()
    assert payload["kind"] == "synthetic-fixture"
    assert payload["readiness"]["validated_inference"] is False
    assert payload["events"][0]["certified_alert"] is False
    try:
        accept_future_trainer(FutureTrainerConfig(), authorized=False)
    except TrainingNotAuthorized:
        pass
    else:
        raise AssertionError("The future trainer constructed state without authorization.")
