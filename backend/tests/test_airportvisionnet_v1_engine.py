"""Synthetic checks for the training-ready contracts. No optimizer and no dataset."""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.adapters import EvidenceAdapter
from app.research.airportvisionnet.v1.augment import AugmentConfig, apply_synchronized
from app.research.airportvisionnet.v1.batching import SupervisedSample, collate_samples, sample_order, supervised_indices
from app.research.airportvisionnet.v1.checkpoints import load_research_checkpoint, partial_load_report, promote_to_production, save_research_checkpoint
from app.research.airportvisionnet.v1.data_contract import assign_split, from_unified_record, validate_groups
from app.research.airportvisionnet.v1.evaluation import detection_scores, event_scores, scene_scores, segmentation_scores, tracking_scores
from app.research.airportvisionnet.v1.model import AirportVisionNetV1
from app.research.airportvisionnet.v1.multitask import MultiTaskModel
from app.research.airportvisionnet.v1.objectives import TaskAvailability, TaskWeights, multitask_loss, temporal_consistency
from app.research.airportvisionnet.v1.optimization import OptimizerSpec, UpdateController, clip_scale, scheduled_learning_rate
from app.research.airportvisionnet.v1.registry import toy_config
from app.research.airportvisionnet.v1.resources import estimate_training_memory, loader_settings
from app.research.airportvisionnet.v1.runtime import ExternalDetection, InferenceProvider, OperatingMode, VideoRuntime
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized
from app.research.airportvisionnet.v1.scene.engine import ActivityEngine, ActivityObservation
from app.research.airportvisionnet.v1.scene.zones import Zone
from app.research.airportvisionnet.v1.stages import apply_stage, validate_stage
from app.research.airportvisionnet.v1.temporal import TemporalFusion
from app.research.airportvisionnet.v1.train import main


def test_adapter_and_temporal_gradients() -> None:
    adapter = EvidenceAdapter(4, ("gray", "edge_orientation", "motion_mask", "flow_magnitude", "motion_confidence"))
    features = torch.randn(1, 4, 8, 8)
    evidence = {
        "gray": torch.rand(8, 8),
        "edge_orientation": torch.zeros(8, 8),
        "motion_mask": torch.ones(8, 8),
        "flow_magnitude": torch.ones(8, 8),
        "motion_confidence": torch.zeros(8, 8),
    }
    enhanced = adapter(features, evidence)
    assert torch.equal(enhanced, features)
    loss = enhanced.square().mean()
    loss.backward()
    assert adapter.proj.weight.grad is not None
    assert float(adapter.proj.weight.grad.abs().sum()) > 0
    fusion = TemporalFusion(2)
    current = torch.randn(1, 2, 6, 6, requires_grad=True)
    previous = torch.randn(1, 2, 6, 6)
    flow = torch.zeros(1, 2, 6, 6)
    motion = torch.rand(1, 3, 6, 6)
    fused = fusion(current, previous, flow, motion, valid=True)
    fused.sum().backward()
    assert fusion.residual.weight.grad is not None
    assert float(fusion.residual.weight.grad.abs().sum()) > 0
    assert fusion.motion.weight.grad is None or float(fusion.motion.weight.grad.abs().sum()) == 0.0
    opened = TemporalFusion(2)
    with torch.no_grad():
        opened.residual.weight.fill_(0.01)
    current = torch.randn(1, 2, 6, 6)
    opened(current, previous, flow, motion, valid=True).sum().backward()
    assert opened.motion.weight.grad is not None
    assert float(opened.motion.weight.grad.abs().sum()) > 0


def test_aligned_temporal_loss_ignores_a_pure_translation() -> None:
    previous = [torch.zeros(1, 1, 8, 8)]
    current = [torch.zeros(1, 1, 8, 8)]
    previous[0][0, 0, 2, 2] = 1
    current[0][0, 0, 2, 4] = 1
    flow = torch.zeros(1, 2, 8, 8)
    flow[0, 0] = 2
    aligned = temporal_consistency(current, previous, True, [flow])
    blocked = temporal_consistency(current, previous, True, None)
    assert float(aligned) < 0.05
    assert float(blocked) == 0.0
    mask = [torch.zeros(1, 1, 8, 8)]
    hidden = temporal_consistency(current, previous, True, [flow], mask)
    assert float(hidden) == 0.0


def test_records_batches_and_augmentation() -> None:
    missing = from_unified_record({"image": "a", "width": 4, "height": 4, "sha256": "aa", "source": "diploma-2", "sequence_id": "d:1", "split": "train"})
    empty = from_unified_record(
        {"image": "b", "width": 4, "height": 4, "sha256": "bb", "source": "airport-ground-operations", "sequence_id": "g:1", "split": "train", "detection_supervision": "available", "detection_boxes": None}
    )
    assert missing.detection == "missing"
    assert empty.detection == "verified-empty"
    train = from_unified_record({"image": "c", "width": 4, "height": 4, "sha256": "cc", "source": "diploma-2", "sequence_id": "same", "split": "train", "average_hash": 0})
    val = from_unified_record({"image": "d", "width": 4, "height": 4, "sha256": "dd", "source": "diploma-2", "sequence_id": "same", "split": "val", "camera_id": "cam", "average_hash": 1, "photometric_group": "copy"})
    other = from_unified_record({"image": "e", "width": 4, "height": 4, "sha256": "ee", "source": "diploma-2", "sequence_id": "other", "split": "test", "camera_id": "cam", "average_hash": 1, "photometric_group": "copy"})
    report = validate_groups([train, val, other])
    assert report["accepted"] is False
    kinds = {item["kind"] for item in report["leaks"]}
    assert "sequence" in kinds and "camera" in kinds and "photometric-copy" in kinds
    try:
        assign_split(other, "train")
    except ValueError:
        pass
    else:
        raise AssertionError("The test split was reassigned.")
    image = torch.zeros(3, 8, 8)
    image[:, :, :4] = 1
    mask = torch.zeros(8, 8, dtype=torch.long)
    mask[:, :4] = 2
    flow = torch.zeros(2, 8, 8)
    flow[0] = 3
    boxes = torch.tensor([[1.0, 1.0, 3.0, 4.0]])
    flipped = apply_synchronized(image, boxes, AugmentConfig(horizontal_flip=True), mask=mask, flow=flow)
    assert flipped["boxes"] is not None
    assert abs(float(flipped["boxes"][0, 0]) - 5.0) < 1e-4
    assert int(flipped["mask"][0, -1]) == 2
    assert abs(float(flipped["flow"][0, 0, 0]) + 3.0) < 1e-4
    thin = torch.tensor([[0.0, 0.0, 0.4, 0.4], [1.0, 1.0, 4.0, 4.0]])
    labels = torch.tensor([3, 7])
    filtered = apply_synchronized(torch.zeros(3, 8, 8), thin, AugmentConfig())
    assert filtered["boxes"].shape[0] == 1
    assert torch.equal(labels[filtered["box_keep"]], torch.tensor([7]))
    pair = apply_synchronized(image, boxes, AugmentConfig(horizontal_flip=True), mask=mask, flow=flow)
    assert torch.equal(flipped["image"], pair["image"])
    detection = SupervisedSample(torch.zeros(3, 8, 8), "diploma-2", "b", torch.zeros(0, 4), torch.zeros(0, dtype=torch.long), None, TaskAvailability(True, False, False), 1)
    segmentation = SupervisedSample(torch.zeros(3, 8, 8), "airport-ground-operations", "a", torch.zeros(1, 4), torch.zeros(1, dtype=torch.long), torch.zeros(8, 8), TaskAvailability(False, True, False))
    batch = collate_samples([detection, segmentation])
    assert supervised_indices(batch, "detection") == [0]
    assert supervised_indices(batch, "segmentation") == [1]
    assert batch["masks"][0] is None
    assert sample_order([detection, segmentation], 7) == sample_order([detection, segmentation], 7)


def test_schedule_checkpoint_and_evaluator(tmp_path) -> None:
    spec = OptimizerSpec(learning_rate=1.0, warmup_steps=2, total_steps=4, min_lr_ratio=0.0)
    assert scheduled_learning_rate(0, spec) == 0.5
    assert scheduled_learning_rate(1, spec) == 1.0
    assert abs(clip_scale(4.0, 2.0) - 0.5) < 1e-6
    controller = UpdateController(accumulation_steps=2)
    assert controller.observe(valid_samples=0, finite=True)["advance_scheduler"] is False
    assert controller.observe(valid_samples=1, finite=False)["reason"] == "nonfinite"
    assert controller.scheduler_steps == 0
    assert controller.observe(valid_samples=1, finite=True)["update"] is False
    assert controller.observe(valid_samples=1, finite=True)["update"] is True
    assert controller.scheduler_steps == 0
    controller.commit()
    assert controller.scheduler_steps == 1
    detector = AirportVisionNetV1(toy_config())
    model = MultiTaskModel(detector)
    report = apply_stage(model, "A")
    assert report["objective"] == "detection"
    assert detector.backbone.stem[0].conv.weight.requires_grad
    try:
        validate_stage(model, "B")
    except ValueError:
        pass
    else:
        raise AssertionError("Segmentation stage accepted a detector-only model.")
    path = tmp_path / "initialized.pt"
    save_research_checkpoint(path, {"weight": torch.zeros(1)}, readiness="initialized", profile="toy", stage="A", config={}, dataset_fingerprint="synthetic", class_mapping_version="airportvision-ontology-0.5.0", git_commit="test")
    try:
        save_research_checkpoint(path, {"weight": torch.zeros(1)}, readiness="trained-unvalidated", profile="toy", stage="A", config={}, dataset_fingerprint="synthetic", class_mapping_version="airportvision-ontology-0.5.0", git_commit="test")
    except ValueError:
        pass
    else:
        raise AssertionError("An untrained file was marked trained.")
    loaded = load_research_checkpoint(path, expected_profile="toy")
    assert loaded["trained"] is False and loaded["load_report"]["compatibility"] == "compatible"
    assert partial_load_report(["weight"], ["weight", "bias"])["missing"] == ["bias"]
    try:
        promote_to_production(path)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Production promotion was accepted.")
    box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    perfect = detection_scores(
        [{"labels": ["aircraft"], "scores": [0.01], "boxes": [box]}],
        [{"labels": ["aircraft"], "boxes": [box], "source": "synthetic"}],
    )
    assert perfect["ap50"] == 1.0
    assert perfect["candidates_retained"] == 1
    assert perfect["confidence_floor"] is None
    mistake = detection_scores(
        [{"labels": ["aircraft"], "scores": [0.9], "boxes": [torch.tensor([20.0, 20.0, 30.0, 30.0])]}],
        [{"labels": ["aircraft"], "boxes": [box], "source": "synthetic"}],
    )
    assert mistake["ap50"] == 0.0
    target = torch.zeros(4, 4, dtype=torch.long)
    assert segmentation_scores(target, target, 5)["mean_iou"] == 1.0
    ignored = torch.full((2, 2), 255)
    assert segmentation_scores(ignored, ignored, 5)["status"] == "unsupported"
    identity_box = torch.tensor([0.0, 0.0, 10.0, 10.0])
    stable = [[{"id": 1, "label": "aircraft", "box": identity_box}], [{"id": 1, "label": "aircraft", "box": identity_box}]]
    truth_ids = [[{"id": 7, "label": "aircraft", "box": identity_box}], [{"id": 7, "label": "aircraft", "box": identity_box}]]
    assert tracking_scores(stable, truth_ids)["id_switches"] == 0
    switched = [[{"id": 1, "label": "aircraft", "box": identity_box}], [{"id": 2, "label": "aircraft", "box": identity_box}]]
    assert tracking_scores(switched, truth_ids)["id_switches"] == 1
    assert scene_scores(None, None, "activity")["status"] == "unsupported"
    assert event_scores(["zone_entry"], ["zone_entry"])["precision"] == 1.0
    estimate = estimate_training_memory("base", 1, 640)
    assert estimate["measured"] is False and estimate["total_bytes"] > 0
    assert loader_settings()["processes_started"] is False
    try:
        main([])
    except TrainingNotAuthorized:
        pass
    else:
        raise AssertionError("The training entry ran without authorization.")
    assert main(["--authorize-training", "--stage", "A"]) == 0


def test_runtime_streams_and_uncertainty() -> None:
    runtime = VideoRuntime(max_streams=2)
    frame = torch.rand(3, 16, 16)
    first = runtime.step(frame, 0.0, mode=OperatingMode.CLASSICAL, stream_id="alpha", camera_mode="stationary")
    second = runtime.step(frame, 1.0, mode=OperatingMode.CLASSICAL, stream_id="beta", camera_mode="unregistered")
    runtime.step(frame, 2.0, mode=OperatingMode.CLASSICAL, stream_id="beta", camera_mode="unregistered")
    assert first.motion_uncertain is False
    assert runtime.streams["beta"].pipeline.previous is not None
    uncertain = runtime.step(frame, 3.0, mode=OperatingMode.CLASSICAL, stream_id="beta", camera_mode="unregistered")
    assert uncertain.motion_uncertain is True
    runtime.reset("alpha")
    assert "alpha" not in runtime.streams and "beta" in runtime.streams
    zone = Zone("stand-a", "stand", torch.tensor([[0.0, 0.0], [30.0, 0.0], [30.0, 30.0], [0.0, 30.0]]))
    occupied = runtime.step(None, 4.0, mode=OperatingMode.FULL, stream_id="beta", external=[ExternalDetection(1, "aircraft", 0.2, (2, 2, 10, 10))], zones=[zone], stand_names=("stand-a",), stand_visible=True)
    assert occupied.detection_input == "external" and occupied.occupancy["stand-a"] == "occupied"
    assert occupied.tracks[0]["velocity"] is None
    empty = runtime.step(None, 5.0, mode=OperatingMode.FULL, stream_id="beta", external=[])
    assert empty.detection_input == "empty"
    missing = runtime.step(None, 6.0, mode=OperatingMode.FULL, stream_id="beta")
    assert missing.detection_input == "missing" and missing.validated is False
    refused = VideoRuntime(provider=InferenceProvider("initialized"))
    status = refused.step(frame, 0.0, mode=OperatingMode.FULL)
    assert status.validated is False and status.source == "untrained-refused"
    engine = ActivityEngine()
    assert engine.update(1, ActivityObservation(None, None, "runway", True, entered_runway=True, frames=8)).state == "unknown"
    report = multitask_loss(availability=TaskAvailability(False, False, True), weights=TaskWeights(temporal=1.0), current_features=[torch.zeros(1)], previous_features=[torch.ones(1)])
    assert float(report["total"]) == 0.0
