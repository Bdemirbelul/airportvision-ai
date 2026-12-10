"""Bounded synthetic checks for v1 assignment, vision, motion, and tracking.

No dataset is loaded and no optimizer step is taken.
"""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.assignment import assign_image
from app.research.airportvisionnet.v1.decode import (
    decode_detections,
    evaluation_decode_config,
    operational_decode_config,
    reference_nms,
    suppress_overlaps,
)
from app.research.airportvisionnet.v1.geometry import box_iou, level_boxes
from app.research.airportvisionnet.v1.imaging import (
    canny,
    connected_components,
    dilate,
    equalize_histogram,
    erode,
    gaussian_kernel1d,
    local_contrast,
    median_filter,
    opening,
    rgb_to_gray,
    sobel,
    threshold_otsu,
)
from app.research.airportvisionnet.v1.losses import detection_loss
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.motion.background import ExponentialBackground
from app.research.airportvisionnet.v1.motion.camera import estimate_camera_motion, register_frame
from app.research.airportvisionnet.v1.motion.difference import frame_difference, three_frame_difference
from app.research.airportvisionnet.v1.motion.flow import pyramidal_lucas_kanade
from app.research.airportvisionnet.v1.pipeline import VisionPipeline
from app.research.airportvisionnet.v1.preprocessing import apply_letterbox, letterbox_params
from app.research.airportvisionnet.v1.registry import build, toy_config
from app.research.airportvisionnet.v1.safety import TrainingNotAuthorized, require_training_authorization
from app.research.airportvisionnet.v1.scene.activity import classify_activity
from app.research.airportvisionnet.v1.scene.zones import Zone, zone_events, zone_membership
from app.research.airportvisionnet.v1.spatial_features import FeatureAdapter, canvas_to_level, letterbox_to_source, source_to_letterbox
from app.research.airportvisionnet.v1.temporal import CausalTemporal, temporal_parameter_count, warp_features
from app.research.airportvisionnet.v1.tracking.associate import linear_sum_assignment
from app.research.airportvisionnet.v1.tracking.kalman import KalmanCV
from app.research.airportvisionnet.v1.tracking.tracker import ResearchTracker


def _supervised(classes: int = 1) -> torch.Tensor:
    return torch.ones(classes, dtype=torch.bool)


def _forward_targets(model: AirportVisionNetV1, box: torch.Tensor):
    levels, _report = assign_image(box, torch.zeros(box.shape[0], dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), model.config)
    return levels


def test_center_region_assigns_several_cells_and_keeps_the_interior_out_of_the_background() -> None:
    config = toy_config(assign_topk=8)
    box = torch.tensor([[8.0, 8.0, 56.0, 56.0]])
    levels, report = assign_image(box, torch.zeros(1, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), config)
    count = sum(int(level.positive.sum()) for level in levels)
    assert count >= 4
    assert report.fallback_cells == 0
    assert report.placed == 1
    level = levels[0]
    assert bool(level.positive[2, 2] or level.ignore[2, 2])
    assert not (bool(level.positive[2, 2]) and not bool(level.box[:, 2, 2].sum()))


def test_collision_reports_a_simultaneous_conflict() -> None:
    config = toy_config(assign_topk=1, assign_pool=1, candidate_budget=9)
    boxes = torch.tensor([[10.0, 10.0, 22.0, 22.0], [10.0, 10.0, 22.0, 22.0]])
    _levels, report = assign_image(boxes, torch.zeros(2, dtype=torch.long), torch.zeros((0, 4)), _supervised(), (64, 64), config)
    assert report.collisions >= 1
    assert report.placed >= 1
    if report.placed < 2:
        assert any("claimed" in reason for reason in report.reasons)


def test_fp32_geometry_survives_half_precision_inputs() -> None:
    logits = torch.randn(1, 4 * 9, 4, 4, dtype=torch.float16, requires_grad=True)
    offset = torch.zeros(1, 2, 4, 4, dtype=torch.float16, requires_grad=True)
    boxes, decoded_offset, _distance = level_boxes(logits, offset, 4, 8)
    assert boxes.dtype == torch.float32
    (boxes.sum() + decoded_offset.sum()).backward()
    assert logits.grad is not None
    huge = torch.tensor([[0.0, 0.0, 1000.0, 1000.0]], dtype=torch.float16, requires_grad=True)
    overlap = box_iou(huge, huge.detach())
    assert overlap.dtype == torch.float32
    assert torch.isfinite(overlap).all()
    assert abs(float(overlap.detach()) - 1.0) < 1.0e-4
    overlap.sum().backward()
    assert huge.grad is not None


def test_ignored_batch_is_a_connected_zero_and_strategies_are_alternatives() -> None:
    model = AirportVisionNetV1(toy_config())
    covered = torch.tensor([[0.0, 0.0, 64.0, 64.0]])
    ignored, _report = assign_image(torch.zeros((0, 4)), torch.zeros(0, dtype=torch.long), covered, _supervised(), (64, 64), model.config)
    image = torch.zeros(1, 3, 64, 64)
    loss = detection_loss(model(image), [ignored], model.config)
    assert int(loss["positives"]) == 0 and int(loss["negatives"]) == 0
    loss["total"].backward()
    assert model.heads.cls.weight.grad is not None
    box = torch.tensor([[12.0, 16.0, 40.0, 36.0]])
    totals = []
    negative_counts = []
    for strategy in ("quality_focal", "balanced", "hard_negative", "focal_background"):
        fresh = AirportVisionNetV1(toy_config(background_strategy=strategy))
        targets = [_forward_targets(fresh, box)]
        current = detection_loss(fresh(image), targets, fresh.config)
        assert current["strategy"] == strategy
        assert torch.isfinite(current["total"])
        totals.append(round(float(current["total"]), 5))
        negative_counts.append(int(current["negatives"]))
    assert len(set(totals)) > 1
    assert negative_counts[2] < negative_counts[0]


def test_class_aware_retention_letterbox_and_clipping() -> None:
    outputs = _synthetic_outputs(batch=2, classes=2, size=64, reg_max=8)
    outputs["cls_logits"][0] = torch.full_like(outputs["cls_logits"][0], -8.0)
    outputs["cls_logits"][0][0, 1] = 4.0
    outputs["cls_logits"][0][0, 0, 0, 0] = 1.0
    decoded = decode_detections(
        outputs,
        image_size=(64, 64),
        reg_max=8,
        candidates_per_class=1,
        confidence_threshold=None,
        max_detections=10,
    )
    assert set(int(label) for label in decoded[0]["labels"].unique()) >= {0, 1}
    frame = letterbox_params(32, 64, 64)
    boxed = decode_detections(outputs, image_size=(64, 64), reg_max=8, letterboxes=[None, frame], confidence_threshold=None, candidates_per_class=20)
    canvas = apply_letterbox(boxed[1]["boxes"], frame)
    if canvas.numel():
        centers = (canvas[:, 0] + canvas[:, 2]) * 0.5
        assert bool((centers >= frame.pad_x).all() and (centers <= frame.pad_x + frame.resized_width).all())
    wide = _synthetic_outputs(batch=1, classes=1, size=64, reg_max=8, distance_bin=8)
    clipped = decode_detections(wide, image_size=(64, 64), reg_max=8, confidence_threshold=None, clip_to_canvas=True, candidates_per_class=5)
    assert float(clipped[0]["boxes"][:, 0].min()) >= -1.0e-4
    assert operational_decode_config().clip_to_canvas and operational_decode_config().confidence_threshold == 0.05
    assert evaluation_decode_config().confidence_threshold is None and not evaluation_decode_config().clip_to_canvas
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [40.0, 40.0, 50.0, 50.0]])
    scores = torch.tensor([0.9, 0.8, 0.7])
    reference = reference_nms(boxes, scores, 0.5, 10)
    selected = suppress_overlaps(boxes, scores, 0.5, 10)
    assert set(reference.tolist()) == set(selected.tolist())
    dirty = outputs["cls_logits"][0].clone()
    dirty[0, 0, 1, 1] = float("nan")
    outputs["cls_logits"][0] = dirty
    finite = decode_detections(outputs, image_size=(64, 64), reg_max=8, confidence_threshold=None, candidates_per_class=5)
    assert torch.isfinite(finite[0]["scores"]).all()


def test_image_processing_primitives() -> None:
    red = torch.tensor([1.0, 0.0, 0.0]).view(3, 1, 1)
    assert abs(float(rgb_to_gray(red)) - 0.299) < 1.0e-5
    kernel = gaussian_kernel1d(1.0)
    assert abs(float(kernel.sum()) - 1.0) < 1.0e-5
    assert torch.allclose(kernel, kernel.flip(0))
    step = torch.zeros(24, 24)
    step[:, 12:] = 1.0
    edges = sobel(step)
    assert float(edges["magnitude"][:, 11:14].max()) > float(edges["magnitude"][:, :4].max())
    assert abs(float(edges["orientation"][12, 12])) < 0.6
    ramp = torch.linspace(0, 1, 64).view(8, 8)
    equalized = equalize_histogram(ramp)
    assert float(equalized.min()) < 0.05 and float(equalized.max()) > 0.9
    flat = torch.full((16, 16), 0.4)
    flat[2, 2] = 0.5
    assert float(local_contrast(flat, tile=16, clip_limit=0).max() - local_contrast(flat, tile=16, clip_limit=0).min()) > 0.2
    salt = torch.zeros(9, 9)
    salt[4, 4] = 1.0
    assert float(median_filter(salt, 3)[4, 4]) == 0.0
    dark = torch.rand(32, 32) * 0.2
    bright = 0.8 + torch.rand(32, 32) * 0.2
    bimodal = torch.cat((dark, bright), dim=1)
    mask, level = threshold_otsu(bimodal)
    assert 0.2 < level < 0.8
    assert float(mask[:, :32].float().mean()) < 0.05
    assert float(mask[:, 32:].float().mean()) > 0.95
    block = torch.zeros(9, 9)
    block[3:6, 3:6] = 1.0
    assert int(dilate(block, 3).sum()) > int(block.sum())
    assert int(erode(block, 3).sum()) < int(block.sum())
    assert int(opening(block, 3).sum()) == int(block.sum())
    left = torch.zeros(12, 12)
    right = torch.zeros(12, 12)
    left[2:5, 2:5] = 1
    right[2:5, 8:11] = 1
    components = connected_components(left + right)
    assert len(components) == 2
    assert sorted(component.area for component in components) == [9, 9]
    assert canny(step, 0.05, 0.2, sigma=1.0).any()


def test_motion_flow_and_camera_failure() -> None:
    still = torch.rand(24, 24)
    same = frame_difference(still, still.clone(), timestamp=1.0, previous_timestamp=0.0, cleanup=False)
    assert not bool(same.mask.any())
    moved = still.clone()
    moved[6:12, 6:12] = 1.0
    changed = frame_difference(moved, still, timestamp=2.0, previous_timestamp=1.0, threshold=0.2, cleanup=False)
    assert bool(changed.mask.any())
    assert changed.causal and changed.coordinate_system == "source"
    following = moved.clone()
    following[6:12, 8:14] = 1.0
    triple = three_frame_difference(still, moved, following, timestamp=2.0, threshold=0.2)
    assert not triple.causal
    background = ExponentialBackground(alpha=0.5, foreground_alpha=0.0)
    base = torch.zeros(16, 16)
    background.update(base)
    square = base.clone()
    square[4:8, 4:8] = 1.0
    foreground = square > 0.5
    for _ in range(20):
        background.update(square, foreground)
    assert float(background.background[6, 6]) < 0.05
    background.reset()
    assert background.background is None
    src = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 5.0], [20.0, 4.0]])
    motion = estimate_camera_motion(src, src + torch.tensor([3.0, -1.0]), seed=0)
    assert motion.accepted and not motion.uncertain
    assert torch.allclose(motion.matrix, torch.tensor([[1.0, 0.0, 3.0], [0.0, 1.0, -1.0]]), atol=1.0e-3)
    failed = estimate_camera_motion(src, torch.rand(6, 2) * 50, seed=1, min_inlier_ratio=0.9)
    assert failed.uncertain and not failed.accepted
    registered, uncertain = register_frame(torch.zeros(8, 8), failed)
    assert registered is None and uncertain
    ys, xs = torch.meshgrid(torch.arange(48), torch.arange(48), indexing="ij")
    previous = torch.exp(-((xs - 16) ** 2 + (ys - 20) ** 2) / 18.0)
    current = torch.exp(-((xs - 18) ** 2 + (ys - 20) ** 2) / 18.0)
    flow = pyramidal_lucas_kanade(previous, current, torch.tensor([[16.0, 20.0]]), levels=2, window=7)
    assert float(flow.vectors[0, 0]) > 0.4
    assert abs(float(flow.vectors[0, 1])) < 1.2


def test_temporal_alignment_first_frame_and_reset() -> None:
    fusion = CausalTemporal(4)
    current = torch.randn(1, 4, 8, 8)
    first, state = fusion(current, None, timestamp=0.0)
    assert torch.equal(first, current)
    assert state.valid
    reset = fusion.reset()
    again, _state = fusion(current, reset, flow=torch.zeros(1, 2, 8, 8), timestamp=1.0)
    assert torch.equal(again, current)
    previous = torch.zeros(1, 4, 8, 8)
    previous[0, 0, 2, 3] = 1.0
    flow = torch.zeros(1, 2, 8, 8)
    flow[:, 0] = 1.0
    warped = warp_features(previous, flow)
    assert warped[0, 0, 2, 4] > warped[0, 0, 2, 3]
    fused, _next = fusion(current, state, flow=torch.zeros(1, 2, 8, 8), timestamp=2.0)
    assert torch.allclose(fused, current, atol=1.0e-5)
    fusion.fusion.residual.bias.requires_grad_(True)
    with torch.no_grad():
        fusion.fusion.residual.bias.fill_(0.05)
    live = current.detach().requires_grad_(True)
    output, _state = fusion(live, state, flow=torch.zeros(1, 2, 8, 8), timestamp=3.0)
    output.sum().backward()
    assert fusion.fusion.gate.weight.grad is not None
    assert live.grad is not None
    base = parameter_count(build("base"))
    assert base == 14_358_116
    assert temporal_parameter_count(160) > 0
    adapter = FeatureAdapter(4, 8)
    assert float(adapter.proj.weight.abs().sum()) == 0.0
    frame = letterbox_params(32, 64, 64)
    point = torch.tensor([[4.0, 8.0]])
    restored = letterbox_to_source(source_to_letterbox(point, frame), frame)
    assert torch.allclose(restored, point, atol=1.0e-4)
    cells = canvas_to_level(source_to_letterbox(point, frame), 4)
    assert cells.shape == (1, 2)


def test_kalman_association_zones_and_activity() -> None:
    filt = KalmanCV(0.0, 0.0)
    filt.x[2] = 3.0
    filt.x[3] = -1.0
    predicted = filt.predict(2.0)
    assert abs(float(predicted[0]) - 6.0) < 1.0e-6
    assert abs(float(predicted[1]) + 2.0) < 1.0e-6
    cost = torch.tensor([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
    rows, cols = linear_sum_assignment(cost)
    assert abs(float(cost[rows, cols].sum()) - 5.0) < 1.0e-5
    tracker = ResearchTracker(min_hits=2, max_missed=3)
    first = torch.tensor([[0.0, 0.0, 10.0, 10.0], [80.0, 80.0, 92.0, 92.0]])
    tracker.update(first, torch.tensor([0.9, 0.8]), torch.zeros(2, dtype=torch.long), 0.0)
    second = torch.tensor([[80.0, 80.0, 92.0, 92.0], [2.0, 1.0, 12.0, 11.0]])
    tracks = tracker.update(second, torch.tensor([0.9, 0.8]), torch.zeros(2, dtype=torch.long), 1.0)
    by_id = {track.track_id: track for track in tracks}
    assert float(by_id[1].box[0]) < 20.0
    assert float(by_id[2].box[0]) > 70.0
    assert by_id[1].world_velocity is None
    assert by_id[1].state == "confirmed"
    lost = tracker.update(torch.zeros((0, 4)), torch.zeros(0), torch.zeros(0, dtype=torch.long), 2.0)
    assert any(track.state == "lost" for track in lost)
    zone = Zone("runway-a", "runway", torch.tensor([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]))
    assert zone_membership(torch.tensor([[5.0, 5.0], [15.0, 15.0]]), [zone]) == [["runway-a"], []]
    assert zone_events(torch.tensor([15.0, 5.0]), torch.tensor([5.0, 5.0]), zone) == ["entry"]
    moving = classify_activity(speed_px=4.0, zone_kind=None, frames=10)
    assert moving.state == "moving" and moving.uncertainty < 1.0
    early = classify_activity(speed_px=4.0, zone_kind="runway", frames=1, axis=torch.tensor([1.0, 0.0]), velocity=torch.tensor([4.0, 0.0]))
    assert early.state == "moving"
    takeoff = classify_activity(speed_px=4.0, zone_kind="runway", frames=8, axis=torch.tensor([1.0, 0.0]), velocity=torch.tensor([4.0, 0.0]))
    landing = classify_activity(speed_px=4.0, zone_kind="runway", frames=8, axis=torch.tensor([1.0, 0.0]), velocity=torch.tensor([-4.0, 0.0]))
    assert takeoff.state == "potential_takeoff"
    assert landing.state == "potential_landing"
    unknown = classify_activity(speed_px=None, zone_kind="runway", frames=8)
    assert unknown.state == "unknown" and unknown.uncertainty == 1.0


def test_pipeline_does_not_invent_detections_and_training_stays_locked() -> None:
    pipeline = VisionPipeline()
    frame = torch.rand(3, 32, 32)
    first = pipeline.observe(frame, 0.0)
    assert first.detections is None
    assert first.evidence.motion_magnitude is None
    second = pipeline.observe(frame, 1.0)
    assert second.detections is None
    assert second.evidence.motion_magnitude is not None
    assert not bool((second.evidence.motion_confidence > 0).any())
    try:
        require_training_authorization(False)
    except TrainingNotAuthorized:
        pass
    else:
        raise AssertionError("Training ran without authorization.")


def _synthetic_outputs(batch: int, classes: int, size: int, reg_max: int, distance_bin: int = 1) -> dict:
    bins = reg_max + 1
    cls_levels = []
    distance_levels = []
    offset_levels = []
    strides = []
    for stride in (4, 8, 16, 32):
        cells = size // stride
        cls_levels.append(torch.full((batch, classes, cells, cells), -6.0))
        distance = torch.full((batch, 4 * bins, cells, cells), -20.0)
        for side in range(4):
            distance[:, side * bins + distance_bin] = 6.0
        distance_levels.append(distance)
        offset_levels.append(torch.zeros(batch, 2, cells, cells))
        strides.append(torch.tensor(stride))
    return {"cls_logits": cls_levels, "distance_logits": distance_levels, "offset_logits": offset_levels, "strides": strides}
