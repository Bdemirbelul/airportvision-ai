"""v1.1 scale-adaptive geometry. No checkpoint and no airport images."""

from __future__ import annotations

import torch

from app.research.airportvisionnet.v1.assignment import _ordinary_candidates, assign_image
from app.research.airportvisionnet.v1.checkpoints import load_research_weights, migrated_reference_state
from app.research.airportvisionnet.v1.geometry import level_boxes
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.registry import base_config, build, toy_config, v11_config, v11_level_bias_parameters
from app.research.airportvisionnet.v1.scale import diagnostic_unit_scale, regression_limits


def _square(canvas: int, max_side_at_640: float) -> torch.Tensor:
    side = max_side_at_640 * canvas / 640.0
    center = canvas / 2.0
    half = side / 2.0
    return torch.tensor([[center - half, center - half, center + half, center + half]])


def _assign(canvas: int, box: torch.Tensor, frame: str):
    config = base_config(distance_frame=frame, reference_canvas=640, level_distance_bias=False)
    supervised = torch.ones(config.num_classes, dtype=torch.bool)
    _levels, report = assign_image(
        box,
        torch.tensor([0]),
        torch.zeros((0, 4)),
        supervised,
        (canvas, canvas),
        config,
    )
    return _levels, report


def test_v10_parameter_counts_stay_and_v11_adds_only_the_level_bias() -> None:
    base = build("base")
    assert parameter_count(base) == 14_358_116
    assert base.config.distance_frame == "stride"
    assert base.heads.level_distance_bias is None
    revised = AirportVisionNetV1(v11_config("base"))
    assert parameter_count(revised) == 14_358_116 + v11_level_bias_parameters(32)
    assert revised.config.distance_frame == "reference"
    assert tuple(revised.heads.level_distance_bias.shape) == (4, 4 * 33)


def test_reference_and_stride_targets_match_at_the_reference_canvas() -> None:
    """The bin targets match. The selected cells do not, because v1.1 ranks the nominal level first."""
    box = _square(640, 110.0)
    _stride_levels, stride_report = _assign(640, box, "stride")
    _reference_levels, reference_report = _assign(640, box, "reference")
    assert stride_report.preferred_levels == reference_report.preferred_levels == [1]
    assert _valid_cells(640, box, "stride") == _valid_cells(640, box, "reference")
    assert reference_report.positives_per_level[1] > 0


def _valid_cells(canvas: int, box: torch.Tensor, frame: str) -> list[int]:
    scale = 1.0 if frame == "stride" else canvas / 640.0
    counts = []
    for stride in (4, 8, 16, 32):
        _row, _col, valid, _sides, _distance = _ordinary_candidates(
            box, stride, canvas // stride, canvas // stride, 32, 1.5, 0.5, 64, scale
        )
        counts.append(int(valid.sum()))
    return counts


def test_reference_level_is_stable_and_stride_level_follows_the_canvas() -> None:
    for canvas, stride_level in ((640, 1), (800, 2), (960, 2)):
        _levels, report = _assign(canvas, _square(canvas, 110.0), "reference")
        assert report.preferred_levels == [1], report.preferred_levels
        assert report.positives_per_level[1] > 0
        _levels, shifted = _assign(canvas, _square(canvas, 110.0), "stride")
        assert shifted.preferred_levels == [stride_level]


def test_reference_bins_keep_a_side_that_stride_bins_saturate_at_960() -> None:
    """Half-side 200 reference pixels fits stride 8. At 960 the canvas half-side is 300."""
    box_640 = _square(640, 400.0)
    box_960 = _square(960, 400.0)
    assert _valid_cells(640, box_640, "stride")[1] > 0
    assert _valid_cells(960, box_960, "stride")[1] == 0
    assert _valid_cells(960, box_960, "reference")[1] > 0
    _levels, reference_960 = _assign(960, box_960, "reference")
    assert reference_960.unrepresentable == 0
    assert reference_960.preferred_levels == [3]
    assert reference_960.positives_per_level[3] > 0
    limits = regression_limits(32, 960, frame="reference")
    assert limits[1]["max_half_side_reference"] == 256.0
    stride_limits = regression_limits(32, 960, frame="stride")
    assert stride_limits[1]["max_half_side_canvas"] == 256.0
    assert stride_limits[1]["max_half_side_reference"] < 200.0


def test_assigned_distances_decode_back_to_the_canvas_box() -> None:
    canvas = 960
    levels, report = _assign(canvas, _square(canvas, 110.0), "reference")
    assert report.placed > 0
    level = levels[report.preferred_levels[0]]
    row, col = level.positive.nonzero(as_tuple=True)
    assert row.numel() > 0
    row, col = int(row[0]), int(col[0])
    stride = level.stride
    span = stride * (canvas / 640.0)
    ref_x = (col + 0.5) * stride + float(level.offset[0, row, col]) * stride
    ref_y = (row + 0.5) * stride + float(level.offset[1, row, col]) * stride
    recovered = torch.tensor(
        [
            ref_x - float(level.distance[0, row, col]) * span,
            ref_y - float(level.distance[1, row, col]) * span,
            ref_x + float(level.distance[2, row, col]) * span,
            ref_y + float(level.distance[3, row, col]) * span,
        ]
    )
    assert torch.allclose(recovered, level.box[:, row, col], atol=1.0e-4)


def test_same_bin_index_grows_with_the_canvas_only_through_the_unit() -> None:
    bins = 5
    reg_max = 4
    stride = 8
    logits = torch.full((1, 4 * bins, 2, 2), -20.0)
    logits.view(1, 4, bins, 2, 2)[:, :, 3] = 20.0
    offset = torch.zeros(1, 2, 2, 2)
    plain, _, distance = level_boxes(logits, offset, stride, reg_max, 1.0)
    scaled, _, _same = level_boxes(logits, offset, stride, reg_max, 1.5)
    assert abs(float(distance[0, 0, 0, 0]) - 3.0) < 1.0e-4
    center = 0.5 * stride
    assert abs(float(plain[0, 0, 0, 0]) - (center - 3.0 * stride)) < 1.0e-4
    assert abs(float(scaled[0, 0, 0, 0]) - (center - 3.0 * stride * 1.5)) < 1.0e-4
    # The diagnostic multiply and the reference-unit decode are the same arithmetic.
    # They differ in whether the bin index was trained as a current-canvas unit.
    assert abs(diagnostic_unit_scale(960) - 1.5) < 1.0e-8
    widened = center - (center - plain[0, 0, 0, 0]) * 1.5
    assert abs(float(widened) - float(scaled[0, 0, 0, 0])) < 1.0e-4


def test_unsupervised_objects_add_no_positives() -> None:
    config = base_config()
    _levels, report = assign_image(
        _square(640, 80.0),
        torch.tensor([0]),
        torch.zeros((0, 4)),
        torch.zeros(config.num_classes, dtype=torch.bool),
        (640, 640),
        config,
    )
    assert report.placed == 0
    assert sum(report.positives_per_level) == 0


def test_overlapping_objects_record_collisions_at_each_canvas() -> None:
    for canvas in (640, 800, 960):
        scale = canvas / 640.0
        shared = torch.tensor([[200.0, 200.0, 360.0, 360.0]]) * scale
        config = base_config(distance_frame="reference", reference_canvas=640, level_distance_bias=False)
        supervised = torch.ones(config.num_classes, dtype=torch.bool)
        _levels, report = assign_image(
            torch.cat((shared, shared), dim=0),
            torch.tensor([0, 1]),
            torch.zeros((0, 4)),
            supervised,
            (canvas, canvas),
            config,
        )
        assert report.collisions > 0
        assert report.placed + report.unmatched == 2
        assert report.preferred_levels == [2, 2]


def test_v11_toy_is_finite_and_the_level_bias_receives_gradient() -> None:
    torch.manual_seed(0)
    model = AirportVisionNetV1(toy_config(distance_frame="reference", reference_canvas=640, level_distance_bias=True))
    model.train()
    for canvas in (640, 800, 960):
        outputs = model(torch.zeros(1, 3, canvas, canvas))
        assert [tuple(level.shape[-2:]) for level in outputs["cls_logits"]] == [
            (canvas // 4, canvas // 4),
            (canvas // 8, canvas // 8),
            (canvas // 16, canvas // 16),
            (canvas // 32, canvas // 32),
        ]
        assert abs(float(outputs["distance_unit_scale"]) - canvas / 640.0) < 1.0e-6
        assert all(torch.isfinite(level).all() for level in outputs["distance_logits"])
    loss = sum(level.sum() for level in outputs["distance_logits"])
    loss.backward()
    gradient = model.heads.level_distance_bias.grad
    assert gradient is not None and torch.isfinite(gradient).all()
    assert float(gradient.abs().sum()) > 0


def test_stride_checkpoint_is_refused_by_a_reference_model() -> None:
    stride = AirportVisionNetV1(toy_config())
    reference = AirportVisionNetV1(toy_config(distance_frame="reference", reference_canvas=640, level_distance_bias=True))
    payload = {"config": stride.config.to_dict(), "state_dict": stride.state_dict()}
    try:
        load_research_weights(reference, payload, allow_zero_level_bias=True)
    except ValueError as exc:
        assert "distance frame" in str(exc)
    else:
        raise AssertionError("A stride-unit checkpoint must not load into a reference-frame model.")
    same_frame = AirportVisionNetV1(toy_config(distance_frame="reference", reference_canvas=640, level_distance_bias=True))
    donor = {key: value for key, value in same_frame.state_dict().items() if key != "heads.level_distance_bias"}
    migrated = load_research_weights(
        reference,
        {"config": same_frame.config.to_dict(), "state_dict": donor},
        allow_zero_level_bias=True,
    )
    assert migrated["zero_initialized"] == ["heads.level_distance_bias"]
    assert torch.count_nonzero(reference.heads.level_distance_bias) == 0
    try:
        load_research_weights(reference, {"config": same_frame.config.to_dict(), "state_dict": donor})
    except ValueError as exc:
        assert "allow_zero_level_bias" in str(exc)
    else:
        raise AssertionError("A missing level bias must not be zero-filled silently.")
    try:
        migrated_reference_state(stride.state_dict(), reference, acknowledge_untrained_reference=False)
    except ValueError as exc:
        assert "acknowledge_untrained_reference" in str(exc)
    else:
        raise AssertionError("Stride weights must not migrate without an explicit acknowledgement.")
    migrated = migrated_reference_state(stride.state_dict(), reference, acknowledge_untrained_reference=True)
    assert migrated["trained_reference"] is False
    assert migrated["zero_initialized"] == ["heads.level_distance_bias"]
    assert torch.equal(migrated["state_dict"]["heads.dist.weight"], stride.state_dict()["heads.dist.weight"])
    assert torch.count_nonzero(migrated["state_dict"]["heads.level_distance_bias"]) == 0
