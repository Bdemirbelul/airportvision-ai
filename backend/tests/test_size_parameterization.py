"""Size-head derivatives, round trips, and checkpoint metadata.

``exp_upper`` matches ``exp_clamp`` on the closed interval [-4, 4] and keeps a
nonzero derivative below that interval. ``softplus`` is a different map.
"""

import math

import pytest
import torch
from torch import nn

from app.research.airportvisionnet.decode import decode_detections
from app.research.airportvisionnet.geometry import (
    decode_center_point,
    decode_size,
    encode_center,
    encode_size_logit,
)
from app.research.airportvisionnet.loss import airportvision_loss
from app.research.airportvisionnet.model import AirportVisionNet, AirportVisionNetConfig, load_detection_state


def _sample(device: torch.device) -> dict:
    supervised = torch.zeros(18, dtype=torch.bool, device=device)
    supervised[0] = True
    return {
        "detection": True,
        "segmentation": False,
        "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]], device=device),
        "labels": torch.tensor([0], device=device),
        "ignore_boxes": torch.tensor([[50.0, 50.0, 60.0, 60.0]], device=device),
        "supervised": supervised,
        "mask": torch.full((64, 64), 255, dtype=torch.uint8, device=device),
    }


def _grad(value: float, transform: str) -> tuple[float, float]:
    raw = torch.tensor(value, dtype=torch.float64, requires_grad=True)
    decoded = decode_size(raw, transform)
    decoded.backward()
    return float(decoded.detach()), float(raw.grad.detach())


def test_exp_upper_matches_the_clamp_inside_the_old_interval_and_not_outside():
    grid = torch.linspace(-4.0, 4.0, 801, dtype=torch.float64)
    assert torch.equal(decode_size(grid, "exp_clamp"), decode_size(grid, "exp_upper"))
    left = grid.clone().requires_grad_()
    right = grid.clone().requires_grad_()
    decode_size(left, "exp_clamp").sum().backward()
    decode_size(right, "exp_upper").sum().backward()
    assert torch.allclose(left.grad, right.grad)

    clamp_value, clamp_grad = _grad(-4.1, "exp_clamp")
    upper_value, upper_grad = _grad(-4.1, "exp_upper")
    assert clamp_value == pytest.approx(math.exp(-4.0))
    assert clamp_grad == 0.0
    assert upper_value == pytest.approx(math.exp(-4.1))
    assert upper_grad == pytest.approx(math.exp(-4.1))
    assert upper_value < math.exp(-4.0)

    for value in (-4.0, 0.0, 4.0):
        assert _grad(value, "exp_clamp") == pytest.approx(_grad(value, "exp_upper"))
    assert _grad(4.5, "exp_clamp")[1] == 0.0
    assert _grad(4.5, "exp_upper")[1] == 0.0
    assert _grad(4.5, "exp_upper")[0] == pytest.approx(math.exp(4.0))


def test_softplus_changes_the_in_range_map():
    raw = torch.tensor([-1.5, 0.0, 2.0], dtype=torch.float64)
    assert not torch.allclose(decode_size(raw, "softplus"), decode_size(raw, "exp_clamp"))
    assert float(decode_size(torch.tensor(0.0), "softplus")) == pytest.approx(math.log(2.0))
    assert float(decode_size(torch.tensor(0.0), "exp_clamp")) == pytest.approx(1.0)
    offset = math.log(math.e - 1.0)
    shifted = torch.nn.functional.softplus(raw + offset)
    assert float(shifted[1]) == pytest.approx(1.0)
    assert not torch.allclose(shifted, decode_size(raw, "exp_clamp"))


def test_extremely_small_and_large_sides_round_trip_when_representable():
    reachable = torch.tensor([1.0e-4, 0.21875, 0.88875, 1.0, 8.75, 40.0], dtype=torch.float64)
    restored = decode_size(encode_size_logit(reachable, "exp_upper"), "exp_upper")
    assert torch.allclose(restored, reachable, rtol=1e-5, atol=1e-8)
    historical = decode_size(encode_size_logit(reachable, "exp_clamp"), "exp_clamp")
    assert float(historical[0]) == pytest.approx(math.exp(-4.0))
    assert torch.allclose(historical[1:], reachable[1:], rtol=1e-5, atol=1e-8)
    too_wide = torch.tensor([math.exp(4.0) + 1.0], dtype=torch.float64)
    assert float(decode_size(encode_size_logit(too_wide, "exp_upper"), "exp_upper")) == pytest.approx(math.exp(4.0))
    with pytest.raises(ValueError):
        encode_size_logit(torch.tensor([0.0]), "exp_upper")


def test_boundary_and_aircraft_boxes_round_trip_through_the_center_encoding():
    cases = (
        ([0.0, 0.0, 8.0, 16.0], 4.0, 8.0, 8),
        ([312.0, 304.0, 320.0, 320.0], 316.0, 312.0, 8),
        ([20.0, 40.0, 300.0, 120.0], 160.0, 80.0, 32),
        ([100.0, 100.0, 100.08, 100.16], 100.04, 100.08, 8),
    )
    for box, center_x, center_y, stride in cases:
        encoded = encode_center(torch.tensor(box), center_x, center_y, stride)
        for transform in ("exp_upper",) if box[2] - box[0] < 1.0 else ("exp_clamp", "exp_upper"):
            restored_size = decode_size(encode_size_logit(encoded[2:], transform), transform)
            values = torch.cat((encoded[:2], restored_size.float()))
            restored = decode_center_point(values, center_x, center_y, stride)
            assert torch.allclose(restored, torch.tensor(box, dtype=torch.float32), atol=1e-4)


def test_decoded_sizes_stay_positive_and_finite_including_float16():
    raw = torch.linspace(-80.0, 6.0, 50)
    for transform in ("exp_clamp", "exp_upper"):
        decoded = decode_size(raw, transform)
        assert torch.isfinite(decoded).all()
        assert bool((decoded > 0).all())
    half = torch.tensor([-8.0, -4.1, 0.0, 4.0], dtype=torch.float16, requires_grad=True)
    decoded = decode_size(half, "exp_upper")
    assert torch.isfinite(decoded).all()
    assert bool((decoded > 0).all())
    decoded.sum().backward()
    assert torch.isfinite(half.grad).all()
    assert float(half.grad[0]) > 0.0
    assert float(half.grad[1]) > 0.0
    wide = torch.tensor(-20.0, dtype=torch.float32, requires_grad=True)
    decode_size(wide, "exp_upper").backward()
    assert float(wide.grad) > 0.0
    underflow = torch.tensor(-20.0, dtype=torch.float16)
    assert torch.isfinite(decode_size(underflow, "exp_upper"))


def test_a_size_below_the_old_floor_can_move_only_without_the_lower_clamp():
    target = torch.tensor([0.22, 0.89])

    def recover(transform: str) -> torch.Tensor:
        raw = nn.Parameter(torch.tensor([-8.0, -8.0]))
        optimizer = torch.optim.AdamW([raw], lr=0.1, weight_decay=0.0)
        for _ in range(400):
            optimizer.zero_grad()
            nn.functional.smooth_l1_loss(decode_size(raw, transform), target).backward()
            optimizer.step()
        return decode_size(raw.detach(), transform)

    stuck = recover("exp_clamp")
    assert torch.allclose(stuck, torch.full_like(stuck, math.exp(-4.0)), atol=1e-6)
    freed = recover("exp_upper")
    assert torch.allclose(freed, target, atol=5e-2)


def test_loss_and_decoder_share_the_configured_size_transform():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    images = torch.rand(1, 3, 64, 64, device=device)
    sample = _sample(device)
    historical = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", size_transform="exp_clamp")).to(device)
    corrected = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", size_transform="exp_upper")).to(device)
    corrected.load_state_dict(historical.state_dict())
    for model in (historical, corrected):
        for head in model.detection_heads:
            nn.init.zeros_(head.box.weight)
            nn.init.zeros_(head.box.bias)
    historical.train()
    corrected.train()
    left = airportvision_loss(historical(images), [sample]).total
    right = airportvision_loss(corrected(images), [sample]).total
    assert torch.allclose(left, right, rtol=1e-5, atol=1e-5)

    for model in (historical, corrected):
        for head in model.detection_heads:
            head.box.bias.data[2:] = -6.0
    clamped = historical(images)
    opened = corrected(images)
    assert torch.allclose(clamped["detection"][0]["box"][:, 2:], torch.full_like(clamped["detection"][0]["box"][:, 2:], math.exp(-4.0)))
    assert torch.allclose(
        opened["detection"][0]["box"][:, 2:],
        decode_size(opened["detection"][0]["box_logit"][:, 2:], "exp_upper"),
    )
    assert float(opened["detection"][0]["box"][0, 2, 0, 0].detach()) < math.exp(-4.0)
    clamped_loss = airportvision_loss(clamped, [sample])
    opened_loss = airportvision_loss(opened, [sample])
    assert not torch.allclose(clamped_loss.total, opened_loss.total)
    clamped_loss.total.backward()
    opened_loss.total.backward()

    def size_channel_grad(model: AirportVisionNet) -> tuple[float, bool]:
        total = 0.0
        connected = False
        for head in model.detection_heads:
            grad = head.box.bias.grad
            if grad is None:
                continue
            connected = True
            total += float(grad[2:].abs().sum())
        return total, connected

    clamped_size, clamped_connected = size_channel_grad(historical)
    opened_size, opened_connected = size_channel_grad(corrected)
    assert clamped_connected and opened_connected
    assert clamped_size == 0.0
    assert opened_size > 0.0
    decoded = decode_detections(opened, score_threshold=0.0)
    assert decoded[0].numel()
    widths = decoded[0][:, 2] - decoded[0][:, 0]
    heights = decoded[0][:, 3] - decoded[0][:, 1]
    assert torch.isfinite(widths).all() and torch.isfinite(heights).all()
    assert bool((widths > 0).all() and (heights > 0).all())


def test_selected_stride_sizes_inside_the_image_are_representable():
    # Smallest cone side, a normal cone side, and the largest side a 320 px
    # image can place on stride 8. All sit inside (-4, 4) in log stride units.
    sides = torch.tensor([0.21875, 0.88875, 320.0 / 8.0], dtype=torch.float64)
    logits = encode_size_logit(sides, "exp_upper")
    assert bool((logits > -4.0).all() and (logits < 4.0).all())
    assert torch.allclose(decode_size(logits, "exp_upper"), sides, rtol=1e-6, atol=1e-8)
    assert torch.allclose(decode_size(logits, "exp_clamp"), sides, rtol=1e-6, atol=1e-8)


def test_giou_balance_shrinks_only_an_oversized_overlap_term():
    from app.research.airportvisionnet.loss import cap_overlap_term

    overlap = torch.tensor(2.0, requires_grad=True)
    parameter = torch.tensor(0.1)
    capped = cap_overlap_term(overlap, parameter)
    assert float(capped.detach()) == pytest.approx(0.1)
    capped.backward()
    assert float(overlap.grad) == pytest.approx(0.05)
    small = torch.tensor(0.04, requires_grad=True)
    unchanged = cap_overlap_term(small, parameter)
    assert float(unchanged.detach()) == pytest.approx(0.04)
    unchanged.backward()
    assert float(small.grad) == pytest.approx(1.0)


def test_stopped_overlap_matches_the_loss_and_spares_the_trunk():
    torch.manual_seed(0)
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", size_transform="exp_upper"))
    images = torch.rand(1, 3, 64, 64)
    sample = _sample(torch.device("cpu"))
    plain = airportvision_loss(model(images), [sample])
    plain.total.backward()
    trunk = next(model.stride8.parameters())
    plain_trunk = trunk.grad.detach().clone()
    plain_boxes = [head.box.weight.grad.detach().clone() if head.box.weight.grad is not None else None for head in model.detection_heads]
    model.zero_grad(set_to_none=True)
    stopped = airportvision_loss(model(images), [sample], stop_giou_trunk=True)
    assert float(stopped.localization.detach()) == pytest.approx(float(plain.localization.detach()))
    stopped.total.backward()
    assert any(
        head.box.weight.grad is not None and float(head.box.weight.grad.detach().abs().sum()) > 0
        for head in model.detection_heads
    )
    assert trunk.grad is not None
    assert not torch.allclose(trunk.grad, plain_trunk)
    for before, head in zip(plain_boxes, model.detection_heads, strict=True):
        after = None if head.box.weight.grad is None else head.box.weight.grad.detach()
        if before is None or after is None:
            assert before is None and after is None
            continue
        assert torch.allclose(before, after)


def test_checkpoint_size_transform_must_match_the_model():
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", size_transform="exp_upper"))
    historical = {"model": model.state_dict()}
    with pytest.raises(ValueError, match="exp_clamp"):
        load_detection_state(model, historical)
    with pytest.raises(ValueError, match="Bare weight"):
        load_detection_state(model, model.state_dict())
    load_detection_state(model, {"state": model.state_dict(), "sizeTransform": "exp_upper"})
    default = AirportVisionNet()
    load_detection_state(default, {"model": default.state_dict()})
    with pytest.raises(ValueError):
        AirportVisionNetConfig(size_transform="log_size")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="autocast is checked on CUDA")
def test_autocast_keeps_the_opened_size_finite():
    model = AirportVisionNet(AirportVisionNetConfig(box_encoding="center", size_transform="exp_upper")).cuda()
    for head in model.detection_heads:
        nn.init.zeros_(head.box.weight)
        head.box.bias.data[2:] = -6.0
    images = torch.rand(1, 3, 64, 64, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        outputs = model(images)
    box = outputs["detection"][0]["box"]
    assert torch.isfinite(box).all()
    assert bool((box[:, 2:] > 0).all())
    assert float(box[0, 2].float().mean()) < math.exp(-4.0)
