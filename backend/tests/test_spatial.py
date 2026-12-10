"""Spatial decoder ablations. Nano, Medium, and production stay unchanged."""

import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.criterion import attention_target_nll, set_criterion
from app.research.airportvisionnet.v2.family import NANO_PARAMETERS, build
from app.research.airportvisionnet.v2.medium_train import MEDIUM_PARAMETERS
from app.research.airportvisionnet.v2.spatial import (
    build_spatial,
    local_sample_count,
    reference_grid,
    reference_residual_center,
    sample_features,
)
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES


def _target(size: int = 64) -> dict:
    supervised = torch.zeros(len(DETECTION_CLASSES), dtype=torch.bool)
    supervised[0] = True
    return {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[8.0, 8.0, 40.0, 36.0]]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": supervised,
    }


def test_nano_medium_and_production_are_unchanged() -> None:
    assert build("nano").parameter_count() == NANO_PARAMETERS == 822_407
    assert build("medium").parameter_count() == MEDIUM_PARAMETERS == 5_301_735
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None


def test_reference_residual_is_identity_at_zero_and_stays_inside_the_image() -> None:
    base = torch.tensor([[0.2, 0.8], [0.5, 0.5]])
    center = reference_residual_center(base, torch.zeros_like(base))
    assert torch.allclose(center, base, atol=1.0e-5)
    moved = reference_residual_center(base, torch.full_like(base, 2.0))
    assert float(moved.min()) > 0.0
    assert float(moved.max()) < 1.0
    grid = reference_grid(64)
    distance = torch.cdist(grid, grid)
    distance.fill_diagonal_(1.0)
    assert float(distance.min()) > 0.1


def test_stride4_window_is_sparse_and_flips_with_the_feature() -> None:
    assert local_sample_count() == 49
    assert 49 < 160 * 160
    torch.manual_seed(0)
    features = torch.rand(1, 4, 8, 8)
    points = torch.tensor([[[[0.25, 0.4], [0.75, 0.6]]]])
    flipped_points = points.clone()
    flipped_points[..., 0] = 1.0 - flipped_points[..., 0]
    original = sample_features(features, points)
    flipped = sample_features(features.flip(-1), flipped_points)
    assert torch.allclose(original, flipped, atol=1.0e-5)


def test_local_attention_has_forty_nine_samples_and_a_finite_loss() -> None:
    torch.manual_seed(0)
    model = build_spatial("stride4")
    outputs = model(torch.rand(2, 3, 64, 64))
    assert outputs["logits"].shape == (2, 64, len(DETECTION_CLASSES) + 1)
    assert outputs["boxes"].shape == (2, 64, 4)
    assert outputs["weights"].shape[-1] == 49
    assert outputs["coordinates"].shape[-2:] == (49, 2)
    assert float(outputs["boxes"].detach().min()) >= 0.0
    assert float(outputs["boxes"].detach().max()) <= 1.0
    loss = set_criterion(
        outputs,
        [_target(), _target()],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.01,
    )
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert torch.isfinite(model.decoder.local_attn.query.weight.grad).all()
    assert float(model.decoder.local_attn.query.weight.grad.abs().sum()) > 0.0


def test_image_conditioned_references_change_with_the_image_and_receive_gradients() -> None:
    torch.manual_seed(0)
    model = build_spatial("queries")
    blank = torch.zeros(1, 3, 64, 64)
    blob = torch.zeros(1, 3, 64, 64)
    blob[:, :, 16:40, 20:48] = 1.0
    with torch.no_grad():
        blank_ref = model(blank)["references"]
        blob_ref = model(blob)["references"]
    assert float((blank_ref - blob_ref).abs().sum()) > 0.0
    outputs = model(blob)
    outputs["references"].sum().backward()
    assert float(model.decoder.objectness.weight.grad.abs().sum()) > 0.0


def test_learned_reference_points_receive_center_gradients() -> None:
    torch.manual_seed(0)
    model = build_spatial("reference")
    outputs = model(torch.rand(1, 3, 64, 64))
    assert outputs["weights"].shape[-1] == 8 * 8 + 4 * 4 + 2 * 2
    outputs["boxes"][..., :2].sum().backward()
    assert float(model.decoder.reference.grad.abs().sum()) > 0.0
    loss = set_criterion(
        outputs,
        [_target()],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.01,
    )
    assert torch.isfinite(loss.total)


def test_combined_and_large_are_capacity_bounded() -> None:
    spatial = build_spatial("spatial")
    large = build_spatial("large")
    assert 5_000_000 < spatial.parameter_count() < 6_500_000
    assert 10_000_000 <= large.parameter_count() <= 15_000_000
    assert large.spec.decoder_dim == 256
    outputs = spatial(torch.rand(1, 3, 64, 64))
    loss = outputs["boxes"].sum() + outputs["logits"].sum()
    loss.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in spatial.parameters() if parameter.grad is not None)


def test_conditioned_queries_run_under_autocast() -> None:
    if not torch.cuda.is_available():
        return
    torch.manual_seed(0)
    image = torch.rand(1, 3, 64, 64, device="cuda")
    for name in ("queries", "spatial"):
        model = build_spatial(name).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs = model(image)
        outputs["boxes"].float().sum().backward()
        assert torch.isfinite(outputs["boxes"]).all()
        assert float(model.decoder.objectness.weight.grad.abs().sum()) > 0.0


def test_per_query_attention_coordinates_prefer_the_matching_peak() -> None:
    coordinates = torch.tensor([[[0.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0]]])
    centers = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    peak = torch.tensor([[0.99, 0.01], [0.01, 0.99]])
    flat = torch.full((2, 2), 0.5)
    assert float(attention_target_nll(peak, coordinates, centers, sigma=0.1)) < float(
        attention_target_nll(flat, coordinates, centers, sigma=0.1)
    )
