"""Analytical center gradients and training-free attention readouts."""

import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.attention_math import (
    cell_overlaps_box,
    competing_mode,
    cross_attention_components,
    expectation_center,
    fused_receptive_fields,
    head_averaged_center_gradient,
    local_expectation,
    peak_center,
    softmax_center,
    softmax_center_gradient,
    temperature_center,
    token_inside_box,
    trace_decoder,
)
from app.research.airportvisionnet.v2.decoder import spatial_centers, token_coordinates
from app.research.airportvisionnet.v2.model import AirportVisionNetV2


def test_softmax_center_gradient_matches_autograd() -> None:
    coordinates = token_coordinates(8, 8, torch.device("cpu"), torch.float64)
    logits = torch.randn(5, coordinates.shape[0], dtype=torch.float64, requires_grad=True)
    center = softmax_center(logits, coordinates)
    analytical = softmax_center_gradient(logits, coordinates)
    for query in range(center.shape[0]):
        for axis in range(2):
            gradient = torch.autograd.grad(center[query, axis], logits, retain_graph=True)[0]
            assert torch.allclose(gradient[query], analytical[query, :, axis], atol=1e-8)


def test_head_average_matches_decoder_center_and_autograd() -> None:
    coordinates = token_coordinates(4, 4, torch.device("cpu"), torch.float64)
    logits = torch.randn(3, 4, coordinates.shape[0], dtype=torch.float64, requires_grad=True)
    weights = torch.softmax(logits, dim=-1).permute(1, 0, 2)
    center = spatial_centers(weights.unsqueeze(0), coordinates)[0]
    analytical = head_averaged_center_gradient(logits, coordinates)
    for query in range(center.shape[0]):
        for axis in range(2):
            gradient = torch.autograd.grad(center[query, axis], logits, retain_graph=True)[0]
            assert torch.allclose(gradient[query], analytical[query, :, :, axis], atol=1e-8)


def test_saturated_peak_has_a_smaller_center_gradient_than_diffuse_attention() -> None:
    coordinates = token_coordinates(8, 8, torch.device("cpu"), torch.float64)
    diffuse = torch.zeros(coordinates.shape[0], dtype=torch.float64)
    sharp = torch.full((coordinates.shape[0],), -20.0, dtype=torch.float64)
    sharp[0] = 0.0
    diffuse_grad = softmax_center_gradient(diffuse, coordinates).norm()
    sharp_grad = softmax_center_gradient(sharp, coordinates).norm()
    assert float(sharp_grad) < float(diffuse_grad)


def test_two_modes_place_the_expectation_between_the_peaks() -> None:
    coordinates = torch.tensor([[0.1, 0.5], [0.9, 0.5], [0.5, 0.1]], dtype=torch.float64)
    logits = torch.tensor([-20.0, -20.0, -20.0], dtype=torch.float64)
    logits[0] = 0.0
    logits[1] = 0.0
    center = softmax_center(logits, coordinates)
    peak = peak_center(logits.softmax(-1).unsqueeze(0), coordinates)[0]
    assert abs(float(center[0]) - 0.5) < 1e-6
    assert float(peak[0]) == 0.1
    local = local_expectation(logits.softmax(-1).unsqueeze(0), coordinates, 16.0, 100)[0]
    assert abs(float(local[0]) - 0.1) < 1e-6


def test_low_probability_token_receives_a_small_center_gradient() -> None:
    coordinates = token_coordinates(4, 4, torch.device("cpu"), torch.float64)
    logits = torch.full((coordinates.shape[0],), -8.0, dtype=torch.float64)
    logits[0] = 4.0
    gradient = softmax_center_gradient(logits, coordinates)
    assert float(gradient[-1].norm()) < float(gradient[0].norm())


def test_temperature_one_matches_the_head_averaged_expectation() -> None:
    coordinates = token_coordinates(4, 4, torch.device("cpu"), torch.float64)
    logits = torch.randn(2, 4, coordinates.shape[0], dtype=torch.float64)
    weights = torch.softmax(logits, dim=-1).mean(dim=-2)
    assert torch.allclose(temperature_center(logits, coordinates, 1.0), expectation_center(weights, coordinates))


def test_cell_overlap_keeps_a_substride_box_with_no_token_center() -> None:
    coordinates = token_coordinates(4, 4, torch.device("cpu"), torch.float32)
    # A box narrower than one cell, sitting on the boundary between cell 0 and cell 1.
    box = torch.tensor([0.25, 0.125, 0.02, 0.02])
    assert not bool(token_inside_box(coordinates, box).any())
    # The 4×4 helper is not the decoder bank. Overlap below uses decoder halves,
    # so construct a box that misses every 80×80 center and still covers a cell edge.
    narrow = torch.tensor([1.0 / 80, 0.5 / 80, 0.002, 0.002])
    # cell_overlaps_box indexes the real banks. Place the box on the first stride-8 edge.
    bank = torch.cat(
        (
            token_coordinates(80, 80, torch.device("cpu"), torch.float32),
            token_coordinates(40, 40, torch.device("cpu"), torch.float32),
            token_coordinates(20, 20, torch.device("cpu"), torch.float32),
        ),
        dim=0,
    )
    assert int(token_inside_box(bank, narrow).sum()) == 0
    assert bool(cell_overlaps_box(bank, narrow).any())


def test_trace_matches_the_decoder_forward() -> None:
    torch.manual_seed(5)
    model = AirportVisionNetV2()
    images = torch.rand(2, 3, 64, 64)
    features = model.encoder(images)
    traced = trace_decoder(model.decoder, features)
    forwarded = model.decoder(features)
    assert torch.allclose(traced["boxes"], forwarded["boxes"], atol=1e-5)
    assert torch.allclose(traced["logits"], forwarded["logits"], atol=1e-5)
    _out, weights = model.decoder.layers[-1].cross_attn(
        model.decoder.layers[-1].cross_norm(torch.zeros(1, 1, model.decoder.dim)),
        torch.zeros(1, 2, model.decoder.dim),
        torch.zeros(1, 2, model.decoder.dim),
    )
    replay, replay_weights, _scores = cross_attention_components(
        model.decoder.layers[-1].cross_attn,
        model.decoder.layers[-1].cross_norm(torch.zeros(1, 1, model.decoder.dim)),
        torch.zeros(1, 2, model.decoder.dim),
        torch.zeros(1, 2, model.decoder.dim),
    )
    assert torch.allclose(weights, replay_weights)
    assert replay.shape == _out.shape


def test_multimodal_flag_requires_a_separated_second_peak() -> None:
    coordinates = torch.tensor([[0.2, 0.2], [0.8, 0.8], [0.22, 0.2]], dtype=torch.float32)
    weights = torch.tensor([[0.50, 0.40, 0.10]])
    found = competing_mode(weights, coordinates, 16.0, 100)
    assert bool(found["multimodal"][0])
    near = torch.tensor([[0.45, 0.05, 0.50]])
    quiet = competing_mode(near, coordinates, 16.0, 100)
    assert not bool(quiet["multimodal"][0])


def test_receptive_field_grows_through_the_pyramid() -> None:
    assert fused_receptive_fields() == {"stride4": 295, "stride8": 303, "stride16": 319, "stride32": 351}


def test_historical_nano_and_production_are_unchanged() -> None:
    assert AirportVisionNetV2().parameter_count() == 822_407
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None
