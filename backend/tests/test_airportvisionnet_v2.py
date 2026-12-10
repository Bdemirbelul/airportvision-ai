"""Correctness tests for the v0.2 query detector. No dataset training."""

import math
from itertools import permutations

import pytest
import torch

from app.research.airportvisionnet.loss import giou_loss
from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.boxes import cxcywh_to_xyxy, xyxy_to_cxcywh
from app.research.airportvisionnet.v2.checkpoint import VERSION, load_checkpoint, save_checkpoint
from app.research.airportvisionnet.v2.criterion import attention_target_nll, set_criterion
from app.research.airportvisionnet.v2.geometry_audit import _classify
from app.research.airportvisionnet.v2.decode import decode_queries
from app.research.airportvisionnet.v2.stability_probe import _duplicates
from app.research.airportvisionnet.v2.decoder import spatial_centers, token_coordinates
from app.research.airportvisionnet.v2.matcher import QueryCapacityError, hungarian, match_queries
from app.research.airportvisionnet.v2.model import AirportVisionNetV2
from app.research.airportvisionnet.geometry import letterbox_params
from app.research.airportvisionnet.v2.native_resolution import bandwidth
from app.research.airportvisionnet.v2.precision import (
    attention_expectation,
    attention_power,
    cell_center_px,
    gaussian_target,
    mode_local_expectation,
    perfect_box_giou,
    ramp_weight,
    relative_center_huber,
    round_trip,
)
from app.research.airportvisionnet.v2.subcell import (
    QueryLocalRefiner,
    SubcellExperiment,
    apply_residual,
    bound_local_residual,
    feature_index,
    global_token_count,
    local_sample,
    space_to_depth,
)


def _model() -> AirportVisionNetV2:
    torch.manual_seed(0)
    return AirportVisionNetV2()


def _supervised(*indices: int) -> torch.Tensor:
    mask = torch.zeros(18, dtype=torch.bool)
    for index in indices:
        mask[index] = True
    return mask


def _target(boxes: torch.Tensor, labels: torch.Tensor, supervised: torch.Tensor, ignore: torch.Tensor | None = None) -> dict:
    if ignore is None:
        ignore = torch.zeros((0, 4))
    return {"boxes": boxes, "labels": labels, "supervised": supervised, "ignore_boxes": ignore}


def test_v01_detector_remains_the_grid_model():
    legacy = AirportVisionNet()
    assert legacy.detection_heads[0].box_encoding == "ltrb"
    assert not any(isinstance(module, torch.nn.GroupNorm) for module in legacy.modules())


def test_forward_shapes_and_variable_sizes():
    model = _model()
    model.eval()
    for size in (64, 96, 128):
        outputs = model(torch.rand(2, 3, size, size))
        assert outputs["logits"].shape == (2, 64, 19)
        assert outputs["boxes"].shape == (2, 64, 4)
        assert float(outputs["boxes"].detach().min()) > 0.0
        assert float(outputs["boxes"].detach().max()) < 1.0
        assert outputs["features"]["stride4"].shape[-2:] == (size // 4, size // 4)
        assert outputs["features"]["stride8"].shape[-2:] == (size // 8, size // 8)
        assert outputs["features"]["stride32"].shape[-2:] == (size // 32, size // 32)
    with pytest.raises(ValueError):
        model(torch.rand(1, 3, 48, 64))


def test_sigmoid_box_has_no_size_floor():
    raw = torch.tensor([0.0, 0.0, -4.6, -4.6], requires_grad=True)
    box = raw.sigmoid()
    assert float(box[2].detach()) < 0.02
    (box[2] + box[3]).backward()
    assert float(raw.grad[2]) != 0.0
    assert float(raw.grad[3]) != 0.0
    restored = cxcywh_to_xyxy(xyxy_to_cxcywh(torch.tensor([[4.0, 8.0, 20.0, 40.0]]), 64, 64), 64, 64)
    assert torch.allclose(restored, torch.tensor([[4.0, 8.0, 20.0, 40.0]]))


def test_nonfinite_matching_cost_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        match_queries(torch.tensor([[float("nan")], [0.0]]))


def test_hungarian_matches_brute_force_and_breaks_ties_toward_the_earlier_query():
    matrices = (
        [[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]],
        [[1.0, 1.0], [1.0, 1.0]],
        [[0.2]],
    )
    for matrix in matrices:
        assigned = hungarian(matrix)
        count = len(matrix)
        best = min(permutations(range(count)), key=lambda perm: sum(matrix[row][perm[row]] for row in range(count)))
        assert sum(matrix[row][assigned[row]] for row in range(count)) == sum(matrix[row][best[row]] for row in range(count))
    query, target = match_queries(torch.ones(4, 1))
    assert query.tolist() == [0]
    assert target.tolist() == [0]
    again, _ = match_queries(torch.ones(4, 1))
    assert torch.equal(query, again)


def test_matching_is_unique_and_capacity_is_explicit():
    cost = torch.rand(64, 40)
    query, target = match_queries(cost)
    assert sorted(target.tolist()) == list(range(40))
    assert len(query.unique()) == 40
    with pytest.raises(QueryCapacityError):
        match_queries(torch.rand(3, 5))


def test_empty_overlapping_and_dense_targets_assign_every_box():
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    outputs = model(images)
    empty = set_criterion(outputs, [_target(torch.zeros((0, 4)), torch.zeros(0, dtype=torch.long), _supervised(0))], (64, 64))
    assert empty.eligible == 0
    assert torch.isfinite(empty.total)
    overlapping = _target(
        torch.tensor([[8.0, 8.0, 32.0, 32.0], [10.0, 10.0, 36.0, 36.0]]),
        torch.tensor([0, 1]),
        _supervised(0, 1),
    )
    dense_boxes = torch.rand(40, 4) * 40
    dense_boxes[:, 2:] = dense_boxes[:, :2] + 8
    dense = _target(dense_boxes, torch.zeros(40, dtype=torch.long), _supervised(0))
    for target, count in ((overlapping, 2), (dense, 40)):
        loss = set_criterion(outputs, [target], (64, 64))
        assert loss.matched == count
        assert loss.eligible == count
        assert torch.isfinite(loss.total)


def test_matched_queries_stay_positive_and_the_cost_is_detached():
    logits = torch.zeros(3, 19, requires_grad=True)
    boxes = torch.tensor(
        [[0.50, 0.50, 0.20, 0.20], [0.10, 0.10, 0.08, 0.08], [0.85, 0.85, 0.10, 0.10]],
        requires_grad=True,
    )
    target = _target(
        torch.tensor([[22.0, 22.0, 42.0, 42.0]]),
        torch.tensor([0]),
        _supervised(0),
        torch.tensor([[48.0, 48.0, 64.0, 64.0]]),
    )
    from app.research.airportvisionnet.v2.criterion import supervision_roles

    roles = supervision_roles(logits, boxes, target, (64, 64))
    assert int(roles["matched"].sum()) == 1
    assert not bool((roles["matched"] & roles["background"]).any())
    assert int((roles["matched"] | roles["background"] | roles["inside_ignore"]).sum()) == 3
    assert not roles["cost"].requires_grad
    loss = set_criterion({"logits": logits.unsqueeze(0), "boxes": boxes.unsqueeze(0)}, [target], (64, 64))
    loss.total.backward()
    matched_query = int(roles["query_index"][0])
    assert float(boxes.grad[matched_query].abs().sum()) > 0.0
    moved = boxes.detach().clone()
    moved[:, 0] = 0.9
    moved[:, 1] = 0.9
    shifted = supervision_roles(logits.detach(), moved, target, (64, 64))
    assert bool((shifted["matched"] & shifted["inside_ignore"]).any())
    assert not bool((shifted["matched"] & shifted["background"]).any())


def test_training_and_inference_softmaxes_diverge_when_classes_are_unsupervised():
    logits = torch.zeros(1, 19)
    logits[0, 8] = 2.0
    supervised = _supervised(8)
    from app.research.airportvisionnet.v2.criterion import _log_probabilities

    trained = _log_probabilities(logits, supervised).exp()
    inferred = torch.softmax(logits, dim=-1)
    assert abs(float(trained[0, 8]) - float(inferred[0, 8])) > 0.05
    assert float(trained[0, 3]) < 1.0e-6
    assert float(inferred[0, 3]) > 1.0e-4


def test_matched_background_norm_does_not_shrink_with_unused_queries():
    logits = torch.zeros(1, 8, 19, requires_grad=True)
    boxes = torch.full((1, 8, 4), 0.2, requires_grad=True)
    boxes.data[0, 0] = torch.tensor([0.5, 0.5, 0.2, 0.2])
    target = _target(torch.tensor([[22.0, 22.0, 42.0, 42.0]]), torch.tensor([0]), _supervised(0))
    mean_loss = set_criterion({"logits": logits, "boxes": boxes}, [target], (64, 64), background_norm="mean")
    matched_loss = set_criterion({"logits": logits, "boxes": boxes}, [target], (64, 64), background_norm="matched")
    mean_grad = torch.autograd.grad(mean_loss.total, logits, retain_graph=True)[0]
    matched_grad = torch.autograd.grad(matched_loss.total, logits)[0]
    # Seven unmatched queries. Matched normalization divides by the one object,
    # mean normalization divides by the seven, and the weight is applied to both.
    assert float(matched_grad[0, 1].norm()) > 5.0 * float(mean_grad[0, 1].norm())


def test_partial_labels_and_ignore_regions_do_not_invent_negatives():
    logits = torch.zeros(1, 3, 19, requires_grad=True)
    boxes = torch.tensor(
        [[[0.50, 0.50, 0.20, 0.20], [0.10, 0.10, 0.08, 0.08], [0.85, 0.85, 0.10, 0.10]]],
        requires_grad=True,
    )
    supervised = _supervised(0)
    target = _target(
        torch.tensor([[22.0, 22.0, 42.0, 42.0]]),
        torch.tensor([0]),
        supervised,
        torch.tensor([[48.0, 48.0, 64.0, 64.0]]),
    )
    loss = set_criterion({"logits": logits, "boxes": boxes}, [target], (64, 64))
    loss.total.backward()
    assert loss.matched == 1
    assert loss.ignored_queries == 1
    assert torch.count_nonzero(logits.grad[0, 2]) == 0
    assert torch.count_nonzero(logits.grad[0, :, 3]) == 0
    assert torch.count_nonzero(logits.grad[0, 1]) > 0


def test_gradients_are_finite_and_checkpoint_round_trip(tmp_path):
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    outputs = model(images)
    target = _target(torch.tensor([[8.0, 8.0, 24.0, 28.0]]), torch.tensor([8]), _supervised(8))
    loss = set_criterion(outputs, [target], (64, 64))
    loss.total.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    assert any(parameter.grad is not None and float(parameter.grad.abs().sum()) > 0 for parameter in model.parameters())
    path = tmp_path / "v2.pt"
    save_checkpoint(path, model, seed=4101)
    restored = _model()
    load_checkpoint(path, restored)
    assert all(torch.equal(left, right) for left, right in zip(model.state_dict().values(), restored.state_dict().values(), strict=True))
    with pytest.raises(ValueError):
        load_checkpoint(path, AirportVisionNetV2(type(model.config)(queries=32)))
    bare = tmp_path / "bare.pt"
    torch.save({key: value.detach() for key, value in model.state_dict().items()}, bare)
    with pytest.raises(ValueError):
        load_checkpoint(bare, _model())
    decoded = decode_queries(outputs, (64, 64), score_threshold=0.05)
    assert decoded[0].shape[-1] == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the device check.")
def test_cuda_forward_and_backward():
    device = torch.device("cuda")
    model = _model().to(device)
    images = torch.rand(1, 3, 64, 64, device=device)
    outputs = model(images)
    target = _target(
        torch.tensor([[8.0, 8.0, 24.0, 28.0]], device=device),
        torch.tensor([8], device=device),
        _supervised(8).to(device),
    )
    loss = set_criterion(outputs, [target], (64, 64))
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert outputs["features"]["stride8"].is_cuda


def test_attention_center_reads_the_selected_cell():
    coordinates = token_coordinates(4, 6, torch.device("cpu"), torch.float32)
    weights = torch.zeros(1, 2, 3, coordinates.shape[0])
    weights[:, :, 0, 0] = 1
    weights[:, :, 1, 6] = 1
    weights[:, :, 2, coordinates.shape[0] - 1] = 1
    centers = spatial_centers(weights, coordinates)
    expected = torch.stack((coordinates[0], coordinates[6], coordinates[-1]), dim=0)
    assert torch.allclose(centers[0], expected)
    assert float(centers.min()) > 0.0
    assert float(centers.max()) < 1.0


def test_box_center_is_the_attention_coordinate_and_not_the_mlp():
    torch.manual_seed(1)
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    features = model.encoder(images)
    keys, _values, coordinates = model.decoder._banks(features)
    queries = model.decoder.query_embed.weight.unsqueeze(0).expand(1, -1, -1).contiguous()
    identity = torch.nn.functional.layer_norm(model.decoder.query_embed.weight, (model.decoder.dim,)).unsqueeze(0)
    weights = None
    for layer in model.decoder.layers:
        queries, weights = layer(queries, keys, _values, identity)
    outputs = model.decoder(features)
    assert torch.allclose(outputs["boxes"][..., :2], spatial_centers(weights, coordinates), atol=1e-5)
    assert model(images)["version"] == VERSION == "0.2.1"


def test_localization_gradient_reaches_the_encoder_and_old_checkpoints_are_refused(tmp_path):
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    outputs = model(images)
    target = _target(torch.tensor([[8.0, 8.0, 40.0, 36.0]]), torch.tensor([8]), _supervised(8))
    loss = set_criterion(outputs, [target], (64, 64))
    loss.total.backward()
    stem = model.encoder.stride2.conv.weight.grad
    projection = model.decoder.project[0].weight.grad
    assert stem is not None and float(stem.abs().sum()) > 0
    assert projection is not None and float(projection.abs().sum()) > 0
    path = tmp_path / "old.pt"
    save_checkpoint(path, model)
    payload = torch.load(path, weights_only=False)
    payload["version"] = "0.2.0"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="0.2.0"):
        load_checkpoint(path, _model())


def test_geometry_partition_uses_oracle_iou_not_pixel_proximity():
    assert _classify(0.20, 0.20, 0.80, True) == "center"
    assert _classify(0.20, 0.80, 0.20, True) == "width-height"
    assert _classify(0.10, 0.30, 0.30, True) == "combined"
    assert _classify(0.80, 0.90, 0.90, False) == "classification"
    assert _classify(0.80, 0.90, 0.90, True) == "correct"


def test_stride4_is_exposed_by_the_encoder_and_not_tokenized():
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    features = model.encoder(images)
    assert features["stride4"].shape[-2:] == (16, 16)
    _keys, _values, coordinates = model.decoder._banks(features)
    assert coordinates.shape[0] == 8 * 8 + 4 * 4 + 2 * 2
    cell = token_coordinates(40, 40, torch.device("cpu"), torch.float32)
    assert torch.allclose(cell[0], torch.tensor([0.5 / 40, 0.5 / 40]))
    assert model.parameter_count() == 822407


def test_attention_target_prefers_the_gaussian_at_the_object():
    coordinates = token_coordinates(8, 8, torch.device("cpu"), torch.float32)
    center = coordinates[27:28]
    sigma = 0.08

    def _gaussian(origin: torch.Tensor) -> torch.Tensor:
        delta = coordinates - origin
        log_target = -0.5 * delta.square().sum(-1) / (sigma * sigma)
        return torch.softmax(log_target, dim=-1).unsqueeze(0)

    matched = attention_target_nll(_gaussian(center), coordinates, center, sigma=sigma)
    shifted = attention_target_nll(_gaussian(coordinates[0:1]), coordinates, center, sigma=sigma)
    uniform = attention_target_nll(torch.full((1, coordinates.shape[0]), 1.0 / coordinates.shape[0]), coordinates, center, sigma=sigma)
    assert float(matched) < float(shifted)
    assert float(matched) < float(uniform)
    assert torch.isfinite(matched)


def test_attention_weight_is_optional_and_its_gradient_is_finite():
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    outputs = model(images)
    target = _target(torch.tensor([[8.0, 8.0, 40.0, 36.0]]), torch.tensor([8]), _supervised(8))
    base = set_criterion(outputs, [target], (64, 64), background_norm="matched")
    peaked = set_criterion(outputs, [target], (64, 64), background_norm="matched", attention_weight=1.0, attention_sigma=0.05)
    assert float(base.attention) == 0.0
    assert torch.allclose(base.total, base.classification + 5.0 * base.box_l1 + 2.0 * base.giou)
    assert float(peaked.total.detach()) > float(base.total.detach())
    peaked.total.backward()
    stem = model.encoder.stride2.conv.weight.grad
    shared = model.decoder.layers[0].cross_attn.out.weight.grad
    assert stem is not None and torch.isfinite(stem).all() and float(stem.abs().sum()) > 0
    assert shared is not None and torch.isfinite(shared).all()
    assert model.parameter_count() == 822407


def test_query_identity_is_preserved_at_initialization_and_is_reproducible():
    def _table(seed: int) -> torch.Tensor:
        torch.manual_seed(seed)
        return AirportVisionNetV2().decoder.query_embed.weight.detach()

    first = _table(4101)
    assert torch.equal(first, _table(4101))
    assert not torch.equal(first, _table(4102))
    normal = first / first.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    cosine = normal @ normal.transpose(0, 1)
    off = cosine[~torch.eye(cosine.shape[0], dtype=torch.bool)]
    assert float(off.abs().mean()) < 0.2


def test_blank_and_shuffled_features_change_the_attention_center():
    torch.manual_seed(5)
    model = _model().eval()
    images = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        real = model(images)["boxes"]
        blank = model(torch.zeros_like(images))["boxes"]
        features = model.encoder(images)
        base = model.decoder(features)["boxes"]
        shuffled = {}
        for name, value in features.items():
            flat = value.flatten(2)
            order = torch.arange(flat.shape[-1] - 1, -1, -1)
            shuffled[name] = flat[..., order].reshape_as(value)
        moved = model.decoder(shuffled)["boxes"]
        flipped = model(images.flip(-1))["boxes"]
    assert torch.isfinite(blank).all()
    assert float((real - blank).abs().mean()) > 1e-6
    assert float((base[..., :2] - moved[..., :2]).abs().mean()) > 1e-4
    assert float((real - flipped).abs().mean()) > 1e-6


def test_empty_scores_decode_to_no_boxes_and_duplicates_are_counted():
    logits = torch.zeros(1, 4, 19)
    logits[..., -1] = 4
    boxes = torch.full((1, 4, 4), 0.5)
    decoded = decode_queries({"logits": logits, "boxes": boxes}, (64, 64), score_threshold=0.05)
    assert decoded[0].shape == (0, 6)
    predictions = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0], [40.0, 40.0, 50.0, 50.0]])
    truth = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    duplicates = _duplicates(predictions, truth)
    assert duplicates["perTruth"] == [2]
    assert duplicates["maxPerTruth"] == 2


def test_space_to_depth_keeps_block_order_and_the_token_count_excludes_stride4():
    value = torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4)
    packed = space_to_depth(value, 2)
    assert packed.shape == (1, 4, 2, 2)
    assert packed[0, :, 0, 0].tolist() == [0.0, 1.0, 4.0, 5.0]
    assert global_token_count(320, 320) == 2100
    assert torch.isclose(feature_index(torch.tensor(4.0), 40, 320), torch.tensor(0.0))


def test_local_sample_reads_the_pixel_and_stays_finite_at_the_border():
    image = torch.zeros(1, 1, 16, 16)
    image[0, 0, 6, 4] = 1
    centers = torch.tensor([[[4.5, 6.5]]], requires_grad=True)
    crop = local_sample(image, centers, window=1.0, out_size=1)
    assert torch.allclose(crop, torch.ones(1, 1, 1, 1, 1), atol=1e-5)
    crop.sum().backward()
    assert centers.grad is not None and torch.isfinite(centers.grad).all() and float(centers.grad.abs().sum()) > 0
    outside = local_sample(image, torch.tensor([[[-20.0, -20.0]]]), window=2.0, out_size=2)
    assert float(outside.abs().sum()) == 0.0


def test_zero_refinement_preserves_the_baseline_and_a_large_residual_stays_bounded():
    torch.manual_seed(0)
    baseline = AirportVisionNetV2()
    torch.manual_seed(0)
    phase = SubcellExperiment("phase")
    torch.manual_seed(0)
    local = SubcellExperiment("local")
    images = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        reference = baseline(images)["boxes"]
        assert torch.allclose(phase(images)["boxes"], reference, atol=1e-5)
        assert torch.allclose(local(images)["boxes"], reference, atol=1e-5)
        assert phase(images)["coordinates"].shape[0] == global_token_count(64, 64)
        assert local(images)["coordinates"].shape[0] == global_token_count(64, 64)
    coarse = torch.tensor([[10.0, 12.0, 0.5, 0.25]])
    bounded = bound_local_residual(torch.tensor([[50.0, -50.0, 50.0, -50.0]]))
    refined = apply_residual(coarse, bounded, window=32.0)
    assert abs(float(refined[0, 0]) - 10.0) <= 16.0 + 1e-4
    assert abs(float(refined[0, 1]) - 12.0) <= 16.0 + 1e-4
    assert float(refined[0, 2]) <= 0.5 * math.exp(2.0) + 1e-4
    assert float(refined[0, 3]) >= 0.25 * math.exp(-2.0) - 1e-4
    assert torch.isfinite(refined).all()
    refiner = QueryLocalRefiner(4, 8)
    crops = torch.rand(2, 3, 4, 8, 8)
    queries = torch.randn(2, 3, 8)
    assert torch.allclose(refiner(crops, queries), torch.zeros(2, 3, 4), atol=1e-6)


def test_subcell_candidates_keep_a_finite_gaussian_gradient():
    torch.manual_seed(1)
    model = SubcellExperiment("local")
    images = torch.rand(1, 3, 64, 64)
    target = _target(torch.tensor([[8.0, 8.0, 20.0, 28.0]]), torch.tensor([8]), _supervised(8))
    loss = set_criterion(model(images), [target], (64, 64), background_norm="matched", attention_weight=1.0, attention_sigma=0.05)
    loss.total.backward()
    stem = model.encoder.stride2.conv.weight.grad
    head = model.refiner.head.weight.grad
    assert stem is not None and torch.isfinite(stem).all() and float(stem.abs().sum()) > 0
    assert head is not None and torch.isfinite(head).all()
    assert model.parameter_count() > 822407
    assert model.parameter_count() < 1_000_000


def test_native_resolution_tokens_and_gaussian_bandwidth_follow_the_input():
    assert global_token_count(640, 640) == 80 * 80 + 40 * 40 + 20 * 20 == 8400
    assert global_token_count(320, 320) == 2100
    frame = letterbox_params(640, 640, 640)
    assert (frame.resized_width, frame.resized_height, frame.pad_x, frame.pad_y) == (640, 640, 0, 0)
    assert bandwidth(640, 0.02) == {"sigma": 0.02, "pixels": 12.8, "stride8Cells": 1.6}
    assert bandwidth(640, 0.01)["pixels"] == 6.4
    assert bandwidth(320, 0.02)["pixels"] == 6.4
    coordinates = token_coordinates(80, 80, torch.device("cpu"), torch.float32)
    assert torch.allclose(coordinates[0], torch.tensor([0.5 / 80, 0.5 / 80]))
    assert float(coordinates[0, 0] * 640) == 4.0


def test_subpixel_boxes_round_trip_and_the_attention_grid_uses_cell_centers():
    boxes = torch.tensor(
        [
            [10.0, 20.0, 10.5, 21.0],
            [0.0, 100.0, 8.0, 101.0],
            [630.0, 4.0, 639.5, 20.0],
            [8.0, 8.0, 8.5, 40.0],
        ],
        dtype=torch.float64,
    )
    restored = round_trip(boxes, 640, 640)
    assert float((restored - boxes).abs().max()) < 1e-6
    assert cell_center_px(0, 80, 640) == 4.0
    coordinates = token_coordinates(80, 80, torch.device("cpu"), torch.float64)
    assert abs(float(coordinates[0, 0] * 640) - 4.0) < 1e-9
    between = torch.tensor([[6.0 / 640, 0.5]])
    target = gaussian_target(coordinates, between, 0.01)
    assert torch.allclose(target.sum(-1), torch.ones(1, dtype=target.dtype), atol=1e-5)
    assert float(target.max()) < 1.0


def test_relative_center_loss_is_stable_for_subpixel_and_degenerate_boxes():
    perfect = torch.tensor([[0.5, 0.5, 0.5 / 640, 1.0 / 640]])
    assert float(relative_center_huber(perfect, perfect, 1.0 / 640, 1.0 / 640)) == 0.0
    shifted = perfect.clone()
    shifted[0, 0] = shifted[0, 0] + 10.0 / 640
    shifted.requires_grad_(True)
    loss = relative_center_huber(shifted, perfect, 1.0 / 640, 1.0 / 640)
    loss.backward()
    assert torch.isfinite(loss)
    assert shifted.grad is not None and torch.isfinite(shifted.grad).all()
    assert float(shifted.grad[0, 0]) != 0.0
    degenerate = torch.tensor([[0.2, 0.2, 0.0, 0.0]])
    value = relative_center_huber(perfect, degenerate, 1.0 / 640, 1.0 / 640)
    assert torch.isfinite(value)
    assert perfect_box_giou(0.5, 1.0, 640) == 0.0
    identical = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert float(giou_loss(identical, identical)) == 0.0


def test_optional_geometry_terms_leave_the_default_loss_unchanged():
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    outputs = model(images)
    target = _target(torch.tensor([[4.0, 8.0, 6.0, 40.0]]), torch.tensor([8]), _supervised(8))
    default = set_criterion(outputs, [target], (64, 64), background_norm="matched", attention_weight=1.0, attention_sigma=0.02)
    absolute = set_criterion(
        outputs,
        [target],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.02,
        relative_center_weight=0.0,
        size_objective="absolute",
    )
    assert torch.allclose(default.total, absolute.total)
    assert float(default.relative) == 0.0
    relative = set_criterion(
        outputs,
        [target],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.02,
        relative_center_weight=1.0,
    )
    logged = set_criterion(
        outputs,
        [target],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.02,
        size_objective="log",
    )
    assert torch.isfinite(relative.total)
    assert torch.isfinite(logged.total)
    relative.total.backward(retain_graph=True)
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    model.zero_grad(set_to_none=True)
    logged.total.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
    assert model.parameter_count() == 822407
    assert VERSION == "0.2.1"


def test_screen_checkpoints_do_not_load_as_the_library_baseline(tmp_path):
    model = _model()
    path = tmp_path / "screen.pt"
    save_checkpoint(path, model)
    payload = torch.load(path, weights_only=False)
    payload["version"] = "0.2.6-screen"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="0.2.6-screen"):
        load_checkpoint(path, _model())
    payload["version"] = "0.2.7-staged"
    torch.save(payload, path)
    with pytest.raises(ValueError, match="0.2.7-staged"):
        load_checkpoint(path, _model())
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head.out_channels > 0


def test_attention_readouts_and_the_loss_ramp_stay_bounded():
    coordinates = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.5, 0.0]])
    weights = torch.tensor([[0.2, 0.2, 0.6]], requires_grad=True)
    powered = attention_power(weights, 4)
    assert torch.allclose(powered.sum(-1), torch.ones(1), atol=1e-5)
    assert float(powered[0, 2].detach()) > float(weights[0, 2].detach())
    center = attention_expectation(powered, coordinates)
    center.sum().backward()
    assert weights.grad is not None and torch.isfinite(weights.grad).all()
    uniform = attention_power(torch.full((1, 3), 1 / 3), 4)
    assert torch.allclose(uniform, torch.full((1, 3), 1 / 3), atol=1e-5)
    local = mode_local_expectation(torch.tensor([[0.1, 0.1, 0.8]]), coordinates, 1.0, 2)
    assert torch.isfinite(local).all()
    assert abs(float(local[0, 0]) - 0.5) < 0.25
    assert ramp_weight(0, 0, 40, 0.2) == 0.0
    assert ramp_weight(20, 0, 40, 0.2) == pytest.approx(0.1)
    assert ramp_weight(40, 0, 40, 0.2) == pytest.approx(0.2)
    assert ramp_weight(80, 0, 40, 0.2) == pytest.approx(0.2)
    assert ramp_weight(10, 20, 40, 0.2) == 0.0
    model = _model()
    images = torch.rand(1, 3, 64, 64)
    outputs = model(images)
    target = _target(torch.tensor([[4.0, 8.0, 6.0, 40.0]]), torch.tensor([8]), _supervised(8))
    base = set_criterion(outputs, [target], (64, 64), background_norm="matched", attention_weight=1.0, attention_sigma=0.02)
    auxiliary = set_criterion(
        outputs,
        [target],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.02,
        relative_center_weight=0.0,
        auxiliary_log_size_weight=0.0,
    )
    assert torch.allclose(base.total, auxiliary.total)
    assert float(base.log_size) == 0.0
    enabled = set_criterion(
        outputs,
        [target],
        (64, 64),
        background_norm="matched",
        auxiliary_log_size_weight=0.01,
    )
    assert torch.isfinite(enabled.total)
    enabled.total.backward()
    assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None)
