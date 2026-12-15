"""Dataset reconstruction checks. No optimizer step and no split rewrite."""

import torch

from app.research.airportvisionnet.v1.geometry import level_boxes
from app.research.airportvisionnet.v1.learning import sampling_diversity, source_balanced_repeats, suppress_near_duplicates
from app.research.airportvisionnet.v1.learning_core import v15_campaign_plan, v15_large_config
from app.research.airportvisionnet.v1.model import AirportVisionNetV1


def test_source_balance_does_not_invent_rare_images():
    per_image = [[0, 1]] + [[1, 0] for _ in range(9)]
    corpus = [9, 1]
    sequences = ["short"] + ["ground"] * 9
    sources = ["diploma-2"] + ["airport-ground-operations"] * 9
    repeats = source_balanced_repeats(
        per_image,
        corpus,
        sequences,
        sources,
        length_limit=4,
        stride=4,
        rare_count=5,
        cap=8,
        minority_cap=4,
    )
    assert repeats[0] <= 4
    assert all(value <= 1 for value in repeats[1:])
    diversity = sampling_diversity(repeats, sequences, sources)
    assert diversity["unique_images"] < 10
    assert diversity["draws"] < 40


def test_near_duplicate_frames_drop_unless_rare():
    repeats = [1, 1, 1]
    hashes = [0b1111, 0b1111, 0b0000]
    per_image = [[5], [5], [0]]
    kept = suppress_near_duplicates(repeats, ["clip"] * 3, [0, 1, 2], hashes, per_image, [100], hamming_limit=0, rare_count=10)
    assert kept == [1, 0, 1]
    rare = suppress_near_duplicates(repeats, ["clip"] * 3, [0, 1, 2], hashes, [[0], [1], [0]], [1], hamming_limit=0, rare_count=10)
    assert rare[1] == 1


def test_decode_offset_ignores_any_ground_truth_tensor():
    distance = torch.zeros(1, 4 * 9, 2, 2)
    offset_logits = torch.tensor([0.8, -0.4], dtype=torch.float32).view(1, 2, 1, 1).expand(1, 2, 2, 2).contiguous()
    boxes, offset, _distances = level_boxes(distance, offset_logits, stride=8, reg_max=8)
    expected = torch.tanh(offset_logits) * 0.5
    assert torch.allclose(offset, expected)
    assert boxes.shape == (1, 4, 2, 2)
    assert "target" not in level_boxes.__code__.co_varnames


def test_frozen_candidate_is_unchanged():
    model = AirportVisionNetV1(v15_large_config())
    assert sum(parameter.numel() for parameter in model.parameters()) == 23_450_241
    plan = v15_campaign_plan()
    assert plan["sampler_policy"] == "source_balanced"
    assert plan["training_authorized"] is False
    assert plan["executes"] is False
