"""Class-weight math and the unchanged default objective."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.balance import NAMES, class_counts, foreground_weights, instance_mean, weight_vector
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.model import AirportVisionNetV2

_MANIFEST = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "external"
    / "runs"
    / "sanity"
    / "v2"
    / "sixteen-image-learning"
    / "manifest.json"
)


def _target() -> dict[str, torch.Tensor]:
    return {
        "labels": torch.tensor([0, 1]),
        "boxes": torch.tensor([[8.0, 8.0, 24.0, 24.0], [32.0, 30.0, 52.0, 50.0]]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.tensor([True, True, False, False]),
    }


def _outputs() -> dict[str, torch.Tensor]:
    boxes = torch.tensor([[[16 / 64, 16 / 64, 16 / 64, 16 / 64], [42 / 64, 40 / 64, 20 / 64, 20 / 64], [0.2, 0.2, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]])
    logits = torch.full((1, 4, 5), -8.0)
    logits[0, 0, 0] = 6.0
    logits[0, 1, 1] = 1.0
    return {"logits": logits, "boxes": boxes}


def test_uniform_weights_match_the_original_objective() -> None:
    outputs = _outputs()
    target = _target()
    plain = set_criterion(outputs, [target], (64, 64), background_norm="matched")
    uniform = set_criterion(outputs, [target], (64, 64), background_norm="matched", class_weights=torch.ones(5))
    assert torch.allclose(plain.total, uniform.total)
    assert torch.allclose(plain.box_l1, uniform.box_l1)
    ignored = torch.ones(5)
    ignored[-1] = 25.0
    unchanged = set_criterion(outputs, [target], (64, 64), background_norm="matched", class_weights=ignored)
    assert torch.allclose(plain.classification, unchanged.classification)
    boosted = torch.ones(5)
    boosted[0] = 3.0
    shifted = set_criterion(outputs, [target], (64, 64), background_norm="matched", class_weights=boosted)
    assert not torch.allclose(plain.classification, shifted.classification)
    assert torch.allclose(plain.box_l1, shifted.box_l1)
    assert torch.allclose(plain.giou, shifted.giou)


def test_singleton_weights_are_finite_and_bounded() -> None:
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    assert manifest["fingerprint"] == "422e8d46190cdc0aae13b2ee72239e88e7465b85732a19c4b242f328b95ea454"
    counts = class_counts(manifest["images"])
    assert counts["aircraft"] == 72
    assert counts["connected-boarding-bridge"] == 3
    assert counts["cargo-loading-equipment"] == 1
    assert counts["baggage-truck"] == 1
    assert sum(counts.values()) == 171
    weights = foreground_weights(counts, alpha=0.5)
    assert all(torch.isfinite(torch.tensor(weight)) for weight in weights)
    present = [weight for name, weight in zip(NAMES, weights, strict=True) if counts[name] > 0]
    assert all(0.5 <= weight <= 3.0 for weight in present)
    assert weights[NAMES.index("baggage-truck")] > weights[NAMES.index("aircraft")]
    assert 0.5 <= instance_mean(weights, counts) <= 1.5
    vector = weight_vector(weights)
    assert int(vector.shape[0]) == len(NAMES) + 1
    assert float(vector[-1]) == 1.0


def test_classifier_step_does_not_move_boxes() -> None:
    torch.manual_seed(0)
    model = AirportVisionNetV2()
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith("decoder.class_head")
    images = torch.rand(1, 3, 64, 64)
    before = model(images)["boxes"].detach().clone()
    optimizer = torch.optim.AdamW((parameter for parameter in model.decoder.class_head.parameters() if parameter.requires_grad), lr=1e-3)
    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0]]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": torch.ones(model.config.classes, dtype=torch.bool),
    }
    optimizer.zero_grad(set_to_none=True)
    loss = set_criterion(model(images), [target], (64, 64), background_norm="matched")
    loss.total.backward()
    optimizer.step()
    after = model(images)["boxes"].detach()
    assert torch.allclose(before, after)
    assert model.parameter_count() == 822_407
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None


def test_absent_class_weight_stays_one() -> None:
    counts = {name: 0 for name in NAMES}
    counts["aircraft"] = 10
    counts["worker"] = 2
    weights = foreground_weights(counts, alpha=0.5)
    assert weights[NAMES.index("baggage-truck")] == 1.0
    assert weights[NAMES.index("aircraft")] != 1.0
    assert float(weight_vector(weights)[-1]) == 1.0
