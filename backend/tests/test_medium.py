"""Medium architecture construction and the unchanged Nano and production paths."""

import torch

from app.research.airportvisionnet.model import AirportVisionNet
from app.research.airportvisionnet.v2.criterion import set_criterion
from app.research.airportvisionnet.v2.family import NANO_PARAMETERS, build, medium_config
from app.research.airportvisionnet.v2.medium_train import MEDIUM_PARAMETERS, TARGETS
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES


def test_medium_matches_the_family_configuration() -> None:
    config = medium_config()
    model = build("medium")
    assert model.parameter_count() == MEDIUM_PARAMETERS == 5_301_735
    assert config.stem_channels == 48
    assert config.stage_channels == (96, 160, 256)
    assert config.residual_depth == 1
    assert config.fused_channels == 96
    assert config.decoder_dim == 256
    assert config.decoder_heads == 8
    assert config.decoder_layers == 3
    assert config.decoder_ffn == 512
    assert config.queries == 64
    assert config.decoder_dim % config.decoder_heads == 0


def test_medium_forward_and_loss_are_finite() -> None:
    torch.manual_seed(0)
    model = build("medium")
    outputs = model(torch.rand(2, 3, 64, 64))
    assert outputs["logits"].shape == (2, 64, len(DETECTION_CLASSES) + 1)
    assert outputs["boxes"].shape == (2, 64, 4)
    assert outputs["weights"].shape[1:] == (8, 64, 8 * 8 + 4 * 4 + 2 * 2)
    assert torch.isfinite(outputs["logits"]).all()
    assert torch.isfinite(outputs["boxes"]).all()
    assert float(outputs["boxes"].detach().min()) >= 0.0
    assert float(outputs["boxes"].detach().max()) <= 1.0
    supervised = torch.zeros(len(DETECTION_CLASSES), dtype=torch.bool)
    supervised[0] = True
    target = {
        "labels": torch.tensor([0]),
        "boxes": torch.tensor([[8.0, 8.0, 40.0, 30.0]]),
        "ignore_boxes": torch.zeros((0, 4)),
        "supervised": supervised,
    }
    loss = set_criterion(
        outputs,
        [target, target],
        (64, 64),
        background_norm="matched",
        attention_weight=1.0,
        attention_sigma=0.01,
    )
    loss.total.backward()
    assert torch.isfinite(loss.total)
    assert any(parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters())


def test_nano_and_production_stay_isolated() -> None:
    assert build("nano").parameter_count() == NANO_PARAMETERS == 822_407
    production = AirportVisionNet()
    assert len(production.detection_heads) == 3
    assert production.segmentation_head is not None


def test_medium_targets_were_frozen_at_the_stated_thresholds() -> None:
    assert TARGETS["meaningful"]["ap50"] == 0.04
    assert TARGETS["meaningful"]["ap50To95"] == 0.01
    assert TARGETS["pilot"]["ap50"] == 0.10
    assert TARGETS["strong"]["medianCenterPxMax"] == 20.0
    assert TARGETS["precisionFloor"] == 0.062934
    assert TARGETS["optimizationRule"].startswith("If the median clip scale")
