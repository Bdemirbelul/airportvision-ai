"""AirportVisionNet v1 detector.

The backbone, bidirectional neck, and shared heads are one forward. The
classification logit is the only score.
"""

from __future__ import annotations

import torch
from torch import nn

from app.research.airportvisionnet.v1.backbone import Backbone
from app.research.airportvisionnet.v1.config import ModelConfig, assert_resolution_divisible
from app.research.airportvisionnet.v1.heads import DetectionHeads
from app.research.airportvisionnet.v1.initialization import initialize
from app.research.airportvisionnet.v1.neck import BidirectionalNeck


class AirportVisionNetV1(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = Backbone(config)
        self.neck = BidirectionalNeck(config)
        self.heads = DetectionHeads(config)
        initialize(self, config)

    def forward(self, images: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("The detector expects an NCHW RGB batch.")
        assert_resolution_divisible(int(images.shape[-2]), int(images.shape[-1]))
        features = self.backbone(images)
        fused = self.neck(features)
        return self.heads(fused)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def save_detector(model: AirportVisionNetV1, path: str) -> None:
    """Write weights and the config. No optimizer state is stored."""
    torch.save(
        {"schema": "airportvisionnet-v1", "config": model.config.to_dict(), "state_dict": model.state_dict()},
        path,
    )


def load_detector(path: str) -> AirportVisionNetV1:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "airportvisionnet-v1":
        raise ValueError("This file is not an AirportVisionNet v1 checkpoint.")
    config = ModelConfig(**payload["config"])
    model = AirportVisionNetV1(config)
    model.load_state_dict(payload["state_dict"])
    return model
