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

    def _check_images(self, images: torch.Tensor) -> None:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("The detector expects an NCHW RGB batch.")
        assert_resolution_divisible(int(images.shape[-2]), int(images.shape[-1]))

    def extract_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the backbone once. The result is P2, P3, P4, and P5."""
        self._check_images(images)
        return self.backbone(images)

    def fuse_features(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Bidirectional neck. Does not run the backbone again."""
        return self.neck(features)

    def predict_detections(self, fused: tuple[torch.Tensor, ...]) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        """Detection heads on fused maps. This is the RGB-only prediction."""
        return self.heads(fused)

    def forward(self, images: torch.Tensor) -> dict[str, list[torch.Tensor] | torch.Tensor]:
        return self.predict_detections(self.fuse_features(self.extract_features(images)))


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
