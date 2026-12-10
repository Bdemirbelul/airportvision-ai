"""AirportVisionNet v0.2.

The encoder exposes multi-scale features. The query decoder predicts a class
distribution, including an explicit no-object logit, and a normalized box.
No segmentation head is attached.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES
from app.research.airportvisionnet.v2.decoder import QueryDecoder
from app.research.airportvisionnet.v2.encoder import VisualEncoder


@dataclass(frozen=True)
class AirportVisionNetV2Config:
    stem_channels: int = 16
    stage_channels: tuple[int, int, int] = (32, 64, 96)
    residual_depth: int = 1
    fused_channels: int = 32
    decoder_dim: int = 128
    decoder_heads: int = 4
    decoder_layers: int = 2
    decoder_ffn: int = 256
    queries: int = 64

    @property
    def classes(self) -> int:
        return len(DETECTION_CLASSES)


class AirportVisionNetV2(nn.Module):
    def __init__(self, config: AirportVisionNetV2Config | None = None) -> None:
        super().__init__()
        self.config = config or AirportVisionNetV2Config()
        self.encoder = VisualEncoder(
            self.config.stem_channels,
            self.config.stage_channels,
            self.config.residual_depth,
            self.config.fused_channels,
        )
        self.decoder = QueryDecoder(
            self.config.fused_channels,
            self.config.classes,
            self.config.decoder_dim,
            self.config.decoder_heads,
            self.config.decoder_layers,
            self.config.decoder_ffn,
            self.config.queries,
        )

    def forward(self, images: torch.Tensor) -> dict[str, object]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("AirportVisionNet v0.2 expects NCHW images with 3 channels.")
        if images.shape[-1] % 32 or images.shape[-2] % 32:
            raise ValueError("The input height and width must be multiples of 32.")
        features = self.encoder(images)
        detected = self.decoder(features)
        return {
            "version": "0.2.1",
            "logits": detected["logits"],
            "boxes": detected["boxes"],
            "features": features,
            "weights": detected["weights"],
            "coordinates": detected["coordinates"],
            "queries": self.config.queries,
            "classes": self.config.classes,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
