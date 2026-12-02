"""AirportVision-Seg v2.

This is a custom encoder-decoder. It does not load a pretrained backbone.
v1 remains AirportVisionSeg in experiment.py and is not changed by this module.

The stem stays at the input resolution so a one-pixel object is not discarded
by the first stride. Each decoder stage concatenates the matching encoder map.
The bottleneck fuses three dilated branches with a global pooled branch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURE = {
    "name": "AirportVision-Seg v2",
    "pretrained": False,
    "stem": "Full-resolution 3x3 convolution, batch norm, ReLU, and one residual block at 32 channels.",
    "encoder": "Four stride-2 residual stages with 64, 128, 256, and 256 channels.",
    "skips": "Each decoder stage concatenates the encoder map from the same resolution, then applies a 3x3 projection and a residual block.",
    "multiScale": "Bottleneck fusion of 3x3 convolutions at dilation 1, 2, and 4, plus a global average-pooled branch, projected back to 256 channels.",
    "decoder": "Bilinear upsampling to the skip resolution. The final 1x1 head predicts class logits at the input resolution.",
    "normalization": "BatchNorm2d",
}


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = features
        hidden = self.act(self.norm1(self.conv1(features)))
        hidden = self.norm2(self.conv2(hidden))
        return self.act(residual + hidden)


class EncoderDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.block = ResidualBlock(out_channels)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.block(self.down(features))


class MultiScaleFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        branch = channels // 4
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channels, branch, 3, padding=dilation, dilation=dilation, bias=False),
                    nn.BatchNorm2d(branch),
                    nn.ReLU(),
                )
                for dilation in (1, 2, 4)
            ]
        )
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, branch, 1, bias=True),
            nn.ReLU(),
        )
        self.project = nn.Sequential(
            nn.Conv2d(branch * 4, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.global_pool(features)
        pooled = F.interpolate(pooled, size=features.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([branch(features) for branch in self.branches] + [pooled], dim=1)
        return self.project(fused)


class SkipFuse(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )
        self.block = ResidualBlock(out_channels)

    def forward(self, decoded: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        decoded = F.interpolate(decoded, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(self.project(torch.cat([decoded, skip], dim=1)))


class AirportVisionSegV2(nn.Module):
    """Encoder-decoder with full-resolution stem, concatenated skips, and multi-scale fusion."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            ResidualBlock(32),
        )
        self.enc1 = EncoderDown(32, 64)
        self.enc2 = EncoderDown(64, 128)
        self.enc3 = EncoderDown(128, 256)
        self.enc4 = EncoderDown(256, 256)
        self.context = MultiScaleFusion(256)
        self.dec3 = SkipFuse(256, 256, 128)
        self.dec2 = SkipFuse(128, 128, 64)
        self.dec1 = SkipFuse(64, 64, 32)
        self.dec0 = SkipFuse(32, 32, 32)
        self.head = nn.Conv2d(32, num_classes, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        full = self.stem(images)
        half = self.enc1(full)
        quarter = self.enc2(half)
        eighth = self.enc3(quarter)
        bottleneck = self.context(self.enc4(eighth))
        decoded = self.dec3(bottleneck, eighth)
        decoded = self.dec2(decoded, quarter)
        decoded = self.dec1(decoded, half)
        decoded = self.dec0(decoded, full)
        return self.head(decoded)
