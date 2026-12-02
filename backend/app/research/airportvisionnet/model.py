"""AirportVisionNet 0.1.

The research note proposed a YOLO11m initialization. This module does not
load those weights. It uses the same data flow: a stride pyramid, an FPN-style
sum, a detection head, and a semantic head on the finest fused map.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SEGMENTATION_CLASSES


@dataclass(frozen=True)
class AirportVisionNetConfig:
    stem_channels: int = 16
    stage_channels: tuple[int, int, int] = (32, 64, 96)
    residual_depth: int = 1
    fused_channels: int = 32

    @property
    def detection_classes(self) -> int:
        return len(DETECTION_CLASSES)

    @property
    def segmentation_classes(self) -> int:
        return len(SEGMENTATION_CLASSES)


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(images)))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = ConvBNAct(channels, channels)
        self.second = nn.Conv2d(channels, channels, 3, 1, 1, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = self.norm(self.second(self.first(features)))
        return self.act(features + residual)


class Stage(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, depth: int) -> None:
        super().__init__()
        self.down = ConvBNAct(in_channels, out_channels, stride=2)
        self.blocks = nn.Sequential(*(ResidualBlock(out_channels) for _ in range(depth)))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(features))


class FeaturePyramid(nn.Module):
    """F_i = Conv(P_i) + Upsample(Conv(P_{i+1})), then a 3×3 smooth."""

    def __init__(self, in_channels: tuple[int, ...], out_channels: int) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(channels, out_channels, 1, bias=False) for channels in in_channels)
        self.output = nn.ModuleList(nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False) for _ in in_channels)

    def forward(self, maps: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        projected = [layer(features) for layer, features in zip(self.lateral, maps, strict=True)]
        fused: list[torch.Tensor] = [projected[-1]]
        for index in range(len(projected) - 2, -1, -1):
            upsampled = nn.functional.interpolate(fused[0], size=projected[index].shape[-2:], mode="nearest")
            fused.insert(0, projected[index] + upsampled)
        return tuple(layer(features) for layer, features in zip(self.output, fused, strict=True))


class DetectionHead(nn.Module):
    def __init__(self, channels: int, classes: int) -> None:
        super().__init__()
        self.stem = ConvBNAct(channels, channels)
        self.box = nn.Conv2d(channels, 4, 1)
        self.objectness = nn.Conv2d(channels, 1, 1)
        self.logits = nn.Conv2d(channels, classes, 1)
        nn.init.constant_(self.objectness.bias, -4.0)
        nn.init.constant_(self.logits.bias, -4.0)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.stem(features)
        distances = self.box(hidden).clamp(-4.0, 4.0).exp()
        return {"box": distances, "objectness": self.objectness(hidden), "logits": self.logits(hidden)}


class AirportVisionNet(nn.Module):
    def __init__(self, config: AirportVisionNetConfig | None = None) -> None:
        super().__init__()
        self.config = config or AirportVisionNetConfig()
        stem = self.config.stem_channels
        c3, c4, c5 = self.config.stage_channels
        self.stride2 = ConvBNAct(3, stem, stride=2)
        self.stride4 = ConvBNAct(stem, stem, stride=2)
        self.stride8 = Stage(stem, c3, self.config.residual_depth)
        self.stride16 = Stage(c3, c4, self.config.residual_depth)
        self.stride32 = Stage(c4, c5, self.config.residual_depth)
        self.pyramid = FeaturePyramid((stem, c3, c4, c5), self.config.fused_channels)
        self.detection_heads = nn.ModuleList(
            DetectionHead(self.config.fused_channels, self.config.detection_classes) for _ in range(3)
        )
        self.segmentation_head = nn.Conv2d(self.config.fused_channels, self.config.segmentation_classes, 1)

    def forward(self, images: torch.Tensor) -> dict[str, object]:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError("AirportVisionNet expects NCHW images with 3 channels.")
        if images.shape[-1] % 32 or images.shape[-2] % 32:
            raise ValueError("The input height and width must be multiples of 32.")
        level4 = self.stride4(self.stride2(images))
        level8 = self.stride8(level4)
        level16 = self.stride16(level8)
        level32 = self.stride32(level16)
        fused4, fused8, fused16, fused32 = self.pyramid((level4, level8, level16, level32))
        detection = [
            head(features)
            for head, features in zip(self.detection_heads, (fused8, fused16, fused32), strict=True)
        ]
        return {
            "strides": (8, 16, 32),
            "detection": detection,
            "segmentation": self.segmentation_head(fused4),
            "segmentation_stride": 4,
        }

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def convolution_flops(model: nn.Module, images: torch.Tensor) -> int:
    """Count multiply and add operations in Conv2d layers for one forward pass."""
    total = 0
    handles = []

    def hook(module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total
        if isinstance(module, nn.Conv2d):
            _batch, _channels, height, width = output.shape
            total += (
                2
                * module.out_channels
                * (module.in_channels // module.groups)
                * module.kernel_size[0]
                * module.kernel_size[1]
                * height
                * width
            )

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook))
    model(images)
    for handle in handles:
        handle.remove()
    return total
