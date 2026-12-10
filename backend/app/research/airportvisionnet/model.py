"""AirportVisionNet 0.1.

The research note proposed a YOLO11m initialization. This module does not
load those weights. It uses the same data flow: a stride pyramid, an FPN-style
sum, a detection head, and a semantic head on the finest fused map.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from app.research.airportvisionnet.geometry import SIZE_TRANSFORMS, decode_size
from app.research.airportvisionnet.vocabulary import DETECTION_CLASSES, SEGMENTATION_CLASSES


@dataclass(frozen=True)
class AirportVisionNetConfig:
    stem_channels: int = 16
    stage_channels: tuple[int, int, int] = (32, 64, 96)
    residual_depth: int = 1
    fused_channels: int = 32
    box_encoding: str = "ltrb"
    center_offset_limit: float = 0.5
    prediction_slots: int = 1
    size_transform: str = "exp_clamp"

    def __post_init__(self) -> None:
        if self.size_transform not in SIZE_TRANSFORMS:
            raise ValueError(f"Unknown size transform {self.size_transform}.")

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
    def __init__(
        self,
        channels: int,
        classes: int,
        box_encoding: str = "ltrb",
        center_offset_limit: float = 0.5,
        prediction_slots: int = 1,
        size_transform: str = "exp_clamp",
    ) -> None:
        super().__init__()
        if box_encoding not in {"ltrb", "center"}:
            raise ValueError(f"Unknown box encoding {box_encoding}.")
        if center_offset_limit <= 0:
            raise ValueError("The center offset limit must be positive.")
        if prediction_slots < 1:
            raise ValueError("A detection head needs at least one slot.")
        if size_transform not in SIZE_TRANSFORMS:
            raise ValueError(f"Unknown size transform {size_transform}.")
        self.box_encoding = box_encoding
        self.center_offset_limit = float(center_offset_limit)
        self.prediction_slots = int(prediction_slots)
        self.size_transform = size_transform
        self.stem = ConvBNAct(channels, channels)
        self.box = nn.Conv2d(channels, 4 * self.prediction_slots, 1)
        self.objectness = nn.Conv2d(channels, self.prediction_slots, 1)
        self.logits = nn.Conv2d(channels, classes * self.prediction_slots, 1)
        nn.init.constant_(self.objectness.bias, -4.0)
        nn.init.constant_(self.logits.bias, -4.0)

    def _decode_box(self, raw: torch.Tensor) -> torch.Tensor:
        if self.prediction_slots == 1:
            if self.box_encoding == "center":
                # Half-cell offset reaches every image point from its nearest cell.
                # Width and height stay positive and are measured in stride units.
                limit = self.center_offset_limit
                return torch.cat(
                    (
                        torch.tanh(raw[:, 0:1]) * limit,
                        torch.tanh(raw[:, 1:2]) * limit,
                        decode_size(raw[:, 2:4], self.size_transform),
                    ),
                    dim=1,
                )
            return decode_size(raw, self.size_transform)
        batch, _channels, height, width = raw.shape
        raw = raw.view(batch, self.prediction_slots, 4, height, width)
        if self.box_encoding == "center":
            limit = self.center_offset_limit
            return torch.cat(
                (
                    torch.tanh(raw[:, :, 0:1]) * limit,
                    torch.tanh(raw[:, :, 1:2]) * limit,
                    decode_size(raw[:, :, 2:4], self.size_transform),
                ),
                dim=2,
            )
        return decode_size(raw, self.size_transform)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.stem(features)
        logit = self.box(hidden)
        distances = self._decode_box(logit)
        # Same weights, detached features. An overlap loss on this tensor updates
        # the box convolution and does not step the stem or the backbone.
        stopped = self._decode_box(self.box(hidden.detach()))
        objectness = self.objectness(hidden)
        objectness_head = self.objectness(hidden.detach())
        logits = self.logits(hidden)
        if self.prediction_slots > 1:
            batch, _channels, height, width = logits.shape
            logits = logits.view(batch, self.prediction_slots, -1, height, width)
        # The detached objectness copy lets a quarantine prior update this conv
        # without sending that gradient through the shared stem and backbone.
        return {
            "box": distances,
            "box_stopped": stopped,
            "box_logit": logit,
            "objectness": objectness,
            "objectness_head": objectness_head,
            "logits": logits,
        }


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
            DetectionHead(
                self.config.fused_channels,
                self.config.detection_classes,
                self.config.box_encoding,
                self.config.center_offset_limit,
                self.config.prediction_slots,
                self.config.size_transform,
            )
            for _ in range(3)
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
            "box_encoding": self.config.box_encoding,
            "center_offset_limit": self.config.center_offset_limit,
            "prediction_slots": self.config.prediction_slots,
            "size_transform": self.config.size_transform,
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


def load_detection_state(model: AirportVisionNet, payload: dict) -> None:
    """Load a detection checkpoint only when its size transform matches.

    A payload without ``sizeTransform`` is the historical ``exp_clamp`` head.
    Bare weight tensors have no metadata and are refused, so an initialization
    tensor is not treated as a trained head.
    """
    if not isinstance(payload, dict):
        raise TypeError("A detection checkpoint must be a mapping.")
    if payload and all(torch.is_tensor(value) for value in payload.values()):
        raise ValueError(
            "Bare weight tensors have no sizeTransform. Refusing to load a detection head without that metadata."
        )
    recorded = str(payload.get("sizeTransform", "exp_clamp"))
    expected = model.config.size_transform
    if recorded != expected:
        raise ValueError(f"Checkpoint size transform is {recorded}, model is {expected}.")
    if isinstance(payload.get("model"), dict):
        state = payload["model"]
    elif isinstance(payload.get("state"), dict):
        state = payload["state"]
    else:
        raise ValueError("Checkpoint has no model or state weights.")
    model.load_state_dict(state)
