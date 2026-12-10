"""Sub-cell geometry helpers for AirportVisionNet v0.2.

The global attention bank stays on strides 8, 16, and 32. These helpers sample
a local window or pack a finer map into the existing stride-8 cells. Neither
path appends tokens.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def global_token_count(height: int, width: int) -> int:
    """Token count of the stride-8/16/32 bank. Stride 4 is not included."""
    if height % 32 or width % 32 or height < 32 or width < 32:
        raise ValueError("Token counts are defined for multiples of 32.")
    return (height // 8) * (width // 8) + (height // 16) * (width // 16) + (height // 32) * (width // 32)


def space_to_depth(features: torch.Tensor, block: int) -> torch.Tensor:
    """Pack a ``block`` by ``block`` neighborhood into channels.

    Output channel order for input channel ``c`` and block offsets ``(by, bx)``
    is ``(c * block + by) * block + bx``. The top-left sample of each block is
    the first channel of that input channel. ``H`` and ``W`` must divide ``block``.
    """
    if features.ndim != 4 or block < 1:
        raise ValueError("Space-to-depth expects NCHW features and a positive block.")
    batch, channels, height, width = features.shape
    if height % block or width % block:
        raise ValueError(f"Feature size {(height, width)} is not divisible by {block}.")
    folded = features.view(batch, channels, height // block, block, width // block, block)
    packed = folded.permute(0, 1, 3, 5, 2, 4).contiguous()
    return packed.view(batch, channels * block * block, height // block, width // block)


def feature_index(pixel: torch.Tensor, feature_size: int, image_size: int) -> torch.Tensor:
    """Feature-pixel coordinate of an image edge coordinate.

    Pixel ``i`` covers edges ``[i, i + 1)``. Feature cell ``j`` on a map that
    divides the image evenly covers edges ``[j * stride, (j + 1) * stride)``.
    """
    if feature_size < 1 or image_size < 1:
        raise ValueError("Feature and image sizes must be positive.")
    return pixel * feature_size / image_size - 0.5


def local_sample(images: torch.Tensor, centers: torch.Tensor, window: float, out_size: int) -> torch.Tensor:
    """Differentiable crop around each center.

    ``images`` is ``(N, C, H, W)``. ``centers`` is ``(N, P, 2)`` in edge-pixel
    ``(x, y)``. The crop covers ``window`` pixels and is resampled to
    ``out_size``. Samples outside the image are zero. Gradients flow into the
    image and into the centers.
    """
    if images.ndim != 4 or centers.ndim != 3 or centers.shape[-1] != 2:
        raise ValueError("Local sampling expects NCHW images and (N, P, 2) centers.")
    if window <= 0 or out_size < 1:
        raise ValueError("The local window and output size must be positive.")
    batch, _channels, height, width = images.shape
    points = centers.shape[1]
    offsets = (torch.arange(out_size, device=images.device, dtype=images.dtype) + 0.5) * (window / out_size) - window / 2
    # (1, 1, out) + (N, P, 1) -> (N, P, out)
    xs = centers[..., 0].unsqueeze(-1) + offsets
    ys = centers[..., 1].unsqueeze(-1) + offsets
    # Edge coordinate e corresponds to grid_sample pixel index e - 0.5.
    grid_x = 2.0 * xs / width - 1.0
    grid_y = 2.0 * ys / height - 1.0
    grid = torch.stack(
        (
            grid_x.unsqueeze(-2).expand(batch, points, out_size, out_size),
            grid_y.unsqueeze(-1).expand(batch, points, out_size, out_size),
        ),
        dim=-1,
    )
    flat_images = images.unsqueeze(1).expand(batch, points, -1, height, width).reshape(batch * points, -1, height, width).contiguous()
    sampled = F.grid_sample(
        flat_images,
        grid.reshape(batch * points, out_size, out_size, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return sampled.view(batch, points, sampled.shape[1], out_size, out_size)


class LocalRefiner(nn.Module):
    """Query-independent residual on a coarse box, read from a local crop.

    The last layer starts at zero. A zero residual leaves the coarse center
    and the coarse width and height unchanged.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        if channels < 1:
            raise ValueError("The local refiner needs at least one channel.")
        self.encoder = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(32, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        """Return ``(dx, dy, log width scale, log height scale)``.

        ``dx`` and ``dy`` are fractions of the crop window, not pixels.
        """
        leading = crops.shape[:-3]
        channels = crops.shape[-3]
        flat = crops.reshape(-1, channels, crops.shape[-2], crops.shape[-1])
        pooled = self.encoder(flat).flatten(1)
        return self.head(pooled).view(*leading, 4)


def bound_local_residual(residual: torch.Tensor, scale_limit: float = 2.0) -> torch.Tensor:
    """Keep the center update inside the crop and the size factor finite.

    A zero residual is unchanged. The offset is ``tanh`` of half the window,
    so the corrected center stays inside the sampled crop. Log size scales
    are clamped to ``[-scale_limit, scale_limit]``.
    """
    if residual.shape[-1] != 4 or scale_limit <= 0:
        raise ValueError("A local residual has four values and a positive scale limit.")
    offset = residual[..., :2].tanh() * 0.5
    scale = residual[..., 2:].clamp(-scale_limit, scale_limit)
    return torch.cat((offset, scale), dim=-1)


def apply_residual(coarse: torch.Tensor, residual: torch.Tensor, window: float) -> torch.Tensor:
    """Apply a local residual to normalized or pixel ``cxcywh`` boxes.

    ``coarse`` and the returned box are in the same unit. ``window`` is the
    crop side in that same unit. Width and height are multiplied by
    ``exp(log scale)`` and clamped away from zero.
    """
    if coarse.shape[-1] != 4 or residual.shape[-1] != 4:
        raise ValueError("Residuals apply to cxcywh boxes.")
    dx = residual[..., 0] * window
    dy = residual[..., 1] * window
    width = coarse[..., 2] * residual[..., 2].exp().clamp(min=1e-3, max=1e3)
    height = coarse[..., 3] * residual[..., 3].exp().clamp(min=1e-3, max=1e3)
    return torch.stack((coarse[..., 0] + dx, coarse[..., 1] + dy, width, height), dim=-1)


class QueryLocalRefiner(nn.Module):
    """Local crop plus the query vector. The last layer starts at zero."""

    def __init__(self, channels: int, query_dim: int) -> None:
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.query = nn.Linear(query_dim, 32)
        self.head = nn.Linear(64, 4)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, crops: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
        leading = crops.shape[:-3]
        flat = crops.reshape(-1, crops.shape[-3], crops.shape[-2], crops.shape[-1])
        spatial = self.spatial(flat).flatten(1)
        mixed = torch.cat((spatial, self.query(queries.reshape(-1, queries.shape[-1]))), dim=-1)
        return self.head(mixed).view(*leading, 4)


class SubcellExperiment(nn.Module):
    """Screened variants. The library default remains AirportVisionNet v0.2.1.

    ``phase`` adds a zero-initialized projection of stride-4 cells packed into
    the existing stride-8 tokens. ``local`` reads a 32 px window of the stride-2
    map at the coarse center and adds a bounded residual. Neither adds tokens.
    """

    def __init__(self, kind: str, window: float = 32.0) -> None:
        super().__init__()
        if kind not in {"phase", "local"}:
            raise ValueError("The sub-cell screen is 'phase' or 'local'.")
        if window <= 0:
            raise ValueError("The local window must be positive.")
        from app.research.airportvisionnet.v2.model import AirportVisionNetV2

        self.kind = kind
        self.backbone = AirportVisionNetV2()
        self.encoder = self.backbone.encoder
        self.decoder = self.backbone.decoder
        self.config = self.backbone.config
        self.window = float(window)
        self.pack = nn.Conv2d(64, 32, 1) if kind == "phase" else None
        self.refiner = QueryLocalRefiner(16, self.config.decoder_dim) if kind == "local" else None
        if self.pack is not None:
            nn.init.zeros_(self.pack.weight)
            nn.init.zeros_(self.pack.bias)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def features(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        encoder = self.encoder
        stride2 = encoder.stride2(images)
        raw4 = encoder.stride4(stride2)
        raw8 = encoder.stride8(raw4)
        raw16 = encoder.stride16(raw8)
        raw32 = encoder.stride32(raw16)
        fused4, fused8, fused16, fused32 = encoder.pyramid((raw4, raw8, raw16, raw32))
        if self.pack is not None:
            fused8 = fused8 + self.pack(space_to_depth(raw4, 2))
        return {"stride2": stride2, "stride4": fused4, "stride8": fused8, "stride16": fused16, "stride32": fused32}

    def forward(self, images: torch.Tensor, *, pool: bool = False) -> dict[str, object]:
        features = self.features(images)
        if pool:
            features = {name: value.mean(dim=(-2, -1), keepdim=True).expand_as(value) for name, value in features.items()}
        hidden: dict[str, torch.Tensor] = {}
        handle = None
        if self.refiner is not None:

            def _capture(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                hidden["queries"] = output

            handle = self.decoder.final_norm.register_forward_hook(_capture)
        try:
            detected = self.decoder({name: features[name] for name in ("stride8", "stride16", "stride32")})
        finally:
            if handle is not None:
                handle.remove()
        boxes = detected["boxes"]
        if self.refiner is not None:
            queries = hidden["queries"]
            height, width = int(images.shape[-2]), int(images.shape[-1])
            centers = torch.stack((boxes[..., 0] * width, boxes[..., 1] * height), dim=-1)
            scale = features["stride2"].shape[-1] / width
            crops = local_sample(features["stride2"].float(), centers.float() * scale, self.window * scale, 16)
            residual = self.refiner(crops, queries.float())
            residual = bound_local_residual(residual)
            pixel = torch.stack((boxes[..., 0] * width, boxes[..., 1] * height, boxes[..., 2] * width, boxes[..., 3] * height), dim=-1)
            refined = apply_residual(pixel.float(), residual, self.window)
            boxes = refined / refined.new_tensor((width, height, width, height))
        return {
            "version": f"0.2.4-{self.kind}",
            "logits": detected["logits"],
            "boxes": boxes,
            "features": {name: features[name] for name in ("stride4", "stride8", "stride16", "stride32")},
            "weights": detected["weights"],
            "coordinates": detected["coordinates"],
            "queries": self.config.queries,
            "classes": self.config.classes,
        }
