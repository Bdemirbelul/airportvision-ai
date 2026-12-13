"""Model profiles. Base, Large, and XL use the same contracts at different width and depth."""

from __future__ import annotations

from app.research.airportvisionnet.v1.config import ModelConfig
from app.research.airportvisionnet.v1.model import AirportVisionNetV1


def base_config(**overrides: object) -> ModelConfig:
    values: dict[str, object] = dict(
        name="base",
        stem_channels=48,
        stage_channels=(96, 192, 320, 448),
        stage_depths=(3, 4, 6, 3),
        fused_channels=160,
        fusion_depth=1,
        drop_path_rate=0.05,
    )
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def large_config(**overrides: object) -> ModelConfig:
    values: dict[str, object] = dict(
        name="large",
        stem_channels=64,
        stage_channels=(128, 256, 384, 512),
        stage_depths=(3, 4, 6, 3),
        fused_channels=192,
        fusion_depth=2,
        drop_path_rate=0.1,
    )
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def xl_config(**overrides: object) -> ModelConfig:
    values: dict[str, object] = dict(
        name="xl",
        stem_channels=80,
        stage_channels=(160, 320, 480, 640),
        stage_depths=(3, 5, 8, 4),
        fused_channels=224,
        fusion_depth=2,
        drop_path_rate=0.15,
    )
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


def toy_config(**overrides: object) -> ModelConfig:
    """Small contract-complete network for shape and gradient tests. Not a profile."""
    values: dict[str, object] = dict(
        name="toy",
        stem_channels=16,
        stage_channels=(16, 16, 16, 16),
        stage_depths=(1, 1, 1, 1),
        fused_channels=16,
        num_classes=1,
        reg_max=8,
        expansion=1,
        kernel_size=3,
        fusion_depth=1,
        drop_path_rate=0.0,
        distance_prior_bin=2,
    )
    values.update(overrides)
    return ModelConfig(**values)  # type: ignore[arg-type]


_BUILDERS = {"base": base_config, "large": large_config, "xl": xl_config}


def v11_level_bias_parameters(reg_max: int = 32) -> int:
    """Four levels, four sides, ``reg_max + 1`` bins. Independent of width and depth."""
    if reg_max < 1:
        raise ValueError("reg_max must be positive.")
    return 4 * 4 * (int(reg_max) + 1)


def v11_config(profile: str, **overrides: object) -> ModelConfig:
    """v1.1 research config. v1.0 ``build`` stays on the stride frame with no level bias."""
    if profile not in _BUILDERS:
        raise ValueError(f"Unknown profile {profile!r}. Expected one of {sorted(_BUILDERS)}.")
    values: dict[str, object] = {
        "distance_frame": "reference",
        "reference_canvas": 640,
        "level_distance_bias": True,
    }
    values.update(overrides)
    return _BUILDERS[profile](**values)


def build(profile: str, **overrides: object) -> AirportVisionNetV1:
    if profile not in _BUILDERS:
        raise ValueError(f"Unknown profile {profile!r}. Expected one of {sorted(_BUILDERS)}.")
    return AirportVisionNetV1(_BUILDERS[profile](**overrides))
