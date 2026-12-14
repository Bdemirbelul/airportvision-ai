"""Shared AirportVisionNet v1.2 learning core.

Base, Large, and XL are one detector. Capacity axes are width, depth, fusion
repeats, and stochastic depth. Geometry, assignment, classification, regression,
supervision, and decoding are the same functions. Historical modes stay
explicit so a v1.0 or v1.1 checkpoint is not silently reinterpreted.

Importing this module does not construct an optimizer and does not train.
"""

from __future__ import annotations

from app.research.airportvisionnet.v1.config import STRIDES, ModelConfig
from app.research.airportvisionnet.v1.model import AirportVisionNetV1, parameter_count
from app.research.airportvisionnet.v1.registry import base_config, large_config, v11_level_bias_parameters, xl_config

PROFILE_BUILDERS = {"base": base_config, "large": large_config, "xl": xl_config}

# Legitimate capacity differences. Everything else is shared.
PROFILE_CAPACITY: dict[str, dict[str, object]] = {
    "base": {
        "stem_channels": 48,
        "stage_channels": (96, 192, 320, 448),
        "stage_depths": (3, 4, 6, 3),
        "fused_channels": 160,
        "fusion_depth": 1,
        "drop_path_rate": 0.05,
        "v1_0_parameters": 14_358_116,
        "v1_1_parameters": 14_358_116 + v11_level_bias_parameters(),
    },
    "large": {
        "stem_channels": 64,
        "stage_channels": (128, 256, 384, 512),
        "stage_depths": (3, 4, 6, 3),
        "fused_channels": 192,
        "fusion_depth": 2,
        "drop_path_rate": 0.10,
        "v1_0_parameters": 23_449_904,
        "v1_1_parameters": 23_449_904 + v11_level_bias_parameters(),
    },
    "xl": {
        "stem_channels": 80,
        "stage_channels": (160, 320, 480, 640),
        "stage_depths": (3, 5, 8, 4),
        "fused_channels": 224,
        "fusion_depth": 2,
        "drop_path_rate": 0.15,
        "v1_0_parameters": 40_880_624,
        "v1_1_parameters": 40_880_624 + v11_level_bias_parameters(),
    },
}

# Opt-in modes. ``build`` and ``v11_config`` are unchanged.
LEARNING_MODES: dict[str, dict[str, object]] = {
    "v1.0": {
        "distance_frame": "stride",
        "level_distance_bias": False,
        "background_strategy": "quality_focal",
        "role": "Campaign A geometry and all-cell quality focal loss",
    },
    "b1": {
        "distance_frame": "stride",
        "level_distance_bias": False,
        "background_strategy": "hard_negative_per_class",
        "role": "Campaign B1 supervision on the v1.0 stride frame",
    },
    "v1.1": {
        "distance_frame": "reference",
        "level_distance_bias": True,
        "background_strategy": "quality_focal",
        "role": "v1.1 reference frame and all-cell quality focal loss",
    },
    "v1.2": {
        "distance_frame": "reference",
        "level_distance_bias": True,
        "background_strategy": "hard_negative_per_class",
        "role": "Reference-frame geometry with the B1 per-class hard-negative rule",
    },
}

SHARED_ACTIVE = (
    "group_norm",
    "silu",
    "residual_blocks",
    "bidirectional_fusion",
    "shared_detection_towers",
    "classification_is_only_score",
    "distribution_focal_regression",
    "half_cell_offset",
    "quality_focal_positive_target",
    "partial_label_mask",
    "ignore_regions",
    "source_coordinate_restoration",
    "classwise_nms",
)

# v1.1 campaign left these off. They exist in the shared loss and sampler.
SHARED_DISABLED_IN_V11 = (
    "hard_negative_per_class",
    "inverse_sqrt_class_weights",
    "class_balanced_sampler",
    "small_object_zoom",
)


def config_for(profile: str, mode: str, **overrides: object) -> ModelConfig:
    """One profile at one historical mode. Does not train."""
    if profile not in PROFILE_BUILDERS:
        raise ValueError(f"Unknown profile {profile!r}.")
    if mode not in LEARNING_MODES:
        raise ValueError(f"Unknown learning mode {mode!r}.")
    values = dict(LEARNING_MODES[mode])
    values.pop("role", None)
    values.update(overrides)
    return PROFILE_BUILDERS[profile](**values)


def build_mode(profile: str, mode: str, **overrides: object) -> AirportVisionNetV1:
    return AirportVisionNetV1(config_for(profile, mode, **overrides))


def measured_parameter_counts() -> dict[str, dict[str, int]]:
    """Count parameters of the constructed modules. No optimizer and no data."""
    counts: dict[str, dict[str, int]] = {}
    for profile in ("base", "large", "xl"):
        historical = parameter_count(build_mode(profile, "v1.0"))
        reference = parameter_count(build_mode(profile, "v1.1"))
        expected_bias = v11_level_bias_parameters()
        if reference - historical != expected_bias:
            raise RuntimeError(
                f"{profile} reference-frame parameter delta is {reference - historical}, expected {expected_bias}."
            )
        counts[profile] = {"v1.0": historical, "v1.1": reference, "level_bias": expected_bias}
    return counts


def parity_rows() -> list[dict[str, str]]:
    """Mechanism states. Shared code paths are not profile forks."""
    rows = [{"mechanism": name, "state": "shared-and-active"} for name in SHARED_ACTIVE]
    rows.extend({"mechanism": name, "state": "shared-but-disabled-in-v1.1-campaign"} for name in SHARED_DISABLED_IN_V11)
    rows.extend(
        [
            {"mechanism": "channel_widths", "state": "intentionally-different"},
            {"mechanism": "stage_depths", "state": "intentionally-different"},
            {"mechanism": "fusion_repeats", "state": "intentionally-different"},
            {"mechanism": "stochastic_depth", "state": "intentionally-different"},
            {"mechanism": "distance_frame", "state": "mode-specific"},
            {"mechanism": "level_distance_bias", "state": "mode-specific"},
            {"mechanism": "background_strategy", "state": "mode-specific"},
            {"mechanism": "strides", "state": "shared-and-active"},
        ]
    )
    if STRIDES != (4, 8, 16, 32):
        raise RuntimeError("The shared stride contract changed.")
    return rows


def classify_state_dict(
    source: dict[str, object],
    destination: dict[str, object],
    *,
    source_profile: str,
    destination_profile: str,
    source_frame: str,
    destination_frame: str,
) -> dict[str, object]:
    """Name every tensor as loaded, shape-mismatch, skipped, or newly initialized.

    This does not copy weights and does not claim a cross-profile map is
    function-preserving. Different profiles are incompatible.
    """
    source_names = set(source)
    destination_names = set(destination)
    loaded: list[str] = []
    mismatched: list[str] = []
    for name in sorted(source_names & destination_names):
        left = source[name]
        right = destination[name]
        left_shape = tuple(getattr(left, "shape", ()))
        right_shape = tuple(getattr(right, "shape", ()))
        if left_shape == right_shape:
            loaded.append(name)
        else:
            mismatched.append(name)
    skipped = sorted(source_names - destination_names)
    new = sorted(destination_names - source_names)
    compatible = (
        source_profile == destination_profile
        and source_frame == destination_frame
        and not mismatched
        and not skipped
        and not new
    )
    return {
        "compatible_exact": compatible,
        "function_preserving_across_profiles": False,
        "source_profile": source_profile,
        "destination_profile": destination_profile,
        "source_frame": source_frame,
        "destination_frame": destination_frame,
        "loaded": loaded,
        "shape_mismatch": mismatched,
        "skipped": skipped,
        "newly_initialized": new,
    }


def proposed_primary_campaign() -> dict[str, object]:
    """One future campaign. ``executes`` and ``training_authorized`` stay false."""
    plan = {
        "name": "v12-base-reference-b1-objective",
        "executes": False,
        "training_authorized": False,
        "profile": "base",
        "mode": "v1.2",
        "parameters": PROFILE_CAPACITY["base"]["v1_1_parameters"],
        "initialization": "migrated-b1-stride-weights",
        "source_checkpoint": "runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt",
        "optimizer_state": "fresh",
        "trained_reference_frame": False,
        "level_distance_bias": "zero",
        "background_strategy": "hard_negative_per_class",
        "class_balance": "inverse_sqrt",
        "sampler_policy": "class_balanced",
        "small_object_focus": 0.0,
        "distance_frame": "reference",
        "reference_canvas": 640,
        "resolution": 640,
        "resolution_schedule": None,
        "batch_size": 1,
        "accumulation": 8,
        "effective_batch_size": 8,
        "learning_rate": 1.0e-5,
        "min_lr_ratio": 0.1,
        "weight_decay": 0.05,
        "decay_policy": "matrix",
        "warmup_steps": 100,
        "max_updates": 2000,
        "seed": 4101,
        "primary_metric": "source-space ranked AP50 at 640",
        "comparison_checkpoint": "campaign-b1-update-2000 source-space 0.045923793407148646",
        "why_not_large": "Matched 2000-update v1.1 Base and Large differed by about 0.002 AP50, both far below B1.",
        "why_not_xl": "XL was never trained. Parameter count is not evidence.",
    }
    if plan["executes"] or plan["training_authorized"]:
        raise RuntimeError("The v1.2 plan must not authorize training.")
    return plan
