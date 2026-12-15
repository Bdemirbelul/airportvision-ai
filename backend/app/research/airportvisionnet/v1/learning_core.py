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
    "v1.3": {
        "distance_frame": "reference",
        "level_distance_bias": True,
        "background_strategy": "positive_relative",
        "role": "Reference frame with one positive-relative negative budget per class per image. Not a trained mode.",
    },
    "v1.4": {
        "distance_frame": "reference",
        "level_distance_bias": True,
        "background_strategy": "hybrid_background",
        "score_mode": "factorized",
        "assignment_mode": "task_aligned",
        "assignment_transition": "geometry_dominant",
        "localization_loss": "ciou",
        "quality_on_selected_negatives": True,
        "background_floor": 32,
        "background_cap": 64,
        "role": "Integrated Large candidate. Not a trained mode and not a measured AP50.",
    },
    "v1.5": {
        "distance_frame": "reference",
        "level_distance_bias": True,
        "background_strategy": "hybrid_background",
        "score_mode": "factorized",
        "assignment_mode": "task_aligned",
        "assignment_transition": "geometry_dominant",
        "localization_loss": "ciou",
        "quality_on_selected_negatives": True,
        "background_floor": 32,
        "background_cap": 128,
        "ranking_loss": "pairwise_capped",
        "role": "Final integrated Large candidate. Not a trained mode and not a measured AP50.",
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


LARGE_RECOVERY_CHECKPOINT = "runs/airportvisionnet-v1/v11-large-reference/update-8000.pt"
LARGE_RECOVERY_SHA256 = "2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8"
LARGE_RECOVERY_PARAMETERS = 23_450_432
LARGE_RECOVERY_OUTPUT = "runs/airportvisionnet-v1/v12-large-b1-learning-recovery"


def superseded_base_campaign() -> dict[str, object]:
    """Earlier Base proposal. The project owner did not select it."""
    return {
        "name": "v12-base-reference-b1-objective",
        "selected": False,
        "executes": False,
        "training_authorized": False,
        "profile": "base",
        "parameters": PROFILE_CAPACITY["base"]["v1_1_parameters"],
        "role": "scientific reference, not the primary recovery",
    }


def proposed_primary_campaign() -> dict[str, object]:
    """Large recovery. ``executes`` and ``training_authorized`` stay false."""
    plan = {
        "name": "v12-large-b1-learning-recovery",
        "selected": True,
        "executes": False,
        "training_authorized": False,
        "profile": "large",
        "mode": "v1.2",
        "parameters": LARGE_RECOVERY_PARAMETERS,
        "initialization": "v11-large-update-8000",
        "source_checkpoint": LARGE_RECOVERY_CHECKPOINT,
        "source_sha256": LARGE_RECOVERY_SHA256,
        "optimizer_state": "fresh",
        "trained_reference_frame": True,
        "level_distance_bias": "preserved",
        "background_strategy": "hard_negative_per_class",
        "hard_negative_ratio": 3,
        "class_balance": "inverse_sqrt",
        "class_weight_cap": 8.0,
        "sampler_policy": "class_balanced",
        "repeat_cap": 4,
        "small_object_focus": 0.0,
        "distance_frame": "reference",
        "reference_canvas": 640,
        "preferred_level_bonus": 1.0,
        "resolution": 640,
        "resolution_schedule": None,
        "batch_size": 1,
        "accumulation": 8,
        "effective_batch_size": 8,
        "precision": "bf16",
        "learning_rate": 1.0e-5,
        "min_lr_ratio": 0.1,
        "floor_learning_rate": 1.0e-6,
        "weight_decay": 0.05,
        "decay_policy": "matrix",
        "warmup_steps": 100,
        "schedule_steps": 2000,
        "max_updates": 2000,
        "validate_every": 1000,
        "checkpoint_every": 500,
        "recovery_every": 250,
        "epochs_ceiling": 12,
        "seed": 4101,
        "output_dir": LARGE_RECOVERY_OUTPUT,
        "primary_metric": "source-space ranked AP50 at 640",
        "continuation_reference_ap50": 0.019735836292842947,
        "historical_reference_ap50": 0.045923793407148646,
        "base_role": "scientific reference",
        "xl_role": "archived",
    }
    if plan["executes"] or plan["training_authorized"]:
        raise RuntimeError("The v1.2 Large recovery must not authorize training.")
    if plan["parameters"] != PROFILE_CAPACITY["large"]["v1_1_parameters"]:
        raise RuntimeError("The Large recovery parameter count drifted from the v1.1 Large module.")
    if plan["output_dir"] == "runs/airportvisionnet-v1/v11-large-reference":
        raise RuntimeError("The recovery output would overwrite the historical Large run.")
    return plan


def phase1_supervision_plan() -> dict[str, object]:
    """v1.3 supervision reconstruction. This plan cannot train and cannot overwrite a checkpoint."""
    plan = {
        "name": "v13-phase1-supervision",
        "executes": False,
        "training_authorized": False,
        "profile": "large",
        "mode": "v1.3",
        "parameters": LARGE_RECOVERY_PARAMETERS,
        "default_build_strategy": "quality_focal",
        "historical_b1_strategy": "hard_negative_per_class",
        "mode_strategy": "positive_relative",
        "optional_strategy": "class_balanced_hard_negative",
        "optimizer_updates": 0,
        "production_promotion": False,
        "checkpoint_writes": False,
    }
    if plan["executes"] or plan["training_authorized"] or plan["production_promotion"] or plan["checkpoint_writes"]:
        raise RuntimeError("Phase 1 must not authorize training, promotion, or checkpoint writes.")
    if plan["parameters"] != PROFILE_CAPACITY["large"]["v1_1_parameters"]:
        raise RuntimeError("The Large parameter count drifted from the v1.1 Large module.")
    if plan["default_build_strategy"] != "quality_focal":
        raise RuntimeError("The historical build default must stay quality focal loss.")
    return plan


def phase2_classification_plan() -> dict[str, object]:
    """Factorized score candidate. This plan cannot train and cannot overwrite a checkpoint."""
    plan = {
        "name": "v13-phase2-classification",
        "executes": False,
        "training_authorized": False,
        "profile": "large",
        "historical_score_mode": "joint",
        "candidate_score_mode": "factorized",
        "historical_parameters": LARGE_RECOVERY_PARAMETERS,
        "parameter_budget": LARGE_RECOVERY_PARAMETERS,
        "candidate_formula": "s(c) = p(c) * q ** alpha",
        "alpha_default": 1.0,
        "alpha_role": "score composition, not a loss weight and not a tuned constant",
        "optimizer_updates": 0,
        "production_promotion": False,
        "checkpoint_writes": False,
        "winning_supervision_mode": None,
    }
    if plan["executes"] or plan["training_authorized"] or plan["production_promotion"] or plan["checkpoint_writes"]:
        raise RuntimeError("Phase 2 must not authorize training, promotion, or checkpoint writes.")
    if plan["historical_parameters"] != PROFILE_CAPACITY["large"]["v1_1_parameters"]:
        raise RuntimeError("The historical Large parameter count drifted.")
    if plan["winning_supervision_mode"] is not None:
        raise RuntimeError("Phase 2 does not select a supervision mode without a measured AP50.")
    return plan


def phase3_assignment_plan() -> dict[str, object]:
    """Opt-in assignment candidates. This plan cannot train and cannot overwrite a checkpoint."""
    plan = {
        "name": "v13-phase3-assignment",
        "executes": False,
        "training_authorized": False,
        "profile": "large",
        "historical_assignment_mode": "legacy",
        "candidate_modes": ("geometry_adaptive", "task_aligned"),
        "historical_parameters": LARGE_RECOVERY_PARAMETERS,
        "factorized_parameters": LARGE_RECOVERY_PARAMETERS - 191,
        "parameter_budget": LARGE_RECOVERY_PARAMETERS,
        "transition_stored_in_checkpoint": False,
        "optimizer_updates": 0,
        "production_promotion": False,
        "checkpoint_writes": False,
        "winning_assignment_mode": None,
    }
    if plan["executes"] or plan["training_authorized"] or plan["production_promotion"] or plan["checkpoint_writes"]:
        raise RuntimeError("Phase 3 must not authorize training, promotion, or checkpoint writes.")
    if plan["historical_parameters"] != PROFILE_CAPACITY["large"]["v1_1_parameters"]:
        raise RuntimeError("The historical Large parameter count drifted.")
    if plan["parameter_budget"] != PROFILE_CAPACITY["large"]["v1_1_parameters"]:
        raise RuntimeError("The parameter budget is the historical Large count.")
    if plan["winning_assignment_mode"] is not None:
        raise RuntimeError("Phase 3 does not select an assignment mode without a measured AP50.")
    if plan["transition_stored_in_checkpoint"]:
        raise RuntimeError("Assignment transition state must not be stored in a checkpoint.")
    return plan


def v14_large_config():
    """The integrated candidate. Historical ``build`` and ``v11_config`` stay unchanged."""
    return config_for("large", "v1.4")


def v14_campaign_plan() -> dict[str, object]:
    """Future campaign description. Constructing this plan does not train."""
    plan = {
        "name": "v14-large-integrated",
        "executes": False,
        "training_authorized": False,
        "profile": "large",
        "mode": "v1.4",
        "historical_parameters": LARGE_RECOVERY_PARAMETERS,
        "candidate_parameters_at_most": LARGE_RECOVERY_PARAMETERS,
        "score_mode": "factorized",
        "assignment_mode": "task_aligned",
        "assignment_transition": "geometry_dominant",
        "background_strategy": "hybrid_background",
        "localization_loss": "ciou",
        "quality_on_selected_negatives": True,
        "evaluation_protocol": "locked source-space ranked AP50 at 640",
        "decoder": "evaluation_decode_config",
        "initialization": "scratch factorized head; no silent load of a joint checkpoint",
        "learning_rate": 1.0e-5,
        "warmup_steps": 200,
        "weight_decay": 0.05,
        "decay_excludes": ("bias", "norm"),
        "batch_size": 1,
        "accumulation": 8,
        "effective_batch_size": 8,
        "precision": "bf16",
        "max_updates": 8000,
        "resolution": 640,
        "seed": 4101,
        "optimizer_updates": 0,
        "production_promotion": False,
        "checkpoint_writes": False,
        "winning_mode": None,
    }
    if plan["executes"] or plan["training_authorized"] or plan["production_promotion"] or plan["checkpoint_writes"]:
        raise RuntimeError("The v1.4 plan must not authorize training, promotion, or checkpoint writes.")
    if plan["winning_mode"] is not None:
        raise RuntimeError("v1.4 does not declare a winner before a measured AP50.")
    if plan["decoder"] != "evaluation_decode_config":
        raise RuntimeError("The locked evaluation decoder must stay the official metric path.")
    return plan


def v15_large_config():
    """The v1.5 candidate. Historical builders and the v1.4 config stay unchanged."""
    return config_for("large", "v1.5")


def v15_campaign_plan() -> dict[str, object]:
    """Future campaign. Constructing this plan does not train or step an optimizer."""
    plan = {
        "name": "v15-large-integrated",
        "executes": False,
        "training_authorized": False,
        "profile": "large",
        "mode": "v1.5",
        "learning_mode": "v1.5",
        "historical_parameters": LARGE_RECOVERY_PARAMETERS,
        "candidate_parameters_at_most": LARGE_RECOVERY_PARAMETERS,
        "score_mode": "factorized",
        "assignment_mode": "task_aligned",
        "assignment_transition": "geometry_dominant",
        "background_strategy": "hybrid_background",
        "background_floor": 32,
        "background_cap": 128,
        "localization_loss": "ciou",
        "ranking_loss": "pairwise_capped",
        "quality_on_selected_negatives": True,
        "sampler_policy": "source_balanced",
        "minority_source_cap": 4,
        "dominant_source_repeat": 1,
        "evaluation_protocol": "locked 18-class source-space AP50 at 640",
        "official_decoder": "evaluation_decode_config",
        "diagnostic_decoder": "diagnostic_area_reserved_config",
        "initialization": "scratch factorized module; shape-matched copy is an explicit untrained initialization",
        "learning_rate": 1.0e-5,
        "warmup_steps": 500,
        "weight_decay": 0.05,
        "decay_excludes": ("bias", "norm"),
        "batch_size": 1,
        "accumulation": 8,
        "effective_batch_size": 8,
        "precision": "bf16",
        "max_updates": 12000,
        "resolution": 640,
        "seed": 4101,
        "ema": False,
        "optimizer_updates": 0,
        "production_promotion": False,
        "checkpoint_writes": False,
        "winning_mode": None,
    }
    if plan["executes"] or plan["training_authorized"] or plan["production_promotion"] or plan["checkpoint_writes"]:
        raise RuntimeError("The v1.5 plan must not authorize training, promotion, or checkpoint writes.")
    if plan["winning_mode"] is not None:
        raise RuntimeError("v1.5 does not declare a winner before a measured AP50.")
    if plan["official_decoder"] != "evaluation_decode_config":
        raise RuntimeError("The locked evaluation decoder must stay the official metric path.")
    return plan


def large_recovery_argv(*, execute: bool = False) -> list[str]:
    """CLI for the Large recovery. The default list does not authorize or execute training.

    ``--init-checkpoint`` loads weights and leaves the optimizer new. ``--resume``
    would also demand the saved 8,000-step cosine and the reference-cost canvas
    schedule, so it is not part of this command.
    """
    from app.research.airportvisionnet.v1.campaign_plan import MANIFEST_RELATIVE

    prefix = ["--authorize-training", "--execute"] if execute else ["--plan"]
    return prefix + [
        "--profile",
        "large",
        "--stage",
        "A",
        "--distance-frame",
        "reference",
        "--resolution",
        "640",
        "--manifest",
        MANIFEST_RELATIVE,
        "--batch-size",
        "1",
        "--accumulation",
        "8",
        "--epochs",
        "12",
        "--max-updates",
        "2000",
        "--learning-rate",
        "1e-5",
        "--weight-decay",
        "0.05",
        "--warmup-steps",
        "100",
        "--min-lr-ratio",
        "0.1",
        "--schedule-steps",
        "2000",
        "--seed",
        "4101",
        "--device",
        "cuda",
        "--amp",
        "bf16",
        "--workers",
        "0",
        "--validate-every",
        "1000",
        "--checkpoint-every",
        "500",
        "--recovery-every",
        "250",
        "--early-stop-patience",
        "5",
        "--background-strategy",
        "hard_negative_per_class",
        "--hard-negative-ratio",
        "3",
        "--class-balance",
        "inverse_sqrt",
        "--sampler-policy",
        "class_balanced",
        "--small-object-focus",
        "0",
        "--decay-policy",
        "matrix",
        "--nonfinite-limit",
        "8",
        "--init-checkpoint",
        LARGE_RECOVERY_CHECKPOINT,
        "--output-dir",
        LARGE_RECOVERY_OUTPUT,
    ]
