"""The proposed v1.1 Large campaign. Importing this module does not train.

The historical CLI default remains a single canvas and uniform AdamW decay.
This plan is opt-in. It does not load Campaign B1, and it does not copy Base
tensors into Large.
"""

from __future__ import annotations

from app.research.airportvisionnet.v1.campaign import campaign_bounds
from app.research.airportvisionnet.v1.optimization import OptimizerSpec, scheduled_learning_rate
from app.research.airportvisionnet.v1.schedule import SCHEDULE_NAME, TRAINING_CANVASES

# Detection-eligible training rows in airport-unified-v1.0.0. The test split is excluded.
ELIGIBLE_TRAIN_IMAGES = 6825
DATASET_FINGERPRINT = "1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727"
CLASS_MAPPING = "airportvision-ontology-0.5.0"
B1_REFERENCE_AP50 = 0.0458207155173772

INITIALIZATION_POLICIES: dict[str, dict[str, object]] = {
    "v11-base-migrated-b1": {
        "profile": "base",
        "distance_frame": "reference",
        "weights": "migrated_reference_state",
        "source_checkpoint": "campaign-b1-update-2000",
        "source_profile": "base",
        "trained_reference": False,
        "optimizer_state": "fresh",
        "role": "optional warm start, labeled untrained in the reference frame",
    },
    "v11-base-scratch": {
        "profile": "base",
        "distance_frame": "reference",
        "weights": "initialize",
        "source_checkpoint": None,
        "source_profile": None,
        "trained_reference": False,
        "optimizer_state": "fresh",
        "role": "capacity control",
    },
    "v11-large-scratch": {
        "profile": "large",
        "distance_frame": "reference",
        "weights": "initialize",
        "source_checkpoint": None,
        "source_profile": None,
        "trained_reference": False,
        "optimizer_state": "fresh",
        "role": "primary campaign",
    },
}


def initialization_policy(name: str) -> dict[str, object]:
    """One named weight policy. Base tensors are never described as Large weights."""
    try:
        policy = INITIALIZATION_POLICIES[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown initialization policy {name!r}. "
            "Base weights are not silently loaded into Large."
        ) from exc
    if policy["source_profile"] not in {None, policy["profile"]}:
        raise ValueError("A policy cannot name a source profile that differs from the destination.")
    return dict(policy)


def assert_same_profile(source_profile: str, destination_profile: str) -> None:
    """Refuse a width or depth change disguised as a checkpoint load."""
    if source_profile != destination_profile:
        raise ValueError(
            f"Checkpoint profile {source_profile!r} does not match {destination_profile!r}. "
            "Base tensors are not loaded into Large."
        )


def proposed_large_campaign() -> dict[str, object]:
    """Fresh Large reference-frame run. This dict does not start it.

    The learning-rate floor is 1e-5, which is Campaign B1's peak, not B1's
    1e-6 floor. B1 had already reached that floor and the last 500 updates
    moved AP50 by 0.0007. A fresh run should not spend its tail there.
    """
    learning_rate = 1.0e-4
    min_lr_ratio = 0.1
    max_updates = 8000
    warmup_steps = 500
    accumulation = 8
    bounds = campaign_bounds(
        ELIGIBLE_TRAIN_IMAGES,
        accumulation=accumulation,
        epochs=12,
        max_updates=max_updates,
        validate_every=1000,
        checkpoint_every=500,
    )
    spec = OptimizerSpec(
        learning_rate=learning_rate,
        weight_decay=0.05,
        warmup_steps=warmup_steps,
        total_steps=max_updates,
        min_lr_ratio=min_lr_ratio,
        accumulation_steps=accumulation,
        clip_norm=1.0,
    )
    images_per_update = accumulation
    images_seen = int(bounds["updates_at_stop"]) * images_per_update
    completed_epochs = int(bounds["completed_epochs_before_stop"])
    tail_updates = int(bounds["updates_into_the_last_epoch"])
    full_windows = int(bounds["full_windows_per_epoch"])
    remainder_images = ELIGIBLE_TRAIN_IMAGES - full_windows * images_per_update
    if tail_updates <= full_windows:
        tail_images = tail_updates * images_per_update
    else:
        tail_images = full_windows * images_per_update + remainder_images
    # Completed epochs each consume every eligible image, including the partial
    # window at the epoch boundary. The tail is the next epoch, up to the stop.
    images_with_partials = completed_epochs * ELIGIBLE_TRAIN_IMAGES + tail_images
    return {
        "name": "v11-large-reference",
        "executes": False,
        "profile": "large",
        "parameters": 23_450_432,
        "distance_frame": "reference",
        "reference_canvas": 640,
        "initialization": "v11-large-scratch",
        "dataset_fingerprint": DATASET_FINGERPRINT,
        "class_mapping": CLASS_MAPPING,
        "eligible_train_images": ELIGIBLE_TRAIN_IMAGES,
        "resolution_schedule": SCHEDULE_NAME,
        "training_canvases": TRAINING_CANVASES,
        "evaluation_canvases": (640, 960),
        "batch_size": 1,
        "accumulation": accumulation,
        "effective_batch_size": images_per_update,
        "optimizer": "adamw",
        "decay_policy": "matrix",
        "learning_rate": learning_rate,
        "weight_decay": 0.05,
        "betas": (0.9, 0.999),
        "clip_norm": 1.0,
        "warmup_steps": warmup_steps,
        "max_updates": max_updates,
        "min_lr_ratio": min_lr_ratio,
        "floor_learning_rate": learning_rate * min_lr_ratio,
        "learning_rate_at_step": {
            "0": scheduled_learning_rate(0, spec),
            "499": scheduled_learning_rate(499, spec),
            "4000": scheduled_learning_rate(4000, spec),
            "7999": scheduled_learning_rate(7999, spec),
        },
        "bounds": bounds,
        "images_seen_if_windows_are_full": images_seen,
        "effective_epochs_if_windows_are_full": images_seen / ELIGIBLE_TRAIN_IMAGES,
        "images_seen_with_epoch_end_partials": images_with_partials,
        "effective_epochs_with_epoch_end_partials": images_with_partials / ELIGIBLE_TRAIN_IMAGES,
        "background_strategy": "quality_focal",
        "class_balance": "none",
        "sampler_policy": "uniform",
        "small_object_focus": 0.0,
        "hard_negative_ratio": 3,
        "loss_coefficients": {"cls": 1.0, "iou": 2.0, "dfl": 0.5, "aux": 1.0},
        "foreground_prior": 0.01,
        "amp": "bf16",
        "workers": 0,
        "validate_every": 1000,
        "checkpoint_every": 500,
        "recovery_every": 250,
        "early_stop_patience": 5,
        "early_stop_metric": "ranked ap50 at 640, confidence floor unset",
        "base_control": {
            "profile": "base",
            "initialization": "v11-base-scratch",
            "updates": 2000,
            "same_schedule": True,
            "same_objective": True,
        },
        "optional_migrated_base": {
            "initialization": "v11-base-migrated-b1",
            "trained_reference": False,
            "compared_as": "initialization arm, separate from the capacity control",
        },
        "historical_b1_ap50_at_640": B1_REFERENCE_AP50,
        "primary_decoder": "evaluation",
        "candidates_per_class": 300,
        "confidence_floor": None,
    }


def optional_sampling_strategies() -> dict[str, dict[str, object]]:
    """Strategies that stay off unless a future campaign names them.

    Each one changes the training distribution. None of them is part of the
    proposed Large run, so a gain cannot be attributed to sampling and
    capacity at the same time.
    """
    return {
        "class_balanced_repeats": {
            "enabled_in_proposal": False,
            "mechanism": "Repeat an image by its rarest class, at most four times.",
            "calibration": "Raises rare-class recall pressure and can inflate scores on repeated scenes.",
            "generalization": "Repeated cameras can look like new evidence.",
        },
        "inverse_sqrt_class_weights": {
            "enabled_in_proposal": False,
            "mechanism": "Scale the positive classification term by a capped inverse-square-root weight.",
            "calibration": "The positive term stays a weighted mean, so the loss scale is stable, but the gradient prefers rare classes.",
            "generalization": "A class with few images can dominate the classification update.",
        },
        "hard_negative_per_class": {
            "enabled_in_proposal": False,
            "mechanism": "Mine three background logits per class per level, including classes with no positive.",
            "calibration": "Suppresses the hardest background scores. Campaign B1 used this and its ranked false-positive count stayed near 4000 per image.",
            "generalization": "The mined cells are the current mistakes, so the background set moves with the model.",
        },
        "small_object_zoom": {
            "enabled_in_proposal": False,
            "mechanism": "With the configured probability, zoom a small box toward a 48-pixel side, capped at 3x.",
            "calibration": "Changes the size distribution the head sees. Campaign B3 used probability 0.5 together with a 960 canvas, and those two effects could not be separated.",
            "generalization": "A zoom that keeps the box on the canvas is a real crop. A zoom that cuts other objects must keep those objects in the ignore set.",
        },
        "quality_target_warmup": {
            "enabled_in_proposal": False,
            "mechanism": "Replace the detached IoU target with 1 for early updates.",
            "calibration": "Early confidence would mean the cell was assigned, and inference would read that confidence as localization quality.",
            "generalization": "Phase 3 showed the box loss already moves while the IoU target is low.",
        },
    }
