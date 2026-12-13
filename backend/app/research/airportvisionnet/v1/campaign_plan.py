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
        checkpoint_every=1000,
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
        "schedule_steps": max_updates,
        "validate_every": 1000,
        "checkpoint_every": 1000,
        "recovery_every": 250,
        "nonfinite_limit": 8,
        "early_stop_patience": 5,
        "early_stop_metric": "ranked ap50 at 640, confidence floor unset",
        "base_control": {
            "profile": "base",
            "parameters": 14_358_644,
            "initialization": "v11-base-scratch",
            "updates": 2000,
            "schedule_steps": max_updates,
            "epochs": 12,
            "seed": 4101,
            "same_schedule": True,
            "same_objective": True,
            "same_resolution_exposure": True,
            "eligible_images_at_stop": eligible_images_processed(2000),
            "learning_rate_at_update_1999": scheduled_learning_rate(1999, spec),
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


MANIFEST_RELATIVE = "data/external/unified/airport-unified-v1.0.0/manifest.json"
LARGE_OUTPUT = "runs/airportvisionnet-v1/v11-large-reference"
BASE_OUTPUT = "runs/airportvisionnet-v1/v11-base-scratch"
B1_CHECKPOINT = "runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt"


def eligible_images_processed(max_updates: int, *, eligible: int = ELIGIBLE_TRAIN_IMAGES, accumulation: int = 8) -> int:
    """Eligible images that enter a window before ``max_updates``.

    Each epoch consumes every eligible image. The last window of an epoch is
    partial when the image count is not a multiple of the accumulation.
    Unsupervised rows are fetched and do not fill a slot, so they do not
    change this count. ``images_seen`` in the log also counts those fetches.
    """
    if max_updates < 0 or eligible < 0 or accumulation < 1:
        raise ValueError("The image accounting needs a non-negative budget and a positive accumulation.")
    full_windows = eligible // accumulation
    per_epoch = full_windows + (1 if eligible % accumulation else 0)
    if per_epoch == 0:
        return 0
    completed = max_updates // per_epoch
    tail = max_updates - completed * per_epoch
    remainder = eligible - full_windows * accumulation
    if tail <= full_windows:
        tail_images = tail * accumulation
    else:
        tail_images = full_windows * accumulation + remainder
    return completed * eligible + tail_images


def _shared_argv() -> list[str]:
    return [
        "--stage",
        "A",
        "--distance-frame",
        "reference",
        "--resolution",
        "640",
        "--resolution-schedule",
        "reference-cost",
        "--manifest",
        MANIFEST_RELATIVE,
        "--batch-size",
        "1",
        "--accumulation",
        "8",
        "--epochs",
        "12",
        "--learning-rate",
        "1e-4",
        "--weight-decay",
        "0.05",
        "--warmup-steps",
        "500",
        "--min-lr-ratio",
        "0.1",
        "--schedule-steps",
        "8000",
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
        "1000",
        "--recovery-every",
        "250",
        "--early-stop-patience",
        "5",
        "--background-strategy",
        "quality_focal",
        "--class-balance",
        "none",
        "--sampler-policy",
        "uniform",
        "--small-object-focus",
        "0",
        "--decay-policy",
        "matrix",
        "--nonfinite-limit",
        "8",
    ]


def frozen_large_argv(*, execute: bool = False) -> list[str]:
    """CLI for the frozen Large run. ``execute`` is the launch form and is not invoked here."""
    prefix = ["--authorize-training", "--execute"] if execute else ["--plan"]
    return prefix + ["--profile", "large", "--max-updates", "8000", "--output-dir", LARGE_OUTPUT] + _shared_argv()


def frozen_base_argv(*, execute: bool = False) -> list[str]:
    """CLI for the Base control. The cosine length stays 8000."""
    prefix = ["--authorize-training", "--execute"] if execute else ["--plan"]
    return prefix + ["--profile", "base", "--max-updates", "2000", "--output-dir", BASE_OUTPUT] + _shared_argv()


def frozen_resume_argv(profile: str, checkpoint: str) -> list[str]:
    """Exact resume. The checkpoint path is the only addition to the launch command."""
    if profile == "large":
        argv = frozen_large_argv(execute=True)
    elif profile == "base":
        argv = frozen_base_argv(execute=True)
    else:
        raise ValueError("Resume profiles are large and base.")
    return argv + ["--resume", checkpoint]


def frozen_score_argv(profile: str, checkpoint: str) -> list[str]:
    """Score one checkpoint and exit. This does not train. The report is written as val-0.json."""
    if profile == "large":
        argv = [item for item in frozen_large_argv(execute=False) if item != "--plan"]
    elif profile == "base":
        argv = [item for item in frozen_base_argv(execute=False) if item != "--plan"]
    else:
        raise ValueError("Score profiles are large and base.")
    return ["--authorize-training", "--score-init", "--init-checkpoint", checkpoint] + argv


def frozen_config_fingerprint() -> str:
    import hashlib
    import json

    payload = {"large": frozen_large_argv(execute=True), "base": frozen_base_argv(execute=True)}
    blob = json.dumps(payload, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def evaluation_protocol() -> dict[str, object]:
    """What a validation file means. Publishing a canvas-space B1 number next to these files is not a comparison."""
    return {
        "primary_metric": "ranked AP50 at 640",
        "primary_file": "val-{updates}.json",
        "secondary_file": "val-{updates}-960.json",
        "secondary_enters_early_stop": False,
        "confidence_floor": None,
        "candidates_per_class": 300,
        "max_detections": 300,
        "nms_iou": 0.5,
        "coordinate_system": "source image when the batch carries a letterbox; historical A/B1/B3 files are canvas-space",
        "align_corners": False,
        "historical_reproduction_align_corners": True,
        "size_bins_area_px": {"small": "area < 32^2", "medium": "area < 96^2", "large": "otherwise"},
        "size_ap": "AP50 in the coordinate system of the scored boxes",
        "per_class_ap50_key": "per_class",
        "per_class_ap50_95_key": "per_class_ap50_95",
        "precision_at_recall_50_key": "precision_at_recall_50_micro",
        "legacy_precision_at_recall_50": "first class in sorted label order, not the pooled curve",
        "false_positive_thresholds": ["0.05", "0.50"],
        "false_positive_key": "false_positives_per_image_at_score",
        "unthresholded_false_positives_key": "false_positives_per_image",
        "candidate_recall": "summarize_stage_recall, replaces_primary_ap false",
        "test_split": "not used for selection",
    }


def decision_gates() -> dict[str, object]:
    """Scored only after the run. None of these is a result of the preflight."""
    return {
        "engineering_success": [
            "The run reaches its update budget or the declared early stop with finite losses.",
            "A checkpoint resumes at the same update, canvas, learning rate, and seed.",
            "Reference-frame Large weights load only into reference-frame Large.",
        ],
        "research_success": [
            "Source-space ranked AP50 at 640 exceeds the source-space B1 re-evaluation, which is a separate prerequisite and is not the published canvas-space 0.0458207155173772.",
            "AP50-95 at 640 is higher than that same B1 re-evaluation.",
            "Aircraft AP50 does not fall below the B1 source-space aircraft AP50.",
            "Cone pre-topk recall at IoU 0.50 is at least the B1 source-space cone pre-topk recall, and cone AP50 is higher.",
            "Worker and safety-vest AP50 are each higher than the B1 source-space values.",
            "Small-object AP50, measured in source pixels, is higher than the B1 source-space small AP50.",
            "False positives per image at scores 0.05 and 0.50 are reported beside recall. A drop that is only a higher threshold is not a gain.",
            "The 960 ranked AP50 is reported and is not required to match the 640 number.",
            "At update 2000, Large and Base-scratch are both reported. A gain that is absent from Base is a capacity result. A gain in both is a recipe result.",
        ],
        "early_stop": "Five completed 640 AP50 checks that do not raise the best. The check that sets the best does not consume patience. The 960 file is ignored by this rule.",
        "checkpoint_selection": "best.json records the highest 640 ranked AP50. The last update file is kept even when it is not the best.",
        "failure": [
            "Eight consecutive non-finite windows stop the run. Resume from the last update-*.pt or recovery.pt after the batch is understood.",
            "A corrupted checkpoint fails the schema or the shape check and is not copied over the last good file.",
            "A completed run that misses the research gates is a finished training run and is not a successful detector.",
        ],
    }
