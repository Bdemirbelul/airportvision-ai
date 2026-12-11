"""Arithmetic for the prepared Campaign A. This does not start training."""

from __future__ import annotations


def campaign_bounds(
    eligible_images: int,
    *,
    accumulation: int = 8,
    epochs: int = 16,
    max_updates: int = 10_000,
    validate_every: int = 1_000,
    checkpoint_every: int = 1_000,
) -> dict[str, int | str]:
    """Say which cap stops Campaign A, using one partial window at each epoch end.

    ``eligible_images`` excludes rows with no detection supervision. Those rows
    are skipped and do not fill an accumulation slot. Batch size is 1, so each
    eligible image is one micro-batch.
    """
    if accumulation < 1 or eligible_images < 0 or epochs < 1 or max_updates < 1:
        raise ValueError("Campaign bounds need a positive accumulation, epoch count, and update cap.")
    full_windows = eligible_images // accumulation
    partial = 1 if eligible_images % accumulation else 0
    per_epoch = full_windows + partial
    if_epochs_finish = per_epoch * epochs
    if max_updates < if_epochs_finish:
        terminator = "max_updates"
        total = max_updates
    else:
        terminator = "epochs"
        total = if_epochs_finish
    full_epochs = total // per_epoch if per_epoch else 0
    remainder = total - full_epochs * per_epoch
    return {
        "eligible_images": eligible_images,
        "updates_per_epoch": per_epoch,
        "full_windows_per_epoch": full_windows,
        "partial_windows_per_epoch": partial,
        "updates_if_all_epochs_finish": if_epochs_finish,
        "terminating_limit": terminator,
        "updates_at_stop": total,
        "completed_epochs_before_stop": full_epochs,
        "updates_into_the_last_epoch": remainder,
        "validation_checks_at_the_update_cap": total // validate_every if validate_every else 0,
        "checkpoints_at_the_update_cap": total // checkpoint_every if checkpoint_every else 0,
    }
