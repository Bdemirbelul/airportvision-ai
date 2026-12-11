# AirportVisionNet v1.0 — Training readiness

The detector was not redesigned. RGB parameter counts are unchanged. No AdamW optimizer was constructed. `--execute` was not passed. No airport image was scored by the model. Test pixels were not opened.

57 v1 tests passed, including the four new gate tests: an unsupervised skip keeps the open window, a two-micro-batch window accumulated at `1/4` is rescaled to a mean of those two, early stopping fires after two non-improving AP50 checks and restores, and a resumed sampler continues the same index order as an uninterrupted run.

## Loop

Early stopping watches validation AP50. Patience defaults to 5 completed checks that fail to beat the best by `min_delta`. The check that sets the best does not consume patience. The default minimum improvement is 0. The state (`best`, `waits`, `stopped`, `best_update`, `checks`) is written into the checkpoint and restored on resume. A restored `stopped` flag ends the run before another update.

An unsupervised micro-batch does not zero gradients and does not occupy an accumulation slot. A non-finite loss or gradient still clears the window. AMP overflow still refuses `commit` and does not advance the scheduler. Each valid micro-batch is scaled by `1/K`. When an epoch ends with `M < K` valid micro-batches still open, that partial window becomes one successful update and the gradients are multiplied by `K/M`, so the step is the mean of the micro-batches that were actually accumulated.

## Resume

The shuffle for an epoch is `torch.randperm` seeded by `seed + epoch`. Augmentation is `resolve_augment(policy, index, epoch, seed)` on a private generator. A checkpoint is written when a window closes, so the gradient buffer is empty.

`boundary: update` stores the position in that permutation. Resume yields from that position onward. Samples before the cursor are not repeated. Samples after it are not skipped. `boundary: epoch-start` stores cursor 0 and the next epoch. A checkpoint that has no integer cursor, which is the older format, resumes at the start of the recorded epoch.

The checkpoint also restores the successful-update counter, scheduler step, AMP state, optimizer state, early-stopping state, and the full Python, NumPy, PyTorch CPU, and CUDA RNG states when those states were saved.

## Evaluation

Synthetic fixtures, not airport images, confirmed the val scorer returns AP50, AP50–95, a precision-recall curve, small and medium bins, per-source scores, and zero false positives per image when the unmatched box sits in an ignore region. `confidence_floor` stays null. An evaluate-purpose dataset with a flip probability of 1.0 still returned the same tensor twice, in canvas coordinates, so validation preprocessing does not apply the training policy.

## Campaign A audit

Configuration file: `backend/app/research/airportvisionnet/v1/campaigns/a-base-rgb-detection.json`.

| Item | Value |
| --- | --- |
| Parameters | 14,358,116 |
| Resolution | 640 |
| Micro-batch | 1 |
| Accumulation | 8 |
| Eligible train images | 6,825 |
| Unsupervised train images, skipped | 10 |
| Full windows per epoch | 853 |
| Partial window per epoch | 1 |
| Successful updates per epoch | 854 |
| Updates if all 16 epochs finish | 13,664 |
| Maximum successful updates | 10,000 |
| Limit that stops the run | The update cap, before the epoch cap |
| Epochs completed before that cap | 11 (9,394 updates) |
| Updates into the next epoch | 606 |
| Validation interval | Every 1,000 successful updates (10 checks if the cap is reached) |
| Checkpoint interval | Every 1,000 successful updates (10 files if the cap is reached) |
| Learning rate | 1e-4 |
| Weight decay | 0.05 |
| Warmup | 500 successful updates, then cosine |
| Precision | BF16 |
| Seed | 4101 |
| Early stopping | Patience 5, minimum improvement 0, metric val AP50 |

Eleven finished epochs are 11 × 854 = 9,394 updates. The cap leaves 606 updates in the following epoch. The run is mid-epoch when it stops, which is why the cursor is part of the checkpoint.

## Command

This command was not run.

```text
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --resolution 640 --batch-size 1 --accumulation 8 --epochs 16 --max-updates 10000 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 1000 --early-stop-patience 5 --early-stop-min-delta 0 --output-dir runs/airportvisionnet-v1/campaign-a-base
```

Run it from `backend`, and only after the owner accepts the gate below.

## Remaining limitations

- Eighteen diploma-2 val images share an 8×8 hash with train. Validation AP50 is slightly exposed to those images. The manifest was not edited.
- Distance 1–4 adds 2,133 train/val pairs. Many join different sources and are lookalikes at 8×8, not file copies.
- Test images were not perceptually hashed.
- Batch sizes above 1 and resolutions above 640 were not measured. Optimizer memory remains an estimate of 8 bytes per parameter.
- There is no v1 AP and no production approval.

## Owner authorization gate

**GO for Campaign A.**

The loop, the mid-epoch cursor, overflow handling, and the synthetic evaluator are in place for the Base configuration above. Authorizing the command is the owner's decision. This report does not start it.
