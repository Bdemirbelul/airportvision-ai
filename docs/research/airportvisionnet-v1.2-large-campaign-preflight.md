# AirportVisionNet v1.2 — Large campaign preflight

Audit date: 2026-12-14. Campaign name: `v12-large-b1-learning-recovery`. This document does not start it. `proposed_primary_campaign()` returns `executes: false` and `training_authorized: false`. `require_training_authorization(False)` still raises `TrainingNotAuthorized`.

## Recommendation

**GO**, for the project owner to launch the command below when they choose to. The checkpoint hash matches, the tensor layout matches reference Large, the parameter count is 23,450,432, the B1 learning switches parse into the run config, the historical file is not the output directory, and the training lock still holds.

This GO is an engineering recommendation. It is not a prediction that source-space AP50 will pass 0.019735836292842947 or 0.045923793407148646. No accuracy claim is made.

## Effective configuration

| Setting | Value | Reason |
| --- | --- | --- |
| Profile | Large | Owner selection |
| Parameters | 23,450,432 | Existing reference-frame Large |
| Initializer | `v11-large-reference/update-8000.pt` | Preserves every learned tensor, including level bias |
| Load switch | `--init-checkpoint` | Fresh AdamW. `--resume` would reject the new cosine and the fixed canvas |
| Output | `runs/airportvisionnet-v1/v12-large-b1-learning-recovery` | Does not overwrite the historical run |
| Resolution | 640, no schedule | Locked comparison canvas. The stored checkpoint resolution is already 640 |
| Batch | 1 × accumulation 8 | Same physical batch as v1.1 Large |
| Precision | BF16 | v1.1 Large setting |
| Seed | 4101 | Historical seed |
| Optimizer | AdamW, fresh | The objective changes, so the saved moments are not the right state |
| Decay | matrix, weight decay 0.05 | v1.1 Large setting. Biases and `level_distance_bias` stay at zero decay. B1 used uniform decay |
| Peak learning rate | 1e-5 | The learning rate already present at update 8,000 (`1.0000003947841705e-05`). The new peak does not step harder than the checkpoint's last step |
| Warmup | 100 | Same fraction of a 2,000-update continuation that B1 used |
| Floor | 1e-6 | `min_lr_ratio` 0.1 on the new peak. The cosine length is 2,000, so the floor is reached at the end of the budget |
| Budget | 2,000 successful updates | One B1-length continuation, not the remaining v1.1 schedule |
| Epoch ceiling | 12 | v1.1 ceiling. The balanced multiset is about 859 updates per epoch, so 12 cannot truncate 2,000 updates |
| Validation | every 1,000 | Two source-space scores inside the budget |
| Checkpoint | every 500 | Owner interval. Historical `update-8000.pt` is not in this directory |
| Recovery file | every 250 | v1.1 interval |
| Early stop | patience 5, min delta 0 | v1.1 setting. Two validations cannot reach patience 5, so early stop is inert for this budget |
| Background | `hard_negative_per_class`, ratio 3 | B1 switch. The ratio still applies per feature level |
| Class weights | `inverse_sqrt`, cap 8 | B1 switch. Single-class images cancel the weight |
| Sampler | `class_balanced`, repeat cap 4 | B1 switch. Historically 35 extra slots |
| Zoom | 0 | v1.1 and B1. B3's zoom stays off |
| Distance frame | reference, canvas 640 | Unchanged |
| Preferred-level bonus | 1.0 | Unchanged, and unablated |
| Non-finite limit | 8 | v1.1 setting |
| Loss weights | 1 / 2 / 0.5 / 1 | Unchanged |

The learning rate is appropriate for a trained checkpoint whose last step already used about 1e-5, provided the goal is a short continuation under a new negative set. It is a poor rate for a from-scratch Large run. v1.1 needed a peak of 1e-4 for that. Reusing 1e-4 here would take a ten-times larger step than the weights have just been using, on an objective the optimizer has never seen. The 2,000-update budget is long enough for roughly two passes over the historical 6,870-draw multiset and short enough that a failed recovery does not repeat the 8,000-update Large cost. It is not sized to guarantee a pass of the B1 number.

## Command

Run from `backend` with `backend\.venv\Scripts\python.exe`. The plan form prints the parsed run and does not train:

```
.\.venv\Scripts\python.exe -m app.research.airportvisionnet.v1.train --plan --profile large --stage A --distance-frame reference --resolution 640 --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --batch-size 1 --accumulation 8 --epochs 12 --max-updates 2000 --learning-rate 1e-5 --weight-decay 0.05 --warmup-steps 100 --min-lr-ratio 0.1 --schedule-steps 2000 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 500 --recovery-every 250 --early-stop-patience 5 --background-strategy hard_negative_per_class --hard-negative-ratio 3 --class-balance inverse_sqrt --sampler-policy class_balanced --small-object-focus 0 --decay-policy matrix --nonfinite-limit 8 --init-checkpoint runs/airportvisionnet-v1/v11-large-reference/update-8000.pt --output-dir runs/airportvisionnet-v1/v12-large-b1-learning-recovery
```

The owner execution form adds `--authorize-training --execute` in place of `--plan`. It is not invoked by this package. It must not include `--resume`.

`large_recovery_argv(execute=False)` is that plan list. Parsing it produces a `TrainConfig` with the table above. The test does not call `main` with `--execute`.

## What the log will contain

From the v1.2 diagnostic path, without an extra forward or backward:

- mean positive IoU and per-class positive IoU
- mean quality target, which is that same IoU under the current loss
- regression saturation
- mean offset L1 per coordinate
- positives per object, per class, and per feature level
- hard-negative count
- class exposure and resolution
- positive and negative classification loss
- learning rate
- classification-tower and box-tower gradient L1 after the real backward

Per-class positive and negative gradient norms beyond those tower totals are **unavailable**. They are not computed, and this campaign does not add a pass to compute them.

Historical update-8,000 values for mean positive IoU and saturation remain **unavailable**.

## Comparison contract

Score source-space ranked detection at 640, the same protocol as the locked tables. Report both references side by side.

Primary continuation reference: Large update 8,000, AP50 0.019735836292842947.

Strongest historical custom reference: B1, AP50 0.045923793407148646.

Report AP50, AP50–95, aircraft, worker, safety-vest, cone, and small-object AP50, precision at a stated recall, false positives per image at score 0.50, and pre-topk, post-topk, and post-NMS recall. A drop in confidence with no gain on those ranking measures is not a successful recovery. Do not describe the result as a Base-versus-Large capacity experiment.

## Tests

`tests/test_airportvisionnet_v12_large_recovery.py` and the updated primary-plan assertion:

- selected plan is Large, 23,450,432 parameters, training locked
- command parses as a warm start, with no `--resume` and no resolution schedule
- checkpoint SHA-256 matches, shapes match, state dict loads, stored strategy remains `quality_focal` inside the historical file
- preferred-level bonus remains 0.01 / 1.0
- single-class class weights cancel in the classification gradient
- a two-class loss keeps the relative weight
- an image with no objects still mines per-level hard negatives
- an unsupervised class contributes neither positives nor negatives
- diagnostic keys are present on that loss

The checkpoint assertion ran against the file in this worktree. No optimizer was constructed.
