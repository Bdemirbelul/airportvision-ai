# AirportVisionNet v1.1 — Phase 5: Final Campaign Preflight

Phase 4 commit `54f49ec` stands. This phase freezes the v1.1 Large campaign and the matched Base control. It does not train, does not start Campaign B4, and does not replace Campaign B1 update-2000. That file is still 172,687,781 bytes.

The recommendation is **GO** for launch readiness. A GO is not authorization to start training. Research success cannot be scored until a separately authorized source-space re-evaluation of Campaign B1 exists. That re-evaluation was not run here.

The frozen command fingerprint is `aa52c151753236c8b97f0ac0e740ca46f8ffe16486ddac52e9eadf1aecdac84a`. It is the SHA-256 of the Large and Base launch argument lists.

## 1. Frozen Large configuration

AirportVisionNet v1.1 Large, 23,450,432 parameters. That is the v1.0 Large count 23,449,904 plus the 528-parameter level-distance bias. Fresh initialization. No Base tensors are loaded.

| Item | Frozen value |
| --- | --- |
| Distance frame | reference, canvas 640, `α = S / 640` |
| Assignment | reference-object size, unchanged |
| Backbone, neck, towers | unchanged |
| Level-distance bias | zero at initialization |
| Loss | Quality Focal Loss, DFL, GIoU |
| Coefficients | `λ_cls = 1`, `λ_IoU = 2`, `λ_DFL = 0.5`, `λ_aux = 1` |
| Foreground prior | 0.01 |
| Sampler | uniform |
| Class balance, zoom, hard-negative mining, quality warm-up | off |
| Seed | 4101 |
| Optimizer | AdamW, betas `(0.9, 0.999)`, matrix decay, weight decay 0.05, clip 1.0 |
| Precision | BF16 autocast, FP32 master weights |
| Microbatch | 1 |
| Accumulation | 8 |
| Effective batch | 8 |
| Peak learning rate | `1e-4` |
| Warm-up | 500 optimizer updates |
| Decay | cosine |
| Minimum learning-rate ratio | 0.1 |
| Floor | `1e-5` |
| Schedule length | 8,000 updates |
| Update budget | 8,000 |
| Epoch cap | 12, which does not bind |
| Canvases | 640, 800, 960 |
| Weights | 225, 144, 100 |
| Validation | every 1,000 updates, ranked AP50 at 640 |
| Checkpoint | every 1,000 updates |
| Recovery file | every 250 updates |
| Non-finite stop | 8 consecutive discarded windows |
| Early stop | patience 5 on the 640 AP50 |
| Workers | 0 |
| Device | CUDA |

Eligible images that enter a window are 63,937. An explicit walk of 6,825 eligible images and 10 unsupervised skips, accumulation 8, reproduces 63,937. The 10 skips do not fill a slot and do not move the partial window. Nine epochs consume `9 × 6825 = 61425` eligible images and 7,686 updates. The next 314 updates are full windows, `314 × 8 = 2512` images. The sum is 63,937. Effective epochs on the eligible count are 9.368. The log field `images_seen` also counts the unsupervised fetches, so it will run ahead of 63,937 by those 10 rows per epoch.

At seed 4101 the 8,000 updates are 3,840 at 640, 2,500 at 800, and 1,660 at 960.

Learning rate on this trajectory: step 0 is `2.0e-7`, step 499 is `1.0e-4`, step 4,000 is `5.970e-5`, step 7,999 is `1.000e-5`.

### Discrepancies closed before the freeze

Phase 4 proposed a checkpoint every 500 updates. This freeze uses 1,000, which is the interval named for the campaign. Recovery stays every 250 updates, so a crash loses at most 250 optimizer updates rather than 1,000. The recovery file is `recovery.pt` and is overwritten. It is not a second research series.

Phase 4 retried a non-finite window forever. The freeze stops after 8 consecutive discarded windows. The historical default remains 0, which is the old retry. The campaign passes `--nonfinite-limit 8`.

The trainer used `max_updates` as the cosine length. A Base run limited to 2,000 updates would have reached the `1e-5` floor at its last step. `--schedule-steps` defaults to 0, which still means "span `max_updates`", so historical runs are unchanged. The frozen Large and Base commands both pass `--schedule-steps 8000`.

`build --plan` reported the v1.0 parameter counts for every profile. With `--distance-frame reference` it now adds the 528 level-bias parameters. A stride-frame plan still reports 23,449,904 for Large.

The manifest header field `ontologyVersion` is `airportvision-ontology-0.4.0`. The training code, the content fingerprint, and the Campaign B1 checkpoints stamp `airportvision-ontology-0.5.0`. The preflight mapping check reads `ontology_version` and does not see the camelCase header, so it does not reject the file. The fingerprint of this file is the B1 fingerprint. The class map used at training time is the code map. The header is not rewritten, because rewriting it would change the file B1 was trained on.

`precision_at_recall_50` in the scorer is the precision-recall curve of the first class in sorted label order. The frozen gate uses the new pooled field `precision_at_recall_50_micro`. The old field is still written, unchanged. Per-class AP50–95 is `per_class_ap50_95`. False positives per image at scores 0.05 and 0.50 are `false_positives_per_image_at_score`. Ranked AP still has no confidence floor.

## 2. Frozen Base control

v1.1 Base from scratch, 14,358,644 parameters. Same seed, same manifest order, same resolution schedule, same AdamW settings, same effective batch, same loss, same 8,000-step cosine. The update budget is 2,000. `--epochs 12` is the same cap as Large and does not bind.

At update 1,999 the shared trajectory is at learning rate `9.141684104366056e-05`. A cosine compressed to 2,000 updates would already be at the `1e-5` floor. Those two numbers are not the same schedule.

Matched exposure at 2,000 updates, for both arms:

| Quantity | Value |
| --- | ---: |
| Eligible images in windows | 15,986 |
| Canvas 640 | 1,004 |
| Canvas 800 | 577 |
| Canvas 960 | 419 |

A gain that appears in Large and not in Base, at this matched exposure, is a capacity result. A gain in both is a recipe result. Neither is automatically an improvement over B1. The optional migrated-B1 arm is not the capacity control and is not part of the frozen launch.

## 3. Dataset integrity

Manifest `backend/data/external/unified/airport-unified-v1.0.0/manifest.json`.

| Check | Result |
| --- | --- |
| Rows | 9,764 |
| Splits | train 6,835, val 1,465, test 1,464 |
| Content fingerprint | `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727` |
| Code class mapping | `airportvision-ontology-0.5.0` |
| Detection-eligible train / val | 6,825 / 1,439 |
| Verified-empty images | 0 |
| Rows with no detection supervision | 48 |
| Quarantined boxes / images | 15,039 / 5,047 |
| Train and val files checked | 8,300 |
| Missing train or val files | 0 |
| Test images opened | 0 |
| Split-group isolation | accepted, 0 leaks |
| Identical sha256 in train and val | 0 |
| Flagged val sha256 present in val / in train | 18 / 0 |

A verified negative is an eligible image whose source supervises the class and whose boxes do not contain it. From the Phase 4 census on this same fingerprint: cone 5,087, safety vest 1,981, worker 533. There is no `verified-empty` image. Quarantined boxes and letterbox padding are ignore regions. An unmatched prediction whose center lies in an ignore region is dropped after matching and is not counted as a false positive.

The 18 flagged validation images are the established 8×8 average-hash twins of training images. They are not byte-identical to a training file. Primary AP includes them. The sensitivity AP excludes them. The split is not leakage-free, and it was not edited. The test split is not used for selection.

Data order is `EpochShuffleSampler` with `manual_seed(seed + epoch)`. Two samplers with seed 4101 and epoch 0 produce the same permutation. Epoch 1 does not. Augmentation uses the same seed, epoch, and index. Zoom probability is 0, so the flip sequence matches the historical policy. `set_resolution` writes the dataset canvas and the augment canvas together. Source boxes are letterboxed with that canvas and, when the batch carries the frame, validation inverts them to the source image.

## 4. Evaluation compatibility

Published Campaign A, B1, and B3 numbers are canvas-space. Their decoder did not receive the letterbox, and their pixels were resampled with `align_corners=True`. B1 AP50 at 640 in that series is 0.0458207155173772. That number is the historical reference. It is not the comparison value for a v1.1 validation file.

The frozen scorer inverts boxes to the source image when a letterbox is present, uses `align_corners=False`, ranks every decoded box, and applies no confidence floor. Size bins are areas in that coordinate system: under `32²` small, under `96²` medium, otherwise large. A source-space small box is not the same object as a canvas-space small box from B1.

A complete B1 re-evaluation under this protocol, at 640 and 960, is a validation pass over 1,439 images twice, plus the candidate-recall diagnostic. Using the Phase 4 Large forward times as an upper bound, one canvas is a few minutes before decode. That is large enough to be a separate authorization, and it was not run. Until it exists, no v1.1 AP is an improvement over B1. The command is the Base score command pointed at `runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt`, with the frozen reference-frame flags removed and the stride-frame B1 configuration restored, `align_corners=True`, and the current source-space inversion left on. That command is a prerequisite design, not a launch command, and it is not executed by this preflight. The frozen v1.1 commands do not load the B1 file.

Primary comparisons keep 300 candidates per class per level. A different budget is a sensitivity file from `candidate_budget_sensitivity_config`. It is not AP. `summarize_stage_recall` reports pre-topk, post-topk, and post-NMS localization recall and sets `replaces_primary_ap` false. The 960 validation file is `val-{updates}-960.json`. Early stopping does not read it.

Positive IoU by class and regression saturation are training-log fields: `positive_iou_by_class` and `saturated_sides` on each optimizer update. They are not validation AP.

## 5. Predeclared decision gates

None of these gates has a result. The preflight did not train.

Engineering success:

- The run reaches 8,000 updates, or the declared early stop, with finite losses.
- A checkpoint resumes at the same update index, canvas, learning rate, and seed.
- Reference-frame Large weights load only into reference-frame Large.

Research success, scored only against the source-space B1 re-evaluation:

- Ranked AP50 at 640 is higher.
- AP50–95 at 640 is higher.
- Aircraft AP50 is not lower.
- Cone pre-topk recall at IoU 0.50 is not lower, and cone AP50 is higher.
- Worker AP50 and safety-vest AP50 are each higher.
- Source-pixel small-object AP50 is higher.
- False positives per image at 0.05 and 0.50 are reported with recall. A drop that comes only from raising a threshold is not a gain.
- The 960 AP50 is reported and is not required to equal the 640 AP50.
- At update 2,000, Large and Base are both reported. Capacity, recipe, and the missing B1 comparison stay separate sentences.

Early stop: five completed 640 AP50 checks that do not raise the best. The check that sets the best does not consume patience. If the best is the first check, at update 1,000, the fifth miss is update 6,000. The 960 file does not count.

Checkpoint selection: `best.json` stores the highest 640 ranked AP50. The last `update-*.pt` is kept even when it is not the best.

Failure: eight consecutive non-finite windows stop the process. The last good `update-*.pt` or `recovery.pt` remains. A corrupted file fails the schema or the shape check and is not copied over that file. A finished run that misses the research gates is a completed training run and is not a successful detector.

## 6. GPU and disk readiness

Phase 4 measured one warmed AdamW step of v1.1 Large on the RTX 5070 Ti Laptop, BF16 autocast, batch 1, no checkpoint. This phase did not repeat that probe.

Measured, one micro-batch plus AdamW state:

| Canvas | Peak allocated | Peak reserved | AdamW state |
| ---: | ---: | ---: | ---: |
| 640 | 2,504,784,896 | 2,692,743,168 | 187,604,780 |
| 800 | 3,741,076,992 | 3,932,160,000 | 187,604,780 |
| 960 | 5,152,555,520 | 5,681,184,768 | 187,604,780 |

All three steps were finite. 960 did not run out of memory. Accumulation does not stack those activations: each micro-batch is backwarded before the next. The analytical `memory_estimate` printed by `--plan` is not a measurement. The table above is the measurement.

Estimated checkpoint bytes, weights plus two FP32 AdamW moments, before pickle overhead:

| Arm | One file | Files retained | Bytes |
| --- | ---: | --- | ---: |
| Large | 281,406,508 | 8 update files plus one recovery | 2,532,658,572 |
| Base | 172,303,728 | 2 update files plus one recovery | 516,911,184 |

The volume holding the repository had 223.4 GB free at preflight. The checkpoint estimate is about 3 GB. Disk space is not a blocker.

Contracts checked in this phase, without another GPU smoke: the 8-step accumulation window commits once; a non-finite limit of 2 stops a toy loop with zero updates; resume refuses a 2,000-step cosine when the configuration asks for 8,000; the same seed repeats the sampler order and the canvas histogram. Optimizer state size, per-canvas memory, and step time remain the Phase 4 measurements.

## 7. Exact commands

Working directory: `backend`. None of these commands was run with `--execute`.

Plan, Large, does not train:

```text
.\.venv\Scripts\python.exe -m app.research.airportvisionnet.v1.train --plan --profile large --max-updates 8000 --output-dir runs/airportvisionnet-v1/v11-large-reference --stage A --distance-frame reference --resolution 640 --resolution-schedule reference-cost --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --batch-size 1 --accumulation 8 --epochs 12 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --min-lr-ratio 0.1 --schedule-steps 8000 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 1000 --recovery-every 250 --early-stop-patience 5 --background-strategy quality_focal --class-balance none --sampler-policy uniform --small-object-focus 0 --decay-policy matrix --nonfinite-limit 8
```

Launch, Large. This is the authorized command. It is not part of the preflight:

```text
.\.venv\Scripts\python.exe -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile large --max-updates 8000 --output-dir runs/airportvisionnet-v1/v11-large-reference --stage A --distance-frame reference --resolution 640 --resolution-schedule reference-cost --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --batch-size 1 --accumulation 8 --epochs 12 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --min-lr-ratio 0.1 --schedule-steps 8000 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 1000 --recovery-every 250 --early-stop-patience 5 --background-strategy quality_focal --class-balance none --sampler-policy uniform --small-object-focus 0 --decay-policy matrix --nonfinite-limit 8
```

Launch, Base control. Same flags, profile `base`, `--max-updates 2000`, output `runs/airportvisionnet-v1/v11-base-scratch`. `--schedule-steps` stays 8000.

Resume replaces nothing except the added flag. Example after update 1000:

```text
--resume runs/airportvisionnet-v1/v11-large-reference/update-1000.pt
```

The rest of the launch command stays identical, including `--schedule-steps 8000`, `--seed 4101`, and `--distance-frame reference`. A changed schedule, decay policy, distance frame, seed, or cosine length is refused before the weights load.

Score one checkpoint and exit. This does not train. The report is written as `val-0.json` because score-init passes update 0:

```text
.\.venv\Scripts\python.exe -m app.research.airportvisionnet.v1.train --authorize-training --score-init --init-checkpoint runs/airportvisionnet-v1/v11-large-reference/update-1000.pt --profile large --max-updates 8000 --output-dir runs/airportvisionnet-v1/v11-large-reference --stage A --distance-frame reference --resolution 640 --resolution-schedule reference-cost --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --batch-size 1 --accumulation 8 --epochs 12 --learning-rate 1e-4 --weight-decay 0.05 --warmup-steps 500 --min-lr-ratio 0.1 --schedule-steps 8000 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 1000 --recovery-every 250 --early-stop-patience 5 --background-strategy quality_focal --class-balance none --sampler-policy uniform --small-object-focus 0 --decay-policy matrix --nonfinite-limit 8
```

In-training validation already writes `val-{updates}.json` and `val-{updates}-960.json` every 1,000 updates. That is the campaign record. `--score-init` is the offline repeat.

Monitoring: `run_header.json` at start, `metrics.jsonl` after each applied update, `best.json` when the 640 AP50 improves. Read `resolution`, `images_seen`, `effective_epochs`, `learning_rate`, `grad_norm`, `mean_positive_iou`, `positive_iou_by_class`, `saturated_sides`, `assignment_positives_per_class`, and the loss components. Checkpoint names are `update-1000.pt` through `update-8000.pt`, plus `recovery.pt`. Each file stores the dataset fingerprint, the class-mapping string, the git commit from `rev-parse` at launch, the seed, the schedule, and the cosine length.

## 8. Estimated computational cost

From the Phase 4 step times and the seed-4101 canvas counts. JPEG decode, host copies, assignment, NMS, and checkpoint writes are outside these figures.

Large training, 8,000 updates: 60,147 seconds, 16.7 hours.

Base training, 2,000 updates, using the Large step times as an upper bound: 14,751 seconds, 4.1 hours. Base was not timed on its own.

Validation, Large forward time as an upper bound, 1,439 images at 640 and 960, eight Large checks and two Base checks, before decode: about 2.6 hours plus 0.6 hours. Decode cost is unmeasured.

A B1 source-space re-evaluation is one Base-sized validation at 640 and 960 and is not included above. It is the scoring prerequisite.

## 9. Regression test results

`backend/tests/test_airportvisionnet_v1_phase5.py` locks the 63,937 and 15,986 image counts, the shared cosine against a compressed 2,000-step cosine, the parser round-trip of both launch commands, the reference-frame parameter count 23,450,432, sampler repeatability, resume refusal of a short cosine, an 8-micro-batch window, the non-finite stop, and the new score fields.

Phase 5, Phase 4, and readiness: 24 passed, exit code 0.

Phase 1, Phase 2, Phase 3, Phase 5, the v1 suite, learning, systems, and executable: 84 passed, exit code 0. The systems warning about converting a gradient-bearing tensor to a scalar is the existing warning.

## 10. Remaining blockers

No engineering blocker prevents launch.

The research comparison is blocked until the source-space B1 re-evaluation is authorized and run. The published canvas-space AP50 is not that baseline.

The manifest header still says ontology 0.4.0. Training stamps 0.5.0. The fingerprint matches B1. The header was left as it is.

The 18 average-hash twins stay inside primary AP. That is a known property of the split, not a new defect.

One Phase 4 sample found the 800 canvas about as slow as 960. The weights stay 225, 144, and 100. They were not searched again.

`--score-init` writes `val-0.json` rather than `val-{updates}.json`. The in-training files are the ones the gates read.

## 11. Recommendation

**GO.**

The Large configuration and the Base control are frozen, the image count is reproduced with partial windows, the dataset file matches the B1 fingerprint, train and val images are present, and the 960 batch-1 step fits in the measured GPU memory. Disk space covers the checkpoint estimate.

Launch still requires a separate authorization. Running the commands in section 7 with `--execute` is that authorization, and this preflight did not give it. A completed run is not a successful detector until the gates in section 5 are scored against the source-space B1 baseline.

Phase 6 does not start from this document.
