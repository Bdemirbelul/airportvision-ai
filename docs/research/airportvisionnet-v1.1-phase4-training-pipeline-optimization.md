# AirportVisionNet v1.1 — Phase 4: Training Pipeline and Learning Strategy

Phase 3 commit `f7d5d19` stands. This phase does not start a training campaign, does not start Campaign B4, and does not replace Campaign B1 update-2000. The checkpoint at `backend/runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt` was rechecked: 172,687,781 bytes, SHA-256 `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a`.

The v1.0 constructor `build("base"|"large"|"xl")` stays on stride-unit distances. `SUPPORTED_RESOLUTIONS` stays `(640, 960, 1280)`. The v1.1 research configuration stays `v11_config`: reference canvas 640, distance unit `α = S / 640`, and the zero-initialized per-level distance bias. Quality Focal Loss, distribution focal loss, GIoU, the foreground prior 0.01, and the loss coefficients `λ_cls = 1`, `λ_IoU = 2`, `λ_DFL = 0.5`, `λ_aux = 1` stay the baseline. The production YOLO pipeline is unchanged. An untrained v1.1 model is not a detection result, and this phase reports no average precision.

## 1. Confirmed training pipeline deficiencies

The trainer that produced Campaigns A, B1, and B3 had one canvas for the whole run. Resume checked that stored resolution against the new configuration. It had no way to restore a sequence of canvases, because no sequence existed.

`default_optimizer` put every trainable parameter, including biases and the level-distance bias, into one AdamW group with weight decay 0.05. That is the historical B1 layout. A fresh Large run that wants matrix decay has to ask for it. The default stays uniform so an old checkpoint can resume.

The CLI default peak is `1e-4` and the CLI default `min_lr_ratio` is `0.01`, so an unattended run decays to `1e-6`. Campaign B1 reached the same floor by a different route: peak `1e-5` and ratio `0.1`. Its last 500 updates moved AP50 by about 0.0007. Those defaults are historical and stay in place. The Large proposal overrides them explicitly.

The authorized factory called `build(profile)`. A Large campaign that used that path would train stride-frame v1.0 Large, 23,449,904 parameters, rather than reference-frame v1.1 Large, 23,450,432 parameters. The reference-frame constructor existed and was not wired to the training entry point.

The metrics record had the loss terms, the learning rate, the gradient norm, assignment counts, and GPU bytes. It did not record the canvas, images seen, effective epochs, mean positive IoU, saturated distance sides, or the classification and box tower gradient sizes.

Validation wrote ranked AP at one canvas. It did not keep a second official canvas out of the early-stopping decision, and it did not separate pre-topk localization recall from average precision.

Class-balanced repeats, inverse-square-root class weights, hard-negative mining, and small-object zoom already exist as explicit flags and default off. Quality-target warm-up does not exist. This phase leaves all five off.

## 2. Implemented engineering improvements

The schedule, the decay split, and the reference-frame model are opt-in.

- `resolution_schedule` defaults to unset. `"reference-cost"` is the only named schedule.
- `decay_policy` defaults to `"uniform"`. `"matrix"` decays rank-2 and higher tensors and leaves 1-D parameters, norm scales, and `level_distance_bias` at zero decay. That bias is rank 2, so the exclusion is by name.
- `distance_frame` defaults to `"stride"`. `"reference"` builds `AirportVisionNetV1(v11_config(profile))`. Stage A of that path is the v1.1 detector. The historical `build()` call remains the stride path.
- A resolution schedule requires `workers=0`. A prefetched batch would letterbox at the previous canvas.
- One optimizer update uses one canvas for every micro-batch in its accumulation window. The canvas changes when the window is empty, before the next fetch.
- The canvas is `canvas_for_update(update_index, seed)`. The function is SplitMix64 on integers. It does not read the process RNG. Restoring the update counter and the seed restores the sequence.
- Exact resume refuses a schedule mismatch, a decay-policy mismatch, a distance-frame mismatch, a schedule-seed mismatch, a `min_lr_ratio` mismatch, a resolution mismatch, or a profile mismatch. A checkpoint that lacks the new keys resumes as a single canvas, uniform decay, and the stride frame. That is the B1 layout.
- `migrated_reference_state` still returns a new state dict, clones shared tensors, zero-fills the level bias, and sets `trained_reference` false. It does not load the module and it does not write a checkpoint. `assert_same_profile` refuses a Base state as a Large initialization.
- The detection loss now also returns a detached `positive_iou_sum` and a count of distance sides at or above `reg_max - 1`. The total loss is unchanged.
- `candidate_budget_sensitivity_config` refuses the primary cap of 300, keeps the confidence floor unset, and keeps `max_detections` at 300. `summarize_stage_recall` is labeled `candidate-diagnostic` and `replaces_primary_ap` is false.
- When the reference-cost schedule is on, validation still returns the AP50 at `config.resolution` to early stopping, and writes a sibling `val-{update}-960.json`. The 960 score does not enter the patience counter.

## 3. Multi-resolution training design

The training canvases are 640, 800, and 960. All three are multiples of 32. 800 is a training canvas only. `set_resolution` rejects 1280. 1280 stays an evaluation resolution and is not part of this schedule.

The reference frame is unchanged. A box of source side `s` on an image whose short side is `m` has reference side `s * min(640 / width, 640 / height)`. At canvas `S` the network regresses that reference side divided by `α = S / 640`. Assignment uses the reference size, so the preferred stride does not move when the canvas moves. At 640, `α = 1` and the reference targets equal the stride-frame targets.

Pixel cost relative to 640 is `(S / 640)²`: 1, 1.5625, and 2.25. Inverse-cost integer weights are 225, 144, and 100. Their sum is 469. Each canvas then has the same expected pixel-work, because cost times weight equals 225 for all three. The fractions are 225/469, 144/469, and 100/469, about 0.480, 0.307, and 0.213. The reference canvas, which is also the canvas where B1 was trained and where `α = 1`, receives the most updates. 960, where the stride-unit scale error showed up, receives the fewest. 800 is the intermediate training canvas so the schedule is not only the two endpoints.

For seed 4101 and 8,000 updates the realized counts are 3,840 at 640, 2,500 at 800, and 1,660 at 960. The function does not consume the training RNG, so those counts are the counts a resumed run will repeat.

The measured wall-clock on one warmed step does not follow the pixel ratios exactly. That measurement is in section 6. The weights stay on the pixel model. One step per canvas is too thin a sample to retune a schedule, and the 640 step was taken immediately after a 640 warmup.

Image and box transforms share the canvas. `set_resolution` writes the dataset resolution and the augment policy's `canvas_size` together. A centered half-width box on an 8×8 source measured 800/640 times wider after the canvas changed from 640 to 800. Zoom stays at probability 0 in the proposal, so the B3 confound of zoom plus a 960 canvas is not repeated. Truncated boxes produced by a future zoom are already appended to the ignore set by the existing augment path.

Gradient shapes do not depend on the spatial size. A fully convolutional head produces the same parameter-gradient shapes at 640, 800, and 960, so an accumulation window can sum them. The window is still single-canvas, so a step never mixes two spatial costs.

## 4. Small-object sampling and supervision analysis

The census reads `airport-unified-v1.0.0` manifest rows. It does not open images and it does not score the test split. The content fingerprint is `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727`. The manifest has 9,764 rows: 6,835 train, 1,465 val, 1,464 test. Detection-eligible training rows are 6,825. Ten training rows have no detection supervision. There are no `verified-empty` images. A verified negative for a class is an eligible image whose source supervises that class and whose boxes do not contain it.

| Class | Objects | Images with the class | Verified-negative images | Reference area p50 | Objects with area under 32² | Max side ≤ 64 | Max side in (64, 128] | Max side in (128, 256] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Worker | 15,432 | 5,837 | 533 | 591 | 11,203 | 10,182 | 5,242 | 8 |
| Safety vest | 10,207 | 4,389 | 1,981 | 231 | 10,170 | 10,202 | 5 | 0 |
| Cone | 3,394 | 1,283 | 5,087 | 119 | 3,394 | 3,394 | 0 | 0 |

Reference max-side percentiles match the source-side percentiles at the reported precision. The short side of an eligible training image is 640 at the minimum, the median, and the 90th percentile, and 1,121 at the maximum. For at least 90 percent of eligible training images the letterbox scale onto the 640 reference is 1, so the reference side is the source side. Cone's reference-area median, 119, matches the letterboxed area reported in the Campaign A forensics.

Every cone falls in the stride-4 size bin `(0, 64]`. Almost every vest does too. Workers split between stride 4 and stride 8, with 8 objects in the stride-16 bin. The nominal level is a property of the reference size. Changing the training canvas does not move a cone onto a coarser level.

Cone appears in 1,283 of 6,825 eligible images, about 18.8 percent. A uniform window of 8 images therefore expects about 1.5 cone images, and about one window in five contains none. Worker appears in 85.5 percent of eligible images and safety vest in 64.3 percent. Aircraft appears in 6,803. The rare diploma labels remain rare: ramp-loader has 4 images and 4 objects, baggage-truck has 14, stairway has 10 images. A uniform sampler will almost never show those labels. That is a property of the manifest.

Verified-negative supervision is already in the default quality-focal term. Cone has 5,087 such images. Worker has 533. The cone failure described in Phase 3 is not a missing negative. It is a positive cell whose detached IoU target is low, so the classification gradient is small while GIoU and distribution focal loss still move the box. Oversampling cones would repeat that weak positive. It would not repair the target.

This phase did not rerun per-class gradient statistics on airport images. Phase 3 already measured them on an untrained v1.1 Base model: a 12-pixel cone produced classification-tower L1 0.00217 against box-tower L1 0.372. The training log now records both tower sizes, the per-class positive counts, the per-level positive counts, and the mean positive IoU on every optimizer update, so the future campaign can see whether that gap closes as the boxes improve.

Optional strategies stay off. Each one changes the training distribution, so turning one on inside the Large run would mix a sampling effect with the capacity effect.

| Strategy | What it would change | Calibration | Generalization |
| --- | --- | --- | --- |
| Class-balanced repeats | Repeat an image by its rarest class, at most four times | Rare-class score pressure rises on repeated scenes | A repeated camera can look like new evidence |
| Inverse-square-root class weights | Scale the positive classification term, cap 8 | The positive term stays a weighted mean, and the gradient prefers rare classes | A class with few images can dominate the classification update |
| Hard-negative mining, ratio 3 | Mine background logits per class, including a class with no positive | B1 used this and ranked false positives stayed near 4,000 per image | The mined cells move with the model |
| Small-object zoom | Zoom one small box toward a 48-pixel side, cap 3× | B3 used probability 0.5 together with a 960 canvas, and those two effects were not separable | A crop that cuts another object has to keep that object in the ignore set |
| Quality-target warm-up | Replace the detached IoU target with 1 for early updates | Early confidence would mean the cell was assigned, and inference would read it as localization quality | Phase 3 showed the box loss already moves while the IoU target is low |

The proposal sets `class_balance=none`, `sampler_policy=uniform`, `small_object_focus=0`, and `background_strategy=quality_focal`. The stored hard-negative ratio remains the historical default 3 and is unused while the strategy is quality focal.

## 5. Optimizer and learning-rate strategy

The optimizer is AdamW, betas `(0.9, 0.999)`, weight decay 0.05 on the matrix group and 0 on biases, norm scales, and the level-distance bias. The clip norm is 1.0. The loss is divided by the accumulation count before backward. `grad_multiplier(K, M) = K / M`, so a partial window equals the mean of the micro-batches that actually accumulated. A unit check on CPU shows two half-scaled backwards match one backward of the same mean under AdamW with zero decay.

Non-finite losses and non-finite gradients discard the window, zero the gradients, and do not advance the scheduler. An AMP overflow aborts the update the same way. BF16 does not use a gradient scaler. Master weights and AdamW moments stay FP32. The smoke below ran the forward and backward in BF16 autocast.

The schedule is linear warmup and then cosine decay, unchanged:

- step `t < warmup`: `lr * (t + 1) / warmup`
- after warmup: cosine from `lr` down to `lr * min_lr_ratio`

The Large proposal uses peak `1e-4`, warmup 500, `min_lr_ratio` 0.1, and 8,000 updates. The floor is `1e-5`, which is B1's peak. It is not B1's `1e-6` floor.

| Optimizer updates already finished | Learning rate |
| ---: | ---: |
| 0 | 2.0e-7 |
| 499 | 1.0e-4 |
| 4,000 | 5.970e-5 |
| 7,999 | 1.000e-5 |

Effective batch size is 8: batch size 1 and accumulation 8. Eligible images are 6,825, so an epoch is 853 full windows plus one partial window of the remaining image, 854 updates. Twelve epochs would be 10,248 updates, so the update cap stops the run. At 8,000 updates the run has completed 9 epochs and 314 updates of the next epoch. Those 314 updates are full windows. Eligible images that enter a window are `9 * 6825 + 314 * 8 = 63,937`. Effective epochs on that count are `63937 / 6825 = 9.368`. The full-window product `8000 * 8 = 64,000` is the count before the nine epoch-end partials, which replace 8 images with 1 and remove 63 images.

The metrics field `images_seen` counts loader fetches. The train split has 6,835 rows, and the 10 rows with no detection supervision are fetched, skipped, and do not fill a slot. Effective epochs in the log divide fetches by the loader length, 6,835. The figure 63,937 is the eligible-image count and is the one the campaign uses.

The CLI defaults are not edited. A run that omits `--min-lr-ratio` still decays toward `1e-6`. The campaign passes `0.1` on the command line.

## 6. Actual GPU memory and timing measurements

The probe built v1.1 Large, 23,450,432 parameters, on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Weights stayed FP32. The forward and backward ran under BF16 autocast. AdamW used the matrix groups. One untimed 640 step allocated the optimizer state. Each measured row then reset the peak counters, synchronized CUDA, ran one forward, one backward, and one AdamW step, and synchronized again. The scalar is the sum of the head outputs. It is not the detection loss. It exists so the backward visits the full network. No checkpoint was written.

| Canvas | Forward | Backward | AdamW step | Peak allocated | Peak reserved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 640 | 0.241 s | 0.279 s | 0.022 s | 2,504,784,896 | 2,692,743,168 |
| 800 | 0.572 s | 0.757 s | 0.028 s | 3,741,076,992 | 3,932,160,000 |
| 960 | 0.563 s | 0.747 s | 0.024 s | 5,152,555,520 | 5,681,184,768 |

AdamW state is 187,604,780 bytes on every row, about two FP32 moments for 23,450,432 parameters. All three steps were finite. 960 did not run out of memory.

Phase 3 measured Large at 960, BF16, batch 1, one backward, and no optimizer, at 4,994,036,736 bytes allocated and 5,502,926,848 bytes reserved. The reserved peak here is 178,257,920 bytes higher, in the same range as the AdamW state. The earlier device query on this GPU reported 12,820,480,000 bytes of CUDA memory. The 960 training peak uses under half of that. The campaign stays at batch 1. A larger batch was not measured.

Forward plus backward is 0.520 s at 640, 1.329 s at 800, and 1.310 s at 960. The 960/640 ratio is 2.52, next to the pixel ratio 2.25. The 800/640 ratio is 2.56, well above the pixel ratio 1.56, and the 800 step is as slow as the 960 step in this single sample. The 640 step followed a 640 warmup, so part of that gap can be cache. The schedule is not retuned from this sample.

A compute-only estimate for 8,000 updates, using these step times, the seed-4101 canvas counts, and eight micro-batches per update, is about 60,100 seconds, or 16.7 hours. That figure excludes JPEG decode, host-to-device copies of real images, the detection-loss assignment, validation, and checkpoint writes. A forward-only sketch of the eight validation points, 1,439 images at both 640 and 960, adds on the order of 2.6 hours and still excludes decode. Treat both numbers as planning bounds from one step per canvas.

## 7. Checkpoint and recovery guarantees

Research checkpoints use schema `airportvisionnet-v1-registry-1`. The library writer stamps `trained-unvalidated` only with authorized optimizer evidence. `load_checkpoint` on the official path refuses research files. This phase did not call either writer on the smoke weights.

An exact resume restores weights, optimizer state, AMP state, RNG, the update counter, the sampler cursor, and early-stopping state. A warm start from `--init-checkpoint` restores weights only. The resolution schedule is a function of the restored update counter and the seed, so the next canvas matches the canvas that would have been chosen had the process never stopped.

Resume rejects the load before `load_state_dict` when the schedule, the decay groups, the distance frame, the seed, the learning-rate floor ratio, the nominal resolution, or the profile disagree. A missing `heads.level_distance_bias` is zero-filled only when the frames already match and `allow_zero_level_bias` is set. A frame mismatch is refused even with that flag. Base tensors are refused as Large tensors by profile name and, independently, by state shape.

Checkpoints are written when a window closes, so the saved gradient buffer is empty. Recovery checkpoints overwrite `recovery.pt` on the recovery interval. They are not a second campaign. Campaign B1's file is not on that path.

`capture_rng_state` and `restore_rng_state` cover Python, Torch, NumPy, and CUDA. A round trip was checked in the Phase 4 tests.

## 8. Training monitoring capabilities

Each applied optimizer update appends one JSON line. The line carries the total loss and the classification, localization, distribution, and auxiliary terms; the learning rate; the clipped gradient norm; per-class and per-level positive counts; class exposure; mean positive IoU; saturated distance sides; classification-tower and box-tower gradient L1; the canvas; images seen; effective epochs; allocated and reserved GPU bytes; and throughput in updates per second. Adding keys does not remove the fields Campaign A and B1 already wrote.

A non-finite loss or gradient increments the non-finite counter, discards the window, and retries the same update index, which is the same canvas. Invalid distance targets still raise inside distribution focal loss when a side leaves `[0, reg_max]`. They are not clamped. A window of verified-negative images can legally contain zero positives, so a zero positive count is recorded and does not by itself stop the run. A long run of zero positives on images that contain objects is a failure to inspect in that log, not an automatic halt.

The primary validation file remains ranked AP at the nominal canvas, with the confidence floor unset and 300 candidates per class per level. The 960 sibling is a second ranked-AP report and is not fed to early stopping. `summarize_stage_recall` reports pre-topk, post-topk, and post-NMS localization recall at IoU 0.50. That recall is a candidate diagnostic. It is not average precision. A sensitivity configuration may change only `candidates_per_class`, must use a count other than 300, and must keep the null confidence floor. The historical cap and `evaluation_decode_config` stay the primary protocol.

Ranked AP in this pipeline does not apply a 0.05 confidence floor. False positives per image belong at documented score thresholds beside the ranked curve. Phase 3 already showed that a 0.50 threshold cuts false positives by discarding recall. This phase does not raise a threshold.

## 9. Regression test results

`backend/tests/test_airportvisionnet_v1_phase4.py` covers the schedule and its histogram, the single-canvas accumulation window, matrix versus uniform AdamW groups, accumulated gradients against the joint mean, the Large learning-rate curve and the `1e-5` floor, the three initialization policies, resume refusal of a schedule change, RNG restoration, non-finite gradients, the metrics line, letterbox scaling across 640 and 800, rejection of 1280 as a training canvas, the candidate diagnostic, and the opt-in reference-frame factory. The reference factory adds exactly 528 parameters to Base, 14,358,644 in total. `SUPPORTED_RESOLUTIONS` is unchanged.

The Phase 4 file was run together with the Phase 1, Phase 2, Phase 3, v1, learning, systems, and executable suites:

`89 passed`, exit code 0.

The warning in the systems suite about converting a grad-bearing tensor to a scalar is pre-existing and did not fail the run.

## 10. Proposed consolidated training campaign

The proposal is a dict, `proposed_large_campaign()`. Importing it does not train. `executes` is false. The command line that matches it is an explicit override of the historical defaults.

Primary arm, v1.1 Large from scratch:

- Profile `large`, `v11_config`, reference frame, reference canvas 640, level-distance bias on, 23,450,432 parameters.
- Initialization `v11-large-scratch`. No checkpoint is loaded. Base tensors are not copied in.
- Dataset fingerprint and ontology as in section 4. Eligible training images 6,825.
- Schedule `reference-cost`, seed 4101, nominal and early-stop canvas 640, extra validation canvas 960.
- Batch 1, accumulation 8, effective batch 8, workers 0.
- AdamW, matrix decay, weight decay 0.05, betas `(0.9, 0.999)`, clip 1.0.
- Peak learning rate `1e-4`, warmup 500, cosine, `min_lr_ratio` 0.1, floor `1e-5`, 8,000 updates.
- Eligible images that enter a window: 63,937. Effective epochs on the eligible count: 9.368. The log's `images_seen` also counts the 10 unsupervised training rows.
- Quality focal loss, uniform sampler, no class weights, no small-object zoom, foreground prior 0.01, coefficients unchanged, BF16.
- Validate every 1,000 updates. Early stopping watches ranked AP50 at 640 only, patience 5, higher is better. The 960 report is written and ignored by that rule.
- Checkpoint every 500 updates. Recovery every 250.
- Primary decoder: confidence floor unset, 300 candidates per class per level, class-aware NMS 0.5, max 300. A candidate-budget sensitivity file, if written, is labeled and is not the primary AP.
- Aligned corners stay at the current default, false. A historical reproduction of A, B1, or B3 still has to pass `align_corners=True`.

Capacity control, v1.1 Base from scratch, same schedule, same objective, same optimizer, 2,000 updates. The comparison at update 2,000 is capacity under one recipe. The optional migrated Base arm calls `migrated_reference_state` with `acknowledge_untrained_reference=True`, starts a fresh optimizer, and is an initialization comparison. It is not the capacity control, and it is not a trained reference-frame model. `migrated_reference_state` does not produce trained v1.1 weights.

Predeclared success criteria, none of which this phase claims to have met:

- Losses and gradients stay finite through the update budget.
- A reference-frame checkpoint loads into a reference-frame model of the same profile, and a Base file is refused by Large.
- At update 2,000, Large and the Base-scratch control are reported together, with pre-topk localization recall beside ranked AP50 and AP50–95, per-class AP, source-space size AP, and false positives per image at the documented thresholds.
- Campaign B1's 640 AP50, 0.0458207155173772, remains the historical reference detector. Beating it is not a criterion this document can score, because the campaign has not run.
- A gain that appears only in the migrated Base arm is an initialization result. A gain that appears in Large and not in the Base-scratch control is a capacity result. A gain that appears in both scratch models, under this recipe, is a training-recipe result. Those three are reported separately.

Early stop: five completed 640 AP50 checks that do not improve the best. The check that sets the best does not consume patience. Hitting the update cap is a normal stop. A non-finite window is retried at the same index. A corrupted checkpoint fails the schema or the shape check and is not copied over the last good file. Recovery resumes from `recovery.pt` or from the last `update-*.pt` with the same schedule, decay policy, distance frame, and seed.

The compute-only planning bound is about 17 hours for the Large arm on this GPU, plus validation, from the measurements in section 6. The Base control is shorter and was not timed separately. Neither arm was launched.

## 11. Remaining risks

The cone classification gradient stays weak until localization improves. The loss was not changed, on purpose. A long run can spend updates moving boxes while cone confidence stays near the prior. The new mean-positive-IoU column is the place to see that.

The 300-candidate budget still removes localized cones, workers, and vests before NMS, as Phase 3 measured. The primary decoder is unchanged. A sensitivity file can separate that ranking loss from a localization miss. It must not be quoted as AP.

Uniform sampling leaves diploma classes almost unseen. Leaving the optional samplers off keeps the capacity comparison interpretable. It also means this campaign is unlikely to move ramp-loader, baggage-truck, or stairway.

The pixel-cost weights give 800 more updates than its measured step time earned in a single sample. If that sample holds up, 800 is as expensive as 960 and the equal-pixel-work story overstates 800's share. The weights were not searched. A later campaign can replace them with a named schedule after a longer timed probe. This one stays `reference-cost`.

The memory probe's backward is a sum of outputs, not `detection_loss`. Assignment tensors are small next to the feature maps, and the 960 reserved peak sits about one AdamW state above the Phase 3 no-optimizer figure. A real detection step could still land a little higher. It was not given a second, longer GPU experiment.

Validation cost, JPEG decode, and checkpoint IO are outside the 16.7 hour figure. The eight-image Phase 3 audit is not a substitute for the 1,439-image validation report.

Published A, B1, and B3 scores are canvas-space. A future report that receives a letterbox is source-space. The two series stay separate. The 18 validation images whose average hash also appears in train stay inside the primary AP. The sensitivity AP excludes them. The split is not leakage-free, and it was not edited.

## 12. Phase 5 readiness recommendation

The training system can carry a controlled v1.1 Large run and a matched Base-scratch control: the schedule resumes, the reference-frame model is opt-in, the learning-rate floor is `1e-5` for that run only, the 960 batch-1 AdamW step fits in this GPU's memory, and the logs can separate localization, ranking, capacity, and initialization.

Phase 5 is not started. The campaign in section 10 is a proposal. Launching it takes a separate authorization. No average precision from this phase should be entered as a v1.1 result.
