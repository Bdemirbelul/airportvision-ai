# AirportVisionNet v1.1 — Phase 3: Detection Head and Learning Dynamics

Phase 2 commit `8463758` stands. This phase does not start Campaign B4, does not train, and does not replace Campaign B1 update-2000. The v1.0 `build("base"|"large"|"xl")` configuration stays on stride-unit distances. The v1.1 research configuration stays `v11_config`: reference canvas 640, distance unit `α = S / 640`, and the zero-initialized per-level distance bias. An untrained v1.1 head is not a detection result.

The head formula is unchanged. The work is a measurement of classification and localization gradients, quality-focal targets, candidate survival, and small-object assignment, plus regression tests that lock those measurements.

## 1. Confirmed detection-head deficiencies

Three behaviors are measured. One is the quality-focal contract. Two are properties of the trained B1 head under the existing ranked decode. None of them is a formula error that this phase rewrites.

**The positive classification gradient collapses when the detached IoU target is low.** At the foreground prior 0.01, with focal gamma 2, the quality-focal gradient of one logit is about `-0.00025` at target 0.05 and about `-1.06` at target 1. A 12-pixel box on an untrained v1.1 Base model decodes to mean positive IoU 0.093. Its classification-tower gradient L1 is 0.0022, while the box-tower gradient L1 is 0.372. Localization still moves. The classification logit of that cell barely moves until the box improves. That coupling is Quality Focal Loss. The IoU written into the target is detached, so the classification term does not send a gradient into the distance head. GIoU and distribution focal loss do not read the quality target.

**Training assignment is outside that loop.** `_detection_targets` calls `assign_image` without predictions. A high-IoU prediction can change task-aligned assignment, and the trainer does not pass one. Poor confidence does not choose the next set of positive cells.

**The trained B1 head fills the ranked candidate budget on every pyramid level.** On eight validation images, every stride retains `8 × 18 × 300 = 43,200` boxes, which is the full per-class top-k. Post-NMS still returns about 5,366 boxes per image at 640. Same-class pairs at IoU 0.50 after NMS are zero, so the density is distinct boxes, not a failed NMS. The cap removes localized objects before that NMS: 8 of 32 cones, 17 of 86 workers, and 9 of 61 safety vests at 640. Aircraft at 640 loses none of its localized boxes to top-k. Raising the cap or the confidence threshold is not a learning fix, and this phase does not do it.

No shared-tower leak, no clamped regression target, and no centered object forced onto an unrepresentable nominal level showed up in the synthetic contracts. Those hypotheses are closed in sections 2 and 5.

## 2. Classification and localization gradient analysis

The classification tower and the box tower are separate `ConvNormAct` stacks. They meet in the neck. A backward through the classification logits leaves every box-tower parameter without a gradient. A backward through the distance logits leaves every classification-tower parameter without a gradient.

The loss normalizes the two classification terms separately. `Z+` is the positive class-cell count and `Z-` is the negative class-cell count. One positive logit is divided by `Z+` only. Doubling the background map from 7 negatives to 15 leaves the positive logit gradient unchanged and scales each negative logit gradient by `7/15`. A single foreground logit is not divided by the background count.

`hard_negative_per_class` with ratio 3 keeps quality focal loss and, for a class with no positive cell, still mines `3 × max(positives, 1)` background logits. Easy background logits outside that budget receive no gradient. v1.1 does not change the default strategy. The default remains `quality_focal`. Campaign B1 selected `hard_negative_per_class` on the command line.

One untrained v1.1 Base model, batch 1, canvas 640, FP32, train mode, one object per backward, no optimizer step, on an NVIDIA GeForce RTX 5070 Ti Laptop GPU:

| Object | Side | Preferred stride | Positives | Mean IoU target | Cls-tower grad L1 | Box-tower grad L1 | Foreground cls grad L1 | Owning-level background cls grad L1 | Distance grad L1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cone | 12 | 4 | 8 | 0.093 | 0.00217 | 0.372 | 0.00130 | 2.25e-6 | 0.999 |
| Safety vest | 24 | 4 | 8 | 0.373 | 0.0943 | 0.185 | 0.0604 | 2.25e-6 | 0.803 |
| Worker | 36 | 4 | 8 | 0.734 | 0.723 | 0.333 | 0.441 | 2.25e-6 | 1.641 |
| Aircraft | 280 | 32 | 8 | 0.722 | 0.607 | 0.203 | 0.419 | 3.66e-8 | 1.250 |

Distance gradient is confined to the level that owns the positives. The other three levels contribute no distance gradient. The background classification gradient stays near `1e-6` across hundreds of thousands of negative class-cells, because a target of 0 against the 0.01 prior has modulating factor `0.01²`. At initialization the background term does not drown the foreground term. The cone's classification gradient is small because its IoU target is 0.093.

The distance prior remains bin 4, bias 6, on every side. With the level bias at zero, the untrained half-side is `4 × stride` reference pixels: 16, 32, 64, and 128. A 12-pixel cone is smaller than the stride-4 prior box, which is why its initial IoU is low. The prior is scale-appropriate across levels. This phase leaves it in place.

## 3. Confidence supervision findings

The classification target on an assigned cell is the detached diagonal IoU of the decoded box. Verified background targets are 0. With the localization, distribution, and auxiliary coefficients set to zero, the classification backward produces a nonzero classification gradient and a zero distance gradient. With the real coefficients restored, a tiny box and a matched box share the same initial logits: the matched box has IoU above 0.9, the tiny box has IoU below 0.2, the matched classification gradient is more than ten times larger, and the tiny box still produces a nonzero distance gradient.

The proposed loop is therefore split in two. Confidence of a badly localized cell learns slowly. The box loss of that same cell does not wait for the confidence target. Scheduled quality warm-up, a second quality head, and a change to the 0.01 foreground prior would all train a score that is no longer the decoded IoU. The measurements do not show a localization deadlock that would justify that split. Quality Focal Loss stays the training and inference score. There is still one sigmoid over the classification logit.

On the trained B1 head the cone score distribution matches that slow start. Across the eight images, content cells at 640 have cone-score median 0.0020, 99th percentile 0.022, and maximum 0.394. The fraction of cone scores at or above 0.50 is zero. Nine of the 32 cones are localized after NMS with score below 0.05, and two more sit between 0.05 and 0.50. None reach 0.50. That is the same confidence gate already separated from cone AP50 in Phase 1. Worker and safety-vest cells do reach 0.50 (maxima 0.848 and 0.804).

## 4. Candidate filtering analysis

The probe is eight validation images from airport-ground-operations, the first eight validation rows that contain a cone, a worker, or a safety vest. It is not a validation AP. Historical pixels use `align_corners=True`. The decode protocol is the ranked configuration: confidence floor unset, 300 candidates per class per level, class-aware NMS at IoU 0.50, maximum 300 per class after NMS. B1 `update-2000.pt` was loaded into the stride-unit Base model and was not written back. SHA-256 before and after is `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a`, 172,687,781 bytes.

The images hold 194 supervised objects: 15 aircraft, 86 workers, 61 safety vests, 32 cones.

Localization recall at IoU 0.50:

| Canvas | Class | Objects | Pre-topk | Post-topk | Post-NMS |
| ---: | --- | ---: | ---: | ---: | ---: |
| 640 | All | 194 | 0.778 | 0.603 | 0.541 |
| 640 | Aircraft | 15 | 0.867 | 0.867 | 0.867 |
| 640 | Worker | 86 | 0.826 | 0.628 | 0.570 |
| 640 | Safety vest | 61 | 0.738 | 0.590 | 0.525 |
| 640 | Cone | 32 | 0.688 | 0.438 | 0.344 |
| 960 | All | 194 | 0.773 | 0.490 | 0.325 |
| 960 | Aircraft | 15 | 0.333 | 0.333 | 0.133 |
| 960 | Worker | 86 | 0.802 | 0.500 | 0.326 |
| 960 | Safety vest | 61 | 0.836 | 0.475 | 0.344 |
| 960 | Cone | 32 | 0.781 | 0.562 | 0.375 |

At 640 the cone and worker losses between pre-topk and post-topk are the candidate cap. Aircraft localization survives the cap. At 960 the same frozen stride-unit head drops aircraft pre-topk recall to 0.333, which is the canvas-scale shift from Phase 1. Cone and safety-vest pre-topk recall at 960 are higher than at 640 on this sample. The 960 cap then removes a larger share, because `candidates_per_class` stays 300 while P2 grows from 160×160 to 240×240 and every level is already full at 640.

Post-NMS duplicate pairs at IoU 0.50 are zero at both canvases. NMS is suppressing overlaps. It is also removing localized boxes: 12 objects at 640 and 32 at 960, including 3 cones at 640 and 6 at 960.

Cross-class counts are predictions whose best other-class ground truth is at IoU ≥ 0.50 and whose own class is below 0.50. There are 882 such boxes at 640 and 400 at 960, over eight images. The largest shares are large vehicle boxes covering a worker or a vest, plus the nested worker and safety-vest pair (30 worker-on-vest and 55 vest-on-worker at 640) and cone boxes sitting on a worker (39) or a vest (32). That is spatial overlap of a dense ranked list with small people. It is not a missing confusion matrix inside the head.

Background scores stay low in the median and high in the tail. The best-class score over content cells at 640 has median 0.016, and 16.1% of cells are at or above 0.05 while 0.23% are at or above 0.50. The operational threshold 0.05 is a display gate. Ranked AP has no such floor, which is why the ranked false-positive count stays in the thousands after the high-confidence false-positive count fell during B1.

## 5. Small-object assignment findings

Reference-frame assignment was checked for centered boxes at canvases 640, 800, and 960. The reference sides 4, 64, 80, 128, 200, and 400 land on preferred levels 0, 0, 1, 1, 2, and 3. Every one is placed. The preferred level receives at least one positive. When that level fills `assign_topk` (8), the other levels receive none. The half-side of each box sits inside `reg_max × stride × α` on its preferred level. Nominal-level priority does not put a centered in-canvas object on a level that cannot represent it.

A synthetic `reg_max` of 1 makes the preferred stride unable to represent a 48-pixel box. The valid-cell mask scores those cells at -1, and the box is placed on stride 32, whose bin range can represent it. A box whose center is on the canvas and whose half-side exceeds every stride is reported unrepresentable, with zero positives. Distribution focal loss raises on a target above `reg_max`. It does not clamp.

The center sampler is `linspace(-1, 1, 8)` for the budget of 64, so the axis does not include 0. The nearest sample is 0.143 of the radius. Two hundred random boxes with sides from 3 to 12 pixels on a 640 canvas were all placed, and the regression test repeats 40 of those trials with zero misses. The missing exact-zero sample does not leave small boxes without a cell. No sampler change is justified, and a shared sampler change would also move historical v1.0 positives.

The 12, 24, and 36-pixel objects in the gradient table all receive their eight positives on stride 4. The 280-pixel aircraft receives its eight on stride 32. Foreground gradient for the 12-pixel box is real on that stride and is carried by the distance head.

## 6. Implemented architectural improvements

No parameter and no formula changed.

The audit closed the changes that were still open after Phase 2: a second quality head, a quality warm-up, a different positive/negative normalizer, a center-sample rewrite, and an extra nominal-level fallback. Each one either duplicates a contract that already holds or would train a different score than the decoded IoU.

What this phase adds is the regression file `backend/tests/test_airportvisionnet_v1_phase3.py`. It locks the quality-target gradient, the detached IoU path, separate tower gradients, separate positive and negative normalization, the hard-negative budget for a class with no positive, the trainer's geometric assignment, multi-resolution representability, unclamped saturation, small-box coverage, the ranked top-k behavior with a null confidence floor, checkpoint frame refusal, finite v1.1 forward and backward, and the parameter counts.

v1.0 `build` remains stride-frame with `level_distance_bias` unset. `background_strategy` remains `quality_focal` on both `build` and `v11_config`. The production YOLO pipeline was not modified.

## 7. Rejected alternatives

- Replacing Quality Focal Loss, or detaching the quality target less aggressively. Localization already receives GIoU and distribution focal gradients while the IoU target is low.
- A localization-quality warm-up or a scheduled blend toward a hard target of 1. That would make early confidence mean "this cell was assigned," which inference would then treat as localization quality.
- A separate quality head. Inference would have two estimates of one IoU, and the towers are already separate.
- Recalibrating the 0.01 foreground prior. The prior keeps an untrained score under the operational 0.05 threshold. Moving it is a training hyperparameter, and this phase did not run a training step.
- A new positive/negative normalizer. The two means already keep one positive logit independent of the negative count.
- Forcing a zero into the center-sample axis. Two hundred small boxes were placed without it, and the axis is shared with v1.0.
- A new fallback when the nominal level is preferred. Invalid cells are already masked out, and the centered boxes at 640, 800, and 960 fit their nominal level.
- Raising the 300-per-class cap or the 0.05 operating threshold. The cap is full, and raising it would publish a longer low-score list. Raising the threshold would hide ranked recall. Concentrating score on the true cell is a training outcome.
- Switching the v1.1 default to `hard_negative_per_class`. B1 used that strategy as an explicit command-line choice. The default stays `quality_focal` until a later campaign records the choice again.
- A neck or backbone change, a larger `reg_max`, or a learned global scale. Phase 2 left those closed, and this phase found no new deficiency in them.

## 8. Updated parameter counts

The counts are the Phase 2 counts. The level bias is 4 levels × 4 sides × 33 bins = 528 parameters. RGB, `reg_max` 32:

| Profile | v1.0 | v1.1 |
| --- | ---: | ---: |
| Base | 14,358,116 | 14,358,644 |
| Large | 23,449,904 | 23,450,432 |
| XL | 40,880,624 | 40,881,152 |

`test_v10_counts_stay_and_v11_adds_only_the_level_bias` builds all six models and checks these integers. The v1.1 level bias is initialized to zero.

## 9. GPU memory measurements

Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU, compute capability 12.0, CUDA memory total 12,820,480,000 bytes. Torch 2.11.0+cu128. Each row is v1.1, batch size 1, train mode, one synthetic box, one forward and one backward. The optimizer was not constructed and `optimizer.step` was not called. Peak allocated and peak reserved are from `torch.cuda.max_memory_*` reset before the step. These peaks include the saved activations. They do not include AdamW moments.

| Profile | Canvas | Precision | Allocated bytes | Reserved bytes |
| --- | ---: | --- | ---: | ---: |
| Base | 640 | FP32 | 1,860,771,840 | 2,222,981,120 |
| Base | 640 | BF16 | 1,651,814,400 | 1,757,413,376 |
| Base | 960 | BF16 | 3,633,781,760 | 3,785,359,360 |
| Large | 640 | BF16 | 2,328,238,080 | 2,493,513,728 |
| Large | 960 | BF16 | 4,994,036,736 | 5,502,926,848 |
| XL | 640 | BF16 | 3,154,817,024 | 3,252,682,752 |

Every one of those backwards was finite. XL at 960 was not measured. Large at 960 BF16 reserves 5.50 GB of the 11.94 GB CUDA total for the microbatch backward alone. That fits. A later training step still has to add optimizer state. The Phase 2 evaluation peaks remain inference numbers and are smaller than these training peaks. Large stays the capacity candidate for a consolidated run, subject to one measured optimizer step before that run is authorized.

## 10. Regression test results

`tests/test_airportvisionnet_v1_phase3.py`: 15 passed.

Existing suites, unchanged by this phase and re-run after the new file: `test_airportvisionnet_v1_phase1.py`, `test_airportvisionnet_v1_phase2.py`, `test_airportvisionnet_v1.py`, `test_airportvisionnet_v1_learning.py`, and `test_airportvisionnet_v1_systems.py`. 58 passed.

The new tests cover confidence-target scaling, detached IoU, foreground and background normalization, reference-frame geometry at 640, 800, and 960, regression saturation, candidate top-k with a null confidence floor, checkpoint frame refusal and v1.1 round-trip, and a finite forward and backward on the toy reference-frame model.

## 11. Remaining risks

The eight-image audit is one sequence-heavy slice of airport-ground-operations validation. It is evidence about candidate survival. It is not a new AP50.

Top-k is saturated at both 640 and 960. A future localization gain can be invisible in post-NMS AP if the true cell still loses the 300-slot cut. Pre-topk recall has to be reported beside AP.

Cone confidence on B1 remains below 0.50 on this slice (maximum 0.394). The head will not invent that score at initialization. It has to be learned, and the quality target withholds classification gradient until the cone box overlaps.

Worker and safety-vest boxes occupy the same pixels. Cross-class IoU between them will remain high for any dense decoder. A training loss that treats that overlap as a classification error needs a label rule this phase does not have.

The 960 column of the B1 audit is still a stride-unit head. Reference-frame training has not been run, so there is no measured AP for v1.1.

The memory table has no optimizer state. Large at 960 fits a batch-1 BF16 backward. That is the readiness evidence available today.

## 12. Phase 4 training pipeline recommendations

Do not start Phase 4 from this document. A training run needs its own authorization.

When that run is authorized:

- Train the reference frame. Include the reference canvas 640 and at least one larger canvas, under one distance unit. Keep B1 update-2000 as the stride-unit reference detector.
- Use Large. The batch-1 BF16 backward at 960 reserved 5.50 GB on this GPU. Before the campaign, measure one optimizer step and record allocated and reserved memory with the optimizer in the process. Do not treat the table in section 9 as the campaign memory number.
- Keep Quality Focal Loss, the detached IoU target, the loss coefficients, and the two-mean normalization. Do not add a quality head or a warm-up.
- Keep the foreground prior at 0.01. If the campaign uses `hard_negative_per_class` with ratio 3, pass it explicitly the way B1 did. Leave the config default at `quality_focal`.
- Warm-start only through `migrated_reference_state(..., acknowledge_untrained_reference=True)`. Record the copy as an untrained reference-frame initialization. `load_research_weights` stays unwilling to load a stride-unit checkpoint into a reference-frame model.
- Score official AP with the ranked protocol, confidence floor unset. Also log pre-topk and post-topk localization recall for cone, worker, and safety vest, so a full candidate budget cannot hide a localization change.
- Leave the operational threshold at 0.05 and the per-class cap at 300. A precision number earned by raising either one is not a detection improvement.
- Do not raise `fusion_depth` or `reg_max` as a substitute for that training.
