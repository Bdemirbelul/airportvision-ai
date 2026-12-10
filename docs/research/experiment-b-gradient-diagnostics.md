# Experiment B.8 gradient diagnostics

The one-image cone gate is initialization-sensitive because the early update drives a box side into the exp clamp, where the size gradient disappears. Which cone and which side depends on the seed. The same early spike is much smaller on the four-image batch, and the four-image backbone gradient is already dominated by width and height. Raising the localization weight or the clip cap, which moves the cone on seed 4101, therefore pushes the four-image trunk in a direction that lowers aircraft AP50.

No tested correction clears the cone gate on two independent initializations while keeping the four-image reference. The single-slot, clip-1, smooth-L1-weight-1 detector stays the baseline. The unmatched aircraft stays in the recall denominator. No 16-image or full-dataset training was run. Experiment A checkpoints and the archived Experiment B JSON files were not rewritten. Production YOLO11m, AirportVision-Seg v2, and Scene Intelligence 1.1 were not modified. The decode threshold stays at 0.05 and class-wise NMS stays at IoU 0.5.

Numbers are in `docs/research/gradient-diagnostics.json`. The baseline cone curves are in `docs/research/gradient-diagnostics-cone-iou.png`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.gradient_diagnostics phase1
.\.venv\Scripts\python -m app.research.airportvisionnet.gradient_diagnostics phase2
.\.venv\Scripts\python -m app.research.airportvisionnet.gradient_diagnostics remedy-warmup
.\.venv\Scripts\python -m app.research.airportvisionnet.gradient_diagnostics remedy-size-init
```

`phase1` writes the step-0 attribution. `phase2` appends the 160-step traces. The two remedy commands append their own blocks. Running `phase1` again replaces the file.

- One-image stability: FAIL
- Four-image learning: PASS for the retained single-slot baseline, reproduced exactly
- Assignment capacity: FAIL, and left unresolved on purpose
- Optimization correction: NO-GO
- Sixteen-image training: NO-GO

## 1. What was held fixed

The evaluator is the corrected ground-truth-first scorer from Experiment B.6. The head is the single-slot center-offset head. Training is 160 steps, 320 px, AdamW at learning rate 0.001 and weight decay 0.01, no augmentation, no schedule except where a remedy says so. The cone protocol uses greedy closest-stride assignment and reloads `evaluation-stability-cone-init.pt` for seed 4101. That checkpoint matches a fresh `torch.manual_seed(4101)` construction. Seed 4102 and seed 4103 are fresh constructions. The four-image protocol uses global matching, one slot, offset limit 0.5, and a fresh seed. The logit quarantine prior is 10 and is applied after the clip, on objectness features that have been detached from the trunk.

The stock loss is still the loss that takes the optimizer step. Component tensors are a second view of the same forward. On GPU the maximum absolute difference between the summed component gradient and the stock main gradient is 0.00125, against a peak element of 8.18. A CPU test requires that difference to be under 1e-5. Every recorded gradient was finite. No step produced a non-finite value.

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py` pass, 52 tests. The new tests check that the split reconstructs the stock loss, that the quarantine prior does not enter the backbone, that negative objectness does not enter the box convolution, and that positive/negative reduction divides each population by its own count.

## 2. Where each loss lands

At step 0 the cone image has 4 positive cells, 2005 negative cells, and 91 quarantine cells. The four-image batch has 50, 7928, and 422. The stock reduction divides every term by the positive count, so the cone negative-objectness scalar is 10.523 and the localization scalar is 1.641 (center 0.184, size 0.411, GIoU 1.046). Classification negatives are already negligible: the focal term on background cells is 0.0027.

The gradient does not follow the scalar. Backbone L2 norms on the shared seed-4101 cone initialization:

| Component | Backbone | Fusion | Detection stem | Owning head |
| --- | ---: | ---: | ---: | ---: |
| Objectness, positive cells | 23.930 | 6.617 | 7.060 | 3.024 |
| Objectness, negative cells | 9.671 | 3.265 | 4.512 | 13.663 |
| Classification, positive cells | 9.084 | 2.428 | 2.358 | 0.826 |
| Classification, negative cells | 0.030 | 0.009 | 0.010 | 0.011 |
| Center offset, smooth L1 | 5.334 | 1.374 | 1.350 | 0.515 |
| Width and height, smooth L1 | 21.772 | 5.794 | 5.903 | 2.355 |
| GIoU | 18.691 | 4.634 | 4.745 | 1.442 |
| Quarantine prior | 0 | 0 | 0 | 4.947 |

Negative objectness is most of the scalar loss and most of the objectness-head gradient. It is 8.0% of the backbone update direction. The backbone projection of the main gradient is GIoU 0.320, positive objectness 0.293, size 0.253, negative objectness 0.080, center 0.046, and positive classification 0.007. Those shares sum to 1.

The same initialization has hard conflicts on the shared trunk. Cosine of the backbone gradients:

| Pair | Backbone cosine |
| --- | ---: |
| Positive objectness, positive classification | -0.551 |
| Positive objectness, center offset | -0.280 |
| Center offset, width and height | -0.200 |
| Width and height, GIoU | -0.205 |

Seed 4102 does not repeat that pattern. Its strongest trunk conflict is positive classification against size, cosine -0.175 on the backbone and -0.303 on the detection stem. Positive objectness is 0.408 of its backbone direction, against 0.293 on seed 4101. The conflict geometry is a property of the initialization.

The box convolution receives center, size, and GIoU only. Objectness and classification contribute zero to it. The quarantine prior contributes zero to the backbone, the pyramid, the detection stem, and the box convolution. It updates the objectness convolution through detached features. That routing is the same fact the unit test locks.

## 3. The clip, then the prior

The step-0 main gradient has global L2 39.309 on the cone seed-4101 initialization and 56.652 on seed 4102. Clip 1.0 therefore scales the main gradient by 0.0254 and 0.0177. After that scale, the objectness-head piece of the main gradient has L2 0.299 and 0.149. The prior then adds L2 4.947 and 4.598 to the same head. The objectness-head step is the prior. On seed 4101 the prior agrees with the clipped main on that head, cosine +0.547. On seed 4102 it opposes it, cosine -0.234.

A pure global scale would cancel inside AdamW. The prior is added after the clip, so the two clip caps are not a pure scale. Over 20 deterministic steps from the shared initialization, clip 1 and clip 10 finish with cone cell IoUs within 0.004 of each other (0.245, 0.144, 0.208, 0.141 against 0.246, 0.142, 0.205, 0.140). The weights have already diverged: backbone RMS difference 0.462, localization-head maximum absolute difference 0.0052. The pre-clip norm stays above 16 in both probes, and the loss at step 19 is 105.0 for clip 1 and 112.5 for clip 10. The prior changes the objectness-head gradient, which changes the global norm, which changes the scale applied to the trunk on the next step. That coupling is small at step 20 and large by step 160, which is the clip-10 result below.

Across the full cone runs the pre-clip norm peaks at 366 on seed 4101 and 525 on seed 4102. The L1-coefficient-4 run peaks at 1786. The four-image baseline peaks at 42.7, on step 1, and its loss peaks at 12.499 on step 27 against a start of 11.590. The cone spike and the four-image spike are different events.

## 4. The four cones, and the exp clamp

Assignment on the cone image is greedy and depends only on the ground-truth boxes. All four cones stay on stride 8 for all 160 updates. The smallest, index 3, is 1.75 by 7.11 px and stays on cell row 25, column 12. Its cell IoU and its class-8 decoded IoU are the same number at the end of every run. Four class-8 boxes are decoded. The miss is the cell's box.

The size head is `exp(clamp(raw, -4, 4))`. The floor is 0.0183156 stride units, 0.147 px at stride 8. At initialization every cone predicts a side near 1.0 stride. The smallest cone's targets are width 0.219 and height 0.889.

On the reproduced seed-4101 baseline the smallest cone's width reaches that floor by update 50 and stays there for 88 of the 161 recorded updates, through update 140. Height keeps moving. Cell IoU sits near 0.05. The width leaves the floor after update 140, cell IoU reaches 0.819 at update 152, and the run ends at 0.498. Mean positive-cell IoU is 0.7486306726932526. Corrected AP50 is 0.7524752475247525, precision 0.75, recall 0.75. The final loss is 9.39825. Those are the Experiment B.6 and B.7 deterministic numbers. The other three cones end at cell IoU 0.816, 0.859, and 0.822.

Seed 4102 does not park that same width. Its smallest cone ends at cell IoU 0.756, with width 0.250 against target 0.219. Cone 1, 2.75 by 11.11 px, ends at cell IoU 0.013 with predicted height 0.025, on the floor. Mean cell IoU is 0.542. AP50 is 0.564, precision 0.75, recall 0.75, still four class-8 boxes. The largest drop in the smallest cone is 0.669, from a peak of 0.768 at update 75 down to the trough at update 103, with GIoU carrying 0.821 of the backbone gradient at the trough step. The failure kind is optimization.

The two B.7 corrections, replayed on seed 4102, reproduce that report. L1 coefficient 4 ends at mean cell IoU 0.661, smallest-cone IoU 0.294, AP50 0.691. The smallest cone's width and height are close to the target at the end; the center offset is 0.069 against a target of 0.172, after a fall from cell IoU 0.803 at update 110 to 0 at update 130. Clip 10 ends at mean cell IoU 0.332, smallest-cone IoU 0.398, AP50 0.086. Cone 1's height is exactly the floor, and cone 0's width is 0.048. At the clip-10 trough, positive classification and size have backbone cosine -0.413.

The curve figure shows all four cones for the two baselines. The dashed line on the earlier capacity plot was mean IoU 0.75. Here each line is one cone.

## 5. Why a cone improvement moves four-image aircraft the wrong way

On the four-image seed-4101 initialization the backbone projection is size 0.489, positive objectness 0.238, GIoU 0.164, positive classification 0.048, center 0.035, and negative objectness 0.026. Size is twice the share it has on the cone image. Seed 4102 gives size 0.688 of the four-image backbone. Aircraft localization is nearly orthogonal to the sum of the other classes: backbone cosine 0.076 on seed 4101 and -0.056 on seed 4102. Per-class localization backbone L2 on seed 4101 is aircraft 8.14, worker 7.29, safety-vest 6.03, cone 3.73, tug 1.80.

Multiplying smooth L1 by 4, or letting a larger clip pass the cone spike, increases a term that is already the largest four-image trunk component and that does not point the same way as aircraft. Experiment B.7 measured the detection cost: L1 coefficient 4 lowered aircraft AP50 from 0.556 to 0.467, and clip 10 lowered it to 0.538. This experiment did not repeat those four-image corrections. It measured the gradient share that makes that cost expected, and it reproduced the cone-side failures.

The four-image baseline itself was retrained under the same instrumentation and matches the retained reference: macro AP50 0.9112770642389316, precision 0.8958333333333334, recall 0.8431372549019608, cell IoU 0.780231242403388, aircraft AP50 0.5563853211946582, aircraft precision 0.7368421052631579, aircraft recall 0.6363636363636364. Tug, worker, safety-vest, and cone are AP50 1, precision 1, and recall 1. Counts are 43 true positives, 5 false positives, and 8 false negatives. Assignment is 50/51. The unmatched box is tug-image index 10. Ignored-cell objectness max is 0.0269, and no ignored cell is above 0.05. Positive-cell classification accuracy is 1. Mean cell IoU at update 160 is cone 0.812, worker 0.861, safety-vest 0.866, tug 0.824, and aircraft 0.681. One assigned aircraft remains at cell IoU 0.043. The fifty-first box is still unassigned. Both facts stay in the recall accounting.

## 6. Two corrections, each alone

The measurements pick two changes and leave the others out. Positive/negative rebalancing would shrink a term that is 8% of the cone backbone direction and 3% of the four-image one. It does not move the exp clamp. A higher localization weight repeats the B.7 arms already in the table. A separate box-head learning rate would not stop the trunk from driving the pre-activation through the clamp, which is what the width trace does between updates 30 and 50.

**Warmup of 40 steps.** Both cone seeds are still above loss 100 at step 40, and the width floor is reached by update 50. Linear warmup over those 40 steps is the schedule change. It was run on seeds 4101, 4102, and 4103 before any four-image remedy run. The rule for continuing to four images was two cone gates passed, including a seed other than 4101. None passed.

| Seed | Mean cell IoU | Smallest-cone IoU | AP50 | Updates on the size floor | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 4101 baseline | 0.749 | 0.498 | 0.752 | 88 | FAIL |
| 4102 baseline | 0.542 | 0.756 | 0.564 | 0 | FAIL |
| 4101 warmup | 0.732 | 0.403 | 0.752 | 0 | FAIL |
| 4102 warmup | 0.716 | 0.226 | 0.752 | 0 | FAIL |
| 4103 warmup | 0.694 | 0.478 | 0.691 | 0 | FAIL |

Warmup removes the floor. The pre-clip peak on seed 4101 falls from 366 to 67.6. The smallest cone is still short of IoU 0.50 on every seed. On seed 4102 the mean rises from 0.542 to 0.716 and the smallest cone falls from 0.756 to 0.226, with center offset 0.332 against a target of 0.172. That is a transfer of the error across cones, which is the opposite of a stable gate. Four-image warmup was not run.

**Size-head initialization.** Each stride's width bias and height bias are set to the mean log target of the boxes assigned to that stride, clipped to [-3.5, 3.5] so the start itself is inside the exp range. The cone image uses the greedy assignment. The four-image batch uses the global assignment. The bias depends on the training boxes, not on a seed's score. On the cone image the only supervised stride is 8, with log width -1.163 and log height 0.189. The same rule on the four images gives stride 8 (-0.915, -0.288), stride 16 (-1.006, 0.047), and stride 32 (0.673, 0.567).

| Seed | Mean cell IoU | Smallest-cone IoU | AP50 | Cones with a side on the floor | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 4101 | 0.670 | 0.452 | 0.752 | none | FAIL |
| 4102 | 0.346 | 0.009 | 0.252 | index 1 for 96 updates, index 3 for 97 | FAIL |
| 4103 | 0.475 | 0.311 | 0.422 | index 1 for 102 updates, index 3 for 95 | FAIL |

Seed 4101 avoids the floor and finishes below its baseline mean. Seeds 4102 and 4103 put two cones on the floor and finish below the seed-4102 baseline. Four-image size initialization was not run.

The two remedies were not stacked. No third change was added after both failed the pre-written two-seed rule.

## 7. Capacity

The single-slot head is unchanged. Global matching still assigns 50 of 51 eligible boxes. The missing annotation is tug-image index 10, an aircraft. It remains in the annotation and in the recall denominator. Prediction slots were not increased during this diagnosis. Coverage without a detection gain was already a failed capacity experiment in B.7, and nothing in the gradient measurements supplies a new reason to open a slot. Capacity stays a separate unresolved issue.

## 8. Decision

One-image stability: FAIL. The reproduced baseline misses mean cell IoU 0.75 on seed 4101 by 0.0014 because the smallest cone spends 88 updates with its width on the exp floor. Seed 4102 misses because a different cone's height falls to that floor. Clip 10 and L1 coefficient 4 reproduce the B.7 seed-4102 failures. Warmup over 40 steps and a per-stride log-size initialization each fail the cone gate on seeds 4101, 4102, and 4103.

Four-image learning: PASS for the retained baseline only. The instrumented rerun matches macro AP50 0.9112770642389316 and aircraft AP50 0.5563853211946582, with tug, worker, safety-vest, and cone at AP50 1. The corrections that move the cone are the ones whose gradient is already the largest four-image trunk term.

Assignment capacity: FAIL. 50/51, with the unmatched aircraft kept in the denominator.

Optimization correction: NO-GO. Neither isolated change improves the cone gate across initializations, so neither is eligible to replace the baseline.

Sixteen-image training: NO-GO. The one-image gate is not stable, and the trunk gradient that would be amplified to chase it is the gradient that competes with aircraft.
