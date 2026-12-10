# Experiment B.7 optimization stability and capacity isolation

The corrected evaluator is unchanged. One-image cone training from the shared seed-4101 initialization still ends with the smallest cone at decoded IoU 0.498, so mean positive-cell IoU stays at 0.749. Raising the center-offset smooth-L1 coefficient to 4, or raising the gradient clip from 1.0 to 10, clears that gate on the shared initialization. An independent initialization, seed 4102, fails both corrections. On four images, both corrections lower aircraft AP50 while the assignment stays 50/51.

The 50/51 global matcher remains the reference. A second prediction slot assigns the leftover aircraft and does not improve detection. Supervising only the extra slot's positive cell drops cone AP50 to 0.564. Keeping the extra slot's background targets assigns 51/51 and leaves macro AP50 at 0.910, with lower aircraft precision, lower cell IoU, and five ignored cells above the 0.05 decode threshold. Aircraft 10 stays in the annotations and in the recall denominator.

No 16-image or full-dataset training was run. Experiment A checkpoints and the archived Experiment B JSON files were not rewritten. Production YOLO11m, AirportVision-Seg v2, and Scene Intelligence 1.1 were not modified. The decode threshold stays at 0.05.

Numbers are in `docs/research/optimization-capacity.json`. The cone IoU curves are in `docs/research/optimization-capacity-cone-iou.png`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.optimization_capacity
.\.venv\Scripts\python -m app.research.airportvisionnet.optimization_capacity clip-follow
```

The first command trains the shared-initialization arms. The second appends the seed-4102 clip-10 cone run and the four-image clip-10 run. Running the first command again retrains those arms and rewrites the JSON.

- One-image stability: FAIL
- Assignment capacity: FAIL
- Four-image learning: PASS for the retained single-slot baseline. The tested corrections regress it and stay off the baseline.
- Sixteen-image training: NO-GO

## 1. Frozen evaluator

Matching order is unchanged from Experiment B.6. For each image and class, predictions are matched greedily to verified boxes at IoU 0.50 in descending score order. A prediction that wins a verified box is a true positive, including when its center also lies in a quarantine region. An unmatched prediction whose center lies in a quarantine region is omitted. Every other unmatched prediction is a false positive. Every verified box stays in the recall denominator. Quarantine annotations are not ground truth.

Two synthetic cases lock that behavior in `tests/test_learning_controls.py`:

- A score-0.9 box covers a verified box and has its center inside quarantine, a score-0.4 box still overlaps that verified box from outside quarantine, and a score-0.95 box sits inside a second quarantine region and matches nothing. Corrected precision is 0.5, recall is 1, and AP50 is 1. The legacy suppress-before-match order gives the match to the lower-score box.
- A verified box `[0, 0, 20, 20]` and a prediction `[1, 1, 18, 18]` overlap a quarantine box `[8, 8, 12, 12]` only in the middle. The prediction center is inside quarantine and the IoU with the verified box is 0.7225. Ground truth stays 1, precision is 1, recall is 1, and AP50 is 1.

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py` pass, 49 tests. Confidence thresholds and the IoU 0.50 match rule were not changed.

## 2. The smallest cone

The one-image protocol is the original cone gate: greedy closest-stride assignment, logit quarantine prior 10 applied after the clip, AdamW at learning rate 0.001 and weight decay 0.01, 160 steps, no augmentation, no learning-rate schedule, threshold 0.05. The baseline reloads `evaluation-stability-cone-init.pt` and uses box L1 coefficient 0, which center encoding treats as smooth L1 weight 1, and clip 1.0. Deterministic runs also set CUDA determinism and seed the CUDA generator.

That baseline reproduces the Experiment B.6 deterministic cone exactly: final loss 9.398, corrected AP50 0.752, precision 0.750, recall 0.750, mean positive-cell IoU 0.7486306726932526, four decoded class-8 boxes. The gate fails because cell IoU is below 0.75.

The four cones, in ground-truth order, after letterbox:

| Cone | Width × height (px) | Baseline decoded IoU |
| --- | ---: | ---: |
| 0 | 2.50 × 8.89 | 0.816 |
| 1 | 2.75 × 11.11 | 0.859 |
| 2 | 3.25 × 12.44 | 0.821 |
| 3 | 1.75 × 7.11 | 0.498 |

Cone 2 is the quarantine-centered true positive from B.6. Cone 3 is a different object: the smallest box, and the one that misses IoU 0.50. Its decoded IoU and its assigned-cell IoU are the same number, so the miss is the cell's box, not a decode or NMS drop. Four class-8 boxes are decoded, and no other class appears.

On the baseline the smallest cone stays near zero through step 120 (decoded IoU 0.049), reaches 0.105 at step 140, and reaches 0.498 at step 160. That one trajectory is still moving at the last step. The loss at step 160 is classification 0.004, localization 0.224, objectness 9.171. Objectness is almost the whole loss, as it is at step 0 (classification 1.086, localization 1.641, objectness 15.023, total 17.749).

## 3. What the clip and the localization term do

The pre-clip global L2 norm on the baseline is 39.3 at step 0 and 28.6 at step 159. Clip 1.0 therefore scales every parameter, including the box head, by about 1/39 at the start. The summed per-parameter L2 norms at step 0 are box 3.88, objectness 20.87, class logits 1.05, and backbone 150.12. The box head is 2.2% of that group sum. By step 159 the box share of the group sum is 0.300 and the global norm is still 28.6, so the clip is still active.

Two single-slot corrections were trained from the same weights. Neither adds parameters.

| Run | Seed | Deterministic | Box L1 | Clip | Gate | AP50 | Precision | Recall | Cell IoU | Smallest cone IoU | Final loss |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4101 shared | yes | 0 | 1 | FAIL | 0.752 | 0.750 | 0.750 | 0.749 | 0.498 | 9.398 |
| L1 coefficient 4 | 4101 shared | yes | 4 | 1 | PASS | 1.000 | 1.000 | 1.000 | 0.848 | 0.802 | 9.135 |
| Clip 10 | 4101 shared | yes | 0 | 10 | PASS | 1.000 | 1.000 | 1.000 | 0.834 | 0.671 | 8.472 |
| L1 coefficient 4 | 4101 shared | no | 4 | 1 | PASS | 1.000 | 1.000 | 1.000 | 0.777 | 0.745 | 9.313 |
| L1 coefficient 4 | 4102 fresh | yes | 4 | 1 | FAIL | 0.691 | 0.750 | 0.750 | 0.661 | 0.294 | 8.660 |
| Clip 10 | 4102 fresh | yes | 0 | 10 | FAIL | 0.086 | 0.250 | 0.250 | 0.332 | 0.398 | 10.336 |

Center encoding uses smooth L1 weight `max(box_l1, 1)`. Setting `box_l1=4` multiplies the dx, dy, width, and height term by 4. At step 0 that raises localization loss from 1.641 to 3.425 and the pre-clip norm from 39.3 to 93.9. The extra gradient lands mostly in the backbone: its group norm goes from 150 to 364, and the box-head share of the group sum only moves from 0.022 to 0.033. Objectness loss is unchanged at 15.023. On the shared initialization the smallest cone reaches decoded IoU 0.802 and the gate passes. The stochastic sibling of the same weights also passes, with mean cell IoU 0.777. One of its other cones ends at decoded IoU 0.628.

Clip 10 leaves the step-0 loss and the step-0 gradient identical to the baseline. The applied step is about ten times larger while the norm stays above 10. On the shared initialization the smallest cone reaches 0.671, mean cell IoU is 0.834, and the gate passes. The pre-clip norm at step 159 is 41.8, so the clip still fires.

Seed 4102 is a fresh initialization, not a reload of the shared checkpoint. With L1 coefficient 4 the smallest cone reaches 0.553 at step 100 and 0.501 at step 140, then finishes at 0.294. With clip 10 it reaches 0.776 at step 120 and finishes at 0.398, and two of the larger cones finish at 0.141 and 0.010. All four decoded boxes are still class 8. The failure is localization. The same object can cross IoU 0.50 and then leave it, so the baseline's late rise on seed 4101 does not establish that more steps would hold the cone on another initialization.

The curves are in `docs/research/optimization-capacity-cone-iou.png`. The dashed line is mean positive-cell IoU 0.75. The shared-initialization corrections finish above it. Seed 4102 finishes below it, and the clip-10 seed-4102 curve turns down after step 120.

Identical weights plus deterministic algorithms reproduce one trajectory. That is the baseline match to B.6. Independent initializations do not share that result. One-image stability requires the original gate, including mean positive-cell IoU of at least 0.75, on those independent runs. The 0.75 bar was not lowered.

## 4. Four-image check of the same corrections

The four-image runs use global matching, one slot, offset limit 0.5, prior 10, seed 4101, and deterministic CUDA. The retained reference is the B.6 deterministic single-slot run: macro AP50 0.911, precision 0.896, recall 0.843, cell IoU 0.780, 43 true positives, 5 false positives, 8 false negatives, aircraft AP50 0.556, aircraft precision 0.737, aircraft recall 0.636. Tug, worker, safety-vest, and cone are AP50 1 and recall 1. Assignment is 50/51. The unmatched box is tug-image index 10. Ignored-cell objectness max is 0.027, and no ignored cell is above 0.05. Its initial loss, 11.590, matches the clip-10 four-image run, which starts from the same seed and the same loss.

| Run | Assigned | AP50 | Precision | Recall | Cell IoU | Aircraft AP50 | Aircraft precision | Aircraft recall | TP / FP / FN | Final loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| B.6 single-slot reference | 50/51 | 0.911 | 0.896 | 0.843 | 0.780 | 0.556 | 0.737 | 0.636 | 43 / 5 / 8 | 2.791 |
| L1 coefficient 4 | 50/51 | 0.893 | 0.875 | 0.824 | 0.756 | 0.467 | 0.684 | 0.591 | 42 / 6 / 9 | 3.178 |
| Clip 10 | 50/51 | 0.908 | 0.875 | 0.824 | 0.771 | 0.538 | 0.684 | 0.591 | 42 / 6 / 9 | 2.435 |

Tug, worker, safety-vest, and cone stay at AP50 1, precision 1, and recall 1 on both corrections. Aircraft recall falls from 14/22 to 13/22. Clip 10 reaches a lower training loss than the reference and a lower aircraft AP50. Positive-cell classification accuracy stays 1.0. Ignored cells stay under 0.05. Peak allocated GPU memory is 132,143,616 bytes. Mean latency of one 320 px forward plus decode, over 20 CUDA events after a warmup, is 62.3 ms for L1 coefficient 4 and 61.5 ms for clip 10. Parameter count stays 414,138.

Both corrections move four-image aircraft detection the wrong way. They are not adopted. The single-slot, clip-1, smooth-L1-weight-1 configuration remains the baseline.

## 5. Why a second slot does not recover the aircraft

The half-cell global matcher still assigns 50 of 51 eligible boxes. Coverage by image is 16/16, 5/5, 13/13, and 16/17. The missing annotation is tug-image index 10, an aircraft. Indexes 2, 5, 10, and 11 share three half-cells. Box 10's cheapest half-cell is the stride-32 cell already given to the tug on slot 0. Slot 1 is allowed to claim that leftover on a cell slot 0 already occupies. The slot-0 match is the one-slot match. Aircraft 10 is not deleted and is not removed from the recall denominator.

The two slots share the backbone. Slot 0 is trained as the original detector. Slot 1, in the full-negative setting, receives the same negative mask on every empty cell plus one positive aircraft target on the tug's cell. Classification, GIoU, smooth L1, and objectness are summed across slots and divided by the total positive count. That count goes from 50 to 51, which does not absorb a second background map. On the four-box cluster used in the unit test, the initial objectness term is 23.057 with slot-1 negatives and 13.533 when slot 1 supervises only its positive cell. Both slot biases start at −4. AdamW weight decay 0.01 still pulls every bias toward zero.

Class-wise NMS at IoU 0.5 does not suppress an aircraft against a tug. Two slots on one cell can therefore both decode when they predict different classes. Same-class duplicates compete in NMS. The localization gradients also compete in the trunk: slot 0 regresses the tug box and slot 1 regresses aircraft 10 on the same features.

The positive-only correction zeros slot-1 objectness weights and class weights off the positive cells. Slot 0 is unchanged. The quarantine prior still reads the mask captured before that zeroing, so ordinary slot-1 background is not treated as quarantine. `extra_slot_negatives=True` restores the B.5 full negative mask. The default for a one-slot model is unchanged, because the branch applies only when `slot_index > 0`.

Both arms were trained on the same deterministic seed-4101 protocol as the single-slot baseline: global matching, offset limit 0.5, prior 10, clip 1.0, box L1 coefficient 0, 160 steps.

| Run | Slots | Assigned | AP50 | Precision | Recall | Cell IoU | Aircraft AP50 | Cone AP50 | TP / FP / FN | Ignored max | Ignored cells above 0.05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| B.6 single-slot reference | 1 | 50/51 | 0.911 | 0.896 | 0.843 | 0.780 | 0.556 | 1.000 | 43 / 5 / 8 | 0.027 | 0 |
| Slot 1 positives only | 2 | 51/51 | 0.823 | 0.808 | 0.824 | 0.748 | 0.551 | 0.564 | 42 / 10 / 9 | 0.162 | 18 |
| Slot 1 full negatives | 2 | 51/51 | 0.910 | 0.860 | 0.843 | 0.760 | 0.550 | 1.000 | 43 / 7 / 8 | 0.122 | 5 |

Positive-only assignment is 51/51 and the training loss falls to 3.120, against a full-negative final loss of 5.742. Detection does not follow the loss. Cone AP50 is 0.564, cone precision 0.500, cone recall 0.750. Worker precision falls to 0.923 with recall 1. Eighteen ignored cells exceed 0.05. Removing the extra background target lets slot-1 objectness fire on cells the single-slot head had kept quiet. Aircraft AP50 stays at 0.551, so the extra negative term was not the reason the added aircraft fails to detect.

Full negatives keep tug, worker, safety-vest, and cone at AP50 1 and recall 1. Aircraft recall stays 0.636, the same 14/22 as the single-slot reference, so the newly supervised aircraft is not recovered at IoU 0.50. Aircraft precision falls from 0.737 to 0.667. False positives rise from 5 to 7. Cell IoU falls from 0.780 to 0.760. Five ignored cells exceed 0.05, with ignored objectness max 0.122. Macro AP50 is 0.910. Coverage without a detection gain is not a pass.

Parameter count rises from 414,138 to 416,415. Peak GPU memory is 133,213,696 bytes for positive-only and 139,594,752 bytes for full negatives. Latency on the same 20-forward measurement is 70.3 ms and 64.1 ms. Positive-cell classification accuracy stays 1.0. No foreign class enters the scored predictions. The B.5 two-slot trajectory, which lowered aircraft AP50 from 0.710 to 0.594 on a different stochastic run, is a separate training path. This matched seed shows the same direction with a smaller aircraft-AP gap and a clear precision, cell-IoU, and quarantine-leak cost.

The second slot stays off the baseline.

## 6. Gate decisions

One-image stability: FAIL. The original cone gate, including mean positive-cell IoU of at least 0.75, passes for L1 coefficient 4 and for clip 10 on the shared seed-4101 initialization, including the stochastic L1 run. Seed 4102 fails both. Deterministic reloads reproduce one trajectory. They do not make the gate repeatable across initializations.

Assignment capacity: FAIL. The reference matcher assigns 50 of 51 eligible objects. Both two-slot arms assign all 51. Positive-only training drops cone AP50 to 0.564 and puts 18 ignored cells above 0.05. Full-negative training keeps the non-aircraft classes and lowers aircraft precision, cell IoU, and quarantine suppression without raising aircraft recall. The unmatched aircraft remains a supervised-capacity gap on the retained baseline, and it remains in the recall denominator.

Four-image learning: PASS for the retained single-slot baseline recorded in Experiment B.6. L1 coefficient 4 lowers that run from macro AP50 0.911 and aircraft AP50 0.556 to 0.893 and 0.467. Clip 10 lowers it to 0.908 and 0.538, with counts 42/6/9 against 43/5/8. Those corrections are not part of the baseline.

Sixteen-image training: NO-GO. The one-image gate is not stable across initializations, and the capacity change that covers all 51 boxes degrades detection.

## 7. Artifacts

Checkpoints and overlays are under `backend/data/external/runs/sanity/`:

- `optimization-capacity-cone-baseline.pt` and `.jpg`
- `optimization-capacity-cone-l1-4.pt` and `.jpg`
- `optimization-capacity-cone-clip-10.pt` and `.jpg`
- `optimization-capacity-cone-l1-4-stochastic.pt` and `.jpg`
- `optimization-capacity-cone-l1-4-seed-4102.pt` and `.jpg`
- `optimization-capacity-cone-clip-10-seed-4102.pt` and `.jpg`
- `optimization-capacity-four-single-l1-4.pt` with images `{0,1,2,3}.jpg` and matching `*-assignment.jpg`
- `optimization-capacity-four-single-clip-10.pt` with images `{0,1,2,3}.jpg` and matching `*-assignment.jpg`
- `optimization-capacity-four-slots2-positive-only.pt` with images `{0,1,2,3}.jpg` and matching `*-assignment.jpg`
- `optimization-capacity-four-slots2-full-negatives.pt` with images `{0,1,2,3}.jpg` and matching `*-assignment.jpg`

Each checkpoint stores the slot count, box L1 coefficient, clip, seed, and, for the four-image runs, the extra-slot negative flag.
