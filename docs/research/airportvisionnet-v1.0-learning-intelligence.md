# AirportVisionNet v1.0 — Learning intelligence

Campaign A showed that the Base detector can learn aircraft and large objects. The same run showed that the classification term, the source mixture, and the rare-class exposure do not match that result. This note records the formulations that were added, the switches that keep Campaign A reproducible, and the limits that remain.

No training run was started. The Base, Large, and XL parameter counts are unchanged. The production pipeline is unchanged.

## What was wrong with the classification number

The Campaign A objective, still the default, is

```text
L_cls = mean(QFL on supervised positive cells) + mean(QFL on supervised negative cells)
```

At 640 the four feature levels contain 34,000 cells. A source that supervises five classes therefore contributes on the order of 10^5 negative class-cells per image, against about eight positive cells per object. Quality focal loss with gamma 2 drives an easy negative, whose probability is near zero, to a value near zero. The mean is then dominated by that count.

Classification loss crossed below 0.01 at optimizer update 560, during warmup, before the first validation. At update 10000 it is 0.00345. Over the same run, ranked false positives per image stayed between 3,579 and 4,139. The operational counts on the saved update-10000 predictions, which do not replace ranked AP, are 3,789 per image at confidence 0.05, 1,980 at 0.25, and 446 at 0.50.

The small loss is the average. The false positives are the upper tail. Those two statements are consistent.

## Hard negatives, one budget per class

`background_strategy` remains `quality_focal` unless a campaign selects another value. The strategies are alternatives. They do not add a second confidence head.

`hard_negative` keeps quality focal loss and retains the hardest background cells across every class, `hard_negative_ratio` times the number of positive cells. A class with larger logits can fill that budget.

`hard_negative_per_class` uses the same ratio inside each supervised class. For class `c` with `P_c` positive cells and a set of verified background cells, the retained count is

```text
min(|background_c|, max(ratio * max(P_c, 1), 1))
```

A class with no positive cell in the image still receives `ratio` hard negatives, so a verified absence is supervised. A class the source does not supervise contributes neither term. Ignore regions and object interiors stay out of the negative set. The positive target on an assigned cell remains the detached IoU of the decoded box. That is the same quality-aware target as Campaign A.

Campaign B1 selects `hard_negative_per_class` with ratio 3.

## Class weights

Let `n_c` be the number of supervised training objects of class `c`, and let `n_ref` be the lower median of the positive counts. On this manifest `n_ref` is 66. The weight is

```text
w_c = min(8, sqrt(n_ref / n_c))    when n_c > 0
w_c = 1                            when n_c = 0
```

The cap of 8 is a fixed contract. The positive classification term is the weighted mean

```text
sum_i w_{c(i)} L_i  /  sum_i w_{c(i)}
```

If every positive cell has the same loss, the weights cancel. A rare positive cell pulls the mean in proportion to its weight. Localization and distribution focal loss stay normalized by the positive-cell count, not by the class weight.

Measured weights from the training manifest:

| Class | Objects | Weight |
| --- | ---: | ---: |
| aircraft | 16,938 | 0.0624 |
| worker | 15,432 | 0.0654 |
| safety-vest | 10,207 | 0.0804 |
| cone | 3,394 | 0.1394 |
| tug | 700 | 0.3071 |
| connected-boarding-bridge | 242 | 0.5222 |
| cargo-loading-equipment | 174 | 0.6159 |
| connected-pushback-tug | 179 | 0.6072 |
| connected-catering-truck | 93 | 0.8424 |
| fuel-truck | 66 | 1.0000 |
| tank-hose | 36 | 1.3540 |
| rolling-stairway | 33 | 1.4142 |
| jet-bridge | 29 | 1.5086 |
| catering-truck | 21 | 1.7728 |
| ground-power-unit | 19 | 1.8638 |
| baggage-truck | 14 | 2.1712 |
| stairway | 13 | 2.2532 |
| ramp-loader | 4 | 4.0620 |

Cone is only about twice the aircraft weight. Its failure is not cured by reweighting alone, which is why B1 also changes the negative term. Diploma-2 classes, which have tens of boxes, receive weights between 1 and 4.

The default configuration leaves `positive_class_weights` unset. Campaign A code that does not pass `--class-balance inverse_sqrt` keeps the unweighted mean.

## Sampling

A uniform epoch shows diploma-2 on 126 of 6,835 images. Loss weights cannot supervise a class on an image the sampler never draws.

The class-balanced sampler builds a multiset. Image `i` is repeated

```text
r_i = clamp(1, 4, floor(max over classes present in i of sqrt(n_ref / n_c)))
```

Every image appears at least once. No image appears more than four times in one epoch. The multiset is shuffled with `seed + epoch`. A cursor slices that order, so a later exact resume of a B1 run can continue it. A Campaign A resume keeps the uniform sampler. The policies are not interchangeable: their epoch lengths differ, and a Campaign A cursor does not address the B1 multiset.

This is exposure control. It does not label an unsupervised source as background.

## Small-object zoom

The zoom is off unless `small_object_probability` is positive. B1 sets it to 0. B3 sets it to 0.5.

When it fires, one box with area below 32 squared pixels is chosen. The scale is

```text
min(3, 0.9 * canvas / side, max(1, 48 / side))
```

and the translation places that box's center on the canvas center after the horizontal flip. Boxes that leave the canvas are dropped by the existing area check. Photometry stays at identity. The flip random draw remains the first draw, so a zoom probability of 0 reproduces the Campaign A flip sequence.

The mechanism exists because 2,428 aircraft boxes and the small cone population sit near or below a stride-4 cell. It is not the primary correction: cone already averages 7.9 interior cells at 640, and mixing zoom into B1 would confound the supervision result.

## Assignment diagnostics

`assign_image` already limited each object to `assign_topk` cells, preferred a scale level, and used a half-cell fallback only when no ordinary cell could represent the object. Distances outside `[0, reg_max]` stay unmatched. That geometry was not changed. The positive budget was not increased.

Two gaps were closed. The report now counts positive cells per class. The training step writes `assignment_objects`, `assignment_placed`, `assignment_unmatched`, `assignment_fallback`, and `assignment_collisions` into `metrics.jsonl`. Campaign A has none of those fields because the report was discarded. Task-aligned assignment scores are still computed only while predictions are present; they were not stored, and this package does not invent them.

## Where the switches live

| Control | Default | B1 |
| --- | --- | --- |
| `background_strategy` | `quality_focal` | `hard_negative_per_class` |
| `hard_negative_ratio` | 3 | 3 |
| `class_balance` | `none` | `inverse_sqrt` |
| `sampler_policy` | `uniform` | `class_balanced` |
| `small_object_focus` | 0 | 0 |
| `allow_resolution_change` | false | false |
| Continuation | `--resume` restores optimizer and scheduler; `--init-checkpoint` alone restores weights | `--init-checkpoint` on update 8000 |

The implementation is in `losses.py`, `learning.py`, `sampling.py`, `assignment.py`, `execution.py`, and `train.py`. The prepared files are `campaigns/b1-balanced-continuation.json`, `campaigns/b2-aircraft-emphasis.json`, and `campaigns/b3-small-object.json`. Loading a campaign file raises if `execute` or `training_authorized` is not false.

## Tests

`tests/test_airportvisionnet_v1_learning.py` checks the weight formula, the repeat cap, per-class hard negatives on a class with no positive cell, cancellation of a constant class weight, flip stability under zoom, the warm-start plan, the unauthorized campaign files, and a one-image prediction census. The systems tests still pass, including the Base parameter count of 14,358,116. No optimizer is constructed.

## Prediction census

The census matches saved decoded boxes at IoU 0.50. On `predictions-10000.pt` it reproduces the official 4,059.73 false positives per image. It also shows what that average is made of.

There are 3.36 true positives per image and about 200 false positives per image in every class. Aircraft supplies 1,996 of the 4,831 true positives. Cone supplies 108. Of the true positives, 4,291 have IoU only in 0.50–0.75, so the stricter AP50–95 thresholds see a miss. Of the false positives, 98 percent have same-class IoU below 0.10, so they are background rather than near misses. Other class labels overlap aircraft ground truth several thousand times. The full table is in the forensics note.

A confidence gate removes score mass. It does not repair a class that produced about 100 true positives and about 300,000 false positives. B1 therefore changes the training negative term and the class exposure. It does not add a threshold to the ranked-AP protocol.

## Limits

The class weights and the repeat counts are functions of this manifest. A new release needs the same functions rerun. They are not a searched hyperparameter set, and they were not trained.

Inverse-square-root weighting gives cone only 0.139 against aircraft at 0.062. Cone's stalled AP50 is more likely the easy-negative mean and the 11-pixel box than the object count. B1 tests that hypothesis. If cone AP50 does not move, the next representation step is B3, not a new backbone.

Diploma-2 repeats are capped at 4. A class with 4 boxes can still be memorized inside a 2,000-update fine-tune. Validation on the official split is the check. The test split stays closed.

There is no training-split AP, so overfitting cannot be separated from an objective that fits easy negatives. The late gap between primary AP50 0.03868 and sensitivity AP50 0.03309 says some of the final score sits on 18 flagged validation images. It does not say the rest of the gain is memorization.

Assignment task scores from Campaign A were not saved. The new logs record counts, not the score distribution, until a future authorized run.

Batch-size-4 disagreement with batch-size-1 was left as an ordering question. Official validation stays at batch size 1. The architecture was not changed because of it.

Large and XL were not launched. Update 10000 was not resumed. The cosine floor at 1e-06 is not a fine-tuning rate.
