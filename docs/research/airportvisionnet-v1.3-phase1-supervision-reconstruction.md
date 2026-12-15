# AirportVisionNet v1.3 — Phase 1 supervision reconstruction

Training stayed locked. No optimizer step ran. No checkpoint was written or replaced. Production YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence were not modified. This phase does not report a new AP50.

## Decisions

| Decision | Result |
| --- | --- |
| Engineering correctness | GO |
| Phase 2 development | GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |

Phase 2 may continue the learning architecture. It may not train, and it may not treat the new budgets as a measured accuracy gain.

## Starting point

Locked source-space AP50 at 640, copied from the existing reports:

| Model | AP50 |
| --- | ---: |
| Campaign B1 | 0.045924 |
| v1.1 Large, update 8000 | 0.019736 |
| v1.2 Large recovery, update 2000 | 0.023082 |
| v1.1 Base control, update 2000 | 0.007547 |

B1 remains the strongest custom checkpoint. The v1.2 recovery used `hard_negative_per_class` and still sits well below B1. That result is why this phase does not treat hard-negative mining as a sufficient fix. The ranking audit still stands: aircraft post-NMS recall stays relatively high while false positives carry high scores. See `airportvisionnet-ranking-diagnostic.json` and the excerpt in `airportvisionnet-v1.3-supervision-diagnostic.json`.

Large parameter count before and after this phase: **23,450,432**. The v1.0 stride Large count remains 23,449,904. The difference is still the 528 reference-frame level-bias parameters. No XL or XXL profile was added. `build()` and `v11_config()` still default to `quality_focal`.

Checkpoint hashes re-read after the code change:

| File | SHA-256 |
| --- | --- |
| `campaign-b1-base/update-2000.pt` | `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a` |
| `v11-large-reference/update-8000.pt` | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` |
| `v12-large-b1-learning-recovery/update-2000.pt` | `8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81` |

`promote_to_production` still raises.

## Supervision path

The path is unchanged in order:

1. The dataset supplies boxes, class supervision bits, and ignore regions.
2. `compose_ignore` turns unsupervised-class boxes into ignore regions. A missing bit is neither a positive nor a negative.
3. `assign_image` writes one `LevelTarget` per pyramid level. A cell is positive for at most one class.
4. `detection_loss` builds a positive channel from the assigned class and a negative channel from supervised cells outside ignore and outside that positive channel.
5. The positive classification target is the IoU of the decoded box, detached. The negative target is 0.
6. Quality focal loss is `|t − σ(z)|^γ · BCEWithLogits(z, t)` with `γ = 2`.
7. Positives and the negatives the active strategy keeps are reduced by separate denominators.
8. The total is `1·L_cls + 2·L_GIoU + 0.5·L_DFL + 1·L_offset`, with the localization terms divided by `max(Z+, 1)`.
9. Decode and class-wise NMS are unchanged. The score is still the sigmoid of the class logit.

Overlap between the positive channel and the negative channel is counted and is 0 on the synthetic probes.

## Modes

`negative_supervision.py` owns the two new budgets. The five historical strategies stay in `detection_loss` with their previous reductions.

| Strategy | What enters `Z−` | Who uses it |
| --- | --- | --- |
| `quality_focal` | Every verified-background class-cell | `build()`, v1.0, v1.1 |
| `balanced` | Every verified-background class-cell, plain BCE | Historical alternative |
| `focal_background` | Every verified-background class-cell, focal on the background only | Historical alternative |
| `hard_negative` | One pooled top-k across classes, per the existing batch reduction | Historical alternative |
| `hard_negative_per_class` | Per class, per pyramid level, `k = r · max(P_level, 1)` | Campaign B1 and the v1.2 recovery |
| `positive_relative` | Per class, per image, pooled across levels | v1.3 mode, opt-in |
| `class_balanced_hard_negative` | Same pool, every class uses the busiest class as the reference | v1.3 option, opt-in |

`r` is the existing `hard_negative_ratio` (3). It is not a new coefficient.

For one image and class `c`, with `P_c` positive class-cells summed across levels and `A_c` verified-background class-cells:

```
positive_relative:              k_c = min(A_c, r · max(P_c, 1))
class_balanced_hard_negative:   P* = max_c P_c
                                k_c = min(A_c, r · max(P*, 1))
```

`max(P, 1)` is one positive-equivalent. An image with no objects receives `r` hard negatives per supervised class, once for the whole image. An unsupervised class has `A_c = 0` and adds nothing. An ignore cell is removed before `A_c` is counted.

On an empty image the two new modes match. When positive counts differ, `positive_relative` follows each class's own count, and `class_balanced_hard_negative` gives the rare class the same count as the busiest class.

Selection ranks `values.detach()` and indexes the original tensor. The ranking signal has no gradient. The selected losses do.

## Loss reduction

```
L_cls = (Σ QFL on positives) / Z+  +  (Σ QFL on the supervised negatives) / Z−
```

`Z+` is the positive class-cell count, or the sum of positive class weights when those weights are set. `Z−` is the count of negatives the strategy actually keeps. A zero denominator is omitted: no positives and no negatives yields a zero connected to the heads; positives without negatives contribute only the positive mean; negatives without positives contribute only the negative mean.

The localization divisor stays `max(Z+, 1)`. DFL is still divided by 4 and the offset term by 2, which are the existing side-count and coordinate-count normalizers.

No new loss weight was added. The historical `quality_focal` denominator still grows with the map. On a toy forward with one fixed positive cell it supervised 33,999 background class-cells at 640, 53,124 at 800, and 76,499 at 960. `positive_relative` supervised 3 cells at each canvas. Those counts are in the diagnostic JSON. They are not validation AP.

## Diagnostics

`supervision_diagnostics.py` runs a forward and a backward and does not construct an optimizer. `airportvisionnet-v1.3-supervision-diagnostic.json` records:

- A 64×64 two-class probe with `positive_relative`. Eight positive cells on class 0, zero on class 1. Selected negatives 24 and 3. Overlap 0. Ignored locations 82. Verified-background locations 508. Loss finite. Backbone gradient norm and classification-head gradient norm both nonzero.
- The 640 / 800 / 960 budget rows above.
- Aircraft false-positive score medians copied from the existing ranking file: B1 0.111761, v1.1 Large 0.478707, v1.1 Base 0.489413.

The foreground/background gradient ratio on that random probe is about 39,442. The negative term there is about `1.0e-6` because an untrained logit is an easy background. That ratio describes the initialization, not the trained Large checkpoint.

## Tests

`tests/test_airportvisionnet_v13_supervision.py` checks the implemented behavior:

1. Positive and negative channels are disjoint, and the negative backward does not touch the positive cell.
2. The single selected negative is the largest detached loss.
3. Each class keeps its own hard negative; pooled `hard_negative` with ratio 1 keeps one cell in total.
4. An empty 4-level image selects `3 + 3` negatives for `positive_relative` and `4 × 2 × 3` for `hard_negative_per_class`.
5. An ignore cell with the largest loss receives no gradient.
6. With localization weights at zero, the distance and offset heads receive no gradient from the IoU target.
7. Growing the easy-background map leaves the `positive_relative` negative mean unchanged and lowers the `quality_focal` mean.
8. Gradients stay finite with and without positives for the historical and the new strategies.
9. The mined budget is 3 at 640, 800, and 960 when the positive count is held at 1.
10. Repeating the same logits repeats the selected loss.
11. A class with no positive keeps a budget of 3 under `positive_relative` and the same budget as the present class under `class_balanced_hard_negative`. Turning its supervision bit off removes it.
12. A BF16 autocast forward and an FP32 loss backward stay finite.
13. `build()` and `v11_config()` stay on `quality_focal`. A 16-cell map still yields 16 `quality_focal` negatives and 3 `hard_negative_per_class` negatives.
14. The three checkpoint hashes above match, and promotion raises.
15. Large v1.1, v1.2, and v1.3 each have 23,450,432 parameters.
16. `require_training_authorization(False)` and `main` without `--authorize-training` raise `TrainingNotAuthorized`.

Final run: `tests/test_airportvisionnet_v13_supervision.py` and `tests/test_airportvisionnet_v12.py`, 28 passed. The learning, phase-3, and v1.2 recovery loss tests passed against the same loss code.

## Migration

Historical experiment names still build the same modules:

| Caller | Strategy after this phase |
| --- | --- |
| `build()`, mode `v1.0` | `quality_focal` |
| mode `b1` | `hard_negative_per_class` |
| `v11_config()`, mode `v1.1` | `quality_focal` |
| mode `v1.2` | `hard_negative_per_class` |
| mode `v1.3` | `positive_relative` |

Mode `v1.3` is a preset. `phase1_supervision_plan()` sets `training_authorized` and `executes` to false and raises if either becomes true. Loading a v1.1 Large checkpoint into mode `v1.3` is a weight-compatible load of the same 23,450,432 parameters. It does not change those weights. Cross-profile copy stays refused.

## What remains weak

- No checkpoint has been trained with `positive_relative` or `class_balanced_hard_negative`. Their effect on AP50 is unmeasured.
- The v1.2 recovery already applied per-class hard negatives and did not approach B1 or 0.50. Aircraft AP50 on that run was 0.133102, below the v1.1 Large figure of 0.142268, while overall AP50 rose only to 0.023082.
- At random initialization the mined negatives are still easy, so mining does not by itself create a large background gradient before the scores rise.
- Dataset class coverage, the reference-frame assignment bonus, and cone recall are unchanged.
- The default training entry still uses `quality_focal` until a future authorized command selects another strategy.

## Phase 2

Phase 2 should stay inside the Large 23,450,432-parameter model. A useful next engineering step is a single-factor comparison plan, still without training until it is authorized: the same v1.2 Large checkpoint, the same learning rate, and the same sampler, changing only the background strategy among `hard_negative_per_class`, `positive_relative`, and `class_balanced_hard_negative`. Overall AP50 against B1 is the success test. A gain over the v1.2 recovery is not that test.

That plan is not authorized by this document.
