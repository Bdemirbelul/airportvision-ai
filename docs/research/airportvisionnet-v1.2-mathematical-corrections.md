# AirportVisionNet v1.2 — Mathematical corrections

Audit date: 2026-12-14. Corrections were applied only where a defect was visible in the current code or in a bounded numerical check. The quality-focal formula, the B1 mining rule, the class-weight formula, and the reference-frame distance formula were left as they are.

## Confirmed defect: diagnostics were computed and then dropped

`detection_loss` returns `positive_iou_sum`, `saturated_sides`, and `positive_iou_class_{index}`. Before this package, `multitask_loss` copied the scalar loss terms and the positive and negative counts, and dropped those diagnostic tensors. `execution.py` already knew how to forward them, and `trainer._log_update` already knew how to write `mean_positive_iou`, `positive_iou_by_class`, and `saturated_sides`. The Phase 6 note records the consequence: the final Large window had 399 positives, and `mean_positive_iou` and `saturated_sides` were null.

`multitask_loss` now forwards `positive_iou_sum`, `quality_target_sum`, `offset_abs_sum`, `saturated_sides`, and every `positive_iou_class_*` key. `quality_target_sum` is the same sum as `positive_iou_sum`, because the positive classification target is that IoU. `offset_abs_sum` is the L1 offset residual already accumulated inside the reference term. The trainer sums those keys across the micro-batches in a window, then writes:

- `mean_positive_iou` and `mean_quality_target`
- `mean_offset_l1`, the offset L1 divided by the positive count and by 2, so the value is the mean per offset coordinate
- `positives_per_object` when `assignment_objects` is present
- the existing per-level assignment counts, class exposure, resolution, hard-negative count, and tower gradient L1

No second forward or backward was added. Historical `metrics.jsonl` files were not rewritten. Those files still lack the dropped fields.

`tests/test_airportvisionnet_v12.py::test_diagnostics_survive_the_multitask_report_and_the_log` checks the passthrough and one log record.

## Ranking regression: what was checked, and what was not changed

Published source-space figures, unchanged by this package:

| Model | Ranked AP50 | Pre-topk recall |
| --- | ---: | ---: |
| v1.0 B1 | 0.045923793407148646 | 0.897660 |
| v1.1 Large update 8000 | 0.019735836292842947 | 0.886633 |

Recall before the top-k stayed close. Ranked AP50 did not. At score 0.50, false positives per image are 16.07991660875608 for B1 and 479.3015983321751 for Large update 8000 (`airportvisionnet-v1.1-phase6-consolidated-training-results.md`).

The shared formula is `|t - σ(z)|^γ` times binary cross-entropy with logits, `γ = 2`. On a positive cell, `t` is the detached IoU. On a background cell, `t` is 0. The reported classification loss is the mean of the positive cells plus the mean of the negative cells. With `quality_focal`, the negative mean runs over every supervised background cell. With `hard_negative_per_class`, each class contributes at most `hard_negative_ratio × max(positives in that class, 1)` cells, and the ratio is 3.

A bounded check on a 64×64 Base module confirmed that the per-class miner selects fewer background cells than all-cell quality focal and that the positive count stays the same. That is a count check. It is not a measurement of the v1.1 gradient ratio on the training set.

Class-weight cancellation is a property of the B1 positive term: a constant per-class weight replaces the positive denominator with the sum of the weights, so one class in the micro-batch cancels its own weight. v1.1 set class balance to none, so that cancellation is not a v1.1 defect.

Score initialization is `logit(0.01)` on every profile. A fresh box has a small IoU, so the positive target starts near the background target. B1 inherited a Campaign A checkpoint whose aircraft AP50 was already 0.342. That interaction is an inference from the formula and the training history. It was not isolated here, and the loss was not redesigned around it.

No change was made to quality focal, mining defaults, or the foreground prior. The v1.1 campaign's decision to leave mining off remains a configuration fact. Turning it on inside `v11_config` would change the historical v1.1 mode.

## Resolution: stride bins versus reference bins

`distance_unit("stride", canvas)` is 1 at 640 and at 960. The bin index is still `pixels / stride`. The same source box, letterboxed onto a larger canvas, is a larger pixel box, so the stride-frame target moves.

`distance_unit("reference", canvas, 640)` is `canvas / 640`. `sides_from_reference` divides by `stride * unit_scale`. A box of `[200, 200, 280, 280]` at 640 and the same box scaled by `960/640`, read from the scaled center at stride 8, produces stride-frame sides exactly `960/640` times larger. The reference-frame sides at 960 match the stride-frame sides at 640, within `1e-4`. `regression_limits` reports the same reference-canvas half-side at 640 and at 960. The check is `test_reference_frame_keeps_a_scaled_source_box_on_the_same_bins`.

Letterbox apply-then-invert restores a source box at 640, 960, and 1280.

This identifies a geometric inconsistency in the stride frame. It does not identify a second bug in the 960 decoder. B1 weights scored at 960 before any B3 update had canvas AP50 0.013342477615008959, and B3 training at 960 finished at 0.025517309830397076. Both sit below the 640 B1 result. The reference frame removes the bin-index growth. It does not, by itself, explain the v1.1 drop at 640, where the unit scale is already 1. The reference frame still changes the preferred-level bonus from 0.01 to 1.0 at every canvas, including 640. That bonus was not ablated.

No full validation was run.

## Supervision checks

On a Base module in mode `b1` with two classes:

- A class marked unsupervised produces no positive cells.
- An explicit ignore rectangle marks ignore cells, and a positive cell is not also ignore.
- Per-class hard-negative selection reduces the negative count relative to all-cell quality focal on the same assignment.

Backward passes on Base, Large, and XL at 64×64 produced finite classification-bias gradients. The test records that each mean absolute bias gradient was positive. It does not claim the three scales match, and it does not treat that synthetic gradient as the v1.1 training gradient.
