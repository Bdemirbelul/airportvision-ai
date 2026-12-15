# AirportVisionNet v1.4 Large — integrated candidate

This is one configuration, `v14_large_config()` in `learning_core.py`. It is the research candidate. It is not a trained detector and it is not a measured AP50.

`build()` and `v11_config()` are unchanged. Their score mode is `joint`, their assigner is `legacy`, their box loss is GIoU, and their background strategy is `quality_focal`. Checkpoints from B1, v1.1, and v1.2 still load into those modules.

## Selected path

| Piece | v1.4 choice | Why this one | Status |
| --- | --- | --- | --- |
| Profile | Large | The only research target. The ceiling is 23,450,432. | Required |
| Parameters | 23,450,241 | Factorized head. No new fusion parameters. | Counted |
| Backbone and neck | Existing bidirectional neck | Softplus-normalized top-down and bottom-up fusion, native residuals, and context on P4 and P5 are already in `neck.py`. Adding another fusion block would change checkpoint shapes or spend parameters that the head already uses. | Existing |
| Score | `factorized` | Semantic confidence and localization quality are different quantities. The joint logit trains both through one target. | Provisional |
| Quality on negatives | On, selected cells only | Quality was supervised only on positives, so background boxes kept an untrained quality logit. The target on a selected negative is 0. Ignore cells stay out. | Provisional |
| Negatives | `hybrid_background`, floor 32, cap 64 | `positive_relative` gives an absent class `r` cells. `class_balanced_hard_negative` copies the busiest class. The hybrid takes the larger of the positive-relative count and the floor, then stops at the cap. Half of the cells are the hardest. The other half is a stride through the rest. | Provisional |
| Assignment | `task_aligned`, transition `geometry_dominant` | Geometry initializes the match. A weight of 0.25 lets detached predictions move it. If the best predicted IoU is below 0.1, the weight is treated as 0. | Provisional |
| Predictions in the trainer | Wired | `compute_batch_loss` passes detached decoded boxes and semantic sigmoids only for this mode when the transition weight is above 0. Quality is not multiplied into the assignment score. | Correctness |
| Box loss | CIoU | Center distance and aspect ratio are in the loss. The aspect weight is detached. GIoU remains the default for every historical mode. | Provisional |
| Decoder | `evaluation_decode_config` | No confidence floor, 300 candidates per class, 300 detections, class-wise NMS at IoU 0.5. | Locked |
| Sampling and augmentation | Existing pipeline | Mosaic is not added. A flip keeps box order and canvas bounds. Repeat caps already exist and are not retuned here. | Unchanged |
| Optimization | Described, not constructed | Peak learning rate 1e-5, 200 warmup steps, AdamW, no decay on bias and norm, clip, bf16, batch 1, accumulation 8, resolution 640, seed 4101, 8,000 updates. | Not executed |

## What the execution path actually runs

For a model built from `v14_large_config()`:

1. The factorized head emits class logits and one quality logit.
2. `compute_batch_loss` runs the forward, then builds targets.
3. Because the mode is `task_aligned` and the transition weight is 0.25, each image receives detached boxes and semantic probabilities.
4. One writer emits the assignment. A cell still receives one box. Sides outside `[0, reg_max]` stay unmatched.
5. The loss uses CIoU on positives, distribution focal loss, and the hybrid negative set.
6. Selected negatives also receive a quality target of 0. The quality term is the mean over positive cells plus those selected negatives.
7. Official decoding, when called, still uses `evaluation_decode_config`.

Legacy and geometry-adaptive models do not receive predictions. `quality_on_selected_negatives` defaults to false, so the Phase 2 factorized tests keep their reductions.

## What this configuration does not claim

No optimizer was constructed. No scheduler was stepped. No checkpoint was written. AP50 is not yet validated. The post-NMS oracle numbers from earlier audits are diagnostics of saved boxes. They are not the score of this candidate.
