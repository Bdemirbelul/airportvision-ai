# AirportVisionNet v1.4 — architecture diff

Comparison against the historical joint Large module (`v11_config("large")`) and against the v1.3 opt-in pieces. Parameter counts are module counts, not trained checkpoints.

| | Joint Large | v1.3 opt-in pieces | v1.4 candidate |
| --- | --- | --- | --- |
| Parameters | 23,450,432 | Factorized head 23,450,241. Assignment and negative modes add 0. | 23,450,241 |
| Score | `sigmoid(class logit)` | `factorized` available, default still joint | `factorized` |
| Quality target | None. The class target is detached IoU. | Detached IoU on positives only | Detached IoU on positives, and 0 on the negatives the strategy selected |
| Negatives | `quality_focal` on the trained runs. `hard_negative_per_class` on B1 and the v1.2 recovery. | `positive_relative` and `class_balanced_hard_negative` added, not selected by a run | `hybrid_background` |
| Assignment | Legacy center sampling, bonus 1.0 on the reference frame | `geometry_adaptive` and `task_aligned` added. The trainer did not pass predictions. | `task_aligned`, and the trainer passes detached predictions |
| Transition | None | Config field, not stored in a checkpoint | `geometry_dominant` (weight 0.25), still not stored |
| Box loss | GIoU | GIoU | CIoU on this candidate. GIoU remains the default. |
| Neck | Bidirectional normalized fusion | Unchanged | Unchanged |
| Decoder | Locked evaluation protocol | Unchanged | Unchanged |
| Checkpoint load | Joint file loads into the joint module | Joint file does not load into the factorized module | Same refusal |

## Integration gap that was closed

`compute_batch_loss` already ran the forward before building targets. It did not pass those outputs to `assign_image`. Task-aligned assignment therefore stayed geometric no matter what the config said. The candidate path now passes detached boxes from `level_boxes` and semantic probabilities from `authoritative_score`. A zero transition weight, and every non-task-aligned mode, still pass nothing.

## Integration gaps that were not opened

- The neck was not given a new fusion block. The requested bidirectional weights already exist.
- The locked decoder was not given a new budget. Stage recall shows the larger recall drop is the existing per-class top-k, and changing that budget would be a protocol change.
- Historical reductions for `quality_focal`, `hard_negative_per_class`, `positive_relative`, and `class_balanced_hard_negative` are still the formulas those names call.
- Production `analysis_jobs.py` still builds a YOLO detector and does not name `score_mode`, `assignment_mode`, or `task_aligned`.

## Parameter movement

The only parameter change relative to joint Large is the one already made for the factorized head: the second classification GroupNorm affine (384 parameters) is removed and a 1×1 quality convolution (193 parameters) is added. Net −191. Hybrid selection, CIoU, and prediction-aware assignment add no parameters.
