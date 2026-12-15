# AirportVisionNet root-cause matrix

Audit date: 2026-12-14. The question is why v1.1 Large update 8000 has source-space AP50 0.019736 at 640 while the unchanged B1 checkpoint has 0.045924, and why 18-class detection has stayed weak across the whole project.

Confidence is a reading of the existing evidence, not a probability. “Confirmed” means the code and a measurement agree. “Plausible” means the mechanism is real and a measurement that isolates it does not exist.

## Ranked hypotheses

### 1. Classification scores are shifted up, so ranking precision collapses

| | |
| --- | --- |
| Hypothesis | v1.1 still places a same-class box on most aircraft, and it assigns those boxes, and the background, much higher scores than B1. Average precision falls because precision at every useful recall falls. |
| Support | Aircraft post-NMS recall 0.761847 versus B1 0.807631, while aircraft AP50 is 0.142268 versus 0.332119. Saved-prediction diagnostic (`airportvisionnet-ranking-diagnostic.json`): aircraft false-positive score median 0.478707 versus B1 0.111761. Aircraft AUPRC against best IoU ≥ 0.50 is 0.149166 versus B1 0.289524. Fraction of decoded boxes at score ≥ 0.50 is 0.150877 versus 0.004221. Official FP/image at 0.50 is 479.302 versus 16.080. Aircraft objects whose first correct box is rank 1: 0.124498 versus 0.352610. |
| Contradiction | Aircraft AUROC is 0.865686 versus B1 0.847147. Order among aircraft boxes is not destroyed. The failure is the absolute score of the negatives and the precision of the ranked list. |
| Missing | A histogram of the training-time negative logits. The diagnostic labels a box by best IoU before NMS suppression, so AUPRC is not the official AP. |
| Confidence | High for the description. High that this is the immediate cause of the AP gap. |
| Impact | The entire 640 AP50 gap. |
| Cheapest check | Already done on the caches. The next check is a training change, in the strategy note. |
| Architecture change required | No. The classification loss and its normalization are the lever. |

### 2. Quality-focal loss averaged over every background cell dilutes hard negatives

| | |
| --- | --- |
| Hypothesis | `quality_focal` with `Z-` equal to every supervised background cell makes the negative gradient on a rare high-score cell vanish in the mean. B1’s `hard_negative_per_class` keeps about three hard cells per positive per class, so those gradients are not diluted. |
| Support | `losses.py` `detection_loss`. v1.1 ran `quality_focal` (`campaign_plan.py`, run headers). B1 ran `hard_negative_per_class` (`airportvisionnet-v1.0-campaign-b1-results.md`). Large update 8000 classification loss is 0.005848 while FP/image at 0.50 is 479. A small mean is what an easy-negative average looks like. B1 classification loss was 0.031 with FP/image at 0.50 of 16.05. v0.5.1 already found that a separate negative mean and focal background reduced false positives on the aircraft-only task. |
| Contradiction | B1 also changed the learning rate, the sampler, and the initialization. The v1.2 Large recovery then ran `hard_negative_per_class` from the v1.1 Large checkpoint and reached source-space AP50 0.023082, above Large update 8000 (0.019736) and still below B1 (0.045924). That run also changed the learning rate, the sampler, and the class weights, so it does not isolate the background rule. It does show that restoring the B1 rule on Large was not sufficient. |
| Missing | A single-change comparison of `quality_focal`, `hard_negative_per_class`, `positive_relative`, and `class_balanced_hard_negative` from the same Large checkpoint. Training is locked, so that comparison has not been run. |
| Confidence | High as a mechanism. The v1.2 recovery lowers the chance that this mechanism is the sole cause. |
| Impact | Large, if the v0.5.1 and B1 false-positive movements generalize. |
| Cheapest check | The v1.3 modes are implemented and covered by tests. No training run is authorized. The earlier Base-only proposal is not the next step. |
| Architecture change required | The default loss is unchanged. `positive_relative` and `class_balanced_hard_negative` are opt-in. |

### 3. Scratch initialization plus a soft IoU target delays positive classification

| | |
| --- | --- |
| Hypothesis | The positive classification target is the detached IoU (`losses.py`). A random box has IoU near 0, so the positive term agrees with the background term until localization exists. B1 inherited Campaign A update 8000, whose aircraft AP50 was already 0.342. |
| Support | The target formula. Campaign A and B1 histories. v1.1 Base at update 2,000 is AP50 0.007547, similar to Campaign A at update 2,000 (canvas-space 0.009187) and far below B1. |
| Contradiction | Campaign A used the same quality-focal target from scratch and reached canvas-space AP50 0.038944 by update 8,000. v1.1 Large at the same update count is 0.019736. Scratch training can move. It did not move as far, under a different learning rate and resolution schedule. |
| Missing | A warm start that copies B1 tensors into v1.1 and zero-inits the 528 biases, with the B1 objective. |
| Confidence | Medium. |
| Impact | Explains a slow start. Does not by itself explain why 8,000 v1.1 updates stay below 8,000 Campaign A updates. |
| Cheapest check | Do this only if hypothesis 2 fails. A warm start confounds initialization with the objective if both change. |
| Architecture change required | No. The 528 biases need an explicit zero fill. The rest of the state dict matches stride Large only if the profile is Large, and B1 is Base, so a Base-to-Large copy is not a compatible load. |

### 4. Learning rate and schedule are unmatched

| | |
| --- | --- |
| Hypothesis | v1.1 peak 1e-4 on a fresh model overshoots the classification logits. B1 peak was 1e-5 on a warm start. |
| Support | Logged rates. Large aircraft scores sit near 0.48 for false positives. Base, trained with the same peak, has an even higher fraction of boxes at ≥ 0.50 (0.181632) and aircraft score–IoU Pearson −0.001. |
| Contradiction | Campaign A also peaked at 1e-4 from scratch and reached a higher AP50 than v1.1 Large. The schedule length and the negative set differed. |
| Missing | A v1.1 arm at 1e-5. |
| Confidence | Medium. |
| Impact | Can inflate scores. Not identified as the only difference. |
| Cheapest check | Leave it fixed in the first follow-up so the objective test stays interpretable. |
| Architecture change required | No. |

### 5. Reference-frame assignment bonus

| | |
| --- | --- |
| Hypothesis | `assignment.py` adds 1.0 to the preferred level in the reference frame and 0.01 in the stride frame. At 640 the distance unit is already 1, so this bonus is the assignment change that still exists on the primary metric. |
| Support | The code comment and the branch. Cone pre-topk recall fell. |
| Contradiction | Aircraft pre-topk recall stayed at 0.939759 versus 0.947390. The aircraft failure is ranking, not missing candidates. |
| Missing | An assignment histogram. `positive_iou` and `saturated_sides` were computed and dropped before logging. |
| Confidence | Low for aircraft AP. Medium for cone pre-topk. |
| Impact | Secondary. |
| Cheapest check | Log preferred level and positive IoU on a future run. Do not retrain only to obtain that log. |
| Architecture change required | Only if a later run shows the bonus moving positives onto the wrong stride. |

### 6. Reference-frame regression caused the 640 regression

| | |
| --- | --- |
| Hypothesis | Predicting distances in 640-stride units hurt the 640 detector. |
| Support | The representation differs by the level bias and by the assignment bonus. |
| Contradiction | At canvas 640, `distance_unit` is 1. The 960 stride-frame failure was a real bug for B1 weights. It is the wrong bug for a model trained and scored at 640. Large is slightly stronger at 960 (0.018376) than B1’s source-space 960 score (0.013278). That is a secondary observation and was not a selection metric. |
| Missing | A stride-frame retraining of the v1.1 recipe. |
| Confidence | Low as the cause of the 640 AP gap. |
| Impact | Small at 640, if the bonus is ignored. Real at 960 for old stride weights. |
| Cheapest check | Not worth a training run until the classification objective is tested. |
| Architecture change required | No. |

### 7. Capacity

| | |
| --- | --- |
| Hypothesis | 23.5 million parameters are too few, or too many. |
| Support | Large beats Base at update 2,000 by 0.0023 AP50. |
| Contradiction | Both are far below the 14.4 million parameter B1 checkpoint. Extra updates from 2,000 to 8,000 raise Large from 0.009844 to 0.019736 and still miss B1. |
| Missing | Nothing required. The capacity control already ran. |
| Confidence | High that capacity does not explain the gap to B1. |
| Impact | None as a next step. |
| Cheapest check | Already executed. |
| Architecture change required | No. |

### 8. Dataset imbalance and partial labels

| | |
| --- | --- |
| Hypothesis | The 18-class task is weakly supervised for equipment, and validation is dominated by sources that do not match training. |
| Support | `dataset-distribution-audit.json`. Training boxes: aircraft 16,938, worker 15,432, vest 10,207, cone 3,394, ramp-loader 4, baggage-truck 14, stairway 13. Ground images supervise aircraft, tug, worker, vest, and cone. Diploma supervises equipment. Turnaround supervises a third subset. Train is 6,370 ground of 6,835 files. Val is 74 ground, 856 diploma, 535 turnaround. A source that does not supervise a class contributes neither positives nor negatives for that class (`losses.py` `supervised`). |
| Contradiction | B1 and v1.1 used the same fingerprint `1a6a1ee4…`. The dataset explains weak equipment AP in every campaign. It does not explain why v1.1 aircraft AP50 is 0.142 and B1 aircraft AP50 is 0.332. |
| Missing | A source-balanced split. Not required to explain the regression. |
| Confidence | High for the long-term equipment failure. Low for the v1.1-versus-B1 gap. |
| Impact | Caps equipment AP no matter which head is trained. |
| Cheapest check | Keep reporting per-source AP. Do not rebuild the split in the next training run. |
| Architecture change required | No. |

### 9. Candidate retention

| | |
| --- | --- |
| Hypothesis | Top-k and NMS drop the true boxes. |
| Support | Overall post-NMS recall 0.590371 versus pre-topk 0.886633. Cone pre-topk is the weak stage for cones (0.577855). |
| Contradiction | Aircraft post-NMS recall remains 0.761847. The aircraft AP gap is much larger than the recall gap. B1 also loses candidates (post-NMS 0.654519) and scores higher AP. |
| Missing | The rank of the true box before top-k, which the stage-recall files do not store as a score. |
| Confidence | High that retention is not the aircraft AP failure. Medium that it contributes to cones. |
| Impact | Secondary for the headline. Primary for cones only in combination with low scores. |
| Cheapest check | Already measured. |
| Architecture change required | No. |

### 10. Evaluation protocol

| | |
| --- | --- |
| Hypothesis | Source-space scoring created the apparent regression. |
| Support | Historical and source-space numbers differ. |
| Contradiction | The same B1 file moves from 0.045821 canvas-space to 0.045924 source-space. |
| Missing | None for this claim. |
| Confidence | High that the protocol is not the cause. |
| Impact | None. |
| Cheapest check | Already done, and locked before training (`d442cac`). |
| Architecture change required | No. |

### 11. Weight decay, resolution schedule, augmentation

| | |
| --- | --- |
| Hypothesis | Matrix decay, or training at 640/800/960, or the absence of B3’s zoom, caused the regression. |
| Support | They differ from B1. |
| Contradiction | No ablation. B3’s zoom at 960 lowered AP relative to B1 at 640 and did not establish zoom as helpful. |
| Missing | A single-resolution v1.1 arm. |
| Confidence | Low. |
| Impact | Unknown. |
| Cheapest check | Do not add it to the first follow-up. |
| Architecture change required | No. |

## Confirmed defects versus open hypotheses

Confirmed, and already measured:

- The 640 AP gap is a ranking and score-level gap for aircraft, worker, and safety vest.
- Cone pre-topk recall is lower, and cone AP50 is still near zero for both models.
- Capacity and the source-space protocol do not explain the gap.
- Positive IoU and regression saturation were dropped in `objectives.py` `multitask_loss` before `execution.py` could log them. The optimized loss is unchanged. The training log cannot support a regression-quality claim.

Open, and not settled by the v1.2 Large recovery:

- The recovery used `hard_negative_per_class`, inverse-sqrt weights, and the class-balanced sampler together. AP50 moved from 0.019736 to 0.023082. Aircraft AP50 moved from 0.142268 to 0.133102. The background rule was not isolated, and the result does not reach B1.

Measured on synthetic maps during v1.3, with one positive cell and no optimizer step:

- `quality_focal` supervises 33,999 background class-cells at 640, 53,124 at 800, and 76,499 at 960.
- `positive_relative` supervises 3 background class-cells at each of those canvases (`hard_negative_ratio` 3 times one positive).

Open, and not the next experiment:

- Learning rate, warm start, assignment bonus, and dataset rebalancing.
- Another Base campaign or a larger profile. Capacity remains rejected, and v1.3 does not add parameters.

## Phase 2 measurements (2026-12-15)

These readings come from the code and from offline probes. They do not change the published AP50 numbers, and they do not select a supervision mode.

### 12. The joint target entangles class identity with box overlap

| | |
| --- | --- |
| Hypothesis | Training the only class logit toward detached IoU makes a correct class with a poor box look like a low score, and it gives inference no separate localization-quality estimate. |
| Support | `losses.py` writes the positive joint target from detached IoU. `decode.py` scores that same logit with a sigmoid. The saved-box audit correlates score with best same-class IoU at Pearson 0.140913 (B1), 0.154592 (v1.1 Large), and 0.120981 (v1.2 recovery). |
| Contradiction | No factorized checkpoint has been trained, so the split has no AP50. A weak correlation is also what a badly calibrated joint score looks like. v0.5.1 already showed that multiplying a second quality by a class logit trained to IoU disagreed with training. The new candidate avoids that product-as-loss. It does not prove the split helps. |
| Missing | A locked-protocol comparison of `joint` and `factorized` from the same initialization. Training is locked, so that comparison has not been run. |
| Confidence | High that the joint target mixes the two questions. Low that splitting them will reach AP50 0.50. |
| Impact | Unknown until a run exists. The candidate is implemented and under the parameter ceiling. |
| Cheapest check | Already implemented as opt-in `score_mode="factorized"`. Do not train it as the next step by itself. |
| Architecture change required | The default remains the joint head at 23,450,432 parameters. Factorized Large is 23,450,241. The 384 dropped GroupNorm affine parameters pay for the 193-parameter quality convolution. |

### 13. Classification and regression gradients oppose each other in the fused maps

| | |
| --- | --- |
| Hypothesis | Because both towers read the same fused maps, the classification gradient cancels the regression gradient and that cancellation caused the AP50 gap. |
| Support | The towers are separate, so the fused maps are the only shared tensors. A cosine can be computed there. |
| Contradiction | On a synthetic 64 canvas, random joint Large defined a cosine on 0 of 4 levels. The historical `update-8000.pt` probe defined three levels at 0.288713, 0.119601, and 0.077222, mean 0.161846. Those values are positive. They are not evidence of opposition, and the canvas is not the training resolution. |
| Missing | A cosine measured on real training images at 640. That measurement would still be a probe, not an AP50 result. |
| Confidence | Low. Interference is not established. |
| Impact | Not identified. |
| Cheapest check | Already recorded in `airportvisionnet-v1.3-gradient-diagnostic.json`. |
| Architecture change required | No change was made to separate the fused maps. The factorized quality convolution reads the classification tower only. |

### What the saved boxes can and cannot support

The offline matcher reproduces the published AP50 values: B1 0.045923793407148646, v1.1 Large 0.019735836292842947, v1.2 recovery 0.023082340150016784. Background boxes dominate the decoded set (5,780,154 / 4,464,245 / 4,591,148). Duplicates are a few thousand. Wrong-class and poor-localization boxes are each about 10^5.

An oracle that reorders the surviving post-NMS boxes by ground-truth same-class IoU reaches 0.556221 on B1, 0.488797 on v1.1 Large, and 0.477456 on the v1.2 recovery. That oracle is an analysis of the candidate pool. It is not detector AP50, and it uses ground truth that inference does not see. The two Large pools do not clear 0.50 even under that reordering. Stage recall says the pre-topk pool already misses objects (B1 overall 0.897660, v1.1 Large 0.886633). The v1.2 recovery has no stage-recall file. Ranking changes cannot restore boxes the decoder dropped.

On `update-8000.pt`, the class-bias mean is −4.589771 against the prior logit −4.595120. The bias stayed near 0.01 probability. The elevated false-positive scores in the prediction cache are not a leftover of the bias initializer.

## Phase 3 measurements (2026-12-15)

These readings come from the historical assigner, from the opt-in candidates, and from the saved stage-recall files. They do not change published AP50, and they do not select an assignment mode.

### 14. The reference-level bonus and the fixed budget put small-object cells on coarse levels

| | |
| --- | --- |
| Hypothesis | A bonus of 1.0 forces a representable nominal level to take every positive, and `assign_topk` 8 gives a cone the same cell count as an aircraft. Spare cone cells then land on coarse strides. |
| Support | On a synthetic 640 reference-frame scene, six 10-pixel cones receive 48 legacy positives: 39 on P2, 3 on P3, 4 on P4, and 2 on P5. A 420-pixel aircraft receives all 8 legacy positives on P5. Geometry-adaptive, which is opt-in, keeps those cone positives on P2 (12 cells, budget 2) and splits the aircraft across P3 and P4. |
| Contradiction | The same scenes still place every object under the legacy assigner. B1 used this assigner and remains the strongest checkpoint. The synthetic difference is not an AP50 measurement. Saved cone pre-topk recall is already 0.667820 on B1 and 0.577855 on v1.1 Large, so many cones never become a decoded box at IoU 0.50. |
| Missing | A locked-protocol run of `geometry_adaptive` or `task_aligned`. Training is locked, so that run does not exist. |
| Confidence | High that the legacy budget and bonus behave as the synthetic counts show. Low that changing them reaches AP50 0.50. |
| Impact | Unknown until a run exists. The default assigner is still legacy. |
| Cheapest check | Already implemented. Do not train it as the next step by itself. |
| Architecture change required | No change to the default. The new modes add no parameters. Joint Large remains 23,450,432. Factorized Large remains 23,450,241. |

### 15. Post-NMS oracle headroom is not assignment coverage

| | |
| --- | --- |
| Hypothesis | Reordering the saved post-NMS boxes would reach AP50 0.50, so assignment is not the remaining gap. |
| Support | The Phase 2 oracle reaches 0.556221 on B1's saved boxes. |
| Contradiction | The same oracle reaches 0.488797 on v1.1 Large and 0.477456 on the v1.2 recovery. Pre-topk recall is 0.897660 and 0.886633. Cone pre-topk recall is the weak stage. The oracle cannot restore a dropped box, and it is not detector AP50. |
| Missing | IoU 0.75 stage recall, per-object maximum IoU, and size-specific decoded recall. The v1.2 recovery has no stage-recall file. Validation-set assignment coverage was not measured. |
| Confidence | High that the two Large pools, as saved, do not contain an oracle path to 0.50. |
| Impact | Limits what a ranking-only change can do with the current decoder. |
| Cheapest check | Already recorded in `airportvisionnet-v1.3-candidate-coverage-diagnostic.json`. |
| Architecture change required | No decoder change in this phase. |

## v1.4 integration (2026-12-15)

v1.4 does not add a measured AP50. The candidate is one Large configuration: factorized scores, hybrid negatives, quality targets on the negatives that strategy selects, task-aligned assignment with detached predictions, and CIoU. The neck is the existing bidirectional fusion. The locked decoder is unchanged. Training remains locked. Joint Large stays 23,450,432 parameters. The candidate is 23,450,241.

### 16. The trainer did not pass predictions into task-aligned assignment

| | |
| --- | --- |
| Hypothesis | `assignment_mode="task_aligned"` was a dead switch because `compute_batch_loss` built targets without the forward outputs. |
| Support | Before this change, `_detection_targets` called `assign_image` with no prediction argument. The comment in that function said task-aligned matching stayed on the geometric fallback. |
| Contradiction | None for the integration gap. Whether prediction-aware assignment improves AP50 is unmeasured. |
| Missing | A locked-protocol run. |
| Confidence | Confirmed as a defect in the execution path. Closed for the v1.4 candidate: detached decoded boxes and semantic sigmoids are passed when the mode is `task_aligned` and the transition weight is above 0. Legacy and geometry-adaptive still receive no predictions. |
| Impact | The task-aligned mode could not see the model until this wiring. |
| Cheapest check | `test_trainer_passes_predictions_only_for_task_aligned_assignment`. |
| Architecture change required | Done on the candidate path. The default assigner remains legacy. |

### 17. Finest-stride eligibility does not put a grid center inside a sub-cell box

| | |
| --- | --- |
| Hypothesis | A cone smaller than one P2 cell can have no grid center inside it, so "eligible for stride 4" is not the same as "representable by a cell center". |
| Support | Cell centers sit at half-stride. A 1-pixel box between those centers contains none of them. The dynamic assigner already falls back to the nearest cell and writes distances from the object center, and it refuses the object when those distances leave `[0, reg_max]`. |
| Contradiction | The fallback is not a new module. A synthetic 1-pixel box at `(100.2, 100.2, 101.2, 101.2)` is placed, uses the fallback, and keeps finite sides inside the regression range. |
| Missing | How often validation cones have no in-box grid center. That count was not computed from the missing live manifest. |
| Confidence | Confirmed as geometry. The fallback is the representation. It is not a guarantee that every small object is representable. |
| Impact | Objects whose sides do not fit the bins stay unmatched. They are not clamped. |
| Cheapest check | `test_subcell_object_uses_the_nearest_cell_without_clamping`. |
| Architecture change required | No new head. Invalid targets stay unmatched. |

### 18. Most of the Large pre-topk to post-NMS recall drop is the per-class top-k

| | |
| --- | --- |
| Hypothesis | The 0.296 drop from Large pre-topk recall 0.886633 to post-NMS recall 0.590371 is NMS suppression. |
| Support | NMS does remove a further 0.101264 after the top-k. |
| Contradiction | The saved stage-recall file has no confidence floor. The drop from pre-topk 0.886633 to post-topk 0.691635 is 0.194997. That is the larger share. Cone pre-topk is already 0.577855, so many cones never enter the pool. |
| Missing | IoU 0.75 coverage and a per-object maximum IoU. Those fields are not in the stage-recall files. The v1.2 recovery has no stage-recall file. |
| Confidence | High for the split of the saved 640 recall. The split is not an AP50. |
| Impact | A different NMS cannot restore boxes the top-k already dropped, and changing the 300-candidate budget would be a protocol change. The official decoder stays `evaluation_decode_config`. |
| Cheapest check | `airportvisionnet-v1.4-candidate-pool-diagnostics.json`. |
| Architecture change required | No change to the locked decoder. |

### 19. Positive-relative and class-balanced budgets mis-cover absent and rare classes

| | |
| --- | --- |
| Hypothesis | `positive_relative` gives an absent class only `r` negatives, and `class_balanced_hard_negative` copies the busiest class onto every class. |
| Support | On inputs `[0, 80]` with ratio 3, the two historical formulas return `[3, 240]` and `[240, 240]`. |
| Contradiction | Neither formula was the trained Large recipe. `quality_focal` and `hard_negative_per_class` are unchanged. |
| Missing | A trained comparison. |
| Confidence | High for the arithmetic. Low that the hybrid replacement reaches AP50 0.50. |
| Impact | Unknown until a run exists. The v1.4 hybrid returns `[32, 64]` on that example: floor 32 for the absent class, cap 64 for the busy class. Half of the selected cells are the hardest. The rest are a deterministic stride through the remainder, so one narrow set of hard cells does not take the whole budget. |
| Cheapest check | `test_hybrid_budget_protects_absent_classes_and_caps_busy_classes`. |
| Architecture change required | Opt-in `hybrid_background`. Historical strategies keep their formulas. |

## v1.5 (2026-12-15)

The official AP50 is the unweighted mean of every class with at least one ground-truth box. The live validation split has all 18 classes. The five ground-source classes are not the denominator. Eight equipment classes have fewer than 40 training boxes. If those eight stay at AP 0, the other ten must average 0.90 before the 18-class mean reaches 0.50. That is a data constraint, not a decoder trick.

Training images are 6,370 ground, 126 diploma, and 339 turnaround. Validation images are 74 ground, 856 diploma, and 535 turnaround. No sequence id and no image stem crosses a split. Ten training images and 26 validation images are marked `absent` rather than verified-empty. Quarantine boxes are ignore regions: 3,721 training images carry them.

v1.5 keeps the locked decoder. A separate diagnostic allocator reserves a quarter of each class budget for boxes of area at most 32² and uses IoU 0.70 when the current box is small. It is not the reported AP. The hybrid cap on the candidate is 128, still independent of the canvas. A capped pairwise term pushes the composed score of a positive above a selected negative and saturates at 1. The sub-cell fallback writes non-negative sides from the object center and an offset that puts the decoded reference on that center. A zero update budget now loads a checkpoint and returns before the cosine, and a shape mismatch still raises. No AP50 was measured.

## Dataset reconstruction (2026-12-15)

All 9,764 manifest images opened. None were unreadable, none had a size or SHA-256 mismatch, and no box sat outside the frame. That does not establish that every object was annotated. 2,800 boxes are under 2 pixels on a side, 2,549 of them aircraft. 8,455 consecutive frame pairs inside a sequence have an average-hash Hamming distance of 6 or less. Three extra files share a hash with another file.

Quarantine remains 12,473 `ground support equipment` boxes and 2,566 `person` boxes, all marked ambiguous. Neither name is an official class. None were promoted. Turnaround boxes are in the loader, and their verification field is blank; they were not re-reviewed into a new verified set. `airport-unified-v2.0.0` was not built. Source-balanced sampling keeps 1,522 unique training images (1,057 ground, 339 turnaround, 126 diploma) and 2,569 draws. The extra draws are repeats of images already kept. They do not add a scene.
