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
