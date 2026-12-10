# Experiment B.6 evaluation integrity and training stability

The one-image cone score was mixing two different questions: whether a decoded box matches a verified cone, and whether its center also falls in a quarantine box. The scorer answered the second question first and deleted the box before the first question was asked. This experiment reverses that order, locks it with synthetic tests, and repeats the one-image and four-image protocols from identical initial weights.

The single-slot global-matching detector remains the research baseline. The two-slot head stays an experimental branch and was not retrained. Aircraft 10 on the tug image remains an unmatched annotation. No 16-image training was run. Experiment A checkpoints and the archived Experiment B JSON files were not rewritten. Production YOLO11m, AirportVision-Seg v2, and Scene Intelligence 1.1 were not modified. Inference still does not receive a ground-truth ignore mask.

Numbers are in `docs/research/evaluation-stability.json`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.evaluation_stability
```

- A. Evaluation correctness: PASS
- B. One-image learning reproducibility: FAIL
- C. Four-image learning: PASS
- D. Assignment capacity: FAIL
- E. Sixteen-image training: NO-GO

## 1. Evaluation root cause

`summarize_detections` used to drop every prediction whose center lay inside any quarantine box, and only then matched what remained to verified ground truth. A box that correctly overlapped a verified object was removed whenever that center also lay in a quarantine region. The verified object stayed in the recall denominator, so one deleted true positive became a false negative. An unmatched prediction in a quarantine region was also removed, which is the part of the old rule that should remain: those boxes are not false positives, and the quarantine annotation is not ground truth.

On the cone image the geometry makes this concrete. After the original cone protocol's class filter there are 4 verified cones and 6 quarantine boxes. One verified cone has its center inside a quarantine box. The other three do not. The largest IoU between a verified cone and a quarantine box is 0.021.

The deterministic repetition below decodes four cones. Scored on the same four boxes:

| Policy | AP50 | Precision | Recall | What happens to the cone at IoU 0.821 |
| --- | ---: | ---: | ---: | --- |
| Legacy, suppress before match | 0.505 | 0.667 | 0.500 | Deleted. Its center is in a quarantine box. |
| Corrected, match then suppress | 0.752 | 0.750 | 0.750 | Kept. It matches a verified cone. |
| Empty ignore | 0.752 | 0.750 | 0.750 | Kept, because nothing is suppressed. |

The legacy row is the archived deterministic report: AP50 0.505, precision 0.667, recall 0.500, cell IoU 0.749. The cell IoU is unchanged because it is measured on assigned feature-map cells, not by the detection scorer. The AP gap on this run is the matcher order. Empty-ignore agrees with the corrected score here because the only quarantine-centered detection is a true positive. An earlier empty-ignore AP50 of 1.0 came from a different training trajectory and is not this decode.

The four decoded cones, in score order:

| Score | Center in quarantine | Best IoU with a verified cone |
| ---: | --- | ---: |
| 0.710 | no | 0.816 |
| 0.682 | yes | 0.821 |
| 0.676 | no | 0.859 |
| 0.652 | no | 0.498 |

Three boxes clear IoU 0.50. The fourth does not. That miss remains after the scorer fix, so the corrected AP50 is 0.752 rather than 1.0. Threshold 0.05 and class-wise NMS were not changed. Decode still returns four boxes, so NMS did not hide a fifth cone.

The same deletion shows up on the four-image baseline. Corrected and empty-ignore scores agree. The legacy order lowers cone recall from 1.0 to 0.75, safety-vest recall from 1.0 to 0.90, and worker recall from 1.0 to 0.917. Aircraft is unchanged across the three policies, so the aircraft misses are not quarantine-center deletions. Macro AP50 falls from 0.911 to 0.824 under the legacy order.

## 2. Matching and ignore semantics

For each image and each class, predictions are matched greedily to verified boxes of that class in descending score order. A pair matches at IoU 0.50. Each verified box is used once.

1. A prediction that wins a verified box is a true positive, including when its center also lies in a quarantine region.
2. An unmatched prediction whose center lies in a quarantine region is omitted. It is neither a true positive nor a false positive.
3. Any other unmatched prediction is a false positive.
4. Every verified box stays in the recall denominator. A miss counts as a false negative.
5. Quarantine annotations are not ground truth and are not added to that denominator.

`ignore_policy="suppress-before-match"` keeps the old order so a decode can be scored both ways. The default is `match-then-suppress`. Average precision remains the 101-point interpolated integral. `torchvision.ops.box_iou` matches `box_iou` on the synthetic boxes. A hand-built two-ground-truth curve, true positive at 0.9, false positive at 0.8, true positive at 0.1, has expected AP `(51 + 50 * 2/3) / 101`, and `average_precision` returns that value.

The synthetic lock is: one verified box, a score-0.9 prediction that covers it but whose center is inside quarantine, a score-0.4 prediction that still overlaps it and whose center is outside quarantine, and a score-0.95 prediction that misses it and sits inside another quarantine box. The corrected score is precision 0.5, recall 1, AP50 1. The legacy score gives the lower-score outside box the match and reports mean IoU 0.72. A lone miss inside quarantine leaves ground truth at 1, recall at 0, and precision undefined, because no prediction remains to score.

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py` pass, 48 tests.

## 3. Optimization stability

There is no augmentation. The learning rate is constant at 0.001. The optimizer is AdamW with weight decay 0.01 and a fresh state on every run. The clip is 1.0. The logit quarantine prior, when used, is applied after the clip. The one-image run uses greedy closest-stride assignment. The four-image run uses global matching, one slot, and offset limit 0.5. Both start from weights built with `torch.manual_seed(4101)` and reloaded, so the repetitions share parameters and a zero AdamW state. They do not resume an Experiment A checkpoint. The deterministic runs also set CUDA determinism and seed the CUDA generator. The stochastic runs use only `torch.manual_seed(4101)`, which is the original cone seeding.

Per-step total, classification, localization, objectness, auxiliary, and pre-clip norm are stored in the JSON. Checkpoints and overlays are under `backend/data/external/runs/sanity/`.

| Run | Deterministic | Prior | Final loss | Cell IoU | Corrected AP50 | Legacy AP50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cone A | yes | 10 | 9.398 | 0.749 | 0.752 | 0.505 |
| Cone B | yes | 10 | 9.398 | 0.749 | 0.752 | 0.505 |
| Cone stochastic | no | 10 | 9.029 | 0.765 | 1.000 | 0.752 |
| Cone, prior off | yes | 0 | 2.043 | 0.750 | 0.571 | 0.376 |
| Four-image A | yes | 10 | 2.791 | 0.780 | 0.911 | 0.824 |
| Four-image B | yes | 10 | 2.791 | 0.780 | 0.911 | 0.824 |
| Four-image stochastic | no | 10 | 2.814 | 0.763 | 0.908 | 0.821 |

Cone A and cone B have identical traces. Four-image A and four-image B have identical traces. The stochastic runs are different trajectories. Cone stochastic clears both 0.75 bars. Cone A reproduces the earlier deterministic cell IoU of 0.7486 and misses the bar by 0.0014. Those two outcomes are not reported as one reproduction.

The four-image stochastic initial loss differs from the deterministic initial loss in the fourth decimal, and the final counts differ: 43/5/8 against 42/6/9. Assignment stays 50/51 on every four-image run, with tug-image index 10 unmatched.

## 4. Quarantine prior

The prior is mean squared error of the objectness logits toward −4 on cells whose centers lie in a quarantine box and that are not positive. The objectness convolution is evaluated on detached backbone features, and its backward is a second step after the gradient clip.

On the cone image, one forward from the shared initialization gives these absolute gradient sums:

| Group | After the clipped detection loss | After the prior backward |
| --- | ---: | ---: |
| Box head | 23.64 | 23.64 |
| Class logits | 3.78 | 3.78 |
| Backbone | 13813.58 | 13813.58 |
| Objectness head | 72.21 | 97.39 |

The prior changes the objectness convolution only. That convolution is shared across the feature map and is not class-specific, so a quarantine cell changes the kernel that also produces objectness on positive cells at the next step. It does not add a localization gradient on the step where it is applied. AdamW weight decay of 0.01 still runs on every parameter, including the objectness bias initialized at −4, so decay pulls that bias toward zero on the following update. The prior then pulls ignored cells back toward −4.

Turning the prior off, from the same cone initialization and the same deterministic setting, is the isolated comparison. Ignored-cell objectness rises from mean 0.022 and max 0.042 to mean 0.928 and max 1.0. Decode emits 60 boxes in cone, jet-bridge, and connected-boarding-bridge. Corrected precision falls to 0.25 while recall stays 1.0, because the four cones are found and twelve other boxes remain outside quarantine. Positive-cell IoU stays near 0.750, so the prior is not what sets the cone localization. It is what keeps the quarantine regions from becoming detections. The coefficient-10 prior stays in place.

## 5. Baseline comparison

The retained baseline is one prediction slot, half-cell center offset, and global matching. This repetition assigns 50 of 51 eligible boxes on all three four-image runs. Coverage by image is 16/16, 5/5, 13/13, and 16/17. The missing box is tug-image index 10. It is still in the annotation file and still in the recall denominator.

Corrected four-image scores for the identical deterministic pair:

| Class | Ground truth | AP50 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Aircraft | 22 | 0.556 | 0.737 | 0.636 |
| Tug | 3 | 1.000 | 1.000 | 1.000 |
| Worker | 12 | 1.000 | 1.000 | 1.000 |
| Safety vest | 10 | 1.000 | 1.000 | 1.000 |
| Cone | 4 | 1.000 | 1.000 | 1.000 |
| All | 51 | 0.911 | 0.896 | 0.843 |

Counts are 43 true positives, 5 false positives, and 8 false negatives. Classification accuracy on positive cells is 1.0. Ignored-cell objectness mean/max is 0.0196/0.0269, and no ignored cell is above 0.05. The stochastic repetition is macro AP50 0.908, precision 0.875, recall 0.824, cell IoU 0.763, with the same five classes at the same pattern: aircraft AP50 0.541 and the other four classes at AP50 1.0 and recall 1.0.

This is not the earlier stochastic baseline that reported empty-ignore macro AP50 0.942 and aircraft AP50 0.710. That run did not reload these weights. On the present decode, empty-ignore and the corrected score are the same number, so the 0.911 result is not an artifact of deleting ignore handling. The two-slot branch from B.5 is unchanged and is not promoted: its 51/51 assignment came with lower detection quality.

Overlays, green verified boxes and red predictions, plus assignment overlays for the four-image runs:

- `backend/data/external/runs/sanity/evaluation-stability-cone-deterministic-a.jpg`
- `backend/data/external/runs/sanity/evaluation-stability-cone-deterministic-b.jpg`
- `backend/data/external/runs/sanity/evaluation-stability-cone-stochastic.jpg`
- `backend/data/external/runs/sanity/evaluation-stability-cone-deterministic-prior-0.jpg`
- `backend/data/external/runs/sanity/evaluation-stability-four-deterministic-a-{0,1,2,3}.jpg`
- `backend/data/external/runs/sanity/evaluation-stability-four-deterministic-b-{0,1,2,3}.jpg`
- `backend/data/external/runs/sanity/evaluation-stability-four-stochastic-{0,1,2,3}.jpg`

Each four-image overlay has a matching `*-assignment.jpg`.

## 6. Gate decisions

A. Evaluation correctness: PASS. Valid matches are resolved before quarantine suppression. Verified boxes stay in the recall denominator. Quarantine annotations stay out of it. The synthetic cases, the 101-point integral, and the torchvision IoU check pass. On the archived deterministic cone decode, the legacy scorer reproduces AP50 0.505 and the corrected scorer keeps the IoU-0.821 cone.

B. One-image learning reproducibility: FAIL. Forced-deterministic runs A and B match exactly, and their corrected AP50 of 0.752 clears 0.75, but positive-cell IoU is 0.749 and the archived bar is 0.75. The stochastic run from the same weights reaches AP50 1.0 and cell IoU 0.765 with a different loss trace. The 0.75 cell-IoU bar was not lowered, and the two trajectories are not one result.

C. Four-image learning: PASS. The corrected protocol repeats: deterministic traces match, and the stochastic run stays within 0.003 macro AP50. Tug, worker, safety-vest, and cone are AP50 1.0 and recall 1.0. Aircraft remains the weak class. Ignored cells stay below the decode threshold. These are training-set scores on four images.

D. Assignment capacity: FAIL. The retained baseline covers 50 of 51 eligible boxes. Aircraft 10 still has no slot. The two-slot branch is not treated as a solution.

E. Sixteen-image training: NO-GO. The evaluator is corrected, and the four-image baseline repeats, but the one-image cone bar does not reproduce across the deterministic and stochastic trajectories.
