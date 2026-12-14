# AirportVisionNet v1.2 — Ranking and gradient audit

Audit date: 2026-12-14. Sources are the published source-space tables, `docs/research/airportvisionnet-ranking-diagnostic.json`, the loss implementation, and bounded synthetic checks. No validation loop was run. Scalar training losses were not treated as gradients.

## The gap

Large update 8,000, source-space at 640, from `airportvisionnet-v1.1-phase6-consolidated-training-results.md`:

| Quantity | Large update 8,000 | B1 |
| --- | ---: | ---: |
| AP50 | 0.019735836292842947 | 0.045923793407148646 |
| AP50–95 | 0.00551444847825007 | 0.015584799087996759 |
| Aircraft AP50 | 0.14226837512578488 | 0.3321192345220738 |
| Worker AP50 | 0.015473559383339042 | 0.099901 |
| Safety-vest AP50 | 0.05153004834526339 | 0.138900 |
| Cone AP50 | 0.0024354614528380504 | 0.000240 |
| Small-object AP50 | 0.013658938236841547 | 0.04415067771449237 |
| Pre-topk recall | 0.886633 | 0.897660 |
| Post-topk recall | 0.691635 | 0.747041 |
| Post-NMS recall | 0.590371 | 0.654519 |
| False positives per image at score 0.50 | 479.3015983321751 | 16.07991660875608 |
| Pooled precision at recall 0.50 | 0.002671817712757319 | 0.0027783174664853315 |

Worker and safety-vest B1 figures in the class table are the published three-to-six-digit source-space values. Aircraft, cone, and the overall metrics above use the full recorded floats. Pre-topk, post-topk, and post-NMS recalls are the full values behind the phase-6 table's four-digit display (0.8866 / 0.6916 / 0.5904 and 0.8977 / 0.7470 / 0.6545).

Aircraft post-NMS recall is 0.7618 for Large and 0.8076 for B1. The boxes often overlap the aircraft. The ranked precision does not. Cone pre-topk is the opposite problem: 0.5778546712802768 versus 0.6678200692041523, so fewer cones have a same-class candidate before selection, while cone AP50 is higher than B1 and still near zero.

Pooled precision at recall 0.50 is essentially the same low number. A lower confidence threshold would not, by itself, be a detection improvement.

## Cached score distributions

`airportvisionnet-ranking-diagnostic.json` scores the decoded boxes already written for the source-space evaluation. AUROC, AUPRC, Brier, and ECE use best same-class IoU at least 0.50 before greedy suppression. Ranks use greedy matching. Eligible images: 1,439. Objects: 7,436.

| | B1 | Large update 8,000 |
| --- | ---: | ---: |
| Predictions per image | 4242.015983321751 | 3309.687977762335 |
| Fraction of boxes at score ≥ 0.50 | 0.004220649736797156 | 0.15087710894572212 |
| True-positive score mean | 0.19665626631216537 | 0.40261501532045396 |
| False-positive score mean | 0.1014322610114523 | 0.2558636035895812 |
| False-positive score p99 | 0.4084256887435913 | 0.8024770081043243 |
| Score–IoU Pearson | 0.2026464496165992 | 0.141674800524105 |
| AUROC | 0.6866139322463115 | 0.6666349610099714 |
| AUPRC | 0.08691002059016888 | 0.059723462502599946 |
| Brier | 0.029852433362705957 | 0.11412283941140144 |
| ECE, 10 bins | 0.08483750525534484 | 0.23708014956962112 |
| Objects whose best box is rank 1 | 0.10704679935449166 | 0.03698224852071006 |

Aircraft on the same file:

| | B1 | Large update 8,000 |
| --- | ---: | ---: |
| Same-class IoU ≥ 0.50 | 2,008 / 2,490 | 1,893 / 2,490 |
| True-positive score mean | 0.4069430759500073 | 0.7340194853570532 |
| False-positive score mean | 0.1343451921094735 | 0.44816808171507394 |
| Pearson | 0.2902757779045605 | 0.173683022172045 |
| AUROC | 0.8471474825794811 | 0.8656856224049592 |
| AUPRC | 0.28952435313944075 | 0.14916588036546988 |
| ECE | 0.1254874634538077 | 0.43764164500939773 |
| Best box is rank 1 | 0.3526104417670683 | 0.12449799196787148 |

Worker, safety vest, and cone keep the same shape. Large's matched scores sit higher, and the unmatched scores sit higher by more in the tail. Worker rank-1 fraction is 0.07759699624530664 for B1 and 0.07133917396745933 for Large. Safety vest is 0.11367673179396093 and 0.10124333925399645. Cone rank-1 fraction is 0 on both. Cone Pearson rises from 0.0312987708240153 to 0.1472056733105541, and cone still has 109 of 289 objects with a same-class box at IoU 0.50 against B1's 74. That is the one cached class in this file whose score–IoU association and hit count both move toward the objects, consistent with the small cone AP50 gain. It does not offset the aircraft ranking loss.

## Confirmed

- Candidate availability is not the main overall gap. Pre-topk recall is 0.886633 against 0.897660.
- High-score background is the operational form of the AP50 gap. At score 0.50, Large emits 479.3015983321751 false positives per image and B1 emits 16.07991660875608.
- Large's score is a weaker ranker of IoU. Overall Pearson, AUPRC, Brier, ECE, and the rank-1 fraction all move in that direction. Aircraft AUROC is slightly higher and aircraft AUPRC is much lower, which matches a score that still orders some aircraft above background and also assigns high scores to a large unmatched set.
- `quality_focal` averages the negative term over every supervised background cell. Easy cells dominate that mean. The logged classification loss at update 8,000 is 0.005848. That scalar is compatible with a diluted negative term. It is not a measurement of the gradient on the high-score cells.
- A constant positive class weight cancels in a single-class loss, including its classification gradient. Two classes in one loss keep a relative weight. Both were reproduced on a 64×64 fixture with localization, DFL, and offset losses set to zero so the gradient was the classification term. See `test_single_class_weight_cancels_and_a_mixed_batch_keeps_the_relative_weight`.
- The balanced sampler's historical extra exposure is 35 image slots. Most of any class-balance effect has to come from the loss weights, and those weights cancel on single-class images.
- The per-class miner runs inside each feature level. The ratio 3 is not a single budget for the whole image.

## Not confirmed

- That turning the miner on will raise source-space AP50. B1 used it and has the better high-score tail, and B1 also had a different initialization, profile, learning rate, and 10,000 prior updates. The cached distributions motivate the recovery. They do not isolate the miner.
- Historical per-class gradient norms. The v1.1 log recorded tower L1 when the trainer wrote it, and this audit did not recompute gradients from saved activations. Positive-versus-negative gradient ratios for the real Large run are **unavailable**.
- Mean positive IoU and regression saturation for update 8,000. Those tensors were computed and dropped before the log. The values are **unavailable**. The recovery log will record them. This package did not invent them.
- That the preferred-level bonus of 1.0 explains the cone pre-topk drop or the aircraft AP drop. It is an unablated assignment difference at 640.
- A cross-class confusion matrix. The ranking file does not contain one. `prediction_census` can build one from saved decoded boxes, and this package did not rescan the prediction cache.

## What was not changed

The classifier, the quality-focal formula, the weight denominator, the per-level miner, and the preferred-level bonus stay as implemented. A denominator that applied inverse-sqrt weights without cancelling them on a single-class image would be a new objective. It is recorded here and left out of `v12-large-b1-learning-recovery`.
