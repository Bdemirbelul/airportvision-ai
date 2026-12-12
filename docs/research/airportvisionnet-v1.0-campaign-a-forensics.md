# AirportVisionNet v1.0 — Campaign A forensics

Campaign A finished its 10,000-update budget. This note reads the saved validation reports, `metrics.jsonl`, the training manifest, and the decoded predictions from update 10000. It does not resume training and it does not repeat neural inference.

The run that produced these files is recorded in `docs/research/airportvisionnet-v1.0-campaign-a-results.md`. Official AP uses 1,439 scored validation images, FP32, batch size 1, no confidence floor, and the vectorized 101-point evaluator.

## Learning curves

| Update | AP50 | AP50–95 | Precision at 50% recall | Small | Medium | Large | FP / image | Learning rate | Loss | Classification | Localization | Distribution | Grad norm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1000 | 0.00908 | 0.00184 | 0.0498 | 0.00108 | 0.00191 | 0.04291 | 3718 | 9.93e-05 | 1.161 | 0.0194 | 0.309 | 1.030 | 26.9 |
| 2000 | 0.00919 | 0.00203 | 0.0293 | 0.00137 | 0.00246 | 0.06774 | 3669 | 9.40e-05 | 0.950 | 0.0129 | 0.254 | 0.838 | 10.2 |
| 3000 | 0.01991 | 0.00697 | 0.1846 | 0.00222 | 0.01435 | 0.07339 | 3629 | 8.40e-05 | 0.910 | 0.0145 | 0.240 | 0.812 | 8.8 |
| 4000 | 0.02176 | 0.00569 | 0.2925 | 0.00132 | 0.00362 | 0.10042 | 3579 | 7.04e-05 | 0.879 | 0.0107 | 0.222 | 0.839 | 9.3 |
| 5000 | 0.03098 | 0.00962 | 0.2517 | 0.00406 | 0.00721 | 0.04593 | 3963 | 5.46e-05 | 0.755 | 0.0072 | 0.192 | 0.719 | 13.5 |
| 6000 | 0.03405 | 0.01081 | 0.2453 | 0.00483 | 0.01361 | 0.07851 | 3864 | 3.84e-05 | 0.696 | 0.0056 | 0.170 | 0.694 | 7.9 |
| 7000 | 0.03820 | 0.01310 | 0.2294 | 0.00761 | 0.02133 | 0.14426 | 3981 | 2.34e-05 | 0.514 | 0.0033 | 0.094 | 0.636 | 7.8 |
| 8000 | 0.03894 | 0.01260 | 0.2932 | 0.01041 | 0.02257 | 0.22698 | 4000 | 1.14e-05 | 0.600 | 0.0060 | 0.131 | 0.656 | 10.3 |
| 9000 | 0.03847 | 0.01162 | 0.2943 | 0.00974 | 0.01785 | 0.24006 | 4139 | 3.69e-06 | 0.602 | 0.0038 | 0.138 | 0.640 | 8.5 |
| 10000 | 0.03868 | 0.01197 | 0.2882 | 0.01050 | 0.02248 | 0.23499 | 4060 | 1.00e-06 | 0.507 | 0.0035 | 0.096 | 0.619 | 11.9 |

Loss, learning rate, and gradient norm are the logged values at that optimizer update. The loss columns at updates 1000 through 10000 match `metrics.jsonl`. Gradient norms stayed finite. The file contains 10,000 applied updates and zero non-finite rows.

Per-source AP50:

| Update | airport-ground-operations | diploma-2 | aircraft-turnaround |
| --- | ---: | ---: | ---: |
| 1000 | 0.00348 | 0.02099 | 0.01562 |
| 4000 | 0.00782 | 0.04402 | 0.02670 |
| 7000 | 0.01677 | 0.08417 | 0.04501 |
| 8000 | 0.01595 | 0.13847 | 0.05203 |
| 10000 | 0.01765 | 0.14372 | 0.05307 |

Best official AP50 is update 8000 at 0.038944. Best AP50–95 is update 7000 at 0.013097. Large-object AP50 peaks at update 9000 (0.24006). After update 8000, AP50 stays inside 0.0385–0.0389 while the learning rate falls from 1.14e-05 to 1.00e-06 and training loss continues from about 0.60 down to 0.507.

## Per-class AP50

| Class | 1000 | 3000 | 6000 | 7000 | 8000 | 10000 | Reading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| aircraft | 0.1020 | 0.1831 | 0.3062 | 0.3059 | 0.3420 | 0.3312 | Rose after a dip at update 2000 (0.0576). Best at 8000. |
| tug | 0.0005 | 0.0005 | 0.0008 | 0.0008 | 0.0008 | 0.0008 | Stayed near zero. |
| connected-boarding-bridge | 0.0005 | 0.0009 | 0.0010 | 0.0009 | 0.0010 | 0.0009 | Stayed near zero. |
| cargo-loading-equipment | 0.0002 | 0.0009 | 0.0064 | 0.0043 | 0.0030 | 0.0042 | Small, unstable gain. |
| connected-catering-truck | 0.0002 | 0.0017 | 0.0043 | 0.0048 | 0.0070 | 0.0109 | Rose at every checkpoint. |
| connected-pushback-tug | 0.0013 | 0.0015 | 0.0055 | 0.0082 | 0.0071 | 0.0087 | Small gain. |
| worker | 0.0048 | 0.0230 | 0.0801 | 0.0771 | 0.0661 | 0.0592 | Peaked at update 6000, then declined. |
| safety-vest | 0.0375 | 0.0374 | 0.0915 | 0.1345 | 0.1133 | 0.1107 | Peaked at update 7000, then eased. |
| cone | 0.0002 | 0.0003 | 0.0006 | 0.0004 | 0.0005 | 0.0005 | Stayed near zero. |
| baggage-truck | 0.0008 | 0.0566 | 0.0484 | 0.0397 | 0.0474 | 0.0343 | Unstable. The update-3000 spike did not hold. |
| catering-truck | 0.0028 | 0.0024 | 0.0026 | 0.0025 | 0.0019 | 0.0021 | Ended below update 1000. |
| fuel-truck | 0.0016 | 0.0275 | 0.0142 | 0.0107 | 0.0187 | 0.0206 | Net gain, with a spike at 3000. |
| ground-power-unit | 0.0000 | 0.0035 | 0.0045 | 0.0282 | 0.0253 | 0.0291 | Late gain. Update 4000 and 6000 fell back near zero. |
| jet-bridge | 0.0096 | 0.0114 | 0.0096 | 0.0161 | 0.0185 | 0.0197 | Slow gain. |
| ramp-loader | 0.0001 | 0.0004 | 0.0005 | 0.0005 | 0.0006 | 0.0006 | Stayed near zero. |
| rolling-stairway | 0.0003 | 0.0008 | 0.0179 | 0.0416 | 0.0229 | 0.0238 | Peaked at 7000. |
| stairway | 0.0009 | 0.0065 | 0.0178 | 0.0061 | 0.0134 | 0.0092 | Unstable. |
| tank-hose | 0.0000 | 0.0001 | 0.0012 | 0.0052 | 0.0114 | 0.0296 | Late gain. |

Classes that moved and then held a higher level: aircraft, safety-vest, worker, connected-catering-truck, fuel-truck, tank-hose, baggage-truck, rolling-stairway. Classes that remained near zero for the whole budget: tug, connected-boarding-bridge, cone, ramp-loader, catering-truck. Catering-truck is the only class whose update-10000 AP50 is below its update-1000 value, and both values are about 0.002. No class that reached a useful AP50 collapsed back to zero. Worker and safety-vest gave back part of their peak after updates 6000 and 7000.

## When the curves moved

Localization loss fell from 0.309 at update 1000 to 0.096 at update 10000. The visible detection gain starts at update 3000, when AP50 doubles and large-object AP50 is already 0.073. The large-object jump from 0.079 at update 6000 to 0.227 at update 8000 is the clearest localization gain. Distribution focal loss remains the largest term at the end (0.619). It declined, and it did not reach the floor.

Classification loss crossed below 0.01 at update 560, while the learning rate was still at the top of warmup (1.0e-04) and before any validation checkpoint. At update 1000, classification loss is 0.019 and AP50 is 0.009. By update 6000 classification loss is 0.0056 and it stays near that level through update 10000, while AP50 is still moving until update 8000. The small classification number is not the point at which classification finished learning.

The AP50 plateau begins once the cosine schedule passes about 1e-05. Update 7000 is the best AP50–95, at learning rate 2.34e-05. Update 8000 is the best AP50, at 1.14e-05. Updates 9000 and 10000, at 3.69e-06 and 1.00e-06, do not improve either metric. That is the schedule reaching the region where this objective stopped moving ranked AP. It is not evidence that 1e-06 is a useful continued-learning rate.

## Underfit, with a late plateau

Training loss decreased through update 10000. Validation AP50 did not. That pair does not by itself mean the model memorized the training set. There is no training-split AP, so a train-versus-validation gap was not measured.

The absolute result is still an underfit detector. AP50 is 0.039. Eleven of eighteen classes are below 0.03 at update 10000. Small-object AP50 is 0.0105. False positives per image stay near 4,000 for the whole campaign.

One narrower signal appears late. Sensitivity AP50, which drops the 18 flagged validation images, is 0.00914 at update 1000 against a primary of 0.00908. At update 10000 the primary is 0.03868 and the sensitivity is 0.03309. Part of the late primary score sits on those 18 images. The rest of the gain, from 0.009 to 0.033 on the unflagged images, is not explained by them.

Assignment statistics were not present in `metrics.jsonl`. The trainer discarded the assignment report. Campaign A therefore has no measured count of positive cells, unmatched objects, or fallback cells. The geometry below is computed from the manifest and the letterbox, not from a training log.

## Training manifest

The training split has 6,835 images. Detection supervision is `available` on 6,825 and missing on 10. There are no `verified-empty` images. A verified negative for a class is an image whose source supervises that class and whose boxes do not contain it. An unknown image is either missing detection supervision or comes from a source that does not supervise that class. Those unknown images do not contribute a negative term.

| Source | Train images |
| --- | ---: |
| airport-ground-operations | 6,370 |
| aircraft-turnaround | 339 |
| diploma-2 | 126 |

`camera_id` is absent on every training row. `sequence_id` is present on every training row, across 66 sequences. No camera distribution can be calculated.

Source vocabulary:

| Source | Supervised classes |
| --- | --- |
| airport-ground-operations | aircraft, tug, worker, safety-vest, cone |
| diploma-2 | aircraft, tug, baggage-truck, catering-truck, fuel-truck, ground-power-unit, jet-bridge, ramp-loader, rolling-stairway, stairway, tank-hose |
| aircraft-turnaround | aircraft, connected-boarding-bridge, cargo-loading-equipment, connected-catering-truck, connected-pushback-tug |

Aircraft is not merely the most frequent box. It is supervised by every source, and 6,803 training images contain at least one aircraft. Only 22 images are verified aircraft negatives. Worker has 15,432 boxes and safety-vest has 10,207, almost all on airport-ground-operations. Diploma-2 classes have between 4 and 66 boxes.

| Class | Objects | Positive images | Verified negatives | Unknown | Negatives per positive image | 640 small / medium / large | Median 640 area | Stride-4 cells, mean | Zero interior cells |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| aircraft | 16,938 | 6,803 | 22 | 10 | 0.003 | 7,386 / 2,455 / 7,097 | 2,255 | 3,718 | 2,428 |
| tug | 700 | 202 | 6,284 | 349 | 31.1 | 418 / 261 / 21 | 683 | 330 | 89 |
| connected-boarding-bridge | 242 | 196 | 143 | 6,496 | 0.73 | 58 / 184 / 0 | 2,375 | 164 | 0 |
| cargo-loading-equipment | 174 | 140 | 199 | 6,496 | 1.42 | 44 / 119 / 11 | 1,960 | 213 | 0 |
| connected-catering-truck | 93 | 79 | 260 | 6,496 | 3.29 | 6 / 72 / 15 | 3,696 | 342 | 0 |
| connected-pushback-tug | 179 | 163 | 176 | 6,496 | 1.08 | 78 / 96 / 5 | 1,292 | 170 | 0 |
| worker | 15,432 | 5,837 | 533 | 465 | 0.091 | 11,203 / 4,229 / 0 | 591 | 51.3 | 134 |
| safety-vest | 10,207 | 4,389 | 1,981 | 465 | 0.45 | 10,170 / 37 / 0 | 231 | 17.6 | 14 |
| cone | 3,394 | 1,283 | 5,087 | 465 | 3.96 | 3,394 / 0 / 0 | 119 | 7.89 | 28 |
| baggage-truck | 14 | 14 | 102 | 6,719 | 7.29 | 0 / 14 / 0 | 2,422 | 200 | 0 |
| catering-truck | 21 | 21 | 95 | 6,719 | 4.52 | 0 / 3 / 18 | 59,613 | 4,731 | 0 |
| fuel-truck | 66 | 66 | 50 | 6,719 | 0.76 | 0 / 24 / 42 | 13,125 | 2,346 | 0 |
| ground-power-unit | 19 | 19 | 97 | 6,719 | 5.11 | 12 / 7 / 0 | 270 | 53.5 | 0 |
| jet-bridge | 29 | 28 | 88 | 6,719 | 3.14 | 0 / 7 / 22 | 15,953 | 1,172 | 0 |
| ramp-loader | 4 | 4 | 112 | 6,719 | 28.0 | 0 / 1 / 3 | 41,048 | 2,062 | 0 |
| rolling-stairway | 33 | 33 | 83 | 6,719 | 2.52 | 0 / 17 / 16 | 7,985 | 789 | 0 |
| stairway | 13 | 10 | 106 | 6,719 | 10.6 | 0 / 6 / 7 | 10,294 | 759 | 0 |
| tank-hose | 36 | 33 | 83 | 6,719 | 2.52 | 22 / 14 / 0 | 253 | 69.6 | 0 |

Areas and cell counts are on the 640 letterbox. Small means area below 32 squared, medium below 96 squared, and large the remainder. An interior cell is a stride-4 cell center that falls inside the letterboxed box. The assignment still keeps at most 8 cells per object, so a large aircraft does not become thousands of positives. The cell count says whether a positive location exists.

## What the counts explain

Aircraft receives more reliable positive supervision than any other class: every source labels it, and almost every training image contains one. It does not receive reliable negative supervision. Twenty-two verified-negative images cannot teach the aircraft class that an apron is empty.

Cone is the opposite case. It has 3,394 objects, all small, a median letterboxed area of 119 pixels, and on average 7.9 stride-4 interior cells. Only 28 cones have no interior cell. It also has 5,087 verified-negative images. Its AP50 stayed at about 0.0005. The failure is not a missing label and it is not an empty assignment. The same pattern holds for tug: 700 objects, hundreds of interior cells on average, 6,284 verified negatives, and AP50 of 0.0008.

Diploma-2 equipment is rare and is unsupervised on the other 6,719 training images. Ramp-loader has 4 boxes. Those classes cannot be expected to reach aircraft AP50 inside a uniform shuffle of 6,835 images. Their unknown images are not background. Treating them as background would invent supervision the manifest does not have.

Worker and safety-vest are frequent and small. Worker has 11,203 small boxes and a mean of 51 interior cells. Safety-vest has 10,170 small boxes and a mean of 17.6 cells. Both learned, and both gave back part of that gain after their peaks. Small-object AP50 moving from 0.00108 to 0.01050 is mostly these classes plus the small aircraft, not a general small-object solution. Cone did not participate.

## Assignment geometry

The stride-4 map is the level whose nominal range is 0 to 64 pixels. At 640, cone, worker, and safety-vest already land on that map. Increasing the positive-cell budget would add cells for objects that already have candidates. It would not create a cell for the 2,428 aircraft and 134 workers whose box contains no stride-4 center. Those objects already have the half-cell fallback when the center is on the canvas and the sides fit `reg_max`.

A 640 letterbox is still a limit. Median cone area is 119 pixels, about an 11-pixel side. Several stride-4 cells fit, but the box is a few pixels across. Raising the canvas to 960 multiplies linear size by 1.5 where the source aspect allows it. That configuration is prepared as Campaign B3. It is not required to explain the cone failure, because the cells are already there.

No training log records task-aligned assignment scores. The code computes them only when decoded predictions are passed into `assign_image`. Campaign A did that during the loss, then discarded the report. Future runs write placed, unmatched, fallback, and collision counts into `metrics.jsonl`.

## Saved predictions at update 10000

The census reuses `predictions-10000.pt`. It does not decode images again. Matching is greedy at IoU 0.50 inside each class. An unmatched box whose center lies strictly inside an ignore region is dropped. Ranked AP is unchanged. The false-positive total, 5,841,954 on 1,439 images, is 4,059.73 per image, the same value as the official report.

True positives: 4,831, or 3.36 per image. False positives: 5,841,954.

Score of matched true positives:

| Score | True positives |
| --- | ---: |
| 0.00–0.05 | 0 |
| 0.05–0.25 | 447 |
| 0.25–0.50 | 1,096 |
| 0.50–0.75 | 1,223 |
| 0.75–1.01 | 2,065 |

Score of false positives:

| Score | False positives | Per image |
| --- | ---: | ---: |
| 0.00–0.05 | 388,874 | 270.2 |
| 0.05–0.25 | 2,603,312 | 1,809.1 |
| 0.25–0.50 | 2,208,117 | 1,534.5 |
| 0.50–0.75 | 574,361 | 399.1 |
| 0.75–1.01 | 67,290 | 46.8 |

The boxes that are actually correct are usually confident: 2,065 of 4,831 true positives score at least 0.75, and none score below 0.05. The false positives are not only low-score debris. 641,651 of them score at least 0.50, which is 445.9 per image and matches the operational count at that gate. A threshold can hide the tail. It does not create the missing true positives.

Same-class IoU of the true positives is loose. 4,291 of 4,831 matched boxes fall in 0.50–0.75. Only 473 fall in 0.75–0.90, and 67 fall above 0.90. That is why AP50–95 stays near one third of AP50. The match clears 0.50 and then misses the stricter thresholds.

Same-class IoU of the false positives is low. 5,721,932 of 5,841,954 have a maximum same-class overlap below 0.10. These are not near-miss localizations of the right class. 3,072 unmatched boxes still overlap a same-class ground-truth box at 0.50 or more; those are extra detections of an object that was already matched.

Per-class counts on the 1,439 scored images:

| Class | True positives | False positives | False positives / image |
| --- | ---: | ---: | ---: |
| aircraft | 1,996 | 280,935 | 195.2 |
| fuel-truck | 251 | 268,107 | 186.3 |
| stairway | 248 | 293,586 | 204.0 |
| worker | 397 | 389,839 | 270.9 |
| safety-vest | 326 | 366,427 | 254.6 |
| tug | 194 | 290,786 | 202.1 |
| rolling-stairway | 193 | 301,462 | 209.5 |
| connected-pushback-tug | 171 | 345,312 | 240.0 |
| ramp-loader | 155 | 292,674 | 203.4 |
| connected-boarding-bridge | 144 | 394,966 | 274.5 |
| jet-bridge | 140 | 289,562 | 201.2 |
| catering-truck | 128 | 265,358 | 184.4 |
| baggage-truck | 124 | 330,518 | 229.7 |
| cone | 108 | 369,288 | 256.6 |
| cargo-loading-equipment | 95 | 318,176 | 221.1 |
| connected-catering-truck | 89 | 303,052 | 210.6 |
| ground-power-unit | 43 | 363,865 | 252.9 |
| tank-hose | 29 | 378,041 | 262.7 |

Every class emits on the order of 200 false positives per image. That is the evaluation decoder keeping up to 300 candidates per class, not a class that learned to be silent. Aircraft is the only class with thousands of true positives. Cone has 108 true positives against 369,288 false positives, which is why an AP50 near 0.0005 can coexist with a large object count.

Cross-class overlap at IoU 0.50, among unmatched predictions, is dominated by other labels sitting on aircraft ground truth. The largest counts are tug 3,595, connected-catering-truck 3,542, connected-pushback-tug 3,540, catering-truck 3,495, and ramp-loader 3,486. Among the 64 highest predictions at score 0.25 or above, different-class boxes overlap at IoU 0.50 in 236,567 pairs, and every scored image has at least one such pair. Class-aware NMS does not remove them. The census does not change that rule.
