# AirportVisionNet v0.5.1 — Results

Branch `research/v0.5.0-spatial`. Same development manifest, same 128-image sequence round-robin, same 1,439-image validation split, and same aircraft-only contract as v0.5.0. Input 640, batch 4, 960 steps, AdamW learning rate 1e-3, weight decay 1e-4, clip 1.0, flip probability 0.5, brightness and contrast ±0.15 with probability 0.8. Score 0.05, class-wise NMS 0.5, maximum 100 detections. Seed 4101 unless a row says otherwise. The spatial network stays at 4,709,724 parameters. The Medium control is the v0.5.0 aircraft-only run at 5,301,735 parameters, learning rate 1e-4, same images and same step budget. The test split was not opened. The 1,024-image run was not started.

## Official validation at score 0.05

| Run | AP50 | AP50–95 | Precision | Recall | FP / image | Center px | True positive | False positive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium control | 0.164 | 0.0574 | 0.578 | 0.254 | 0.320 | 31.4 | 632 | 461 |
| Spatial v0.5.0 | 0.112 | 0.0338 | 0.058 | 0.484 | 13.55 | 31.0 | 1,205 | 19,498 |
| B background mean | 0.118 | 0.0344 | 0.144 | 0.427 | 4.39 | 35.2 | 1,063 | 6,311 |
| D IoU class, seed 4101 | 0.153 | 0.0635 | 0.083 | 0.475 | 9.04 | 29.0 | 1,182 | 13,002 |
| D IoU class, seed 4102 | 0.121 | 0.0431 | 0.069 | 0.535 | 12.39 | 24.6 | 1,332 | 17,836 |
| C focal background | 0.135 | 0.0402 | 0.283 | 0.302 | 1.32 | 40.0 | 751 | 1,901 |

Ground truth is 2,490 aircraft. Small-object AP50 stays at about 0 on every spatial validation row, as it did for v0.5.0 (1.1e-5) and for Medium (0). None of these runs recovered small-aircraft detection.

B is the separate-mean background quality loss. It is the precision gain from giving verified background a zero quality target: false positives per image fall from 13.55 to 4.39, precision rises from 0.058 to 0.144, and recall stays at 0.427. AP50 moves from 0.112 to 0.118. Scoring that same checkpoint with class probability alone returns 13.8 false positives per image and precision 0.064, so the product is still doing the filtering. The blank product peak on B is 0.370, above the v0.5.0 peak of 0.110, because the class peak rose from 0.288 to 0.540 while the quality peak stayed near 0.70.

D adds a detached IoU class target on top of B and keeps the product at inference. Seed 4101 is the highest official AP50 of the spatial runs, 0.153, and its AP50–95 of 0.0635 is above the Medium control's 0.0574. Precision falls back to 0.083 and false positives rise to 9.04 per image. Seed 4102, identical settings, lands at official AP50 0.121. The mean of the two seeds is 0.137. The IoU class target does not reproducibly pass the Medium AP50 of 0.164.

C is B with the negative quality term replaced by focal loss normalized by the positive count. Official AP50 is 0.135. Precision at 0.05 is 0.283 and recall is 0.302, so this is the first spatial operating point near the stretch band of precision 0.30, with recall still above the Medium recall of 0.254. False positives fall to 1.32 per image. The median matched center moves to 40.0 px, and the mean matched IoU is 0.282. Every one of the 960 steps clipped.

## Training split, same checkpoints

| Run | AP50 | Precision | Recall | FP / image | Center px |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial v0.5.0 | 0.711 | 0.090 | 0.834 | 12.70 | 10.1 |
| B background mean | 0.811 | 0.249 | 0.881 | 4.00 | 7.79 |
| D seed 4101 | 0.648 | 0.135 | 0.855 | 8.29 | 10.9 |
| D seed 4102 | 0.476 | 0.102 | 0.813 | 10.83 | 16.3 |
| C focal background | 0.800 | 0.606 | 0.829 | 0.813 | 8.28 |

There are 193 training aircraft. C fits the training images with precision 0.606 and 0.81 false positives per image. Its official validation precision is 0.283 and its validation AP50 is 0.135. The training-to-validation AP gap remains large. The false-positive gap is much smaller than it was for v0.5.0, where training and validation were both about 13 false positives per image.

## Threshold-free precision-recall

These curves rank every post-NMS box, including scores below 0.05, with the same IoU-0.5 match-then-suppress rule and the same 101-point AP. They answer a different question from the table above. Medium's published 0.164 is the official 0.05-threshold AP. A threshold-free Medium curve was not computed.

| Run | Curve AP50 | Precision at recall 0.25 | Precision at recall 0.40 | Recall at precision 0.30 | Recall at precision 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.5.0 product | 0.116 | 0.186 | 0.104 | 0.111 | 0.032 |
| B background mean | 0.133 | 0.237 | 0.158 | 0.186 | 0.013 |
| D seed 4101 | 0.157 | 0.315 | 0.128 | 0.271 | 0.048 |
| C focal background | 0.191 | 0.295 | 0.236 | 0.198 | 0.076 |

C's ranked list is the first spatial curve whose AP50, 0.191, sits above the Medium official AP50 of 0.164. The gain over its own official AP50 of 0.135 means a substantial part of the ranking credit comes from boxes below 0.05. The official threshold was not moved. Precision at recall 0.40 is 0.236. The stretch point of precision 0.30 together with recall 0.40 is not on this curve.

C's 21-point interpolated precision, at recall 0.00, 0.05, …, 1.00, is:

`1.000, 0.676, 0.391, 0.348, 0.298, 0.295, 0.284, 0.267, 0.236, 0.190, 0.146, 0.103, 0.064, 0, 0, 0, 0, 0, 0, 0, 0`

The arrays for B and D are `grounded-confidence/background-quality/curves.json` and `grounded-confidence/iou-class/curves.json`. The frozen-checkpoint curves are in `forensic.json`.

## Image dependence

Peaks are the maximum over cells before top-K and NMS. Decoded counts use the official 0.05 product threshold. The first training image is 1280×720 with a 140 px letterbox pad on the top and bottom, and its single aircraft covers every 160 px window inside the content rectangle, so that image has no aircraft-free content crop. The content crop below is training index 1, a 160 px window at (480, 140) inside the content rectangle and disjoint from that image's aircraft. The rest of the canvas is 0.5.

| Probe | v0.5.0 | B | D seed 4101 | C |
| --- | ---: | ---: | ---: | ---: |
| Blank product peak | 0.110 | 0.370 | 0.167 | 0.011 |
| Blank class peak | 0.288 | 0.540 | 0.278 | 0.106 |
| Blank quality peak | 0.787 | 0.703 | 0.606 | 0.107 |
| Blank decoded boxes | — | 4 | 3 | 0 |
| Content-crop product peak | — | 0.302 | 0.060 | 0.214 |
| Content-crop decoded boxes | — | 3 | 1 | 4 |
| All-aircraft masked, decoded boxes | — | 7 | 13 | 1 |
| Original decoded boxes on that image | — | 5 | 8 | 1 |

C is the first of these checkpoints that emits nothing on a black image. The same checkpoint still emits 4 boxes on a real apron patch that contains no aircraft, with class peak 0.501 and quality peak 0.427. Flat input is suppressed. Textured background is not. Masking the aircraft on the first training image leaves C with 1 detection, the same count as the unmasked image, and a product peak of 0.226. The nearest prediction center on that image is 29.8 px from the aircraft center.

Flip and 16 px shift, nearest prediction center to the transformed ground truth, on that same first image: B 32.2 px flip and 39.7 px shift against an original nearest of 46.1 px; D 22.8 / 24.6 against 23.3; C 22.0 / 17.0 against 29.8. These are single-image distances, not a validation metric.

Two noise draws on B disagree, 0.065 and 0.215, because they are different `torch.rand` tensors. The blank zeros match across the two functions. C's recorded noise product peak is 0.054 on one draw and 0.029 on the other, with 2 cells above 0.05 on the higher draw.

## Overlays

Green is ground truth and red is the official decode. Each pair is the highest false-positive count and the highest true-positive count among the first 40 validation images.

| Checkpoint | False positives in the chosen frame | True positives in the chosen frame |
| --- | ---: | ---: |
| B | 12, index 16 | 1, index 18 |
| D seed 4101 | 9, index 16 | 1, index 0 |
| C | 3, index 1 | 0, index 0 |

C's official validation recall is 0.302 across all 1,439 images. Inside this 40-image prefix the best true-positive count is 0. The files are `docs/research/airportvisionnet-v0.5.1-overlays/`.

## Reading

Background quality was unsupervised, and the decoded quality score is the same for true positives and false positives. Giving verified background a zero target, with the positive and negative means kept separate, is what cuts the false-positive rate. Focal reweighting of that negative term is what drops the blank product under 0.05 and brings official precision to 0.283, at a recall of 0.302 and an official AP50 of 0.135. The ranked curve for that one seed reaches AP50 0.191 because boxes below the official threshold still carry true positives. A second seed of the IoU-class variant did not repeat its first-seed AP50. An aircraft-free apron crop still produces detections, so the remaining error is background texture rather than a constant score on empty input.

The 1,024-image experiment was not started. The official validation AP50 does not exceed the Medium control of 0.164 on any seed, and the one curve that does, C at 0.191, is a single seed counted below the official threshold. Capacity was not increased.

## Artifacts

| Path | Contents |
| --- | --- |
| `backend/data/external/runs/sanity/v2/grounded-confidence/forensic.json` | Frozen-checkpoint categories, histograms, Experiment A, blank components |
| `grounded-confidence/gradient-diagnostics.json` | Per-head and per-level gradients for the three losses |
| `grounded-confidence/background-quality/` | Experiment B checkpoint, metrics, scene probes, class-only rescore, curve |
| `grounded-confidence/iou-class/` | Experiment D seed 4101 |
| `grounded-confidence/iou-class-seed-4102/` | Experiment D seed 4102 |
| `grounded-confidence/focal-quality/` | Experiment C checkpoint, metrics, curve, content crop |
| `docs/research/airportvisionnet-v0.5.1-overlays/` | Six prediction overlays |
| `grounded-recovery/aircraft128/latest.pt` | Unmodified v0.5.0 checkpoint used as the audit source |

Reproduce from `backend` with the project virtualenv:

```
.\.venv\Scripts\python -m pytest tests/test_grounded.py
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.confidence
```

The runner writes a variant only when that variant's `metrics.json` is absent.
