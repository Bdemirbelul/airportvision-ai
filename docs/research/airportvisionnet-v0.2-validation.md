# AirportVisionNet v0.2 validation

Research result for the query detector in `app.research.airportvisionnet.v2`. The model is not production-ready. v0.1 checkpoints and the archived experiment records were not overwritten. No 16-image run and no full-dataset run were started.

The scorer is `summarize_detections` with `match-then-suppress`, IoU 0.50, and score threshold 0.05. That is the same research protocol as the v0.1 reports. It is not complete-scene average precision, and a v0.2 score is not an incremental result on the v0.1 grid detector. The v0.1 four-image reference on `exp_clamp`, seed 4101, was macro AP50 0.911. That number is cited only to keep the protocol identifiable.

Raw traces are in `docs/research/airportvisionnet-v0.2-runs.json`. Checkpoints are under `backend/data/external/runs/sanity/v2/`.

## Tests

`tests/test_airportvisionnet_v2.py` passed, 9 tests, on CPU with the CUDA test included:

- Forward shapes at 64, 96, and 128, and rejection of a side that is not a multiple of 32.
- Sigmoid width near 0.01 has a nonzero derivative. A pixel box round-trips through normalized cxcywh.
- Hungarian matches brute-force optima for the checked matrices. Equal costs select the earlier query. The same cost returns the same assignment.
- 64 queries assign all 40 ground-truth indexes exactly once. Three queries against five boxes raise `QueryCapacityError`.
- Empty ground truth, two overlapping boxes, and 40 dense boxes all return a matched count equal to the eligible count.
- An ignore-centered query gets no gradient. An unsupervised class logit gets no gradient. A query outside the ignore region does receive the no-object gradient.
- Every gradient used by the backward is finite, a checkpoint reloads equal weights, a bare tensor dict is refused, and a query-count mismatch is refused.
- CUDA forward and backward stay finite, and the stride-8 feature is on device.

The v0.1 class still builds a grid detector. These tests do not train.

## Training setup

One configuration, not a search: AdamW at \(10^{-4}\), weight decay \(10^{-4}\), clip 1.0, 300 steps, seeds 4101, 4102, and 4103. The cone image is batch 1. The four images are one batch of 4. Input is 320 px, the same letterbox as the earlier research. CUDA autocast covers the forward. The loss and the matcher run in fp32. Initialization is the v0.2 seed, not a v0.1 checkpoint.

The one-image sample supervises cone only. The four images are the existing ground-operations representatives: cone anchor, large aircraft, workers and vests, tug. Eligible boxes are 4 on the cone image and 51 across the four images. The query budget is 64, and every training step reported a matched count equal to the eligible count.

## One image

Gates fixed before the run: coverage 1, decoded classes only cone, at most 8 decoded boxes, AP50 at least 0.75, precision and recall at 0.50 at least 0.75, on all three seeds.

| Seed | Loss start | Loss end | AP50 | Precision | Recall | TP | FP | FN | Boxes | Classes | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 4101 | 10.374 | 1.497 | 0.150 | 0.097 | 0.750 | 3 | 28 | 1 | 32 | cone | 4/4 |
| 4102 | 11.914 | 1.778 | 0.053 | 0.105 | 0.500 | 2 | 17 | 2 | 33 | cone | 4/4 |
| 4103 | 11.551 | 2.180 | 0.000 | 0.000 | 0.000 | 0 | 31 | 4 | 32 | cone | 4/4 |

Small-object AP50 equals the cone AP50 on this image, because the four cones are small: 0.150, 0.053, and 0.000. Mean matched IoU, with a miss counted as 0, is 0.529, 0.332, and 0.154.

Nonfinite steps: 0. Training peak memory: 64.4 MiB on every seed.

Matched training boxes are not pinned to one width. Seed 4101 widths are four distinct values from 3.48 px to 4.61 px, and the shortest side is 3.48 px. Seeds 4102 and 4103 likewise have four distinct widths, with shortest sides 3.75 px and 3.42 px. There is no `exp(-4)` floor in this box head. The localization is still not a detection: dozens of extra cone boxes clear 0.05 after class-wise NMS at 0.5.

Seed 4101 is the only seed whose recall meets 0.75. No seed meets the precision, AP50, or box-count bars. One-image result: **FAIL**.

## Four images

Gates fixed before the run: every eligible box assigned, macro AP50 at least 0.75, and aircraft, tug, worker, safety-vest, and cone each at least 0.50 AP50 where that class is present. A decoded class outside the supervised set is an unsupported-class failure.

Assignment is 51/51 on every seed. Nonfinite steps: 0. Training peak memory: 140 MiB.

| Seed | Loss start | Loss end | Macro AP50 | Precision | Recall | TP | FP | FN | Boxes | Small AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 10.639 | 2.319 | 0.047 | 0.044 | 0.157 | 8 | 173 | 43 | 200 | 0.006 |
| 4102 | 11.473 | 2.526 | 0.106 | 0.035 | 0.137 | 7 | 191 | 44 | 219 | 0.002 |
| 4103 | 10.982 | 2.329 | 0.053 | 0.056 | 0.216 | 11 | 187 | 40 | 216 | 0.036 |

Per-class AP50, then true positives / false positives / false negatives:

| Class | GT | 4101 | 4102 | 4103 |
| --- | ---: | --- | --- | --- |
| aircraft | 22 | 0.221 (6/45/16) | 0.193 (6/78/16) | 0.096 (7/48/15) |
| tug | 3 | 0.000 (0/9/3) | 0.337 (1/4/2) | 0.000 (0/9/3) |
| worker | 12 | 0.015 (2/56/10) | 0.000 (0/45/12) | 0.168 (4/85/8) |
| safety-vest | 10 | 0.000 (0/33/10) | 0.000 (0/59/10) | 0.000 (0/43/10) |
| cone | 4 | 0.000 (0/8/4) | 0.000 (0/4/4) | 0.000 (0/1/4) |

No focus class reaches 0.50 AP50. Safety-vest and cone have no true positive on any seed. Mean matched IoU is 0.242, 0.186, and 0.257.

Decoded classes outside the supervised set:

| Seed | Unsupported detections |
| --- | --- |
| 4101 | connected-boarding-bridge 16, connected-catering-truck 1, rolling-stairway 5 |
| 4102 | jet-bridge 1 |
| 4103 | tank-hose 1 |

Those classes are masked out of the training softmax, so their logits receive no classification gradient and stay near the initial foreground bias of −2. Inference still takes a softmax over all 19 logits. A frozen logit can outrank a supervised logit that training has pushed down. The counts are small next to the 173–191 false positives on supervised classes. Removing them would not move macro AP50 to 0.75.

Matched box widths across the 51 objects are 51 distinct values on every seed. The shortest matched side is 6.91 px, 7.81 px, and 7.53 px. The widest matched box is about 222–225 px, in the same range as the largest ground-truth side on these images. The head is not collapsed onto one size.

Four-image result: **FAIL**.

## Multi-seed stability

All six runs finish 300 steps with finite gradients. Assignment coverage is 1.0 in every final evaluation. The loss falls from about 10–12 to about 1.5–2.5 and still moves by several tenths of a point late in training.

The detection scores do not agree across seeds. On the cone image, recall is 0.75, 0.50, and 0.00. On the four images, macro AP50 is 0.047, 0.106, and 0.053, and the best focus-class AP50 in the whole table is tug at 0.337 on seed 4102 only. The repeated outcome is a large set of low-quality boxes, not memorization of the labeled objects.

## Latency and memory

Eval-mode profile, batch 1, RTX 5070 Ti Laptop, 822,407 parameters:

| Input | Mean of 10 forwards | Peak allocated |
| --- | ---: | ---: |
| 320 px | 34.5 ms | 46.0 MiB |
| 640 px | 33.5 ms | 69.2 MiB |

## Decisions

| Gate | Decision | Why |
| --- | --- | --- |
| Architecture | PASS | Shapes, unique complete Hungarian assignments, an explicit capacity error, finite gradients, partial-label masking, and versioned checkpoint refusal all passed. |
| One-image | FAIL | Coverage is complete and the only decoded class is cone, but AP50, precision, and the box count miss the gates on every seed. Recall misses on two seeds. |
| Four-image | FAIL | Coverage is 51/51, and macro AP50 stays near 0.05–0.11. No focus class holds 0.50 AP50 across the seeds. Each seed emits at least one unsupported class. |
| 16-image | NO-GO | Not started. The one-image gate and the four-image gate both failed. |
| Full dataset | Not started | The prerequisite gates are not met. |
| Production | Not ready | This is a research checkpoint from 300 steps on at most four images. |

The configuration was not retuned after these measurements. A second learning rate, a longer run, or a different no-object weight would be a new experiment, and this validation does not contain one.
