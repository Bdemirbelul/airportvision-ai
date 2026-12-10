# AirportVisionNet v0.5.1 — Confidence Recovery

The spatial detector from v0.5.0 is unchanged in capacity and topology. This pass measures why its decoded boxes are mostly false positives, then trains the same 4,709,724-parameter network with a supervised quality target on verified background. Production YOLO, the library forward, the v0.5.0 checkpoints, and the development partitions were left in place. The test split was not opened.

## Frozen model

`SpatialDetector` in `backend/app/research/airportvisionnet/v2/grounded.py` keeps the residual encoder, bidirectional fusion, strides 4/8/16/32, the half-cell anchor, and the ltrb box head. Parameter count remains 4,709,724. Inference still decodes class probability times quality probability, keeps the top 100 cells per level, applies class-wise NMS at IoU 0.5, and caps 100 detections. The official score threshold remains 0.05. Stride 4 stays in the network.

Aircraft boxes are the only positives. Other labeled classes are aircraft background. Letterbox pads and quarantine regions are ignore. A positive cell that falls inside an ignore region stays positive. Images with no aircraft box are verified aircraft negatives under this contract.

## What the blank score 0.110 is

On the frozen v0.5.0 checkpoint `grounded-recovery/aircraft128/latest.pt`, a 640×640 black image produces:

| Quantity | Blank | Noise |
| --- | ---: | ---: |
| Class probability peak | 0.288 | 0.191 |
| Quality probability peak | 0.787 | 0.793 |
| Product peak | 0.110 | 0.107 |
| Cells with product above 0.05 | 32 | 35 |

The 0.110 reported in v0.5.0 is the maximum of `sigmoid(class) * sigmoid(quality)` over every cell, before top-K and NMS. It is not a decoded-box score. Quality is the saturated term. Class is also above 0.05, so the product crosses the official threshold on 32 cells.

## False-positive categories

Categories are assigned on decoded product-score boxes at or above 0.05, before the official ignore suppression. A box is a true positive at IoU ≥ 0.5 against an unused aircraft, a duplicate at IoU ≥ 0.5 against an already matched aircraft, poor localization at IoU ≥ 0.1, a vehicle or infrastructure hit at IoU ≥ 0.3 against another labeled class, a pad hit when its center lies in the letterbox pad, and uncertain when its center lies in a quarantine region. Everything else is background. The bucket sum is larger than the official false-positive count because the official matcher then suppresses boxes that land on ignore regions.

Validation, 1,439 images, 2,490 aircraft:

| Category | Count | Share of non-true-positives |
| --- | ---: | ---: |
| Background | 10,940 | 0.544 |
| Poor localization | 7,853 | 0.391 |
| Duplicate | 547 | 0.027 |
| Pad | 414 | 0.021 |
| Vehicle or infrastructure | 229 | 0.011 |
| Uncertain annotation | 114 | 0.006 |
| True positive | 1,205 | — |

The same checkpoint on the 128 training images (193 aircraft): background 675, poor localization 776, duplicate 128, vehicle 68, pad 27, uncertain 17, true positive 161.

By feature level on validation:

| Stride | True positive | Background | Poor localization | Duplicate |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 80 | 5,936 | 658 | 24 |
| 8 | 131 | 2,419 | 957 | 59 |
| 16 | 459 | 2,124 | 5,586 | 271 |
| 32 | 535 | 461 | 652 | 193 |

Stride 4 contributes the background flood and few true positives. Stride 16 contributes most of the poorly localized boxes. Stride 32 holds the largest share of true positives. Silencing stride 4 was already measured in v0.5.0 and lowered AP50, so it was not removed.

Decoded boxes whose center falls on an assigned cell: 1,908. Decoded boxes whose center does not: 19,394. Assigned cells on the validation set: 23,248. The top-100 cap per level pushed 1,098 assigned level-object pairs under the kept set, and 29,537 of the top-100 cells were below 0.05. The cap removes some assigned cells. It is not the source of the false-positive count, which is dominated by unassigned cells.

## Score distributions

Quality does not separate decoded true positives from false positives. Class probability does, and both distributions sit next to the 0.05 product threshold.

Validation decoded boxes, 20-bin summaries:

| Score | True positive p50 / p90 | False positive p50 / p90 |
| --- | --- | --- |
| Class probability | 0.20 / 0.50 | 0.10 / 0.20 |
| Quality probability | 0.70 / 0.80 | 0.70 / 0.80 |
| Product | 0.15 / 0.40 | 0.05 / 0.15 |

On the full maps, before decoding, validation positive cells have quality p50 0.60 (23,248 cells) and verified background cells have quality p50 0.50 (28,174,678 cells). The background head was never given a target, and it settled at one half.

Training-split decoded quality is only slightly more separated: true-positive p50 0.75, false-positive p50 0.70. The false positives are already present on the images the model was trained on (12.7 per image).

## Experiment A — ranking on the frozen checkpoint

No weights were updated. Each score was decoded with the same top-K and NMS, then measured at 0.05 on the full validation set.

| Score | AP50 | AP50–95 | Precision | Recall | False positives per image |
| --- | ---: | ---: | ---: | ---: | ---: |
| Class | 0.118 | 0.0367 | 0.040 | 0.528 | 21.85 |
| Quality | 0.092 | 0.0150 | 0.027 | 0.617 | 39.20 |
| Product | 0.112 | 0.0338 | 0.058 | 0.484 | 13.55 |
| Geometric mean | 0.116 | 0.0350 | 0.030 | 0.582 | 32.26 |

The product row reproduces the v0.5.0 validation result. The geometric mean is the square root of the product, so it does not change the ranking. At a fixed threshold of 0.05 it keeps every box whose product is at least 0.0025, which is why the false-positive count rises. Quality alone is the weakest ranker.

Threshold-free curves use every post-NMS box, including scores below 0.05. Product and geometric mean therefore share one curve. Precision at recall 0.40 is 0.104 for the product and 0.113 for class alone. Recall at precision 0.30 is 0.111 for the product and 0.151 for class. No operating point on the frozen checkpoint reaches precision 0.30 and recall 0.40 together. The full 21-point curves are in `grounded-confidence/forensic.json`.

## Quality supervision

v0.5.0 applies binary cross-entropy on quality only where a cell is positive, against a centerness target, and divides by the positive count. The gradient of that loss with respect to background quality cells is zero. On four training images from the frozen checkpoint the quality-head gradient norm is 0.443, the quality loss is 0.551, and the negative quality gradient norm is 0.0. The 0.55 value is the equilibrium of centerness targets against predictions near 0.5–0.7. It is not, by itself, evidence that the positive term failed to fit.

The corrected target is detached from the box:

- On an assigned positive cell, `q* = IoU(predicted box, target box)` with the IoU detached.
- On a verified background cell, `q* = 0`.
- Ignore, pad, and unknown regions contribute neither term.

Positive and negative sums are reduced separately. With `N+` positive cells and `N-` background cells:

```
L_quality = mean(BCE(q, q*)) over positives + mean(BCE(q, 0)) over background
```

which is implemented as `sum_pos + sum_neg * N+ / N-`, then divided by `N+` with the rest of the detection loss. The background count cannot rescale the positive term. This is Experiment B. It is the loss that was trained, not a sum of every background cell divided only by `N+`.

A one-batch probe of that loss on the frozen checkpoint, before any v0.5.1 training, raised the quality-head gradient norm from 0.443 to 8.92. The negative mean was 0.744, which is the cross-entropy of a probability near 0.5 against a target of 0. The positive mean was 0.529.

## Experiment C — focal background term

After B, the mean negative loss fell to about 0.02 while blank-image peaks remained high. Averaging over every background cell lets the easy cells hide the peaked ones. Experiment C changes only that negative term. Positives stay plain BCE against detached IoU. Background uses the same `focal_binary` as classification (`gamma = 2`, `alpha = 0.25`). For a target of 0 the weight is `0.75 * p^2`. The focal sum is divided by `N+`, not by `N-`:

```
L_quality = mean(BCE(q, q*)) over positives + sum(focal_binary(q, 0)) / N+
```

Easy cells near zero add almost nothing. A cell whose probability stays high keeps a weight. The class target stays hard, and inference stays the product.

On the frozen checkpoint this term is the wrong scale: background probabilities are already near 0.5, the negative contribution to the normalized loss is 374, and the quality-head gradient norm is 10,374. That probe is why C was trained from the same prior as B (class and quality bias −4.595, probability about 0.01), not by fine-tuning the saturated v0.5.0 checkpoint. From that prior the negative contribution during training stayed between about 0.03 and 0.33, while the mean over all background cells stayed near 0. The last logged values were positive quality 0.542, negative contribution 0.075, gradient norm 8.62. Every step still clipped at norm 1.

## Experiment D — IoU as the class target

B improved the fixed threshold and did not move AP50 past the Medium control, so the positive class target was changed from 1 to the same detached IoU. Inference remained class times quality. The class logit is asked to carry localization, and the published score still multiplies by the quality head. Seed 4101 and seed 4102 both use that pair. The tensor that holds the class target is `class_map`; an earlier draft reused the parameter name and would have ignored the IoU branch. Seed 4101 was trained after that rename.

## Experiment E — duplicates

Duplicates are 547 of the 20,097 non-true-positive validation boxes, about 2.7%. They are real and they are not the mass of the error. Background and poor localization account for 93% of it. NMS stayed at IoU 0.5. No assignment or decode change was made to hide the background scores.

## Gradients on one frozen batch

Four training images, one backward each, no optimizer step. Classification gradients are already balanced by the focal class loss: positive class gradient norm 0.0236, negative class gradient norm 0.0226, in all three losses. Box-head gradient norm is 2.03 in all three, because the IoU target is detached and the box term is shared.

| Loss | Quality-head norm | Positive quality grad | Negative quality grad | Negative contribution |
| --- | ---: | ---: | ---: | ---: |
| v0.5.0 centerness, positives only | 0.443 | 0.0144 | 0.000 | 0.000 |
| Detached IoU plus background mean | 8.92 | 0.0158 | 0.00045 | 0.744 |
| Detached IoU plus focal background | 10,374 | 0.0158 | 0.661 | 374 |

Per level, the v0.5.0 quality gradient is confined to strides 16 and 32 on this batch (norms 0.0064 and 0.0129). Strides 4 and 8 have no positive box in these four images, so their quality gradient is zero until background supervision is turned on. Under the background mean, stride-4 quality gradient norm is 0.0017. Under the focal term applied to the saturated checkpoint it is 2.00, the largest level, which matches the validation count of 5,936 stride-4 background detections.

Class-head norm is 3.98, offset-head norm is 4.68, box-head norm is 2.03. The logged training norms of 5–9 on B and 8–32 on C are the global clip inputs. The clip threshold stayed 1.0. The loss scale was not repaired by raising the learning rate or the clip.

## Code

`grounded_loss` accepts `quality_target` (`centerness` or `iou`), `background_quality`, `class_target` (`hard` or `iou`), and `negative_quality` (`mean` or `focal`). The defaults reproduce v0.5.0. `backend/app/research/airportvisionnet/v2/confidence.py` is the v0.5.1 runner. It reads the v0.5.0 checkpoint for the audit and writes `backend/data/external/runs/sanity/v2/grounded-confidence/`. `backend/tests/test_grounded.py` covers the score modes, the separate background mean, the exclusion of a fully ignored map, and the focal term's concentration on a hard cell. The full file passed, 13 tests.

```
cd backend
.\.venv\Scripts\python -m pytest tests/test_grounded.py
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.confidence
```

The runner skips any variant whose `metrics.json` is already on disk. v0.5.0 artifacts under `grounded-recovery/` are read and not rewritten.
