# AirportVisionNet v0.2.2 — Detection Stability

The v0.2.1 architecture stays the research baseline. One training change, a Gaussian attention target on matched queries, makes one-image cone detection pass on all three seeds without moving the center readout and without adding parameters. The same change does not make four-image detection pass. Sixteen-image and sixty-four-image training were not started.

Checkpoint version remains `0.2.1`. The box center is still the attention-weighted token coordinate. Width and height still come from the sigmoid box head. The new term is off unless `attention_weight` is set, so the published v0.2.1 checkpoints and the default criterion are unchanged.

## Decision

| Gate | Result |
| --- | --- |
| Gate 1, one image, three seeds | **PASS.** Confidence-ranked AP50, precision, and recall are 1.0 on seeds 4101, 4102, and 4103. Minimum Hungarian IoU is 0.736, 0.760, and 0.856. No untrained class is decoded. Blank-image box L1 stays 0.047–0.133. Spatial-mean features still move the center by 81–96 px. |
| Gate 2, four images, three seeds | **FAIL.** Macro AP50 is 0.453, 0.435, and 0.523. Precision is 0.50, 0.44, and 0.53. Recall is 0.51, 0.49, and 0.53. False positives are 26, 32, and 24. The 0.90 target is not met. |
| Gate 3, sixteen images | **NO-GO.** Not started. |
| Gate 4, sixty-four images | **NO-GO.** Not started. |

The remaining blocker is four-image localization after the loss has flattened. On the seed-4101 four-image run, 24 of 51 ground-truth objects still have Hungarian IoU under 0.50. Eight of those misses have center error above 5 px, including misses at 16–54 px. The other 16 have center error at or under 5 px, and several of those are under 1 px with a width and height that still miss IoU 0.50. Box L1 on that run moved only from 0.0352 at step 280 to 0.0343 at step 299. More steps of this recipe are not the next experiment, and a larger training set is not justified while these misses remain.

## Root cause

The v0.2.1 matched checkpoints were loaded and measured. They were not retrained. Records are in `airportvisionnet-v0.2.2-stability-probe.json`.

The one-image misses are geometric, and they sit on the narrowest cone. That cone is about 1.75 px wide at 320 px. Seed 4101 places it with center error 0.46 px and IoU 0.642. Seed 4102 places it with center error 0.92 px, predicted width 2.66 px, and IoU 0.402. Seed 4103 places it with center error 1.24 px, predicted width 3.13 px, and IoU 0.307, and misses a second cone at center error 1.51 px and IoU 0.332. Decoded output is exactly four cones on every seed. Pairwise decoded IoU is 0. No unmatched query overlaps a cone at IoU 0.50.

Matched-query attention on those checkpoints is broad. Entropy as a fraction of the uniform entropy is 0.83–0.93 for the matched queries, and 0.95–0.98 for the background queries. The narrowest cone has the broadest map: top-10 token mass 0.03–0.05 and 3×3 stride-8 neighborhood mass about 0.002. The largest cone is the sharpest, with neighborhood mass 0.04–0.06. The box loss sees only the centroid of that map, so a wide symmetric blob can sit on the cone and pay almost no extra penalty. Width and height are then read from the residual stream, which still carries query identity, and they come out near one typical cone width.

The eight candidate causes, from the same checkpoints:

1. **Broad matched attention, with size read from the residual, is the one-image cause.** The centroid is already within about 1 px. That is a large fraction of a 2 px object, and the width error removes the remaining IoU margin.
2. **Background-loss normalization is already the matched scale.** Background no-object probability is 0.68, 0.75, and 0.83. Background foreground probability is 0.075, 0.028, and 0.024. Exactly four queries fire. The mean scale was already measured in v0.2.1 and flooded seed 4101 with 31 false positives. It was not repeated.
3. **Foreground/background imbalance is not the residual error.** Four positives against about 55 background queries do not produce extra detections once the matched scale is used. Focal loss is not justified: there is no mass of medium-confidence negatives behind the IoU misses.
4. **Query embeddings do not collapse.** Mean off-diagonal cosine is 0.0085, 0.0009, and 0.0015. The decoded maps do look alike (attention cosine 0.92–0.94) because most of the mass is shared. The centroids of the four matched queries are still on four different cones.
5. **Classification and localization gradients do not cancel.** At the trained one-image checkpoints their cosine is −0.010, 0.111, and −0.048. Localization norm is 275, 160, and 150 against classification norm 1.21, 1.10, and 0.63. The shared cross-attention projection cosine is −0.17, 0.33, and −0.05. The localization term dominates the scale. It does not point opposite the classification term.
6. **Hungarian assignment is stable on one image and unstable on four images.** Published one-image switch counts are 14, 21, and 7 over 300 steps. Four-image switch counts are 631, 606, and 684. One-image misses are not assignment churn. Four-image coverage is 51/51 and is not a detection score.
7. **Partial labels do not create the duplicate tugs.** See the audit below.
8. **Confidence calibration does not decide the one-image gate.** Matched foreground probability is 0.50–0.64, no-object probability is about 0.01, and the operating threshold is 0.05. All four cones fire. The misses are IoU, not score. The threshold and the class-wise NMS at 0.5 were not changed.

Query budget is sufficient. The four development images contain at most 17 verified objects. The decoder has 64 queries.

## Label audit

Quarantine boxes on all four images are ambiguous ground-support equipment. None are labeled tug. Supervised tug boxes on the tug image do not overlap each other at IoU 0.50 (maximum pairwise IoU 0.441), and none of their centers lie in an ignore box. The five extra tug detections from the v0.2.1 seed-4101 and seed-4103 checkpoints also have centers outside every ignore box. Seed 4101 puts two decoded tugs on one ground-truth tug and two more at IoU 0.23 and 0.03. Seed 4103's two extras are at IoU 0.09 and 0.00. Seed 4102 decodes exactly three tugs, one per ground-truth box. The repeated tug is a prediction, not a duplicated annotation and not an ignored negative.

Two supervised aircraft pairs on that same image do overlap above IoU 0.50 (maximum 0.871). Those overlaps are in the labels. A detector that emits one box per labeled aircraft will show duplicate aircraft boxes because the ground truth itself overlaps.

One supervised cone center on the cone-anchor image falls inside an ambiguous ground-support ignore region. The matched query for that cone is still a positive. Unmatched queries whose centers fall in that region are left out of the no-object loss. On the one-image checkpoints that exclusion did not produce a fifth detection.

## Baseline reproduction

Protocol, unchanged from v0.2.1: AdamW at 1e-4, weight decay 1e-4, gradient clip 1, 300 steps, CUDA autocast, seeds 4101, 4102, and 4103, 320 px, score threshold 0.05, class-wise NMS at IoU 0.5. One image is the cone representative with cone-only supervision. Four images are the fixed development selection, with each source's own supervision mask. The frozen test split was not read.

The loaded matched checkpoints reproduce the published one-image detection result. Hungarian IoU is:

| Seed | Matched IoU | Decoded | Center of the failing cone |
| --- | --- | ---: | --- |
| 4101 | 0.744, 0.642, 0.903, 0.863 | 4 cones | none fail; narrow cone at 0.46 px, IoU 0.642 |
| 4102 | 0.933, 0.402, 0.628, 0.680 | 4 cones | 0.92 px, IoU 0.402 |
| 4103 | 0.748, 0.728, 0.307, 0.332 | 4 cones | 1.24 px and 1.51 px |

That is the published matched AP50 of 1.000, 0.752, and 0.505. Four-image counts in the probe match the published false-positive picture: the tug image decodes 5, 3, and 5 tugs against 3 ground-truth tugs.

## Loss

Let \(A_q\) be the last-layer cross-attention of matched query \(q\), averaged over heads, and let \(u_k\) be the normalized token coordinate. For ground-truth center \(c_q\) and \(\sigma = 0.02\):

\[
T_q(k) = \frac{\exp(-\lVert u_k - c_q \rVert^2 / (2\sigma^2))}{\sum_j \exp(-\lVert u_j - c_q \rVert^2 / (2\sigma^2))}
\]

\[
L_{\text{attn}} = \operatorname{mean}_q \left[ -\sum_k T_q(k) \log A_q(k) \right]
\]

The total is the existing set loss plus this term:

\[
L = L_{\text{cls}} + 5 L_1 + 2 L_{\text{GIoU}} + \lambda L_{\text{attn}}
\]

\(L_{\text{cls}}\) still uses the matched background normalization and no-object weight 0.1. Only the Hungarian-matched queries receive \(L_{\text{attn}}\). The assignment is detached, as before. Unmatched queries are not pulled onto objects. \(\sigma = 0.02\) is 6.4 px at 320 px, about one stride-8 cell. A uniform map pays about \(\log 2100 \approx 7.65\). A map that matches the Gaussian pays the Gaussian entropy, near 2.8 on the cone image after training.

\(\lambda = 1\) and \(\lambda = 10\) were both trained on seed 4101. Both pass Gate 1. Minimum IoU is 0.736 at \(\lambda = 1\) and 0.728 at \(\lambda = 10\). The smaller coefficient is the one that was repeated on the other seeds and on the four images. The choice is the minimum IoU, not the training loss.

## Architecture

No layer was added. Parameter count is 822,407. The decoder now also returns the last attention weights and the token coordinates so the loss can see the map. Boxes are unchanged as a function of the weights: the center is `spatial_centers`, and the size is `sigmoid(box_head(hidden))[..., 2:]`. A v0.2.1 checkpoint loads and produces the same boxes it produced before this return value existed.

The center readout was not replaced. The attention target trains the same weights the readout already averages. It adds the constraint the box loss does not have: the map has to match a Gaussian, not only share its mean.

## Ablation

Same images, seeds, optimizer, budget, threshold, and scorer. Confidence-ranked AP50 is `summarize_detections` after the 0.05 threshold and class-wise NMS. Assignment recall is the fraction of ground-truth boxes whose Hungarian match has IoU at least 0.50. On the one-image runs those two numbers agree. On the four-image runs they do not.

| Run | \(\lambda\) | Seeds | One-image AP50 | Min IoU | Center px | Blank L1 | Spatial-mean center px | Four-image AP50 | FP |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |
| v0.2.1 matched, published | 0 | 3 | 1.000, 0.752, 0.505 | one or two cones under 0.50 on 4102 and 4103 | 0.42, 0.56, 0.94 | 0.044, 0.046, 0.017 | 89–98 | 0.526, 0.439, 0.436 | 29, 36, 35 |
| Attention target | 1 | 3 | 1, 1, 1 | 0.736, 0.760, 0.856 | 0.252, 0.198, 0.132 | 0.122, 0.133, 0.047 | 89.5, 95.8, 81.0 | 0.453, 0.435, 0.523 | 26, 32, 24 |
| Attention target | 10 | 4101 | 1 | 0.728 | 0.220 | 0.174 | 94.4 | not run | — |

Matched-query attention entropy on the cone image fell from 0.83–0.93 to 0.234, 0.242, and 0.275. The cone 3×3 neighborhood mass on the \(\lambda = 1\) seed-4101 model is 0.53, against about 0.002 for the narrow cone on the baseline. Query-embedding cosine stays 0.007, 0.001, and 0.003. Assignment switches on the one-image runs are 19, 22, and 15, and they stop by step 40.

Four-image detail for \(\lambda = 1\). Every supervised class is scored. None were dropped.

| Class | GT | Baseline AP50 | \(\lambda=1\) AP50 |
| --- | ---: | --- | --- |
| aircraft | 22 | 0.345, 0.359, 0.326 | 0.240, 0.390, 0.369 |
| tug | 3 | 1, 1, 1 | 1.000, 0.663, 1.000 |
| worker | 12 | 0.548, 0.528, 0.541 | 0.632, 0.616, 0.617 |
| safety-vest | 10 | 0.673, 0.307, 0.059 | 0.392, 0.505, 0.543 |
| cone | 4 | 0.064, 0.000, 0.252 | 0.000, 0.000, 0.086 |

Tug precision is 1.0, 0.67, and 1.0. Seeds 4101 and 4103 no longer emit the two extra tugs. Seed 4102, which was exact under v0.2.1, drops to precision and recall 0.67. Maximum decoded boxes per ground-truth object at IoU 0.50 is still 2. Safety-vest is less scattered across seeds and is still far from 0.90. Cone detection on the four-image mix does not improve. Decoded box counts are 55, 61, and 53, against 51 ground-truth boxes. Pairwise decoded IoU at or above 0.50 is 0–2 pairs per image. The score is not being rescued by NMS.

Seed 4101's four-image misses split into two groups. Image 0 has nine boxes under IoU 0.50, four of them with center error 21–30 px. Image 1 has a miss at center error 0.71 px and IoU 0.013. Image 3 has misses at 5.8, 16.5, and 53.6 px. The attention target sharpened the maps that already sat near an object. It did not bring every assigned query onto its object, and it did not fix size on the queries that did.

## Gradients

One-image, \(\lambda = 1\), seed 4101, full-parameter vectors:

| Step | Classification | Localization | Attention | Class–box cosine | Attention–box cosine |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 46.6 | 30.2 | 6.84 | 0.20 | 0.15 |
| 299 | 0.81 | 38.4 | 1.48 | −0.23 | −0.03 |

At the end of four-image training the localization norm is still an order of magnitude above the other two terms. Attention–box cosine is −0.03, −0.06, and 0.29 across the three seeds. The new term agrees in direction with the box term on some seeds and is nearly orthogonal on others. It does not reverse the localization gradient.

All recorded gradients were finite. Gradient clipping stayed at 1.

## Cost

| Run | Parameters | Wall time | Peak GPU |
| --- | ---: | ---: | ---: |
| One image, \(\lambda = 1\), three seeds | 822,407 | 124 s, 119 s, 112 s | 79.2 MiB |
| One image, \(\lambda = 10\), seed 4101 | 822,407 | 120 s | 79.2 MiB |
| Four images, \(\lambda = 1\), three seeds | 822,407 | 279 s, 322 s, 337 s | 189 MiB |

These times include a three-way gradient decomposition at step 0 and at step 299, plus the visual suite and the overlays. The v0.2.1 training loop without that instrumentation was about 40 s and 100 s. Inference cost is unchanged because no weights were added. The attention tensor is kept for the loss, which accounts for the higher four-image allocation against the published 161 MiB.

## What was not changed, and why

- **Background weight and focal loss.** The matched scale already suppresses background queries, and the one-image errors are IoU on boxes that fire. A second background weight would not move a 1 px center. Focal loss was not trained.
- **Gradient rebalancing.** The cosine measurements do not show a conflict. The scale imbalance remains, and the one-image class head already emits the right four cones. Rebalancing was not trained.
- **Hungarian cost.** One-image assignment settles within 40 steps. Four-image switches fall only from above 600 to 589, 599, and 595 with the attention target. Retuning the cost was not trained. The late matches are still spatially wrong, so a cost change would reassign boxes that are already in the wrong place.
- **Combining terms.** Only the attention target was validated, and only on one image. It was not stacked with an untested loss.
- **NMS and the 0.05 threshold.** Unchanged. One-image pairwise IoU is 0, so NMS removes nothing there.
- **Data, classes, and splits.** No new images. Quarantined classes were not trained. The frozen validation and test splits were not read.

\(\lambda = 10\) is a negative result only in the selection sense: it also passes Gate 1 on seed 4101, with a slightly lower minimum IoU and a larger blank-image response. It was not worse in a way that rejects the loss.

## Visual dependence

The one-image \(\lambda = 1\) models are image-conditioned on the view they trained on.

- Blank-image permutation L1 is 0.122, 0.133, and 0.047. The v0.2.0 failure mode was 0.0006.
- Replacing each feature map by its spatial mean moves the center by 89.5, 95.8, and 81.0 px.
- Matched attention puts mass 0.53 on the cone neighborhood for seed 4101, against about 0.002 on the baseline narrow cone.
- Query cosine stays near 0, so the four boxes are not four copies of one embedding.
- Held-out translations of 8–36 px miss. Center error on those views is 35–69 px. This recipe does not train shifts. The v0.2.1 box-only shift curriculum is a different run and was not repeated.
- A horizontal flip of the training view leaves the center 143 px away on seed 4101. The joint recipe does not train flips. GroupNorm and convolution are not flip-equivariant under oriented kernels. That was already measured for v0.2.1.

Four-image blank L1 is 0.092, 0.090, and 0.083. Spatial-mean center error is 78, 75, and 72 px. The four-image model still reads the image. It does not yet place a box on every object.

## Overlays

Green is ground truth and red is the decoded box. Attention images are the mean matched-query stride-8 map, upsampled and blended onto the frame.

- `docs/research/airportvisionnet-v0.2.2-overlays/one-image-attention-1-seed-4103-image0-boxes.jpg`
- `docs/research/airportvisionnet-v0.2.2-overlays/one-image-attention-1-seed-4103-image0-attention.jpg`
- `docs/research/airportvisionnet-v0.2.2-overlays/four-image-attention-1-seed-4101-image3-boxes.jpg`

The one-image attention map concentrates on the cone group by the wing and the ground equipment, which is the neighborhood the mass measurement reports. The tug-image overlay shows large aircraft boxes that meet their ground truth and smaller ground objects whose red boxes miss the green ones. The full set, both box overlays and attention maps, for every trained seed and image, is in that directory. Checkpoints are under `backend/data/external/runs/sanity/v2/stability/`. The v0.2.1 recovery checkpoints were not overwritten.

## Tests

`tests/test_airportvisionnet_v2.py` now covers the attention target, the optional weight, query-table reproducibility, a finite blank forward, a spatial reversal of the feature maps, a flip of the image, empty-score decoding, and duplicate counting. Existing tests still cover the attention center, checkpoint refusal of `0.2.0`, matched background normalization, partial-label ignore regions, deterministic Hungarian matching, and finite gradients.

The model suites that were run, all passing: `test_airportvisionnet_v2.py`, `test_airportvisionnet.py`, `test_learning_controls.py`, `test_trunk_gradients.py`, and `test_size_parameterization.py`.

## What the detector is doing

On the single cone image, the model is learning an image-conditioned detection. The attention peak moves onto the cones, the center moves with that peak, a blank image and a spatially pooled feature map both move the boxes, and the query table stays diverse. The operating threshold does not hide extra boxes: there are four decoded cones and no pair overlaps at IoU 0.50.

On four images, the same recipe is still image-conditioned and is not a finished detector. It emits about as many boxes as there are objects, only from supervised classes, and leaves a large fraction of those objects with a matched query tens of pixels away or with a bad size at a good center. That is not fixed by post-processing, and it is not query-identity memorization. It is incomplete assignment of attention to objects.

## Next engineering action

Keep v0.2.1 as the architecture and keep the published matched checkpoints as the multi-image baseline. Keep \(\lambda = 1\), \(\sigma = 0.02\) as the one-image training recipe, since that is what passes Gate 1.

The next experiment stays on these four images. Split the remaining misses into the two measured groups before changing another variable: matched queries whose center is still tens of pixels from the object at step 300, and matched queries whose center is already under 2 px but whose width and height miss IoU 0.50. The first group is an assignment-and-attention problem. The second is a size readout problem. Do not raise the score threshold, do not add images, and do not start a sixteen-image run until a single change moves four-image AP50, precision, and recall together.
