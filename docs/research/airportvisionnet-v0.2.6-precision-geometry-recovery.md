# AirportVisionNet v0.2.6 — Precision Geometry Recovery

Gate 2 remains blocked. The v0.2.5 checkpoint at 640 px, sigma 0.01, seed 4101, reproduces its published AP50 of 0.605524 with a gap of zero. The coordinate path is exact. The remaining deficit is the geometry of queries that are already matched and already decoded. Five single-component corrections were trained from the same initialization protocol. Every one lowered AP50. The library forward stays AirportVisionNet v0.2.1: 822,407 parameters, strides 8/16/32, attention-weighted centers, residual width and height. Seeds 4102 and 4103 were not trained. Sixteen-image training was not started.

## Decision

| Question | Result |
| --- | --- |
| Coordinate correctness | **GO.** Pixel round trip error is 1e-13. No defect was found, so no coordinate patch was applied. |
| Attention supervision | **NO-GO.** Sigma 0.0075 and 0.0050 lower AP50 to 0.376 and 0.364. Sigma 0.01 stays the control. |
| Geometry optimization | **NO-GO.** Relative-center Huber and log-size training lower AP50 to 0.110–0.170 and regress wide objects. |
| Candidate promotion | **NO-GO.** No screen reached AP50 0.75. The optional loss arguments default to the previous objective. |
| Gate 2 | **NO-GO.** Best learned AP50 remains 0.606. |
| Sixteen-image training | **NO-GO.** |
| Full dataset training | **NO-GO.** |
| Production deployment | **NO-GO.** The production detector and the YOLO11m weights were not modified. |

## Starting state

The research baseline is the unchanged v0.2.1 decoder. The strongest measured configuration, from v0.2.5, is that decoder trained for 300 steps at the original 640 px source resolution with Gaussian sigma 0.01 and attention weight 1. Published scores on seed 4101: AP50 0.606, precision 0.589, recall 0.647, narrow recall 0.53, wide recall 1.00, cone AP50 0.257. Seventeen narrow objects sit under IoU 0.50.

The official loader refuses the file. The refusal message is `airportvisionnet-0.2 0.2.5-baseline` against library version `0.2.1`. The audit then checked that the tensor names and shapes match a fresh v0.2.1 module and loaded that state. Parameter count is 822,407. The reproduced scores, including per-class AP50 and the 33/23/18 detection counts, match the published JSON exactly.

## Coordinate audit

Encoding and decoding use one edge convention. A box center is `(x1 + x2) / 2`. An attention cell center is `(index + 0.5) / cells * image_size`. Stride-8 cell 0 is pixel 4, and `token_coordinates` returns that same value.

Ninety synthetic boxes were converted to normalized cxcywh and back: widths 0.5, 1, 2, 3, 4, and 8 px, square and elongated, including centers on a cell, between cells, and on the image border. The maximum absolute error is 1.1e-13 px. The same round trip on the 51 real boxes is 5.7e-14 px. The loss clamp that forces normalized boxes into `[0, 1]` changes none of them.

The shared GIoU divides by a union clamped at 1e-6 in normalized coordinates. A perfect copy of every one of the 51 boxes, including both 0.5 by 1.0 aircraft, has GIoU loss 0. Their normalized areas sit above the clamp. There is no artificial IoU ceiling on this set, and there is no half-pixel or stride shift to patch. Mixed precision wraps the forward only. The criterion casts logits, boxes, and attention to fp32 before the geometry terms.

## Oracle decomposition

Oracle edits are applied to a copy of the reproduced predictions. They are not a trained detector and they do not pass a gate. All 51 matched queries already decode: confidence is above 0.05 and above the no-object score. Matched queries have no class errors. Hungarian assignment covers every ground-truth box. Nine of the 51 assigned queries are not the query with the best IoU to that box.

| Intervention | AP50 | Precision | Recall | What changed |
| --- | ---: | ---: | ---: | --- |
| Reproduced detector | 0.606 | 0.589 | 0.647 | Nothing |
| Ground-truth center, predicted size | 0.722 | 0.704 | 0.725 | Center only |
| Ground-truth size, predicted center | 0.631 | 0.630 | 0.667 | Width and height only |
| Ground-truth box | 0.960 | 0.895 | 0.961 | Center and size |
| Ground-truth class scores | 0.567 | 0.593 | 0.686 | Class logits only |
| Ground-truth box and class | 0.980 | 0.907 | 0.980 | Box and class |
| Rank a matched detection first | 0.671 | 1.000 | 0.647 | Scores only |
| Drop extra overlaps | 0.606 | 0.589 | 0.647 | Four duplicate overlaps removed |
| Drop unmatched decoded boxes | 0.671 | 1.000 | 0.647 | Twenty-three background boxes removed |

Duplicates do not move AP50. Removing every unmatched decoded box, or ranking the true matches first, raises precision to 1 and AP50 only to 0.671, because recall stays 0.647. Confidence ranking and background-query suppression are not the gap to 0.90.

Center correction is the largest single geometry term, 0.116 AP50. Size correction is 0.025. Together they reach 0.960. The interaction is the deficit: six misses are fixed by center alone, two by size alone, and nine by neither component alone. Substituting the ground-truth class on the Hungarian query lowers AP50 to 0.567. That query is not always the best box, and raising its score promotes a worse detection.

The full-geometry oracle leaves aircraft at 0.819 because some aircraft boxes are 0.5 px wide. Every other supervised class reaches 0.982 to 1.000 under that oracle. Cone reaches 1.000 when the box is replaced and stays at 0.257 on the learned detector.

### The 17 learned misses

Kind is the component test on the fixed Hungarian pair. `center` means the ground-truth center alone reaches IoU 0.50. `width-height` means the ground-truth size alone does. `combined` means neither does. Peak distance is the attention mode. Center distance is the attention mean, which is the decoded center.

| Image | Index | Class | Kind | IoU | Center px | Peak px | Width ratio | Height ratio |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | cone | center | 0.139 | 4.20 | 24.9 | 1.10 | 0.71 |
| 0 | 2 | cone | combined | 0.000 | 45.12 | 5.4 | 9.42 | 1.85 |
| 0 | 3 | cone | width-height | 0.306 | 3.26 | 7.5 | 2.29 | 1.06 |
| 0 | 4 | aircraft | combined | 0.004 | 21.49 | 5.2 | 7.48 | 3.38 |
| 0 | 5 | aircraft | combined | 0.003 | 2.16 | 3.9 | 28.79 | 13.20 |
| 0 | 11 | worker | center | 0.206 | 35.14 | 2.3 | 0.91 | 1.31 |
| 1 | 0 | aircraft | center | 0.427 | 0.78 | 5.5 | 1.70 | 1.05 |
| 1 | 1 | aircraft | combined | 0.012 | 1.76 | 5.8 | 9.73 | 8.76 |
| 2 | 0 | aircraft | combined | 0.031 | 5.67 | 0.5 | 4.75 | 6.78 |
| 2 | 1 | aircraft | combined | 0.114 | 3.38 | 2.9 | 4.96 | 1.31 |
| 2 | 2 | aircraft | width-height | 0.235 | 0.60 | 10.4 | 1.54 | 2.76 |
| 2 | 3 | aircraft | combined | 0.046 | 5.60 | 2.3 | 3.14 | 6.87 |
| 2 | 9 | safety-vest | combined | 0.215 | 6.58 | 2.9 | 1.79 | 1.19 |
| 2 | 12 | safety-vest | center | 0.279 | 3.66 | 8.9 | 1.18 | 0.98 |
| 3 | 6 | aircraft | center | 0.444 | 2.48 | 3.1 | 1.05 | 1.03 |
| 3 | 13 | worker | combined | 0.354 | 6.70 | 10.9 | 1.24 | 1.71 |
| 3 | 15 | worker | center | 0.017 | 44.76 | 8.5 | 1.21 | 0.94 |

Three coarse misses have the mode within 8 px of the object and the mean more than 15 px away: the 6.5 px cone (peak 5.4, mean 45), the 4.5 px aircraft (peak 5.2, mean 21), and the 15.5 px worker (peak 2.3, mean 35). The decoded center is the mean, so leftover attention mass moves the box off an object the mode has already found. Fourteen of 51 matched maps are multimodal by the test that a second peak, outside a 16 px neighborhood, holds at least half the primary peak.

Narrow median center error remains 2.89 source px. Median absolute relative center error is 0.23 of the width and 0.08 of the height. Wide relative center error is 0.04 and 0.07. Narrow width ratio is 1.10 and height ratio is 0.99. The typical narrow box is the right size and a few pixels off. The tail is not typical: width ratios of 5 to 29, and three means past 20 px.

## Attention target

Sigma is a fraction of the 640 input. The target is the normalized discrete Gaussian on all 8,400 tokens, not on stride 8 alone. Stride-16 and stride-32 centers fall between stride-8 centers, so the available centers are 4 px apart. A perfect match to the target has this center error on the 51 real objects:

| Sigma | Bandwidth | Median lattice bias | Max lattice bias | Median target mass inside 8 px |
| ---: | --- | ---: | ---: | ---: |
| 0.0100 | 6.4 px, 0.8 stride-8 cells | 0.39 px | 0.68 px | 0.55 |
| 0.0075 | 4.8 px, 0.6 cells | 0.60 px | 0.92 px | 0.76 |
| 0.0050 | 3.2 px, 0.4 cells | 0.89 px | 1.48 px | 0.96 |

The learned 2.9 px error is not the lattice floor. At sigma 0.01 the target mean can sit within 0.7 px of every object. Narrowing the Gaussian raises that floor and moves more target mass inside 8 px. At sigma 0.0025 a center halfway between tokens is already 1.98 px away from the one-hot mean, which is the quantization regime. The trained attention NLL at sigma 0.01 is 3.22, against a uniform value of 9.04.

On the loaded control the loss values are classification 0.131, weighted L1 0.128, weighted GIoU 0.982, and attention 3.220. Attention is 72 percent of the total 4.46. Parameter gradient norms on that same backward are encoder 174, attention parameters 143, box head 9.95, class head 0.29. One profiled step on the loaded weights took 0.75 s in the encoder, 0.13 s in the decoder, 0.45 s in the loss, and 3.65 s in the backward, and peaked at 529 MB allocated. The backward figure includes the first synchronized step and is not the steady training rate. The v0.2.5 control trained at 0.80 steps per second.

The geometry gradient at this operating point is already larger on narrow boxes than on wide boxes, because their GIoU is worse: median center-gradient norm 134 against 52. A size-relative Huber at delta 1 and a one-pixel floor would add a median center gradient of 21 on narrow boxes and 1.3 on wide boxes. That is a reweighting toward narrow objects, not evidence that narrow objects currently receive no center gradient.

## What was trained

Each run is seed 4101, 300 steps, AdamW at 1e-4, weight decay 1e-4, gradient clip 1, batch 4, fp16 forward, fp32 loss, attention weight 1, and the same four images. One component changes. The control is the reproduced checkpoint, not a sixth training run. Checkpoints are stamped `0.2.6-screen` and the v0.2.1 loader refuses them.

| Run | Hypothesis | AP50 | AP50–95 | Precision | Recall | Narrow recall | Wide recall | Cone AP50 | Narrow center px |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control, sigma 0.01 | Reproduced v0.2.5 baseline | 0.606 | — | 0.589 | 0.647 | 0.53 | 1.00 | 0.257 | 2.89 |
| Sigma 0.0075 | Tighter target, lattice bias still under 1 px | 0.376 | 0.237 | 0.462 | 0.471 | 0.33 | 0.93 | 0.000 | 3.77 |
| Sigma 0.0050 | 3.2 px target against a 4 px lattice | 0.364 | 0.233 | 0.429 | 0.471 | 0.36 | 0.80 | 0.086 | 4.10 |
| Relative center, weight 1 | Huber on center error divided by floored object size | 0.110 | 0.048 | 0.155 | 0.176 | 0.03 | 0.53 | 0.000 | 6.98 |
| Relative center, weight 5 | Same term at a weight comparable to GIoU | 0.170 | 0.072 | 0.235 | 0.235 | 0.19 | 0.33 | 0.000 | 8.46 |
| Log size | Log width and height replace absolute size L1 | 0.155 | 0.078 | 0.328 | 0.373 | 0.39 | 0.60 | 0.000 | 8.95 |

The one-pixel floor is `1 / image_size` in normalized units. Huber delta is 1, so the gradient becomes constant once the error exceeds the floored width or height. A half-pixel box cannot divide by less than one pixel, and a 45 px miss cannot produce an unbounded update. The implementation is finite on a zero-size target. Those properties were not enough.

At step 0 the relative term is 31.4, against an attention term of 9.1. Weight 1 therefore starts at a total loss of 51, and weight 5 starts at 177. Attention on those runs ends at 5.31 and 7.17, against 3.22 on the control. The queries never concentrate, narrow recall falls to 0.03 and 0.19, and wide recall falls to 0.53 and 0.33. The gradient audit that motivated the term was taken at the trained control, where the relative residual is already moderate. From initialization the same term dominates the objective that has to put attention on the object.

Log size does what its formula says. Narrow width ratio ends at 0.99 and height ratio at 0.94, closer to 1 than the control. Center error rises to 8.95 px and wide recall falls to 0.60, so AP50 is 0.155. At step 0 the log term makes box L1 6.30 instead of 1.24, and with the existing weight of 5 that term is larger than attention. Size accuracy was purchased by giving up the attention concentration the center depends on.

Narrower Gaussians do concentrate. Final attention NLL is 2.65 at sigma 0.0075 and 1.98 at sigma 0.005. Detection still falls. Narrow center error rises to 3.77 and 4.10 px. Sigma 0.005 also drops wide recall from 1.00 to 0.80. Mass inside narrow boxes rises, and the boxes get worse. Matching a sharper target is not the same as moving the mean onto the object. The lattice bias moving from 0.39 px toward 0.89 px is the measured limit, and the trained error moved the other way, past that limit.

Blank-image L1 stays above the 0.01 floor on every run: 0.162, 0.150, 0.214, 0.073, and 0.092. Spatial-mean centers stay between 142 and 165 px, above the 80 px floor used at 640. The weight-5 run has the lowest blank L1 of the screen and is rejected for the detection regression, not for a visual-dependence collapse. No run was promoted for a gain on one metric.

Parameter count is 822,407 on every run. Peak allocated memory is 527–528 MB, the same as the 503–529 MB control profile. One-image eval latency on the screen measured 18–32 ms, against 41 ms for the control under the same 20-forward protocol. The architecture is identical, so the spread is run variance. Nothing was added to the network.

No screen reached AP50 0.75. The joint log-size plus relative-center run was not started, because neither component beat the control. Gate 1, seeds 4102 and 4103, and the sixteen-image gate were not started.

## What this identifies

The coordinate converter, the attention grid, the Gaussian normalization, and the GIoU clamp are not the bottleneck on these 51 objects.

The learned gap to Gate 2 is the matched box. Ranking, duplicates, and class scores cannot close it. An oracle center is worth 0.12 AP50. An oracle box is worth 0.35 and reaches 0.96. Six objects need the center, two need the size, and nine need both. Three of the coarse failures already have an attention mode on the object and a mean pulled off it.

The losses that attack that residual directly are unsafe in the from-scratch protocol. Attention is most of the trained objective, and it is the term that falls from the uniform value of 9.04 to about 3.2 when the control succeeds. A relative-center term of 31, or a log-size term that multiplies box L1 by five at step 0, keeps attention from making that fall. A narrower Gaussian lets attention fall further and moves the decoded mean the wrong direction.

The next measurement, if one is run, is a schedule on the existing control: keep sigma 0.01 and the current loss until attention has concentrated, then add a relative-center weight small enough that the term stays below the attention term at that checkpoint. That tests the operating-point gradient without repeating the initialization failure. It was not trained here. Another from-scratch weight, another sigma, and another head are not supported by these runs.

## Tests and artifacts

New tests cover the subpixel round trip, the stride-8 cell center at pixel 4, Gaussian target normalization, a sub-cell Gaussian that is not a one-hot, relative-center Huber at a perfect box and at a 0.5 px box, a zero-size target, finite gradients through the optional terms, equality of the default loss with the explicit absolute-size path, refusal of a `0.2.6-screen` checkpoint, and construction of the v0.1 detector with its three detection heads. The default loss test also checks that the library parameter count is still 822,407 and the version string is still `0.2.1`.

`tests/test_airportvisionnet_v2.py` passed after the criterion change, 32 tests. The same run included `test_airportvisionnet.py`, `test_learning_controls.py`, `test_trunk_gradients.py`, and `test_size_parameterization.py`, and the combined pytest exited 0. The pre-existing warning in `test_size_parameterization.py` about converting a grad tensor to a float is unchanged.

Machine-readable records:

- `docs/research/airportvisionnet-v0.2.6-precision-audit.json` — reproduction, oracles, coordinate audit, gradients, the 51-object table.
- `docs/research/airportvisionnet-v0.2.6-precision.json` — the five screens, curves, and per-object rows.
- Overlays in `docs/research/airportvisionnet-v0.2.6-overlays/`.
- Checkpoints in `backend/data/external/runs/sanity/v2/precision-geometry/`, version `0.2.6-screen`.

The v0.2.5 native checkpoints and the earlier stability, recovery, geometry, and subcell checkpoints were not overwritten.
