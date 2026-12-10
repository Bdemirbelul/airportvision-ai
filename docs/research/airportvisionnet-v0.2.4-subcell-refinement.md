# AirportVisionNet v0.2.4 — Sub-Cell Spatial Refinement

Gate 2 is still blocked. The library forward remains AirportVisionNet v0.2.1: 822,407 parameters, strides 8/16/32, 2,100 attention tokens, attention-weighted centers, residual width and height. Two candidates were screened on seed 4101 for 300 steps with the v0.2.2 Gaussian target (sigma 0.02, weight 1). Both kept the one-image gate. Neither reached four-image macro AP50 0.90. Seeds 4102 and 4103 were not trained, and the sixteen-image gate was not started.

The screen checkpoints are stamped `0.2.4-phase` and `0.2.4-local`. They do not load into the v0.2.1 model.

## Decision

| Candidate | Tokens | Parameters | Gate 1, seed 4101 | Four-image AP50 | Narrow matched recall | Wide matched recall |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| v0.2.2 baseline, published | 2,100 | 822,407 | Pass, three seeds | 0.453 / 0.435 / 0.523 | 0.36 / 0.36 / 0.39 | 0.93 / 0.93 / 0.93 |
| Phase pack of stride 4 into the stride-8 tokens | 2,100 | 824,487 | Pass. AP50 1.0, minimum IoU 0.761 | 0.292 | 0.25 | 0.80 |
| Local stride-2 residual, 32 px window | 2,100 | 836,075 | Pass. AP50 1.0, minimum IoU 0.730 | 0.523 | 0.50 | 0.93 |

Gate 3 is **NO-GO**. The adopted detector is the v0.2.1 forward with the optional Gaussian loss.

## Reconciled baseline

The four development images are unchanged. Baseline and oracle AP50 both use `summarize_detections` at threshold 0.05 with match-then-suppress. Macro AP50 is the unweighted mean of the per-class scores. The Hungarian mean IoU is a different number: it scores the assigned query, while the decoded mean counts a miss as zero after same-class matching. On seed 4101 those two means are 0.504 and 0.508. The oracle table below uses the detection AP, so it is comparable to the baseline AP.

| Seed | Objects | Narrow and correct | Narrow and missed | Wide and correct | Wide and missed | Class mismatches | Detection AP50 | Geometry-oracle AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 51 | 13 | 23 | 14 | 1 | 0 | 0.453 | 0.976 |
| 4102 | 51 | 13 | 23 | 14 | 1 | 0 | 0.435 | 0.979 |
| 4103 | 51 | 14 | 22 | 14 | 1 | 0 | 0.523 | 0.980 |

Narrow means width under 8 px after the 320 letterbox. Thirteen or fourteen of those 36 boxes are already localized. The failure is the other 22 or 23, not the whole narrow set. Wide objects are solved on 14 of 15 boxes in every seed. Four boxes are narrower than 1 px. Matched queries have no class errors. Replacing the matched box with ground truth, and leaving every unmatched prediction in place, is an AP50 of 0.976 to 0.980.

The four source frames are 640 by 640. The letterbox scale is 0.5 on both axes and the pad is zero, so a network coordinate is half the source coordinate and the grid is aligned to the image corner. No source box of at least 2 px becomes a sub-pixel box. The six sides under 1 px were already under 2 px in the 640 image.

Impulse peaks on stride 2, raw stride 4, and fused stride 4 land on `floor(pixel / stride)`. Fused stride 8 and the projected stride-8 map do not: their energy peak moves by about one cell. The coordinate used by the decoder is still the cell center `(i + 0.5) / cells`, which is pixel `8i + 4` on the stride-8 grid.

## Where sub-cell position survives

A 3 px rectangle on noise, with held-out offsets of ±0.5 and ±2.5 px and a held-out width of 2.5 px, was read by a frozen CNN or a small MLP on the cell that contains it. Chance offset error on that set is 1.50 px. Log-width error of a constant predictor is 0.18.

| Frozen map | Trained encoder offset MAE | Within 1 px | Random encoder offset MAE |
| --- | ---: | ---: | ---: |
| RGB 8×8 cell | 0.60 | 0.89 | 1.21 |
| Stride 2, 4×4 cell | 0.21 | 0.99 | 0.28 |
| Raw stride 4, packed 2×2 | 0.32 | 0.94 | 0.37 |
| Fused stride 8, one cell | 0.82 | 0.68 | 0.97 |

A positive control on the same rectangles, before this table, recovered held-out offsets to 0.21 px from the RGB cell alone. The early maps keep that phase. A random encoder keeps it too, so the phase is the sampling structure of the stride, and training does not remove it. Fused stride 8 is the weak map. Width at a half-pixel difference stays at the chance log-error on every map, including RGB, so a 2.5 px box and a 3 px box are not separated by this probe.

The same readout on the real narrow boxes, trained on shifts of three images and tested on shifts of the fourth, stays near a 2 px chance error at RGB, stride 2, packed stride 4, and fused stride 8. The encoder was fit on all four images; the probe was not. A synthetic rectangle is readable. The real narrow object, moved to a held-out frame, is not.

That splits the bottleneck. Input resize halves the 640 frame and leaves the early maps able to place a synthetic sub-cell mark. The global decoder never sees stride 2 or raw stride 4. Its center is a convex combination of token coordinates whose finest spacing is 8 px:

\[
\hat c = \sum_i \bar a_i g_i
\]

\(\bar a_i\) is the attention weight averaged over heads, and \(g_i\) is the center of token cell \(i\). Attention can sit between two cells. It cannot move inside a cell that has all of the mass. The query width head then reads the query residual, which the v0.2.3 audit already showed does not track layout.

## Local crops around the current centers

For each Hungarian match, the cover radius is the half-side of the square, centered on the predicted center, that contains the ground-truth box. On the narrow misses:

| Seed | Misses | Median center px | Median cover px | Cover ≤ 16 px | Cover ≤ 32 px | Cover > 48 px | Max cover px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 23 | 2.17 | 5.91 | 17 | 21 | 1 | 55.0 |
| 4102 | 23 | 2.54 | 4.73 | 19 | 22 | 0 | 37.6 |
| 4103 | 22 | 2.16 | 5.34 | 18 | 20 | 1 | 52.4 |

Most misses sit a few pixels from the object. A 32 px window around the predicted center contains the box for 20 to 22 of them. One or two misses per seed, with cover past 48 px and a maximum of 55 px, are coarse-search failures: the object is outside any local window that stays near the prediction. A ground-truth-centered crop is an oracle and was not used in training.

A head trained only on synthetic rectangles does not transfer. At a 32 px window its recall at IoU 0.50 on the real narrow boxes is 0.11 when the crop is on the ground-truth center, and 0.03 when the crop is on the predicted center. A head trained on the real boxes of three images and tested on the fourth reaches narrow recall between 0 and 0.29, with width ratios that swing from about 0.04 to about 4.6. The attainable local oracle on held-out images is well below the gate.

## Candidates

```mermaid
flowchart LR
  rgb[RGB 320] --> s2[stride 2]
  s2 --> s4[stride 4]
  s4 --> s8[fused stride 8 / 16 / 32]
  s8 --> bank["2100 tokens"]
  bank --> center[attention center]
  s4 --> pack["pack 2x2, zero 1x1"]
  pack --> s8
  s2 --> crop["32 px crop at the center"]
  crop --> residual[bounded residual]
  center --> box[cxcywh]
  residual --> box
```

The pack and the crop were trained separately. The default forward uses neither.

**Phase pack.** Raw stride 4 is rearranged into the stride-8 grid without new tokens. For input channel \(c\) and block offsets \((b_y, b_x)\),

\[
\mathrm{pack}(F)_{(c \cdot 2 + b_y) \cdot 2 + b_x}(u, v) = F_c(2u + b_y, 2v + b_x)
\]

A 1×1 convolution from 64 channels to 32, initialized at zero, is added to fused stride 8. At step 0 the tokens match v0.2.1. The cost is 2,080 parameters (824,487 total) and 378M MACs against 374M for the baseline on one 320 image. One-image training took 101 seconds and peaked at 78 MB. Four-image training took 202 seconds and peaked at 177 MB. Gate 1 passed. Four-image AP50 fell to 0.292, precision 0.40, recall 0.39, with 20 true positives and 30 false positives. Narrow matched recall fell to 0.25. Wide matched recall fell to 0.80. Blank L1 stayed 0.076 and the spatially pooled center stayed 79 px. The extra phase in the token values did not become a better center or a better box.

**Local residual.** The coarse center stays the attention coordinate. A 32 px window of the stride-2 map is resampled to 16×16 at that center, in feature pixels, with bilinear sampling and zero padding outside the map. Gradients flow into the sample grid and into the stride-2 features. A small convolution of the crop is concatenated with a projection of the query, and the last layer starts at zero. The residual is bounded so a zero vector leaves the coarse box unchanged and a saturated vector stays inside the crop:

\[
(\delta_x, \delta_y) = \tanh(r_{xy}) \cdot 16, \qquad \log s = \mathrm{clamp}(r_{wh}, -2, 2)
\]

\[
c' = c + \delta, \qquad w' = w e^{s_w}, \qquad h' = h e^{s_h}
\]

The factor \(e^{\pm 2}\) is about 0.14 to 7.4, which covers the width ratios near 2.3 in the v0.2.3 misses, and the offset cannot exceed 16 px. Objects whose cover radius is larger than that remain coarse-search failures by construction. The head adds 13,668 parameters (836,075 total) and raises the MAC count from 374M to 427M. One-image training took 84 seconds and peaked at 282 MB. Four-image training took 139 seconds and peaked at 990 MB. Measured eval latency on one 320 image was 34 ms for the baseline, 23 ms for the phase pack, and 35 ms for the local head; the phase timing is faster than its MAC count allows and is run variance, so the MAC count is the cost comparison.

Gate 1 passed, with blank L1 0.111 and a pooled-feature center error of 88 px through the full local path. Four-image results on seed 4101:

| | AP50 | Precision | Recall | TP | FP | FN | Narrow recall | Narrow center px | Narrow width ratio | Wide recall | Wide width ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.2 baseline | 0.453 | 0.50 | 0.51 | 26 | 26 | 25 | 0.36 | 1.38 | 1.48 | 0.93 | 0.95 |
| Local residual | 0.523 | 0.556 | 0.588 | 30 | 24 | 21 | 0.50 | 0.72 | 1.21 | 0.93 | 0.99 |

Per class, the local run is aircraft 0.437, tug 1.0, worker 0.590, safety-vest 0.590, cone 0.0. Aircraft and vests moved up from the v0.2.2 seed-4101 scores of 0.240 and 0.392. Cone detection is unchanged at zero. Blank L1 on the four-image model is 0.100 and the pooled center error is 77 px. Wide boxes stay at a width ratio of 0.99 and matched recall 0.93. The gain is real and it is not the gate: 18 of 36 narrow boxes are still under IoU 0.50, and macro AP50 is 0.523.

**Scale-aware loss was not trained.** The frozen probes do not separate a 2.5 px width from a 3 px width even in the RGB cell, and the v0.2.3 oracle already showed that correcting size alone leaves recall near 0.55. A loss reweighting does not create a measurement the features do not support.

## What this leaves

On objects at least 8 px wide, the four-image model already learns center, width, height, and class. The local residual keeps that and, on one seed, moves the narrow median center to 0.72 px and the narrow width ratio to 1.21. It does so from a stride-2 crop, which is image content, and the zero-initialized head cannot store a box until the crop and the query change it. The same seed still misses half of the narrow objects, including every cone, and a probe that has not seen the held-out image cannot recover those offsets from the pixels.

The token count is not what failed this round. Both candidates held it at 2,100, and adding tokens was the v0.2.3 failure. Packing finer phase into the existing tokens made detection worse. The local window cannot reach the one or two matches per seed whose predicted center is 48 to 55 px from the box. The boxes under 1 px are already smaller than a pixel after the fixed 640-to-320 letterbox.

The next experiment, if one is run, is a resolution check on these same four images with the unchanged v0.2.1 decoder: whether the boxes that are 2 to 6 px at 320 become localizable at the source 640. That is a different question from another head or another loss. It was not run.

Overlays for the seed-4101 screen are in `docs/research/airportvisionnet-v0.2.4-overlays/`. Probe tables are in `airportvisionnet-v0.2.4-subcell-probe.json`, `airportvisionnet-v0.2.4-subcell-control.json`, and `airportvisionnet-v0.2.4-screen.json`.

Tests cover space-to-depth channel order, the 2,100-token count, local sampling of a known pixel, gradients at the sample grid, zero-residual preservation of the v0.2.1 box, the bounded update, finite Gaussian gradients through the local head, and checkpoint refusal of a mismatched version. The model suites that were run, all passing: `test_airportvisionnet_v2.py`, `test_airportvisionnet.py`, `test_learning_controls.py`, `test_trunk_gradients.py`, and `test_size_parameterization.py`.
