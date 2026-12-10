# AirportVisionNet v0.2 visual path recovery

v0.2.0 assigned every eligible ground-truth box and still predicted boxes that ignored the image. This note traces that path, names the break, and records the one structural correction shipped as version 0.2.1. The parameter count is unchanged at 822,407. The evaluator, the 0.05 score, the 0.50 IoU, the partial-label mask, and the v0.1 grid detector are unchanged. No 16-image or full-dataset run was started.

Measurements are in `airportvisionnet-v0.2-visual-path.json`, `airportvisionnet-v0.2-visual-path-screen.json`, and `airportvisionnet-v0.2-visual-path-recovery.json`. Box comparisons are permutation-invariant unless a row says the query order was kept.

## 1. Visual information flow

The cone image is 320 px with four cones. Their normalized widths are 0.005 to 0.010, about 2 to 3 px. The path below is the untrained seed-4101 network, evaluated in fp32.

| Stage | What the image does |
| --- | --- |
| Stride-8 features | Blanking replaces them. Mean absolute change 0.368 against a standard deviation of 0.506. Relative L2 is 1.0. A horizontal flip moves them by 0.347. Shuffling each map in space moves them by relative L2 1.12. |
| 1×1 projection | Still moves. Blank mean absolute change 0.204 against a projected RMS of 0.292. |
| Sine table and scale embedding | Image-independent. Sine RMS is 0.707. The scale vector RMS is 1.000, larger than the projected content. Both are added to every token. |
| Cross-attention logits | Position and scale set the score variation. Content score standard deviation is 0.075; position-plus-scale is 0.438. Content is 0.17 of position. |
| Attention weights | Entropy is 0.997 of the uniform entropy over 2,100 tokens. Mean peak weight is 0.00081, against a uniform weight of 0.00048. Query maps differ by 0.039. Blanking leaves the weights at cosine 0.998. A spatial shuffle leaves them at cosine 0.995. |
| Cross-attention output | Norm 29.9. Blank cosine 0.992. Shuffle mean absolute change 0.0013. The pool keeps a global shift and drops the spatial arrangement. |
| Query state | Diversity, measured as one minus the mean pairwise cosine, is 0.0058 after layer 1 and 0.0028 at the final norm. The 64 queries are copies of one vector. |
| Boxes | Blank mean absolute change 0.0051 at initialization. Shuffle change 0.00017. Replacing the memory with position and scale alone moves the boxes by 0.0044. The layout of the features has already been discarded. |

The attention implementation matches a second realization of the same formula, and a one-hot weight selects the corresponding value token. The sine table varies with row in the vertical half and with column in the horizontal half. The failure is not a transposed head or a swapped axis.

Gradients of a box-only loss do reach earlier modules. On the same cone image the parameter gradient norms are: box head 13.7, first cross-attention 13.6, query embedding 3.28, stride-8 stage 0.73, stem 0.23, stride-8 projection 0.85. The stride-8 feature gradient L2 is 0.0055. The graph is connected. The spatial part of that gradient is small because the softmax is spread over 2,100 tokens.

## 2. Root cause

The earliest break is the cross-attention pool, after the projection and before the box head.

The encoder and the 1×1 projection carry a spatial image signal. The keys are dominated by the sine table and the scale embedding, so the softmax barely changes when the picture changes. Near-uniform weights then average the tokens. Averaging keeps a global component and cancels the spatial pattern, which is why a shuffle of the feature map changes the projection by 0.24 and the attention output by 0.0013. The residual stream is that shared vector. Query diversity collapses to 0.003, and the box MLP can distinguish queries only by a residual that does not depend on where anything is. Training on one image uses that residual. The published v0.2.0 checkpoints are the trained form of this: blanking the cone image moves normalized boxes by 0.0006, and a flip moves them by about 0.00007, while the stride-8 features move by 0.53.

This is not one of the following:

- A wrong tensor layout. The reference attention matches.
- A missing encoder signal. Blank, flip, and shuffle all rewrite the feature maps.
- A disconnected gradient. The box loss reaches the stem.

It is a weak spatial gradient caused by a uniform, position-dominated pool, which makes query-only memorization the easy solution. The localization plateau at mean IoU 0.25 was this pool, not a separate optimizer limit. Once the center is the attention coordinate, the same optimizer and the same 300 steps reach mean IoU 0.66 on the cone image.

## 3. Minimal correction

Version 0.2.1 changes only the visual readout. The encoder, the loss, the matcher, the decoder width, and the parameter count stay as they were. A 0.2.0 checkpoint is refused.

Five facts from a 160-step box-only screen on seed 4101 decided which pieces were necessary. Center error is the matched distance in pixels. Blank L1 is the permutation-invariant box change when the image is replaced by zeros.

| Variant | Center px | Mean IoU | Blank L1 | Flip center px | 16 px shift center px |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.2.0 baseline | 2.86 | 0.254 | 0.0009 | 167 | 21.2 |
| Query identity re-injected, MLP boxes | 1.26 | 0.350 | 0.0027 | 174 | 14.9 |
| Centroid on the old tokens | 6.54 | 0.125 | 0.024 | 113 | 27.0 |
| Content keys, MLP boxes | 4.20 | 0.210 | 0.026 | 164 | 15.6 |
| Content keys, centroid, no identity | 5.18 | 0.132 | 0.087 | 137 | 12.2 |
| Content keys, centroid, identity | 3.88 | 0.097 | 0.041 | 145 | 6.2 |
| Balanced keys, content values, centroid, identity | 1.69 | 0.457 | 0.052 | 129 | 5.4 |
| Same readout, features replaced by their spatial mean | 105 | 0.000 | 0.0001 | 105 | 86.0 |

Identity alone memorizes a tighter box and stays blind to the image. A centroid on the old tokens does not beat the baseline. Content keys without a centroid do not follow a shift. Removing the query identity from the centroid readout drops IoU to 0.13. Removing position from the keys makes the 160-step run unstable. Replacing features by their spatial mean freezes every center at the image center. The shipped readout is the only row that both localizes and moves when the picture or a small shift changes, and it is the row the spatial-mean control cannot imitate.

The v0.2.1 forward is that row:

1. Each projected map is layer-normalized per token.
2. Values are that content. Sine position and the scale embedding are added to the keys only, so a pooled value is image content rather than a constant positional vector.
3. The layer-normalized query embedding is added again, after the cross-attention layer norm, at every layer. The residual stream no longer has to preserve query identity by itself.
4. The box center is the last layer's attention-weighted token coordinate. Width and height still come from the sigmoid MLP. There is no residual that can write a center without moving attention.

## 4. Original versus corrected sensitivity

v0.2.0 numbers are the published learning audit. v0.2.1 numbers are seed 4101 after 300 box-only steps.

| Measurement | v0.2.0 trained | v0.2.1, one image | v0.2.1, shifts and flip |
| --- | ---: | ---: | ---: |
| Blank, permutation box L1 | 0.0006 | 0.0413 | 0.0776 |
| Flip, matched center error | boxes stay, raw change 0.00007 | 141 px | 9.3 px |
| Spatial-mean features, center error | not measured; boxes ignored the image | 90.0 px | 90.0 px |
| Training-image center error | mean IoU 0.25 under fixed box loss | 0.60 px, mean IoU 0.660 | 2.03 px, mean IoU 0.409 |

On the one-image run the model is using the picture: deleting spatial content moves the centers from 0.60 px to 90 px, and blanking the image moves the box set by 0.041. It has not seen a mirrored cone, and the flip error stays at 141 px. That is an out-of-sample orientation, not a return of the old invariance. The old model did not move under a blank image either.

The shift curriculum trains the original, its horizontal flip, and eight translations that keep every cone inside the frame. Held-out translations that were not in the curriculum land at 5.8, 3.7, and 5.7 px. The same curriculum with spatial content removed lands the flip at 48 px and the original at mean IoU 0.024. Moving the cones moves the corrected boxes. Removing the spatial features removes that ability.

Attention after the one-image box run is broader than a single cell. Entropy is 0.83 of uniform, the peak weight is 0.012, and the best query puts 0.015 of its mass in the 3×3 stride-8 neighborhood of a cone. The center is still within 0.60 px because it is the mean of that distribution, not the argmax cell.

## 5. Independent localization

Box loss only, Hungarian matching on L1 plus GIoU, seed 4101, 300 steps, AdamW at 1e-4. No classification term.

| Run | Original center | Original IoU | Flip center | Held-out shift centers |
| --- | ---: | ---: | ---: | --- |
| Visual readout, one image | 0.60 px | 0.660 | 141 px | 20, 9.1, 28 px |
| Visual readout, shifts and flip | 2.03 px | 0.409 | 9.3 px | 5.8, 3.7, 5.7 px |
| Spatial-mean features, one image | 7.34 px | 0.388 | not trained | position keys only |
| Spatial-mean features, shifts and flip | 9.49 px | 0.024 | 48 px | does not track the set |

The spatial-mean training still has sine keys, so a single image can be memorized through position. It reaches 7.3 px and IoU 0.39, well short of the visual readout, and it does not survive a flip. Evaluated with content removed, the visual readout itself falls to 90 px. The learned center is carried by the image features, not by the query table.

Assignment coverage on these runs is 4/4. That is not the result above. The result is the center error under a permutation-invariant match, including on images whose cones were moved.

## 6. Classification and no-object

Classification was added only after the box-only runs. The training softmax is unchanged: unsupervised logits are filled with −10,000 before the softmax, ignore regions are not given a no-object target, and the 0.05 inference rule is untouched. Unsupervised class biases stayed at −2.000 on every joint run. No decoded box used an unsupervised class, on the cone image or on the four images. Weight decay over 300 steps does not lift an untrained bias off −2, and those rows receive no loss gradient.

The two background scales, seed 4101, 300 steps, cone image:

| | Mean over spare queries | Divided by matched objects |
| --- | ---: | ---: |
| Decoded boxes | 50 | 4 |
| TP / FP / FN | 0 / 31 / 4 | 4 / 0 / 0 |
| AP50 | 0.000 | 1.000 |
| Precision / recall | 0 / 0 | 1 / 1 |
| Mean matched IoU | 0.148 | 0.788 |
| Matched class NLL | 0.083 | 0.030 |
| Background NLL | 1.975 | 0.0046 |
| Assignment switches | 124 | 14 |
| Blank box L1 | 0.028 | 0.044 |
| Center error | 2.49 px | 0.42 px |

TP, FP, and FN are the existing match-then-suppress counts. Decoded boxes are the count before ignore-region suppression, which is why 50 decoded cones become 31 false positives. The mean scale still under-weights the no-object term: background NLL stays near 2 and spare queries fire. The matched-object scale drives background NLL to 0.0046 and leaves four cones. Both scales keep the blank-image response. The matched scale does not buy its precision by making the boxes ignore the picture.

On this seed, 23 queries sit in ignore regions under the mean scale and 7 under the matched scale. They are left out of the loss. Matched queries are removed before that test, so a positive query is not also trained as background.

## 7. Multi-seed learning

Same protocol as the v0.2 runs: AdamW 1e-4, weight decay 1e-4, gradient clip 1, 300 steps, autocast on CUDA, seeds 4101, 4102, and 4103. One image is batch 1. Four images are batch 4. The matched-object background scale is reported beside the original mean because section 6 showed the mean still floods the cone image with false positives.

### One image

| Seed | Scale | AP50 | Precision | Recall | TP | FP | FN | Boxes | Mean IoU | Center px | Blank L1 | Switches |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | mean | 0.000 | 0.000 | 0.000 | 0 | 31 | 4 | 50 | 0.148 | 2.49 | 0.028 | 124 |
| 4102 | mean | 0.901 | 0.667 | 1.000 | 4 | 2 | 0 | 6 | 0.709 | 0.45 | 0.045 | 38 |
| 4103 | mean | 0.505 | 0.500 | 0.500 | 2 | 2 | 2 | 5 | 0.400 | 1.43 | 0.021 | 19 |
| 4101 | matched | 1.000 | 1.000 | 1.000 | 4 | 0 | 0 | 4 | 0.788 | 0.42 | 0.044 | 14 |
| 4102 | matched | 0.752 | 0.750 | 0.750 | 3 | 1 | 1 | 4 | 0.661 | 0.56 | 0.046 | 21 |
| 4103 | matched | 0.505 | 0.500 | 0.500 | 2 | 2 | 2 | 4 | 0.529 | 0.94 | 0.017 | 7 |

Every decoded class is cone. Replacing the features by their spatial mean moves the centers to 89–98 px on every seed. The v0.2.0 matched-scale run was AP50 0.381, 0.064, and 0.000, with blank-image box change under 0.01. The readout is what changed.

Seed 4103 does not clear a 0.75 precision and recall bar on either scale. The gate is not carried by seed 4101.

### Four images

Matched-object scale. Macro AP50 is the unweighted mean over classes that have ground truth. Counts use the same scorer. Assignment coverage is 51/51 on every seed, and that coverage is not the score.

| Seed | AP50 | Precision | Recall | TP | FP | FN | Boxes | Mean IoU | Blank L1 | Switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 0.526 | 0.482 | 0.529 | 27 | 29 | 24 | 58 | 0.474 | 0.080 | 631 |
| 4102 | 0.439 | 0.390 | 0.451 | 23 | 36 | 28 | 62 | 0.492 | 0.109 | 606 |
| 4103 | 0.436 | 0.397 | 0.451 | 23 | 35 | 28 | 64 | 0.445 | 0.095 | 684 |

Blank L1 across the four images is 0.058 to 0.159. Spatial-mean features move the first image's centers to 72–76 px. Decoded classes are only the five supervised classes.

Per-class AP50:

| Class | GT | 4101 | 4102 | 4103 |
| --- | ---: | ---: | ---: | ---: |
| aircraft | 22 | 0.345 | 0.359 | 0.326 |
| tug | 3 | 1.000 | 1.000 | 1.000 |
| worker | 12 | 0.548 | 0.528 | 0.541 |
| safety-vest | 10 | 0.673 | 0.307 | 0.059 |
| cone | 4 | 0.064 | 0.000 | 0.252 |

The original mean scale on the same readout is worse on false positives: 75, 92, and 89, with macro AP50 0.406, 0.342, and 0.400. It also decodes only supervised classes. The matched scale is the better of the two and still leaves several dozen false positives. Safety-vest and cone are not stable across the three seeds. Four-image assignment switches stay above 600.

The v0.2.1 forward on this machine, eval mode, batch 1, three warmup passes and ten timed passes: 7.8 ms and 56.6 MiB at 320 px, 7.5 ms and 93.4 MiB at 640 px. Training peak allocation was 76.8 MiB for the cone image and 161 MiB for the four-image batch. One-image steps took about 40 s and four-image steps about 100 s. The earlier architecture note recorded a slower 320 px timing for v0.2.0; this table is the v0.2.1 measurement, not a paired rerun of that timing.

## 8. Decisions

| Gate | Decision |
| --- | --- |
| Visual readout | PASS. Version 0.2.1. The pool was the break. The center is an attention coordinate over content values, query identity is re-injected, and the parameter count is 822,407. A 0.2.0 checkpoint does not load. |
| Visual dependence | PASS. On every joint-training seed, blanking the image moves boxes by 0.017 to 0.046 on the cone image and by 0.058 to 0.159 on the four-image set. Replacing features by their spatial mean throws the centers off by 70 to 98 px. The v0.2.0 blank change was 0.0006. |
| One-image localization | PASS for the box-only test. One image reaches 0.60 px and mean IoU 0.660. A shift-and-flip curriculum follows held-out shifts to 3.7–5.8 px and a flip to 9.3 px. The spatial-mean curriculum does not. |
| One-image detection | FAIL. Matched-scale AP50 is 1.000, 0.752, and 0.505. Seed 4103 precision and recall are 0.50. The mean scale is worse, with AP50 0.000, 0.901, and 0.505. |
| Four-image detection | FAIL. Matched-scale macro AP50 is 0.526, 0.439, and 0.436. False positives are 29, 36, and 35. Tug, aircraft, and worker repeat. Safety-vest and cone do not. |
| Unsupervised classes | PASS at this step count. Biases stay at −2 and no unsupported class is decoded. The inference threshold was not changed. |
| 16-image | NO-GO. Not started. |
| Full dataset | Not started. |

Hungarian coverage remains 4/4 and 51/51. Those counts were already true when the boxes ignored the image, and they are not the pass condition.
