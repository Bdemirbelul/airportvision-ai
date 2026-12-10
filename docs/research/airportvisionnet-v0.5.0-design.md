# AirportVisionNet v0.5.0 — Spatial detector design

Branch `research/v0.5.0-spatial`. This document records the formulation and the experiment rules before the new runs. Numbers in the baseline section come from saved artifacts. Numbers for the new detector are not claimed here.

## Baseline that this design is answering

The query Medium model has 5,301,735 parameters. On the frozen 1,024-image multiclass protocol its selected checkpoint, epoch 30 step 7680, has validation AP50 0.028928, recall 0.14255, and median center error 71.55 px. A fresh Medium memorizes the first 16 manifest images at AP50 0.730 and center error 0.97 px. Four spatial readouts on that same query decoder were worse. Those validation numbers are multiclass. They are not the aircraft-only control for this sprint.

The separate center-heatmap detector, 4,488,490 parameters, is a finished negative result and is not this architecture. Its oracle on the 1,024-image set recovered AP50 0.9956 with center error 0.0 px, aside from 38 same-cell collisions. Sixteen aircraft images reached AP50 0.90099 and center error 0.022 px. The same recipe on 128 aircraft images, epoch 30, has validation AP50 0.002398 and 40,629 false positives. The 18-class run, epoch 30, has validation AP50 0.021265 and 84,732 false positives. Assigned-cell geometry was not the failure. The heatmap did not select the right cell on new images, and size did not transfer.

v0.1's dense head failed for three recorded reasons: every interior cell of a box was positive, one objectness channel sat near the score threshold, and unsupervised class logits won an argmax. This design does not repeat those three choices.

## Formulation

```text
RGB
  residual encoder, GroupNorm, SiLU
  P2 stride 4, P3 stride 8, P4 stride 16, P5 stride 32
  lateral 1x1, top-down sum, bottom-up sum
  shared classification tower and shared localization tower
  class logits, positive distances (l, t, r, b), quality logit
```

The Medium-capacity configuration is stem 48, stages (96, 160, 256), residual depth 2, fused width 64, two blocks in each tower. The exact parameter count is measured at runtime and written to `hardware.json`. There is no BatchNorm and no query.

For a cell whose center is `(x, y)` at stride `s`, the localization tower emits a positive distance in stride units:

```text
(l, t, r, b) = softplus(z) * exp(a_level)
box = (x - l*s, y - t*s, x + r*s, y + b*s)
```

`a_level` is a scalar per level, initialized at 0. The box is a function of that cell. It is not an attention expectation.

A box smaller than one cell often contains no cell center, so a positive distance from the cell center cannot describe it. Those objects use the nearest stride-4 cell and a residual of at most half a cell:

```text
anchor = (column + 0.5 + delta) * stride,  |delta| <= 0.5
```

The distances are then measured from that anchor, which is the object center. Cells that already sit inside a box keep a zero residual, so their anchor stays on the cell center. A center that falls outside the canvas is counted unmatched.

The training score and the decoded score are the same product:

```text
score = sigmoid(class logit) * sigmoid(quality logit)
```

Both heads are initialized at logit -4.59512, so a flat network scores about 0.0001 and decodes to no boxes at the 0.05 threshold.

A cell is positive when its center lies inside a supervised box, lies within `1.5 * stride` of that box center, and the longest distance from the cell to a box edge falls in the level range. The ranges are `(0, 64]`, `(64, 128]`, `(128, 256]`, and `(256, inf)` pixels for P2 through P5. Two objects on one cell keep the smaller box, and the event is counted. A supervised box that receives no cell gets one fallback: the nearest stride-4 cell, and only when that cell center is inside the box and within the same radius. A box that still cannot be represented, including a box that contains no cell center, is counted as unmatched. Ignore regions suppress background loss only. A real object whose cell falls inside an ignore region stays positive. Padded letterbox strips are ignore regions.

The loss is

```text
L = (L_focal + 2 * L_GIoU + L_quality) / max(N_pos, 1)
```

Focal loss is the binary form with gamma 2 and alpha 0.25. GIoU is computed on the decoded boxes at positive cells. Quality is binary cross-entropy against the centerness of the cell inside its box. Locations in ignore regions contribute nothing. Empty images have classification loss only.

Decode keeps the top 100 cells per level with score at least 0.05, applies class-wise NMS at IoU 0.5, and caps the image at 100 boxes. The candidate count above 0.05 is stored before that cap.

## What is reused

The residual block and GroupNorm convolution come from the v0.2 encoder. Letterbox math, the development split, the source supervision table, flip, the research checkpoint schema, and `summarize_detections` are unchanged. Production YOLO, the v0.2.1 library forward, and the saved Medium checkpoint are not modified. The test split is not opened.

## Aircraft protocol

All three detection sources already list aircraft as a verified foreground class. An image from those sources with no aircraft box is a verified aircraft negative under that contract. Quarantine boxes are ignore. Other annotated classes are not aircraft, so their cells are background for this phase rather than a second foreground class. This is not a new claim that every ramp was audited for missed aircraft beyond the existing source table.

The 16-image check uses the first 16 manifest-order training images that contain an aircraft. The 128-image set round-robins the frozen training manifest by sequence until it holds 128 images, so one sequence cannot fill the subset. Validation is the existing development validation split, which does not share sequences with training. The test split stays closed.

## Rules fixed before the runs

| Run | Budget | Continue only if |
| --- | --- | --- |
| Pipeline tests and a geometry oracle | No training | Oracle AP50 above 0.99 on a synthetic box, and a real-image oracle is written |
| 16 aircraft images | 800 steps, batch 4, seed 4101 | Median matched center at most 8 px, recall at least 0.5, AP50 at least 0.5, blank-image peak score under 0.05 |
| Spatial and Medium on the same 128 | 960 steps each | The 16-image rule passed |
| 1,024 images, larger capacity, full split, motion | Not started with the 128 run | Validation AP50 at least 0.05, recall at least 0.10, and fewer than 15 false positives per image |

Clip stays at 1.0. Learning rate for the spatial detector is 1e-3 with warmup and cosine decay. The Medium control keeps its recipe learning rate of 1e-4. Both use AdamW, weight decay 1e-4, flip probability 0.5, and the same images. Mixed precision is enabled only if four probe steps have finite gradients. A result below the 128 bar stops the sprint. The bar is not lowered.

## Failure hypotheses

1. Center-region assignment leaves too many aircraft unmatched, so recall cannot rise.
2. P2 adds small-object positives that the 128-image set cannot support, and the stride-8-and-up head is the stabler detector.
3. Classification on tens of thousands of background cells again outruns the positive term, and false positives dominate even when assigned-cell GIoU is high.
4. The representation fits the training images and misses the validation cameras, which is the same gap the query Medium and the center heatmap both showed.
5. Gradient clipping at 1.0 fires on nearly every step because the loss scale is wrong. The clip threshold is not raised to hide that.

## Complexity

At 640 px the four maps contain `160² + 80² + 40² + 20² = 34,000` cells. Each cell emits `C + 4 + 1` values. The encoder is the dominant cost, on the order of the previous 4.5M to 5.3M residual towers rather than the query decoder's token attention. Exact parameters, step time, and reserved memory are measured for 640 and 960 and stored with the run.
