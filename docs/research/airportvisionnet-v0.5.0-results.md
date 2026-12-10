# AirportVisionNet v0.5.0 — Results

Branch `research/v0.5.0-spatial`. The detector is `SpatialDetector` in `backend/app/research/airportvisionnet/v2/grounded.py`. It is not the earlier center-heatmap model, and it was not initialized from Medium. Production YOLO was not changed. The test split was not opened. Seed 4101. One seed only.

## What was measured

| Run | Status |
| --- | --- |
| Assignment and geometry oracle | Done. Second oracle, after the half-cell anchor, AP50 1.0 on 57/57 aircraft. |
| 16 aircraft images, 800 steps | Done. Correctness gate passed. |
| Spatial and Medium on the same 128 images, 960 steps, full development validation | Done. |
| Image dependence, source probe, inference-time P2 silence | Done on the saved checkpoints. |
| 1,024 images, larger capacity, full training split, second seed, motion | Not run. |

The absolute continue rule written before these scores was validation AP50 at least 0.05, recall at least 0.10, and fewer than 15 false positives per image. The spatial model met that rule. It did not beat the Medium control on AP50, so the 1,024-image run was not started.

## Model and hardware

The spatial network has 4,709,724 parameters. The Medium control has 5,301,735. At 640 px, batch 4, the profile reserved 1,568,669,696 bytes. At 960 px, batch 2, it reserved 1,965,031,424 bytes. Both profiled steps were finite. The 640 timing was the first CUDA step and is not a steady-state throughput. Training stayed in fp32. An AMP probe was not repeated on this network. The earlier center-heatmap probe on this GPU had a non-finite fp16 gradient.

Every logged spatial update was clipped at norm 1. The threshold was not raised. On the 128-image run the last logged norm was 4.64, so the applied scale was 0.215.

## Oracle

The first oracle, with distances measured only from cell centers, left 12 of 57 aircraft unmatched. Those boxes were 0.5 to 4.5 px on the 640 canvas, so no stride-4 cell center fell inside them. AP50 was 0.782 and recall was 0.789. The assignment was then given a half-cell residual on the nearest stride-4 cell for any box that still had no cell. The repeated oracle placed all 57, with 0 collisions, AP50 1.0, recall 1.0, and 0 false positives.

## Sixteen-image check

Eight hundred steps, batch 4, the first 16 manifest-order training images that contain an aircraft.

| Metric | Value |
| --- | --- |
| AP50 | 0.657 |
| AP50–95 | 0.607 |
| Precision | 0.494 |
| Recall | 0.684 |
| Small AP50 | 0.466 |
| Median matched center | 1.08 px |
| False positives per image | 2.5 |
| Assigned-cell median IoU | 0.962 |
| Blank peak score | 0.0298 |
| Noise peak score | 0.348 |
| Flip nearest center | 0.037 px |
| 16 px shift nearest center | 0.020 px |

The gate required AP50 at least 0.5, recall at least 0.5, center at most 8 px, and blank peak under 0.05. It passed. The same checkpoint still scores 0.348 on random noise, above the 0.05 decode threshold. Masking one aircraft box left the detection count at 27, equal to the unmasked count, because that image has more than one object.

## 128-image comparison

The training subset round-robins sequences and contains 128 images, 62 sequences: 105 diploma-2, 17 aircraft-turnaround, and 6 airport-ground-operations. Validation is the existing development validation split, 1,439 images and 2,490 aircraft. Both models saw 960 updates, batch 4, flip probability 0.5, and the same photometric jitter. Spatial learning rate 1e-3. Medium learning rate 1e-4, its existing recipe.

| Metric | Spatial, training images | Spatial, validation | Medium, validation |
| --- | --- | --- | --- |
| AP50 | 0.711 | 0.112 | 0.164 |
| AP50–95 | 0.396 | 0.0338 | 0.0574 |
| Precision | 0.090 | 0.058 | 0.578 |
| Recall | 0.834 | 0.484 | 0.254 |
| Small AP50 | 0.00072 | 1.08e-5 | 0.0 |
| Median matched center | 10.1 px | 31.0 px | 31.4 px |
| Mean matched IoU |  | 0.437 | 0.231 |
| False positives per image | 12.7 | 13.5 | 0.320 |
| True positives |  | 1,205 | 632 |
| False positives |  | 19,498 | 461 |

Cells above 0.05 on the spatial validation pass: 313,644, about 218 per image, before the top-100 and NMS cap. The Medium column does not have an equivalent raw-candidate count. Medium validation AP50 on this aircraft-only protocol is not the historical multiclass number 0.0289.

On the training images the spatial false-positive rate is already 12.7 per image. Validation does not create that flood. It does worsen the center error from 10.1 px to 31.0 px and drops AP50 from 0.711 to 0.112.

## Probe on 256 validation images

This probe is a sequence round-robin, not a replacement for the 1,439-image table.

| Slice | Images | AP50 | Recall | False positives per image | Median center |
| --- | --- | --- | --- | --- | --- |
| All four levels | 256 | 0.206 | 0.590 | 14.37 | 24.4 px |
| P2 logits silenced at inference | 256 | 0.179 | 0.521 | 9.03 | 28.4 px |
| diploma-2 | 163 | 0.326 | 0.724 | 14.02 | 20.6 px |
| aircraft-turnaround | 75 | 0.203 | 0.573 | 13.89 | 26.7 px |
| airport-ground-operations | 18 | 0.0 | 0.0 | 19.44 | 71.3 px |

Silencing P2 was not a retrained model. It removed some false positives and some true positives, and AP50 fell. Small-object AP50 on the probe was 0 with and without P2. The ground-operations slice had no true positive. That source contributed 6 of the 128 training images.

The 128-image checkpoint's blank peak is 0.110 and its noise peak is 0.112. A horizontal flip of the first training image moved the nearest detection to 45.5 px, against 29.0 px on the original. The sixteen-image checkpoint does not behave this way.

## Tests

`pytest tests/test_grounded.py` finished with 10 passed. The checks cover the Medium and production parameter counts, the absence of BatchNorm, the oracle round trip, a large box staying off the stride-4 map, smaller-box ownership, the half-cell sub-cell path, ignore regions, an empty image, a flat prior decoding to nothing, an unsupervised class, and a 60-step synthetic overfit above IoU 0.5.

## Reproduce

From `backend`, with CUDA visible:

```text
.\.venv\Scripts\python -m pytest tests/test_grounded.py
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.grounded_train
```

Checkpoints and metrics are under `backend/data/external/runs/sanity/v2/grounded-recovery/`. Overlays from the validation probe are in `docs/research/airportvisionnet-v0.5.0-overlays/`.
