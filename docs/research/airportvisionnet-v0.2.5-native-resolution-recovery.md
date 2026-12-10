# AirportVisionNet v0.2.5 — Native Resolution Recovery

Gate 2 is still blocked. The best measured point is the unchanged v0.2.1 decoder at the original 640 px source resolution with Gaussian sigma 0.01: four-image macro AP50 0.606, precision 0.589, recall 0.647, on seed 4101. That is the largest detection gain in this series, and it is 0.29 short of the 0.90 gate. The library forward remains v0.2.1: 822,407 parameters, strides 8/16/32, attention-weighted centers, residual width and height. Seeds 4102 and 4103 were not trained. The sixteen-image gate was not started.

## Decision

| Configuration | Input | Sigma | Bandwidth | Tokens | Parameters | AP50 | Precision | Recall | Narrow recall | Wide recall |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.2.2 baseline, published | 320 | 0.02 | 6.4 px, 0.8 cells | 2,100 | 822,407 | 0.453 | 0.500 | 0.510 | 0.36 | 0.93 |
| v0.2.4 local residual, published | 320 | 0.02 | 6.4 px, 0.8 cells | 2,100 | 836,075 | 0.523 | 0.556 | 0.588 | 0.50 | 0.93 |
| Unchanged decoder | 640 | 0.02 | 12.8 px, 1.6 cells | 8,400 | 822,407 | 0.484 | 0.509 | 0.549 | 0.42 | 0.93 |
| Unchanged decoder | 640 | 0.01 | 6.4 px, 0.8 cells | 8,400 | 822,407 | 0.606 | 0.589 | 0.647 | 0.53 | 1.00 |
| Local residual, 32 px window | 640 | 0.01 | 6.4 px, 0.8 cells | 8,400 | 836,075 | 0.520 | 0.574 | 0.608 | 0.50 | 1.00 |
| Local residual, 64 px window | 640 | 0.01 | 6.4 px, 0.8 cells | 8,400 | 836,075 | 0.474 | 0.500 | 0.549 | 0.44 | 0.87 |

All four 640 runs are seed 4101, 300 steps, Gaussian weight 1, confidence threshold 0.05. Narrow means source width under 16 px, the same 36 objects as the 320 study. Wide is the other 15.

| Gate | Result |
| --- | --- |
| Gate 1, one cone image, three seeds | Not started. No 640 configuration reached four-image AP50 0.75. |
| Gate 2, four-image AP50, precision, and recall at least 0.90 | **NO-GO.** Best AP50 0.606, precision 0.589, recall 0.647. |
| Sixteen-image development gate | **NO-GO.** |
| Adopt 640 px or the local head as the library forward | **NO-GO.** Checkpoints are stamped `0.2.5-baseline` and `0.2.5-local` and do not load into v0.2.1. |
| Another decoder or loss variant on these four images | **NO-GO.** |
| Implement a standalone multi-scale anchor-free CNN | **NO-GO.** The within-cell offset that head would add was the local residual, and at 640 it lowered AP50 from 0.606 to 0.520 and 0.474. |

The adopted research detector stays the v0.2.1 forward with the optional Gaussian loss. The 640 px, sigma 0.01 run is the best operating point measured for that decoder. It is recorded and not promoted.

## What was held fixed

The four development images are the same frozen train representatives. Each source frame is 640 by 640. At 640 the letterbox scale is 1 and the pad is 0, so the tensor is the source image. The loader aborts if a 640 load is padded or resized. The 320 tensors were not upscaled.

Optimizer, initialization, and schedule match v0.2.2: AdamW, learning rate 1e-4, weight decay 1e-4, gradient clip 1.0, 300 steps, CUDA autocast in fp16, seed 4101. Classification and geometry losses are unchanged. Background normalization is matched. The operating threshold stays 0.05 and class-wise NMS stays at IoU 0.5. Size-bin membership is the source width, so the same object is narrow at both resolutions. Center error below is in source pixels. A 320 network error converts to source pixels by dividing by the letterbox scale 0.5.

The run used 51 objects, 36 of them narrow, before training. Every ground-truth box received a Hungarian partner in every 640 run. Matched queries have no class errors. The misses are partners whose box is under IoU 0.50.

## Resolution and bandwidth

Stride-8, stride-16, and stride-32 tokens at 640 are 80² + 40² + 20² = 8,400. The profile measured 8,400 coordinates. Step 0 attention NLL was 9.075 against a uniform entropy of ln(8400) = 9.036, which is the initial attention sitting on the uniform map. The stride-8 cell at index 0 has its center at pixel 4: `(0.5 / 80) * 640`. Parameter count of the unchanged decoder is 822,407 at both resolutions. The local head adds the same 13,668 parameters as in v0.2.4, for 836,075.

Sigma is a fraction of the network input. The two 640 settings separate pixels from bandwidth:

| Setting | Sigma | Absolute bandwidth | Stride-8 cells | What it matches |
| --- | ---: | ---: | ---: | --- |
| 320 baseline | 0.02 | 6.4 px | 0.8 | Published recipe |
| 640, image-relative | 0.02 | 12.8 px | 1.6 | The same fraction of the frame |
| 640, absolute | 0.01 | 6.4 px | 0.8 | The original pixel bandwidth and the original cell bandwidth |

The image-relative Gaussian at 640, which widens to 12.8 px, reaches AP50 0.484. That is 0.031 above the 320 baseline. Native pixels with a wider target do not move detection.

The absolute Gaussian at 640, held at 6.4 px and 0.8 stride-8 cells, reaches AP50 0.606. Against the 320 baseline, the pixels changed and the bandwidth did not: the gain is 0.152. Against the image-relative 640 run, the pixels are identical and only the bandwidth changed: the gain is 0.121. The improvement requires both. Native resolution without the original 6.4 px bandwidth stays near the 320 score. The original bandwidth at native resolution is the configuration that moves boxes across IoU 0.50.

Attention follows the same split. On the image-relative run, mean entropy is 6.32 of a 9.04 uniform, entropy fraction 0.70, top-10 mass 0.19, and median attention mass inside narrow boxes is 0.050. On the absolute run, entropy falls to 5.81, entropy fraction 0.64, top-10 mass rises to 0.35, narrow mass rises to 0.228, and wide mass is 0.631. Cone-neighborhood mass rises from 0.17 to 0.38. The tighter target is where the attention actually sits on the object.

## Four-image scores

Detection scores are confidence-ranked macro AP50 from `summarize_detections`. Macro AP50 is the unweighted mean of the five supervised classes. Hungarian IoU is the assigned query and is the number in the per-object table. Detection recall counts a miss as a false negative after same-class matching.

| | 640 σ 0.02 | 640 σ 0.01 | 640 local 32 | 640 local 64 |
| --- | ---: | ---: | ---: | ---: |
| AP50 | 0.484 | 0.606 | 0.520 | 0.474 |
| Precision | 0.509 | 0.589 | 0.574 | 0.500 |
| Recall | 0.549 | 0.647 | 0.608 | 0.549 |
| TP / FP / FN | 28 / 27 / 23 | 33 / 23 / 18 | 31 / 23 / 20 | 28 / 28 / 23 |
| Decoded boxes | 55 | 56 | 54 | 57 |
| Extra overlaps at IoU 0.50 | 7 | 4 | 5 | 5 |
| Mean matched IoU | 0.518 | 0.518 | 0.573 | 0.527 |
| Aircraft AP50 | 0.395 | 0.381 | 0.414 | 0.262 |
| Tug AP50 | 1.000 | 1.000 | 1.000 | 1.000 |
| Worker AP50 | 0.473 | 0.627 | 0.541 | 0.502 |
| Safety-vest AP50 | 0.554 | 0.763 | 0.642 | 0.522 |
| Cone AP50 | 0.000 | 0.257 | 0.000 | 0.086 |

Cone AP50 is nonzero for the first time on this four-image set, at 0.257, and only on the unchanged decoder with sigma 0.01. One of the four cones is a detection. The 32 px local head returns cone AP50 to zero. Tug stays perfect in every run. Worker and safety-vest carry most of the sigma 0.01 gain. Aircraft stays near 0.38 on the two unchanged runs and falls to 0.262 when the crop grows to 64 px.

False positives remain. The best run has 23 false positives and only 4 extra predictions that also overlap a truth at IoU 0.50, so the false positives are mostly new boxes rather than duplicates of a matched object. Maximum predictions on one truth is 2.

### Geometry in source pixels

The 320 baseline column is the published v0.2.2 seed-4101 checkpoint reloaded and scored with the same matcher as the 640 runs. Its detection AP50, precision, and recall are the published 0.453, 0.500, and 0.510. The published narrow center of 1.38 network px is 2.76 source px; this reload's median is 2.66 source px. The 320 local center of 0.72 network px is 1.44 source px.

| | 320 baseline | 320 local 32 | 640 σ 0.02 | 640 σ 0.01 | 640 local 32 | 640 local 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Narrow recall at IoU 0.50 | 0.36 | 0.50 | 0.42 | 0.53 | 0.50 | 0.44 |
| Narrow median IoU | 0.390 | — | 0.380 | 0.521 | 0.585 | 0.338 |
| Narrow median center, source px | 2.66 | 1.44 | 2.89 | 2.89 | 2.58 | 3.09 |
| Narrow center / short side | 0.60 | — | 0.70 | 0.40 | 0.32 | 0.56 |
| Narrow width ratio | 1.47 | 1.21 | 1.53 | 1.10 | 1.22 | 1.21 |
| Narrow height ratio | 0.97 | — | 1.15 | 0.99 | 1.09 | 1.06 |
| Narrow mass inside the box | 0.048 | — | 0.050 | 0.228 | 0.204 | 0.175 |
| Wide recall at IoU 0.50 | 0.93 | 0.93 | 0.93 | 1.00 | 1.00 | 0.87 |
| Wide median IoU | 0.840 | — | 0.850 | 0.732 | 0.897 | 0.792 |
| Wide median center, source px | 0.77 | — | 3.13 | 3.32 | 3.69 | 4.34 |
| Wide center / short side | 0.022 | — | 0.060 | 0.095 | 0.048 | 0.104 |
| Wide width ratio | 0.95 | 0.99 | 0.97 | 0.93 | 1.02 | 0.95 |
| Wide height ratio | 0.94 | — | 1.00 | 0.94 | 1.04 | 0.98 |

The absolute-bandwidth run does not tighten the narrow median center. It stays at 2.89 source px, against 2.66 for the reloaded 320 baseline and 1.44 for the published 320 local head. The AP gain is the width ratio moving from 1.47 to 1.10, the height ratio staying at 0.99, and 19 of 36 narrow boxes crossing IoU 0.50 instead of 13. Object-relative center error on the narrow set falls from 0.60 to 0.40 of the short side because the median object changed, while the median absolute error did not.

Wide recall reaches 1.00. The single wide miss at 320, the 21.0 by 10.7 aircraft on the tug image, is recovered at IoU 0.533. Median wide IoU loosens from 0.84 to 0.73 and the median wide center moves from 0.77 to 3.32 source px. The 316 by 280 aircraft on that image has a 26.7 px center error and IoU 0.80, which pulls the pixel median. Relative to the short side the wide median is 0.095. Every wide box still matches. The 64 px crop is the run that loses wide objects: recall 0.87.

### Visual dependence

Blank permutation L1 stays well above the 0.01 floor: 0.182, 0.174, 0.178, and 0.169 across the four runs. Spatially pooled centers land 166, 166, 167, and 164 px from the objects. The 640 floor used for this check is 80 px. Flip centers are 120, 119, 118, and 124 px. On the best run the three held-out shifts miss by 95, 93, and 206 px, with matched IoU under 0.06. The model still reads the image. One-image joint training does not include flips or shifts, so those errors are the expected behavior of a model fit to four frames.

### Memory, throughput, and latency

The profile ran one training step of the real 4 by 640 batch on the RTX 5070 Ti Laptop GPU before any of the 300-step runs.

| Measurement | Unchanged decoder | Local head, 64 px window |
| --- | ---: | ---: |
| GPU | RTX 5070 Ti Laptop | same device |
| Total memory | 12,820,480,000 bytes | same device |
| Peak of one train step, before the runs | 475,328,512 bytes | 3,794,504,192 bytes |
| Peak across the 300-step run | 528,094,208 bytes | 3,801,950,720 bytes |
| Fits in 12 GB | yes | yes |

| Run | Wall seconds | Steps per second | Eval latency, one 640 image |
| --- | ---: | ---: | ---: |
| Sigma 0.02 | 351 | 0.854 | 41.7 ms |
| Sigma 0.01 | 374 | 0.801 | 40.9 ms |
| Local 32 px | 377 | 0.796 | 64.9 ms |
| Local 64 px | 378 | 0.794 | 52.9 ms |

Memory is not the constraint. The 640 step of the unchanged decoder uses about 0.5 GB. The local head uses about 3.6 GB. The published one-image latency at 320 was 34 ms for the baseline and 35 ms for the local head. A 640 image is 41 ms for the unchanged decoder and 65 ms for the 32 px head. Training throughput is about 0.8 steps per second at batch 4.

## Where the 51 objects moved

Image 0 is the cone anchor, image 1 the large aircraft, image 2 the workers and vests, image 3 the tug. IoU columns are the Hungarian match. The last four columns are the sigma 0.01 decoder: source-pixel center error, that error divided by the short side, and width and height ratios. A row is a recovery when the 320 IoU is under 0.50 and the sigma 0.01 IoU is at least 0.50.

| Image | Index | Class | Source px | Bin | 320 IoU | σ 0.02 | σ 0.01 | Local 32 | Local 64 | Center px | Center / side | Width | Height |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | cone | 5.00 x 17.78 | narrow | 0.431 | 0.380 | 0.539 | 0.244 | 0.572 | 0.65 | 0.13 | 1.66 | 0.84 |
| 0 | 1 | cone | 5.50 x 22.22 | narrow | 0.484 | 0.453 | 0.139 | 0.353 | 0.357 | 4.20 | 0.76 | 1.10 | 0.71 |
| 0 | 2 | cone | 6.50 x 24.89 | narrow | 0.000 | 0.020 | 0.000 | 0.000 | 0.000 | 45.12 | 6.94 | 9.42 | 1.85 |
| 0 | 3 | cone | 3.50 x 14.22 | narrow | 0.397 | 0.265 | 0.306 | 0.190 | 0.036 | 3.26 | 0.93 | 2.29 | 1.06 |
| 0 | 4 | aircraft | 4.50 x 8.89 | narrow | 0.000 | 0.082 | 0.004 | 0.000 | 0.038 | 21.49 | 4.78 | 7.48 | 3.38 |
| 0 | 5 | aircraft | 0.50 x 1.00 | narrow | 0.003 | 0.002 | 0.003 | 0.001 | 0.002 | 2.16 | 4.32 | 28.79 | 13.20 |
| 0 | 6 | aircraft | 362.50 x 431.11 | wide | 0.972 | 0.988 | 0.968 | 0.944 | 0.937 | 2.18 | 0.01 | 0.99 | 0.97 |
| 0 | 7 | aircraft | 88.17 x 34.67 | wide | 0.861 | 0.518 | 0.612 | 0.561 | 0.424 | 9.20 | 0.27 | 0.98 | 1.34 |
| 0 | 8 | worker | 12.00 x 66.67 | narrow | 0.755 | 0.829 | 0.865 | 0.847 | 0.914 | 0.79 | 0.07 | 0.96 | 0.90 |
| 0 | 9 | worker | 11.50 x 38.22 | narrow | 0.383 | 0.823 | 0.539 | 0.806 | 0.729 | 5.98 | 0.52 | 0.77 | 1.01 |
| 0 | 10 | worker | 12.50 x 45.33 | narrow | 0.764 | 0.904 | 0.766 | 0.919 | 0.852 | 2.12 | 0.17 | 0.84 | 0.94 |
| 0 | 11 | worker | 15.50 x 48.00 | narrow | 0.823 | 0.168 | 0.206 | 0.090 | 0.124 | 35.14 | 2.27 | 0.91 | 1.31 |
| 0 | 12 | safety-vest | 12.00 x 21.33 | narrow | 0.783 | 0.870 | 0.824 | 0.781 | 0.890 | 1.02 | 0.09 | 0.92 | 0.96 |
| 0 | 13 | safety-vest | 11.00 x 21.33 | narrow | 0.376 | 0.792 | 0.573 | 0.794 | 0.790 | 3.59 | 0.33 | 0.85 | 0.88 |
| 0 | 14 | safety-vest | 9.00 x 23.11 | narrow | 0.620 | 0.769 | 0.728 | 0.787 | 0.930 | 0.90 | 0.10 | 0.86 | 0.85 |
| 0 | 15 | safety-vest | 11.50 x 19.56 | narrow | 0.019 | 0.223 | 0.534 | 0.347 | 0.642 | 4.59 | 0.40 | 0.89 | 0.97 |
| 1 | 0 | aircraft | 1.50 x 8.00 | narrow | 0.381 | 0.452 | 0.427 | 0.749 | 0.620 | 0.78 | 0.52 | 1.70 | 1.05 |
| 1 | 1 | aircraft | 0.50 x 1.00 | narrow | 0.013 | 0.012 | 0.012 | 0.010 | 0.007 | 1.76 | 3.51 | 9.73 | 8.76 |
| 1 | 2 | aircraft | 447.50 x 392.00 | wide | 0.987 | 0.984 | 0.975 | 0.973 | 0.989 | 1.75 | 0.00 | 1.00 | 0.98 |
| 1 | 3 | worker | 20.50 x 104.00 | wide | 0.768 | 0.961 | 0.875 | 0.983 | 0.951 | 0.46 | 0.02 | 0.93 | 0.94 |
| 1 | 4 | safety-vest | 12.50 x 33.78 | narrow | 0.842 | 0.894 | 0.921 | 0.877 | 0.873 | 0.25 | 0.02 | 0.95 | 0.97 |
| 2 | 0 | aircraft | 2.50 x 1.78 | narrow | 0.032 | 0.018 | 0.031 | 0.038 | 0.044 | 5.67 | 3.18 | 4.75 | 6.78 |
| 2 | 1 | aircraft | 1.50 x 8.00 | narrow | 0.341 | 0.102 | 0.114 | 0.387 | 0.290 | 3.38 | 2.26 | 4.96 | 1.31 |
| 2 | 2 | aircraft | 4.00 x 2.67 | narrow | 0.156 | 0.160 | 0.235 | 0.077 | 0.205 | 0.60 | 0.22 | 1.54 | 2.76 |
| 2 | 3 | aircraft | 5.00 x 1.78 | narrow | 0.031 | 0.022 | 0.046 | 0.065 | 0.031 | 5.60 | 3.14 | 3.14 | 6.87 |
| 2 | 4 | aircraft | 446.00 x 428.44 | wide | 0.990 | 0.990 | 0.979 | 0.971 | 0.965 | 2.13 | 0.00 | 1.00 | 0.98 |
| 2 | 5 | worker | 9.00 x 48.89 | narrow | 0.749 | 0.786 | 0.521 | 0.666 | 0.521 | 3.16 | 0.35 | 1.05 | 0.90 |
| 2 | 6 | worker | 15.00 x 40.00 | narrow | 0.000 | 0.000 | 0.712 | 0.704 | 0.326 | 1.51 | 0.10 | 0.87 | 0.81 |
| 2 | 7 | worker | 9.00 x 52.44 | narrow | 0.624 | 0.714 | 0.561 | 0.822 | 0.809 | 4.66 | 0.52 | 0.95 | 0.86 |
| 2 | 8 | worker | 15.00 x 48.89 | narrow | 0.883 | 0.834 | 0.670 | 0.904 | 0.850 | 2.89 | 0.19 | 0.95 | 1.03 |
| 2 | 9 | safety-vest | 7.50 x 17.78 | narrow | 0.000 | 0.000 | 0.215 | 0.263 | 0.000 | 6.58 | 0.88 | 1.79 | 1.19 |
| 2 | 10 | safety-vest | 8.50 x 14.22 | narrow | 0.081 | 0.601 | 0.702 | 0.282 | 0.333 | 1.34 | 0.16 | 1.02 | 0.99 |
| 2 | 11 | safety-vest | 8.50 x 25.78 | narrow | 0.707 | 0.735 | 0.522 | 0.721 | 0.719 | 2.83 | 0.33 | 1.09 | 0.92 |
| 2 | 12 | safety-vest | 6.00 x 16.89 | narrow | 0.408 | 0.630 | 0.279 | 0.620 | 0.338 | 3.66 | 0.61 | 1.18 | 0.98 |
| 3 | 0 | tug | 41.22 x 26.67 | wide | 0.805 | 0.516 | 0.521 | 0.897 | 0.730 | 8.00 | 0.30 | 0.88 | 1.00 |
| 3 | 1 | tug | 66.70 x 76.00 | wide | 0.883 | 0.930 | 0.642 | 0.773 | 0.845 | 8.88 | 0.13 | 0.86 | 0.77 |
| 3 | 2 | tug | 66.70 x 34.67 | wide | 0.894 | 0.879 | 0.657 | 0.743 | 0.800 | 3.44 | 0.10 | 0.78 | 0.91 |
| 3 | 3 | aircraft | 10.49 x 13.33 | narrow | 0.413 | 0.561 | 0.650 | 0.735 | 0.158 | 1.94 | 0.18 | 1.15 | 0.84 |
| 3 | 4 | aircraft | 20.98 x 10.67 | wide | 0.000 | 0.000 | 0.533 | 0.527 | 0.000 | 5.31 | 0.50 | 0.99 | 1.03 |
| 3 | 5 | aircraft | 29.23 x 26.67 | wide | 0.840 | 0.630 | 0.783 | 0.908 | 0.792 | 2.44 | 0.09 | 0.96 | 0.90 |
| 3 | 6 | aircraft | 7.83 x 8.06 | narrow | 0.262 | 0.760 | 0.444 | 0.585 | 0.856 | 2.48 | 0.32 | 1.05 | 1.03 |
| 3 | 7 | aircraft | 41.97 x 26.67 | wide | 0.700 | 0.797 | 0.565 | 0.768 | 0.764 | 6.35 | 0.24 | 0.83 | 0.93 |
| 3 | 8 | aircraft | 66.70 x 44.00 | wide | 0.803 | 0.850 | 0.676 | 0.828 | 0.734 | 1.15 | 0.03 | 0.79 | 0.86 |
| 3 | 9 | aircraft | 316.43 x 280.00 | wide | 0.950 | 0.968 | 0.797 | 0.895 | 0.918 | 26.74 | 0.10 | 0.95 | 0.94 |
| 3 | 10 | aircraft | 65.20 x 33.33 | wide | 0.768 | 0.738 | 0.732 | 0.927 | 0.757 | 3.32 | 0.10 | 0.84 | 0.93 |
| 3 | 11 | aircraft | 33.56 x 26.67 | wide | 0.803 | 0.799 | 0.851 | 0.903 | 0.648 | 2.38 | 0.09 | 0.91 | 0.99 |
| 3 | 12 | aircraft | 8.24 x 9.28 | narrow | 0.571 | 0.253 | 0.534 | 0.740 | 0.198 | 2.02 | 0.25 | 0.94 | 0.85 |
| 3 | 13 | worker | 7.49 x 20.00 | narrow | 0.000 | 0.149 | 0.354 | 0.242 | 0.160 | 6.70 | 0.89 | 1.24 | 1.71 |
| 3 | 14 | worker | 6.00 x 25.33 | narrow | 0.000 | 0.000 | 0.511 | 0.121 | 0.073 | 2.02 | 0.34 | 1.89 | 1.01 |
| 3 | 15 | worker | 9.74 x 53.33 | narrow | 0.726 | 0.000 | 0.017 | 0.000 | 0.039 | 44.76 | 4.60 | 1.21 | 0.94 |
| 3 | 16 | safety-vest | 8.24 x 18.67 | narrow | 0.648 | 0.321 | 0.873 | 0.826 | 0.704 | 0.09 | 0.01 | 0.89 | 0.98 |

Nine objects cross IoU 0.50 that the 320 baseline missed:

| Image | Index | Class | 320 IoU | σ 0.01 IoU | Source px |
| ---: | ---: | --- | ---: | ---: | --- |
| 0 | 0 | cone | 0.431 | 0.539 | 5.0 x 17.8 |
| 0 | 9 | worker | 0.383 | 0.539 | 11.5 x 38.2 |
| 0 | 13 | safety-vest | 0.376 | 0.573 | 11.0 x 21.3 |
| 0 | 15 | safety-vest | 0.019 | 0.534 | 11.5 x 19.6 |
| 2 | 6 | worker | 0.000 | 0.712 | 15.0 x 40.0 |
| 2 | 10 | safety-vest | 0.081 | 0.702 | 8.5 x 14.2 |
| 3 | 3 | aircraft | 0.413 | 0.650 | 10.5 x 13.3 |
| 3 | 4 | aircraft | 0.000 | 0.533 | 21.0 x 10.7 |
| 3 | 14 | worker | 0.000 | 0.511 | 6.0 x 25.3 |

Two narrow workers that were correct at 320 fall below 0.50: image 0 index 11, from 0.823 to 0.206 with a 35 px center, and image 3 index 15, from 0.726 to 0.017 with a 45 px center. Net change is seven additional Hungarian matches. Detection true positives move from 26 to 33. The one-count gap between 34 Hungarian matches and 33 true positives is the usual difference between assignment and confidence-ranked matching.

The 17 objects still under IoU 0.50 are all narrow. They split into three measured groups.

Two aircraft are 0.5 by 1.0 source px, one on the cone image and one on the large-aircraft image. Their IoU stays under 0.02 and their width ratios are 29 and 10. They were already under 1 px after the 320 letterbox. Doubling the input does not give them a pixel of appearance.

Four matches have centers beyond 20 source px: the 6.5 px cone at 45 px with width ratio 9.4, the 4.5 px aircraft at 21 px with width ratio 7.5, and the two workers lost from the 320 model at 35 px and 45 px. These are coarse-search failures. A local window around the predicted center does not contain the object, and both crop sizes leave them under IoU 0.13.

The other eleven have centers inside 7 px. Several already have a width ratio near 1 and still miss IoU 0.50: the 5.5 px cone at IoU 0.14 with width ratio 1.10, the 6 px vest at IoU 0.28 with width ratio 1.18, and the 7.8 px aircraft at IoU 0.44 with width ratio 1.05. The 4 by 2.7 aircraft has a 0.6 px center and width ratio 1.54, so the miss is the box rather than the search. The remaining members of this group are small aircraft and one worker whose width ratios run from 1.2 to 5.0.

## Local refinement at 640

The local branch is the v0.2.4 stride-2 residual: a crop of the stride-2 map, resampled to 16 by 16, conditioned on the query, last layer zero, offset bounded to half the window, log-size clamped to ±2. It was trained only after both unchanged decoders had finished, and only with the winning sigma of 0.01. The two windows are the absolute 32 px extent used at 320, and 64 px, which is the same fraction of the 640 frame that 32 px was of the 320 frame.

Neither window beats the plain decoder. The 32 px head reaches AP50 0.520. It does move individual near-misses: the 1.5 by 8 aircraft on the large-aircraft image goes from IoU 0.43 to 0.75, the 7.8 px aircraft on the tug image goes from 0.44 to 0.59, and the 6 px vest goes from 0.28 to 0.62. The same head drops the recovered cone back under 0.50, returns cone AP50 to 0, and lowers worker and vest AP enough that the macro score falls by 0.086. The 64 px head reaches AP50 0.474, narrow recall 0.44, and wide recall 0.87. The crop that preserves the old image-relative extent is the worse of the two, and it is the run that gives back a wide object.

The 32 px crop is not the right window at 640, and the window that matches the old relative extent is worse. Parameter growth of 13,668 is enough to implement the head. The head's per-object wins do not survive as a set.

## Why the other seeds were not run

A configuration was treated as promising when its seed-4101 four-image AP50 reached 0.75. The historical spread of this decoder on these four images is 0.435 to 0.523. A spread of that size applied to 0.606 stays near 0.69 and cannot reach 0.90. Gate 1, seeds 4102 and 4103, and the sixteen-image gate were therefore not started. The decision string stored with the runs is: no 640 px configuration reached AP50 0.75 on seed 4101.

## Architecture decision

Native resolution produced a real gain, and only together with the original 6.4 px Gaussian. Local refinement at that same setting produced a loss. The condition for leaving the query decoder was that both would fail to move detection. The decoder moved detection by 0.15 AP50 and still missed the gate.

The remaining blocker is the 17 narrow objects under IoU 0.50. Four of them are coarse, two of them are half a pixel wide, and eleven are already within 7 px of the prediction. The local residual is the within-cell correction a dense head would apply at the predicted center. It was given the early stride-2 map, which the v0.2.4 probe can read to 0.21 px on a synthetic rectangle, and on these real boxes it lowered the set. A standalone multi-scale anchor-free CNN would change the search for the four coarse misses. Four objects cannot close a 0.29 AP50 gap, and the half-pixel boxes have no appearance for a denser grid to read. The eleven local misses are the same failure the crop already had in its window.

That is the measured reason to stop. A dense detector is not the next implementation. Another query head, another loss weight, and another crop size are not the next implementation either. The v0.2.3 geometry oracle remains the ceiling on these labels: replacing the matched box with ground truth is AP50 0.976 to 0.980, so the annotations are consistent and the predictor is what falls short. The research baseline stays v0.2.1 at the published 320 px checkpoints. Production detection and the YOLO11m weights were not touched.

## Preserved artifacts

Checkpoints for this experiment are under `backend/data/external/runs/sanity/v2/native/`, stamped `0.2.5-baseline` or `0.2.5-local`, with sigma, window, and input size stored beside the weights. The v0.2.2 stability checkpoints, the v0.2.1 recovery checkpoints, and the v0.2.3 and v0.2.4 checkpoints were not overwritten.

Overlays for all four seed-4101 runs are in `docs/research/airportvisionnet-v0.2.5-overlays/`. The machine-readable record, including every per-object row and the 320 reload, is `docs/research/airportvisionnet-v0.2.5-native.json`.

Tests covering this experiment, re-run after the training finished and passing: token count 8,400 at 640 and 2,100 at 320, identity letterbox of a 640 frame, Gaussian bandwidth of 12.8 px and 6.4 px, stride-8 cell 0 at pixel 4, zero-residual preservation of the v0.2.1 box, and stride-4 remaining computed and untokensized at 822,407 parameters. The library version string remains `0.2.1`.
