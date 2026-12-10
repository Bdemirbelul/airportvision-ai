# AirportVisionNet v0.4.0 — Spatial redesign

The Medium decoder already memorizes one, four, and sixteen training images. Replacing its center with a stride-4 window, image-conditioned queries, or a reference-point residual makes that memorization worse. None of the four variants met the predeclared gate, so the 1,024-image run and the 10.1M model were not trained.

## Decision

| Question | Result |
| --- | --- |
| Stride-4 local access | **NO-GO.** Sixteen-image median center error is 82.2 px against the Medium control at 0.97 px. |
| Image-conditioned queries | **NO-GO.** The one-image center stays within 2 px of Medium. Sixteen-image AP50 falls from 0.730 to 0.297. |
| Reference-point residual | **NO-GO.** Sixteen-image AP50 is 0.493 and the center error is 7.54 px, both behind Medium. |
| Combined spatial decoder | **NO-GO.** Sixteen-image center error is 28.2 px and small-object AP50 is 0. |
| Localization transfer | **NO-GO.** The new readouts are already worse on images they train on. |
| Small-object detection | **NO-GO.** Medium sixteen-image small AP50 is 0.797. The best new variant is 0.100. |
| Large capacity scaling | **NOT RUN.** The 10,066,520-parameter model fits in 2.24 GB and was not trained. |
| Full-dataset eligibility | **NO-GO.** |
| 1,024-image training | **NOT RUN.** |
| Multi-seed robustness | **NOT ESTABLISHED.** |
| Airport context | **NOT RUN.** |
| Final test split | **UNTOUCHED.** |
| Production deployment | **NO-GO.** |

## 1. What was preserved

Commit `76abe07`. Nano and the Medium epoch-30 checkpoint were not overwritten. Production YOLO11m was not changed. The test split was not opened. No pretrained weights were loaded. The frozen manifest fingerprint remains `8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843`.

The capacity-matched control is a fresh Medium model, seed 4101, trained with the same clip of 1.0, the same flip probability of 0.5, and the same step budget as each ablation. The historical Medium validation row, AP50 0.028928, is the unsolved 1,439-image baseline. This sprint did not rescore it.

## 2. Spatial formulation

Let an image have width `S`. A stride-4 map has `S/4` cells. Dense attention over that map would use 25,600 tokens at 640 px. The local window does not do that.

The window is a 7 by 7 lattice, radius 3, spacing 16 px:

```text
p_{q,k} = clamp(a_q + Δ_k, 0, 1)
Δ_k ∈ {-48, -32, -16, 0, 16, 32, 48}^2 px / S
```

There are 49 samples. Features at `p_{q,k}` are bilinear samples, so the anchor `a_q` receives a gradient. The local center is the head-averaged softmax expectation of those 49 coordinates. The attention loss uses the same per-query coordinates. A shared token list is no longer required.

Image-conditioned references use the stride-8 map. A 1 by 1 objectness convolution adds one logit at every cell:

```text
r_q = softmax(q_embed · token + objectness) · cell_center
query_q = q_embed + Linear(sample(feature, r_q))
```

The reference residual keeps the center inside the image:

```text
center = sigmoid(inverse_sigmoid(base) + residual_xy)
```

A zero residual leaves `base` unchanged. Width and height stay independent sigmoid outputs. For the reference-only ablation, `base` is a learned 8 by 8 grid. For the combined model, `base` is the stride-4 expectation around the image-conditioned reference.

The Nano and Medium decoders are unchanged. Their center is still the stride-8/16/32 attention expectation.

## 3. Capacity and hardware

Device: NVIDIA GeForce RTX 5070 Ti Laptop, 12 GB. The profile is the existing four-image protocol. Batch 4 fits for every variant, including Large. No gradient accumulation was required.

| Model | Parameters | Forward | Backward | One-image inference | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium control | 5,301,735 | 50.1 ms | 159.2 ms | 31.2 ms | 1.52 GB | 1.77 GB |
| Stride-4 | 5,589,735 | 59.2 ms | 187.6 ms | 56.2 ms | 1.46 GB | 1.73 GB |
| Queries | 5,326,664 | 42.9 ms | 154.0 ms | 47.4 ms | 1.58 GB | 1.76 GB |
| Reference | 5,301,863 | 52.6 ms | 178.9 ms | 50.9 ms | 1.52 GB | 1.73 GB |
| Combined | 5,614,664 | 54.4 ms | 171.7 ms | 52.2 ms | 1.51 GB | 1.76 GB |
| Large | 10,066,520 | 67.5 ms | 172.0 ms | 62.5 ms | 1.90 GB | 2.24 GB |

Large widens the convolutional backbone to stem 64 and stages (128, 192, 320) at depth 2. The decoder dimension stays 256. Decoder width was not increased.

## 4. Medium gradient balance

Four training batches from the frozen epoch-30 checkpoint, with the training loss weights. Means over the four batches:

| Term | Loss value | Gradient norm | Encoder norm | Decoder norm |
| --- | ---: | ---: | ---: | ---: |
| Classification | 0.227 | 9.02 | 8.33 | 3.38 |
| Box L1, weight 5 | 0.204 | 3.72 | 2.92 | 2.16 |
| GIoU, weight 2 | 0.762 | 10.25 | 9.47 | 3.80 |
| Attention | 3.035 | 5.49 | 5.34 | 1.26 |
| Total | 4.228 | 19.93 | 18.64 | 6.67 |

Attention is about 72% of the scalar loss and about 28% of the gradient norm. GIoU carries the largest gradient. The cosines are positive: attention against classification is 0.083, attention against GIoU is 0.251, and GIoU against the total is 0.796. The losses are not pointing in opposite directions. A total norm near 20 means a clip of 1.0 keeps about 5% of the step, which matches the Medium training median of 0.049. Clip 10 was not repeated.

## 5. Qualification rule

The rule was written to `config.json` before the ablation scores existed.

A variant qualifies for the 1,024-image run only when all of these hold:

- The one-image median center error is within 2 px of the Medium control.
- The sixteen-image center improves by more than 2 px, or sixteen-image AP50 improves by more than 0.05.
- The run is finite and peak allocated memory stays under 10 GB.

Budgets, shared by every variant: 400 steps on 1 image, 400 steps on 4 images, 800 steps on 16 images. The images are the first 16 entries of the frozen manifest. Seed 4101. Clip 1.0. No optimizer reset on these short runs. The first queries and combined attempts failed an fp16 parameter cast and were rerun after the cast was fixed. The table below is the completed rerun.

## 6. Measured ablations

Sixteen images is the decision set. One and four images show whether the model can memorize at all.

| Variant | 1-image AP50 | 1-image center | 4-image AP50 | 4-image center | 16-image AP50 | 16-image AP50–95 | 16-image center | 16-image small AP50 | 16-image proposal recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Medium control | 0.851 | 0.32 px | 0.902 | 0.73 px | 0.730 | 0.492 | 0.97 px | 0.797 | 0.879 |
| Stride-4 | 0.779 | 2.48 px | 0.068 | 46.2 px | 0.168 | 0.044 | 82.2 px | 0.0026 | 0.149 |
| Queries | 0.723 | 0.81 px | 0.627 | 3.38 px | 0.297 | 0.066 | 7.78 px | 0.100 | 0.496 |
| Reference | 0.056 | 5.21 px | 0.272 | 9.81 px | 0.493 | 0.324 | 7.54 px | 0.049 | 0.362 |
| Combined | 0.779 | 8.08 px | 0.058 | 9.66 px | 0.300 | 0.121 | 28.2 px | 0.000 | 0.177 |

Medium’s sixteen-image P90 and P95 center errors are 2.62 px and 3.37 px. Stride-4’s P90 is 204 px. The combined model’s P90 is 75.8 px. Reference is the closest new center, at P90 21.2 px, and it still trails Medium by 6.6 px at the median.

Small-object proposal recall on the sixteen images is 0.819 for Medium, 0.309 for queries, 0.138 for reference, 0.021 for stride-4, and 0.021 for the combined model. The stride-4 window does not recover small objects. Once the anchor is off the object, the 49 samples stay inside a ±48 px box and the center cannot leave it.

Every logged ablation step was clipped. Combined clip scales at the end of the sixteen-image run are about 0.006. The control’s final clip scale is 0.067. The new models are not failing because the clip was removed.

Peak allocated memory on the sixteen-image runs is 1.28 GB for Medium and stride-4, 1.28 GB for reference, and 1.36 GB for queries and the combined model.

## 7. What was not trained

No variant qualified. The 1,024-image, 30-epoch run was not started. Seeds 4102 and 4103 were not started. Large was profiled and not trained. The acceptance thresholds, validation AP50 ≥ 0.10, AP50–95 ≥ 0.05, recall ≥ 0.20, and median center ≤ 50 px, were not lowered and were not measured on a new 1,439-image model.

## 8. Tests and files

`tests/test_spatial.py` checks the residual identity, the 49-sample window, flip-consistent sampling, reference gradients, per-query attention coordinates, and an fp16 forward of the conditioned models. `tests/test_medium.py` still requires Nano at 822,407 parameters and Medium at 5,301,735. Both files passed.

Run directory: `backend/data/external/runs/sanity/v2/spatial-redesign/`. Overlays for the sixteen-image models are under `overlays/`. Sixteen-image checkpoints are `sixteen-control.pt`, `sixteen-stride4.pt`, `sixteen-queries.pt`, `sixteen-reference.pt`, and `sixteen-spatial.pt`. They are not the Medium epoch-30 checkpoint.

The resume command, from `backend`, reloads the finished scores and does not start a 1,024-image run:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.spatial_train
```
