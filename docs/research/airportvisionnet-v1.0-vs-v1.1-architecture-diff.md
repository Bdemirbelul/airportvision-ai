# AirportVisionNet v1.0 B1 versus v1.1 Large

Audit date: 2026-12-14. Source of truth is the code on `research/v1.0-architecture` at the Phase 6 results commit `11f5c6a`, plus the frozen campaign reports. This diff compares the network that produced Campaign B1 `update-2000.pt` with the network that produced `v11-large-reference/update-8000.pt`.

B1 is stride-frame Base, 14,358,116 parameters. v1.1 Large is reference-frame Large, 23,450,432 parameters. The backbone family is the same. The training recipe is not.

## Shared detector

Both models are `AirportVisionNetV1` (`backend/app/research/airportvisionnet/v1/model.py`).

| Piece | Implementation | Same in B1 and v1.1 Large |
| --- | --- | --- |
| Stem | Two 3×3 convolutions, first stride 2. `Backbone.stem` in `backbone.py` | Yes |
| Downsampling | One stride-2 `ConvNormAct` per stage | Yes |
| Blocks | `LargeKernelBlock`, kernel 7, expansion 2 | Yes, width and depth differ |
| Normalization | `GroupNorm`, `norm_groups` in `config.py` | Yes |
| Activation | SiLU in `ConvNormAct` | Yes |
| Strides | P2–P5 = 4, 8, 16, 32 | Yes |
| Neck | FPN-style fusion. `fusion_depth` is 1 on Base and 2 on Large | Width and depth differ |
| Towers | Shared classification tower and box tower, two `ConvNormAct` each. `DetectionHeads` | Width differs |
| Classification | 3×3 conv, one logit per class, sigmoid score. No second quality head | Yes |
| Box regression | Categorical distance, `reg_max` 32, plus a 2-channel half-cell offset | The distance unit differs |
| DFL | `distribution_focal` in `losses.py`. Targets outside the bins raise | Yes |
| Decode budget | 300 candidates per class, 300 detections, NMS IoU 0.5, no confidence floor | Yes |
| Augmentation contract | Flip policy on train, no test-time augmentation | The B3 zoom was not used in B1 or v1.1 |

`heads.py` states why there is no second quality head: v0.5.1 showed that multiplying a quality probability by the class probability made training and inference describe different quantities once the class target itself was an IoU.

## What actually changed

### 1. Width, depth, and parameter count

| | B1 | v1.1 Large |
| --- | --- | --- |
| Profile | `base_config` | `large_config` via `v11_config("large")` |
| Stem / stages / fused | 48 / (96, 192, 320, 448) / 160 | 64 / (128, 256, 384, 512) / 192 |
| Depths | (3, 4, 6, 3) | (3, 4, 6, 3) |
| Fusion depth | 1 | 2 |
| Drop path | 0.05 | 0.1 |
| Parameters | 14,358,116 | 23,450,432 |

Source: `registry.py`; counts in `airportvisionnet-v1.1-phase3-detection-head-optimization.md` and the Phase 5 preflight. The 528-parameter difference between stride Large (23,449,904) and reference Large is `4 levels × 4 sides × 33 bins` (`v11_level_bias_parameters`).

Why: Phase 5 froze a capacity control. Base scratch (14,358,644) was the matched-width arm.

Independently measured: yes, at update 2,000, same seed, same v1.1 recipe. Large AP50 0.009844 versus Base 0.007547. Both remain below B1. Capacity was measured inside v1.1. It was not measured as the cause of the gap to B1.

Could it explain the regression: no. The larger model is the weaker one relative to B1, and the smaller v1.1 model is weaker still. Files: `registry.py` `base_config`, `large_config`, `v11_config`.

### 2. Reference-frame distances and level bias

B1 uses `distance_frame="stride"`. A bin is one stride of the current canvas. `distance_unit` returns 1.

v1.1 uses `distance_frame="reference"`, `reference_canvas=640`. A bin is one stride of the 640 canvas. Decode multiplies by `canvas / 640`. At 640 the unit scale is 1, so a centered box has the same bin index as the stride frame. `level_distance_bias` is a zero-initialized per-level residual on the distance logits (`heads.py`).

Why: Phase 1 and Phase 2. The same B1 weights, scored at 960, fell from canvas-space AP50 0.045821 to 0.013342 because the target bin index grew by 1.5. `airportvisionnet-v1.1-phase1-architecture-audit.md`.

Independently measured: the failure of stride weights at 960 was measured (B3 initialization score, then the source-space rescore). No run trained the reference frame while holding the B1 objective, initialization, and learning rate fixed. The 640 regression happened where the unit scale is already 1, so the 960 bin-growth bug does not explain the 640 AP drop.

Could it contribute: yes, through the assignment bonus below, and through the 528 new parameters starting at zero. It does not, by itself, rescale 640 targets.

### 3. Target assignment

`assign_image` in `assignment.py` is shared code. Two branches differ when `distance_frame` is `reference`:

- Nominal object size is `canvas size / unit_scale`. At 640 this equals the stride-frame size. At 800 and 960 it is the reference-canvas size, which is the intended scale rule.
- The preferred-level bonus is 1.0 in the reference frame and 0.01 in the stride frame (`assignment.py` around the `bonus` assignment). The comment in that function says 0.01 does not overcome the geometric preference for a coarser stride, and 1.0 does.

Why: Phase 2 wanted the nominal level filled before other levels once distances were resolution-stable.

Independently measured: no training ablation. At the primary canvas of 640 the size ranges match and the bonus does not. That bonus is a real assignment change on the metric that failed.

Could it contribute: plausible for which feature level receives the positive, including cones. Cone pre-topk recall fell from 0.667820 to 0.577855. Aircraft pre-topk stayed high (0.947390 to 0.939759). The bonus is not a sufficient explanation of the aircraft AP drop.

### 4. Classification objective

The loss function in `losses.py` is the same file. The active strategy is not.

| | Campaign A | B1 | v1.1 Base and Large |
| --- | --- | --- | --- |
| `background_strategy` | `quality_focal` | `hard_negative_per_class` | `quality_focal` |
| Negative set | Every supervised background cell | About 3 hard cells per positive, per class | Every supervised background cell |
| Positive class weights | None | `inverse_sqrt`, cap 8 | None (`--class-balance none`) |
| Sampler | Uniform | `class_balanced`, 6,870 draws | Uniform |

`quality_focal` is `|t - σ(z)|^γ * BCEWithLogits`, γ = 2. Positive `t` is the detached IoU. Negative `t` is 0. The reported classification loss is the mean over positives plus the mean over negatives (`losses.py` `detection_loss`).

Why v1.1 went back to `quality_focal`: Phase 5 froze “optional learning strategies disabled.” Those strategies were the ones Campaign B used to move AP50 from 0.038944 to 0.045821. The code comment in `learning.py` says the default remains the Campaign A objective.

Independently measured: B1 versus Campaign A is the measurement of this objective, on a warm start, at learning rate 1e-5, on the stride Base model. It is not a measurement on v1.1. The v1.1 arms did not repeat B1’s strategy.

Could it explain the regression: this is the change with the strongest support. See the root-cause matrix. High-confidence false positives per image at score 0.50 are 16.08 for source-space B1 and 479.30 for Large update 8,000. Averaging the negative term over every easy cell dilutes the gradient on the rare high-score background cells. Hard-negative mining does the opposite.

A constant positive class weight cancels inside a single-class micro-batch because the positive term divides by the sum of the weights (`learning.py` `positive_class_weights`, and the B1 results note). v1.1 did not use those weights, so cancellation is not the v1.1 defect. It is a limit on how much of B1’s class-balance effect the loss could have delivered.

### 5. Initialization and optimization

| | B1 | v1.1 Large |
| --- | --- | --- |
| Weights | Campaign A `update-8000.pt` | Fresh initialization |
| Optimizer state | New AdamW. Campaign A moments were not loaded | New AdamW |
| Peak learning rate | 1e-5 | 1e-4 |
| Warmup | 100 updates | 500 updates |
| Schedule length | 2,000 (the budget) | 8,000 |
| Floor | 1e-6 | 1e-5 (`min_lr_ratio` 0.1) |
| Updates | 2,000 | 8,000 |
| Weight decay | 0.05, AdamW | 0.05, matrix decay |
| Batch | Micro-batch 1, accumulation 8 | Same |
| Precision | BF16 autocast, FP32 validation | Same |
| Seed | 4101 | 4101 |
| Resolution | 640 only | 640, 800, 960 with weights 225, 144, 100 |
| Loss coefficients | 1, 2, 0.5, 1 | Same |

Why: Phase 4 and Phase 5 wanted a longer cosine, a higher peak, and resolution coverage. The preflight recorded the commands. v1.1 did not compress the cosine for the 2,000-update Base arm.

Independently measured: no. The learning-rate ratio between the arms is 10 at the peak. B1 had already learned aircraft localization before its own 2,000 updates. v1.1 had not.

Could it contribute: yes. A soft IoU target on a randomly initialized box is near zero, so early positive classification looks like background. B1 started from a checkpoint whose aircraft AP50 was already 0.342. That interaction is inferred from the objective and the training history. It was not isolated in a warm-start of v1.1.

### 6. Decoding and coordinates

`decode_detections` still uses the official 300 / 300 budget and class-wise NMS at 0.5. Ranked AP has `confidence_floor = null`.

The evaluation coordinate change is real and was measured. Historical A/B1/B3 scores used canvas coordinates and `align_corners=True`. The Phase 6 source-space rescore of the same B1 file, with `align_corners=False`, is AP50 0.045924 versus the published 0.045821. The protocol shift is about 0.0001. The v1.1 gap is about 0.026. The new scorer does not explain the regression.

Candidate recall is canvas-frame and is not AP. Large update 8,000 overall pre-topk / post-topk / post-NMS is 0.886633 / 0.691635 / 0.590371, against B1 0.897660 / 0.747041 / 0.654519 (`stage-recall-8000.json`, `airportvisionnet-v1.1-phase6-b1-source-space-baseline.json`).

## What should not be blamed on “the new architecture”

The stem, residual block, GroupNorm, SiLU, strides, shared towers, DFL, GIoU, QFL formula, loss coefficients, candidate cap, and NMS are the same family. v1.1 Large is a wider, deeper instance plus a reference-frame distance and a different training history. Treating the whole of v1.1 as one rejected design overstates what the campaign identified.
