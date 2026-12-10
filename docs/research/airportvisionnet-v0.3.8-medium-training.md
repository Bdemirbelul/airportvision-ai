# AirportVisionNet v0.3.8 — Medium training

Medium was trained from random initialization for 30 epochs on the frozen 1,024-image manifest. The selected checkpoint is epoch 30. Validation AP50 rose from the Nano baseline of 0.0118219 to 0.028928, precision rose from 0.112934 to 0.360544, and false positives fell from 6,920 to 1,880. Those gains miss the predeclared meaningful thresholds. A matched retraining with gradient clip 10 was worse. The 6,825-image pilot was not started.

## Decision

| Question | Result |
| --- | --- |
| Historical Nano qualification | **GO.** Nano weights, the Nano recipe, and the production YOLO11m pipeline were not modified. |
| Medium architecture verification | **GO.** 5,301,735 parameters. Analytical MACs 11,372,986,368. |
| Medium hardware qualification | **GO.** Batch 4 fits in 12 GB. Loss, gradients, and the checkpoint round-trip were finite. |
| Medium training | **COMPLETE.** 30 epochs, 7,680 updates, one optimizer reset. |
| Independent validation | **COMPLETE.** Full 1,439-image development split at epochs 0, 5, 10, 20, and 30. |
| Capacity scaling benefit | **INCONCLUSIVE.** Absolute validation gains are real and remain below the meaningful bar. |
| Visual representation improvement | **CONFIRMED** for the frozen probes. Balanced class accuracy stays low. |
| Localization transfer | **NO-GO.** Training center error is 2.61 px. Validation center error is 71.55 px. |
| Small-object improvement | **NO-GO.** Validation small-object AP50 is 0.001849. |
| Meaningful validation improvement | **NO-GO.** AP50, AP50–95, recall, and center error all miss their thresholds. |
| Optimization recovery | **NO-GO.** Clip 10 lowered validation AP50 to 0.012965. |
| Full-dataset eligibility | **NO-GO.** |
| Full-dataset pilot | **NOT RUN.** |
| Larger architectural redesign | **YES.** Another width increase is not the next experiment. |
| Airport context | **NOT RUN.** |
| Multi-seed robustness | **NOT ESTABLISHED.** |
| Final test split | **UNTOUCHED.** |
| Production deployment | **NO-GO.** |

## 1. Starting state

The worktree was on commit `76abe07`, dirty with the v0.3.5–v0.3.7 research tree. No Medium checkpoint existed. No other GPU training process was running. The S2 comparison prepared at the end of v0.3.7 was not started.

The Nano control is the completed v0.3.6 horizontal-flip run, checkpoint `backend/data/external/runs/sanity/v2/spatial-equivariance-augmentation/seed-4101-epoch-20.pt`, step 5,120. Its validation row is AP50 0.0118219, AP50–95 0.00220839, precision 0.112934, recall 0.118478, median center 79.871 px, small-object AP50 2.23075e-05, aircraft AP50 0.19899, 881 true positives, 6,920 false positives, 6,555 false negatives, and 34 of 63 sequences at AP50 0. Its training AP50 on the same 1,024 images is 0.155356, with median center error 5.898 px.

The manifest is the existing v0.3.5 file. Rule `v0.3.5-coverage-1024-v1`. Fingerprint `8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843`. It resolved to 1,024 training images and 1,439 validation images. The subset was not rebuilt.

Targets were written to `medium-training/config.json` before the GPU profile and before the first optimizer step.

## 2. Architecture

The existing `medium_config()` was instantiated. No second Medium was defined.

| Item | Value |
| --- | --- |
| Parameters | 5,301,735 |
| Stem / stages / residual depth | 48 / (96, 160, 256) / 1 |
| Fused channels | 96 |
| Decoder dimension, heads, layers, FFN | 256, 8, 3, 512 |
| Queries / tokens / input | 64 / 8,400 / 640 |
| Foreground classes | 18, plus the no-object logit |
| Encoder backbone | 2,379,984 |
| Feature pyramid | 385,536 |
| Token projection | 74,496 |
| Decoder layers | 2,372,864 |
| Class head / box head | 4,883 / 66,820 |
| Analytical MACs | 11,372,986,368 |

Channel counts are divisible by the GroupNorm group count of 8. The decoder dimension is divisible by 8 heads, so the head dimension is 32. The center is still the last-layer head-averaged attention expectation. Stride 4 is computed and is not tokenized. The parameter count matches the expected 5,301,735 with no discrepancy. The MAC figure is the analytical estimate in `mac_estimate`, not a CUDA profiler.

Component weights are not a subset of Nano. Medium was not initialized from the Nano checkpoint.

## 3. Hardware

Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12,227 MB. The profile is the existing protocol: three warmup steps, then one synchronized forward, backward, and optimizer step on four 640 px images, then one-image inference. Those weights were discarded. A separate two-step smoke test used the training criterion, saved `qualification.pt`, restored it with the exact loader, and deleted the file. Both smoke losses were finite (16.304 and 17.604).

| Measurement | Nano | Medium |
| --- | ---: | ---: |
| Forward | 50.48 ms | 47.53 ms |
| Backward | 163.87 ms | 177.33 ms |
| Optimizer | 8.48 ms | 9.55 ms |
| One-image inference | 41.21 ms | 49.01 ms |
| Peak allocated | 575,446,528 | 1,521,470,976 |
| Peak reserved | 706,740,224 | 1,721,761,792 |

Batch 4 fits. No microbatch and no resolution change were required. GroupNorm does not depend on the batch, so the batch-4 updates are the normalization behavior of this architecture. The profile is fp32. Training uses the same fp16 autocast path as the Nano flip run, and its peak allocated memory was 1,311,094,784 bytes. Measured step time does not scale with the 5.9× analytical MAC ratio.

## 4. Training

Run directory: `backend/data/external/runs/sanity/v2/medium-training/`.

Seed 4101, AdamW, learning rate 1e-4, betas (0.9, 0.999), weight decay 1e-4, clip 1.0, one reset at step 300, horizontal flip probability 0.5, attention sigma 0.01, score threshold 0.05. Batch groups and the flip generator use the same seed as the Nano flip run. Flip exposures were 15,450 of 30,720 images, fraction 0.503, the same count recorded for Nano.

The loop ran all 7,680 updates. It was not stopped for low AP. The logged average at step 7,600 is 3.69 images per second, and that clock includes the milestone evaluations. The training-loop elapsed time in `status.json` is 8,988 s. Every logged update was clipped. The median clip scale is 0.04905. The learning rate stayed 1e-4. Step 7,600 loss is 4.570, of which attention is 3.225, GIoU 0.464, classification 0.172, and box L1 0.049. The gradient norm is 17.63, the update-to-weight ratio is 0.000517, and the weight norm is 98.13. No non-finite loss occurred.

The 32-image training probe at epoch 30 has AP50 0.459 and median center error 2.73 px. The full 1,024-image training score of the selected checkpoint is AP50 0.434095, AP50–95 0.201801, precision 0.482789, recall 0.721351, median center 2.611 px, small-object AP50 0.316874, and matched-class accuracy 0.982783. Medium fits the training set more strongly than Nano. That is not a validation result.

## 5. Matched epochs

Unrestricted development validation, 1,439 images, 7,436 objects.

| Epoch | Nano AP50 | Medium AP50 | Nano AP50–95 | Medium AP50–95 | Nano center | Medium center |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 128.049 | 126.111 |
| 5 | 0.005454 | 0.016808 | 0.001500 | 0.004738 | 89.773 | 71.305 |
| 10 | 0.009027 | 0.015783 | 0.002172 | 0.003649 | 84.604 | 74.564 |
| 20 | 0.011822 | 0.012955 | 0.002208 | 0.002362 | 79.871 | 75.868 |
| 30 | 0.009003 | 0.028928 | 0.001567 | 0.007913 | 73.601 | 71.555 |

Nano's selected checkpoint is epoch 20. Medium's selected checkpoint is epoch 30, by highest validation AP50–95, then AP50, then the earlier step. Epoch 5 was ahead of epoch 20, and epoch 30 was ahead of both.

## 6. Selected comparison

| Metric | Nano | Medium | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Parameters | 822,407 | 5,301,735 | +4,479,328 | +545% |
| Training AP50 | 0.155356 | 0.434095 | +0.278739 | +179% |
| Validation AP50 | 0.0118219 | 0.028928 | +0.017106 | +145% |
| Validation AP50–95 | 0.00220839 | 0.00791316 | +0.005705 | +258% |
| Precision | 0.112934 | 0.360544 | +0.247610 | +219% |
| Recall | 0.118478 | 0.142550 | +0.024072 | +20.3% |
| Median center error | 79.871 px | 71.555 px | −8.316 px | −10.4% |
| Small-object AP50 | 2.23075e-05 | 0.00184906 | +0.001827 | not used |
| Inference latency | 41.21 ms | 49.01 ms | +7.81 ms | +18.9% |
| Peak allocated VRAM | 575,446,528 | 1,521,470,976 | +946,024,448 | +164% |

The relative AP columns start from a near-zero baseline. The absolute columns are the ones that decide the targets. Precision and the false-positive count are the clearest detection changes: 1,060 true positives, 1,880 false positives, and 6,376 false negatives, against Nano's 881, 6,920, and 6,555. Class-agnostic recall is 0.151829. Mean matched IoU is 0.120. Center P90 is 222.5 px and P95 is 272.5 px. Median width and height ratios are 1.527 and 1.364, so matched validation boxes are still large. Source-masked AP50 is 0.036935 and annotation-aware AP50 is 0.031101. Masking does not turn this into a strong detector.

The frozen meaningful rule required AP50 ≥ 0.04, AP50–95 ≥ 0.01, recall ≥ 0.15, and median center ≤ 65 px, together with precision ≥ 0.062934, aircraft AP50 no more than 0.03 below 0.19899, and at least five sequences above the Nano epoch-20 AP50. Precision, aircraft, and the sequence count pass. The four primary metrics fail. `meaningfulMet` is false. The pilot and strong targets also fail.

## 7. Classes and sequences

Aircraft AP50 is 0.300906, up from 0.19899. Worker is 0.049815, jet-bridge 0.056336, rolling-stairway 0.054094, fuel-truck 0.022699, and tank-hose 0.014852. Tug, cargo-loading equipment, cone, ground-power unit, ramp-loader, and stairway remain at AP50 0. No class that Nano had already scored above 0.01 went backwards. Aircraft is the only such class, and it improved.

By source, ground AP50 is 0.060965 with recall 0.049362, turnaround AP50 is 0.028331 with recall 0.137460, and diploma-2 AP50 is 0.066443 with recall 0.194703. All three are above the Nano epoch-20 source AP50. The ground gain is a precision effect: its recall is low.

29 of 63 sequences have AP50 strictly above the Nano epoch-20 value for that sequence. 30 of 63 still have AP50 0, compared with 34 of 63 for Nano. The gain is spread across sequences and still leaves about half of the sequences undetected.

## 8. Representation

The v0.3.7 probes were repeated on the selected Medium checkpoint. The linear probe reads the native fused width. That width is 96 for Medium and 32 for Nano. The step budget, optimizer, and retrieval rules are the same. The first probe run crashed on a hardcoded width of 32 after the objectness steps. The resumed probe reproduced the same stride-8 loss trajectory and then completed.

Frozen 1×1 objectness, 51 validation images, 524 objects, 5,100 peaks:

| Stride | Nano median px | Medium median px | Nano recall @ 16 px | Medium recall @ 16 px | Medium precision @ 16 px |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 20.671 | 17.522 | 0.162 | 0.250 | 0.0257 |
| 8 | 46.504 | 19.713 | 0.092 | 0.309 | 0.0318 |
| 16 | 40.152 | 18.682 | 0.120 | 0.279 | 0.0286 |
| 32 | 28.727 | 15.810 | 0.137 | 0.235 | 0.0241 |

Oracle-region features, pooled inside ground-truth boxes, are not a detector. Within-class instance cosine is 0.758615 against Nano's 0.729. Between-class instance cosine is 0.621282 against 0.603. Linear-probe accuracy is 0.446565 against 0.300, and balanced accuracy is 0.178656 against 0.109. Nearest-neighbor accuracy is 0.356870. The class gap is slightly wider and still small. Balanced accuracy remains poor.

On the 32-image attention probe, 134 objects, 64 have attention mass inside the box below 0.05, 104 have a wrong center, and 17 are detected. Of 43 small objects, 37 have encoder energy inside the box no stronger than the surrounding cells. Replacing the matched-query center with the ground-truth center on a 16-image oracle raises that probe's AP50 to 0.120525. Replacing the whole box raises it to 0.125799. Localization is still a large part of the error, and correcting matched boxes does not recover the unmatched objects.

## 9. Optimization comparison

The median primary clip scale, 0.04905, was below 0.1, so the predeclared branch retrained Medium from random initialization with clip 10 and the same step-300 reset. Architecture, manifest, flips, seed, and evaluator were unchanged. The first-step loss and gradient norm matched the primary run (19.8185 and 44.284). The first-step clip scale was 0.225814, ten times the primary scale, because the threshold moved from 1 to 10. The run still clipped on the logged steps.

| Epoch | Clip 1 AP50 | Clip 10 AP50 | Clip 1 AP50–95 | Clip 10 AP50–95 | Clip 10 recall | Clip 10 center |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.016808 | 0.013814 | 0.004738 | 0.002668 | 0.118074 | 81.943 |
| 10 | 0.015783 | 0.013788 | 0.003649 | 0.002447 | 0.125874 | 81.467 |
| 20 | 0.012955 | 0.008183 | 0.002362 | 0.001979 | 0.082840 | 76.172 |
| 30 | 0.028928 | 0.012965 | 0.007913 | 0.002902 | 0.070468 | 70.557 |

Clip 10 selects epoch 30. Validation AP50 is 0.012965, precision 0.152948, recall 0.070468, aircraft AP50 0.056667, and true positives 524. Its full training AP50 is 0.341047, below the clip-1 training AP50 of 0.434095. Its frozen stride-8 median nearest error is 14.98 px and its linear-probe accuracy is 0.450, so the feature probe did not collapse, and the decoded detector did. The intervention is not kept.

## 10. What was not run

The full-dataset pilot was not run. Pilot targets require AP50 ≥ 0.10, AP50–95 ≥ 0.05, recall ≥ 0.20, and median center ≤ 50 px. None of those were met. No 10–20M model was built. Airport-context features were not connected. The test split was not opened. A second seed was not trained.

## 11. Next architecture

Medium shows that more width improves training fit, frozen spatial peaks, precision, and aircraft AP. It does not show that the same attention decoder will transfer localization. Queries still miss validation objects, stride 4 is still invisible to those queries, and raising the clip threshold made the detector worse.

The next design should change the localization path rather than add another uniform width increase. The concrete candidate is a high-resolution readout of the stride-4 map, image-conditioned or reference-point queries, and box decoding from a reference point plus a residual. A hybrid dense proposal at stride 4 followed by query refinement is the alternative if pure queries still leave objects unmatched. A 10–20M model is justified only when that path is part of the design. Context features stay unwired until a visual detector clears the meaningful bar.

## 12. Files and tests

New trainer: `backend/app/research/airportvisionnet/v2/medium_train.py`. New tests: `backend/tests/test_medium.py`. The frozen-feature linear probe in `attention_audit.py` now uses the feature width instead of a hardcoded 32. `pytest tests/test_medium.py tests/test_scale.py` passed, 11 tests, before the GPU run.

Checkpoints and scores are under `backend/data/external/runs/sanity/v2/medium-training/`. Overlays for four validation images are in `overlays/`. The selected file is `seed-4101-epoch-30.pt`. The clip-10 file of the same name is the rejected comparison, not the selected model.

Resume and evaluation, from `backend`:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.medium_train
```

A completed run loads the epoch-30 checkpoint, finds `optimization.json` complete, and returns. It does not start a third training branch.
