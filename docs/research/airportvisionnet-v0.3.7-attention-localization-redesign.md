# AirportVisionNet v0.3.7 — Attention Localization Redesign

The frozen horizontal-flip Nano localizes its training images and misses the same objects on development validation. The miss is in the attention map. Replacing the expectation with the attention peak, or with a 16 px window around that peak, moves the center farther from the object and lowers validation AP50. A 1×1 objectness head trained on the frozen encoder does not recover object centers at stride 4, 8, 16, or 32. No localization architecture was changed, and no new detector was trained.

## Decision

| Question | Result |
| --- | --- |
| Historical Gate 2 | **GO.** The Nano forward, the loss, and the production YOLO11m pipeline are unchanged. |
| Baseline reproduction | **GO.** Epoch-20 validation AP50 0.0118219, absolute delta 0. |
| Localization mathematics | **GO.** The head-averaged softmax expectation matches autograd. |
| Attention readout as the cause | **REJECTED.** The peak is the worse center. |
| Encoder spatial readout | **CONFIRMED** for a 1×1 head. A wider encoder was not trained. |
| Query initialization as the cause | **UNCONFIRMED.** The same queries reach 6.83 px on the training probe. |
| Optimization interference | **UNCONFIRMED.** Loss gradients point the same way. The clip scale is 0.023. |
| Architectural intervention | **NO-GO.** Candidates A, B, C, and D fail the measurements. |
| Controlled localization run | **NOT RUN.** |
| Independent validation of a new model | **NOT RUN.** The existing validation score was reproduced. |
| Generalization of a new model | **INCONCLUSIVE.** No candidate was trained. |
| Localization transfer | **NO-GO.** Validation median center error remains 79.871 px. |
| Small-object recovery | **NO-GO.** |
| Screening | **NOT RUN.** |
| Multi-seed robustness | **NOT ESTABLISHED.** |
| Encoder-capacity comparison eligibility | **GO** for a later Nano-versus-S2 run. |
| Larger-model training | **NOT RUN.** |
| Airport context | **NOT RUN.** |
| Full dataset | **NOT RUN.** Eligibility **NO-GO.** |
| Final test split | **UNTOUCHED.** |
| Production deployment | **NO-GO.** |

## 1. Starting state

The worktree was on commit `76abe07a8237c307e18c754dea238d77bbb17bae`, dirty with the v0.3.6 research tree. No newer completed detector run was present. The selected augmented baseline is `backend/data/external/runs/sanity/v2/spatial-equivariance-augmentation/seed-4101-epoch-20.pt` (10,023,290 bytes, step 5,120, flip probability 0.5, manifest fingerprint `8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843`). The unaugmented epoch-10 file was left in place. Nano remains 822,407 parameters, 8,400 tokens, 64 queries, and 18 foreground classes.

Screening thresholds were written to `attention-localization-redesign/config.json` before any diagnostic score and before any candidate training. They were not applied, because no candidate was trained.

## 2. Baseline reproduction

`score_samples` on the frozen 1,439-image development-validation split reproduced the published epoch-20 row exactly: AP50 0.0118219, AP50–95 0.00220839, precision 0.112934, recall 0.118478, median center 79.871 px, P90 center 260.8 px, aircraft AP50 0.19899, 881 true positives, 6,920 false positives. The absolute AP50 delta is 0. The tolerance written in advance was 0.01.

## 3. Localization mathematics

The decoded center is the last decoder layer only. Each head softmaxes its own cross-attention scores. The four probability maps are averaged, and the center is the expected token coordinate of that average. Width and height are the last two sigmoid outputs of the box head. The box head's first two channels are computed and do not enter the box. Stride 4 is computed by the encoder and is not tokenized. Token coordinates are cell centers, `(index + 0.5) / cells`.

```text
p_h = softmax(s_h)
c = sum_j mean_h(p_h,j) * position_j
d c / d s_h,j = p_h,j * (position_j - c_h) / heads
```

`c_h` is that head's own expectation. A saturated head sits on its peak, so `position_j - c_h` is near zero and the center gradient vanishes. A token with tiny probability also receives a tiny factor from `p_h,j`, so a missed object is hard for the center loss to recruit. A flat map has the larger total center gradient. Unit tests compare this expression with autograd on a single softmax and on the four-head average used by `spatial_centers`.

The Gaussian target in the loss is rebuilt from the matched ground-truth center at sigma 0.01. It supervises the head-averaged map. It does not supervise the peak.

Kernel support of the fused maps, counting each 3×3 and the fact that the pyramid upsamples the map before the output convolution: stride 4 is 295 px, stride 8 is 303 px, stride 16 is 319 px, and stride 32 is 351 px. This is the kernel footprint, not a measured sensitivity.

```mermaid
flowchart LR
  image[640 input] --> encoder[GroupNorm encoder]
  encoder --> s4[stride 4 fused]
  encoder --> s8[stride 8 tokens]
  encoder --> s16[stride 16 tokens]
  encoder --> s32[stride 32 tokens]
  s8 --> banks[8400 tokens]
  s16 --> banks
  s32 --> banks
  banks --> cross[last-layer cross-attention]
  queries[64 learned queries] --> cross
  cross --> expectation[mean of head softmaxes]
  expectation --> center[expected token coordinate]
  hidden[query hidden state] --> size[sigmoid width and height]
  center --> box[cxcywh box]
  size --> box
```

## 4. Where the attention map sits

Probes were chosen by SHA-256 before looking at scores: 32 smallest training images, 32 smallest validation images, 16 smallest images from each validation source, and 32 smallest validation images that contain a letterboxed box under 32² px. Every supervised object received a Hungarian query. Overlays are under `attention-localization-redesign/overlays/`.

| Probe | Objects | Expectation px | Peak px | Local 16 px | Mass inside 16 px | Competing-object mass | Decoded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 254 | 6.834 | 7.724 | 6.024 | 0.701 | 0.288 | 115 |
| Validation, 32 images | 134 | 78.313 | 104.320 | 103.740 | 0.00294 | 0.321 | 19 |
| Stratified validation | 512 | 109.462 | 166.692 | 167.953 | 0.00033 | 0.537 | 24 |
| Small-object images | 231 | 88.877 | 125.045 | 124.635 | 0.00093 | 0.488 | 27 |

On training images the map is on the object: median mass inside 32 px is 0.934, and the second decoder layer moves the median from 162.689 px to 6.834 px. On validation the same layer only moves it from 119.619 px to 78.313 px. Median mass inside 8 px is 0.000381. Median mass on other annotated objects is 0.321, larger than the mass inside the target box (0.089 on the 32-image set, 0.000315 on the stratified set). About half of the validation queries are multimodal by the v0.2.7 test, and the primary peak is still the worse location. The peak is inside 16 px for 4.7% of the objects whose expectation is outside 16 px.

Every validation object overlaps at least one token cell. On the 32-image validation probe, 3 objects overlap a cell without containing a token center. The small-object miss is not a missing token center. All four heads have validation medians from 80.280 px to 91.701 px. Conditional expectation inside the stride-8 bank, which already holds median mass 0.733, is 72.364 px. Stride 16 is 91.571 px and stride 32 is 106.037 px.

Temperature 0.5, 1, and 2 were fixed before the scores. On the 32-image validation probe, temperature 0.5 moves the median from 78.313 px to 70.486 px. On the stratified probe it moves the median from 109.462 px to 113.453 px, and on the small-object probe from 88.877 px to 95.628 px. That set was not promoted and was not scored as a detector on the full split.

## 5. Encoder probes

Each probe is a 1×1 convolution, AdamW at learning rate 1e-3 and zero weight decay, 500 updates, trained on the frozen epoch-20 encoder. The target is a Gaussian mixture at verified centers, sigma 0.01. Ignore-region cells are removed from the softmax. Unannotated cells compete in that softmax; they are not verified background labels. Evaluation is 51 validation images, 524 objects, class-agnostic peaks with 8 px suppression. The peak cap of 100 was hit on every image, so each map contributed 5,100 peaks.

| Stride | Precision at 16 px | Recall at 16 px | Precision at 32 px | Recall at 32 px | Median nearest peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.0167 | 0.162 | 0.0612 | 0.595 | 20.671 px |
| 8 | 0.0094 | 0.092 | 0.0296 | 0.288 | 46.504 px |
| 16 | 0.0124 | 0.120 | 0.0339 | 0.330 | 40.152 px |
| 32 | 0.0141 | 0.137 | 0.0439 | 0.427 | 28.727 px |

A 10×10 grid of 100 peaks has spacing 64 px. A Monte Carlo of that cell gives median distance 25.538 px, a 0.196 fraction within 16 px, and a 0.786 fraction within 32 px. Stride 4 has a closer median and a lower fraction within 32 px. Its precision at 16 px is 0.017, so the high-scoring peaks are mostly off the objects. Stride 4 does not justify adding those tokens to the decoder. The one-image rejection of stride-4 tokens in v0.2 is a separate result and was not rerun.

Oracle-region class vectors pool stride-8 cells inside the ground-truth box. This is not an image-wide detector. On the 524 validation objects, within-class instance cosine is 0.729 and between-class instance cosine is 0.603. Between-class centroid cosine is 0.778. The centroid figure is a different statistic from the instance figure, which is why the v0.3.6 comparison of within-class instances with between-class centroids is not reused as a separation test. A nearest-neighbor classifier on the 9,119 training objects scores validation accuracy 0.324 and balanced accuracy 0.173. A linear probe trained for 500 steps scores 0.300 and balanced accuracy 0.109. Support is concentrated in worker (179), safety-vest (128), aircraft (87), and cone (64). Thirty-four objects had no stride-8 cell center inside the box and used the nearest cell.

## 6. Training-free readouts on the full validation split

Classification scores and predicted width and height stay. Only the center changes. The peak is the argmax of the head-averaged map. Nothing chooses the peak nearest the ground truth. v0.2.7 already measured these readouts on a four-image model whose expectation was the better center, and they lowered AP50. The same screen on this checkpoint is the transfer setting.

| Readout | AP50 | AP50–95 | Precision | Recall | Median center, rematched | Median center, fixed assignment |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Expectation | 0.011822 | 0.002208 | 0.112934 | 0.118478 | 79.871 px | 79.871 px |
| Peak | 0.003696 | 0.000690 | 0.069839 | 0.070065 | 80.479 px | 110.115 px |
| Local 16 px | 0.003993 | 0.000788 | 0.073088 | 0.072754 | 79.779 px | 108.914 px |

The rematched median stays near 80 px because Hungarian matching can pair a moved center with a different object. The fixed assignment, which keeps the expectation's matches, shows the peak and the local window move those queries from 79.871 px to 110.115 px and 108.914 px. P90 rises from 260.8 px to 281.675 px and 282.379 px. True positives fall from 881 to 521 and 541.

## 7. Gradients at epoch 20

Eight training batches were replayed from the augmentation generator after 5,120 steps, seed 4101. Each loss term was differentiated separately in the training autocast. The weighted terms are classification, box L1 times 5, GIoU times 2, and attention times 1.

The mean total gradient norm is 50.526. All 8 batches exceed the clip of 1. The mean clip scale is 0.023. One AdamW step from the saved moments, on the step-5120 batch, has gradient norm 49.456, update norm 0.02007, and weight norm 59.796. The update is 0.000336 of the weight norm.

Mean gradient norms on the encoder backbone: classification 14.034, box 11.078, GIoU 24.851, attention 15.850, total 48.556. Attention is large and is not the largest term. Pairwise mean cosines across parameter groups are classification–box 0.024, classification–GIoU 0.059, classification–attention 0.033, box–GIoU 0.342, box–attention 0.270, and GIoU–attention 0.297. The geometry terms are weakly aligned. The box head receives gradient from the size terms and none from classification or attention, which matches a center that is an attention expectation.

The clip is binding. It is also the regime in which the training probe reaches 6.834 px, so the clip does not by itself explain a validation center of 79.871 px. A clip change was not run.

## 8. Why no architecture was implemented

The selection was written against the measurements above.

- Candidate A, a concentrated readout, requires a correct mode that the expectation is pulling away from. The peak is farther on every validation probe, and both training-free replacements lower AP50. This repeats the v0.2.7 result on a model that does not transfer. A hard argmax remains non-differentiable in the mode index.
- Candidate B, reference points, requires features that mark object locations the queries fail to use. The 1×1 head does not mark them. The queries already localize the training probe, so an image-independent reference is not the missing piece for scenes the model has fit.
- Candidate C, stride-4 tokens, requires early maps that preserve centers the token banks lose. Stride 4 is the least weak probe and still has precision 0.017 at 16 px. Adding 160×160 tokens would multiply cross-attention cost without a measured target.
- Candidate D, iterative refinement, requires a later layer that undoes a useful earlier center. Layer 2 is the better layer on every probe.

The implemented change is diagnostic code only. The parameter count stays 822,407. The library forward stays v0.2.1.

## 9. What was not trained

There is no A1 checkpoint. Matched-epoch tables, a selected development checkpoint, screening acceptance, oracle decomposition of a new model, and a training-set rescore of a new model were not produced. The v0.3.6 epoch-20 training score remains the latest training-set number for this recipe: AP50 0.155356 and median center 5.898 px, against validation AP50 0.011822 and median center 79.871 px.

Per-source validation of that same checkpoint, from the reproduced score, is unchanged: diploma-2 AP50 0.037914, turnaround 0.018197, ground 0.003915. Aircraft remains the only class with meaningful AP50, 0.19899. Small-object AP50 on that checkpoint is 2.23e-5.

## 10. Hardware

Profile of a throwaway random Nano, three warmup steps then one synchronized forward, backward, and optimizer step on four 640 px images. Inference is one image after three warmup forwards. The profile updates weights and was not applied to the epoch-20 checkpoint.

| Measurement | Value |
| --- | ---: |
| Parameters | 822,407 |
| Encoder backbone | 340,336 |
| Feature pyramid | 43,520 |
| Token projection | 12,672 |
| Scale embedding | 384 |
| Query embedding | 8,192 |
| Decoder layers | 397,824 |
| Class head | 2,451 |
| Box head | 17,028 |
| Tokens | 8,400 |
| Analytical MACs | 1.9269e9 |
| Attention activation, fp16, both layers | 8,601,600 bytes |
| Forward | 45.125 ms |
| Backward | 144.761 ms |
| Optimizer | 8.194 ms |
| Single-image inference | 40.014 ms |
| Peak allocated | 575,446,528 bytes |
| Peak reserved | 706,740,224 bytes |

The MAC count is the analytical estimate in `family.mac_estimate`, not a profiler. Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU. The diagnostic script took 2,032 s, including two full validation passes, the probes, and the gradient batches. S2, which was not trained, is 3,016,695 parameters and 5.377e9 analytical MACs at the same 8,400 tokens.

## 11. Tests and files

New files:

- `backend/app/research/airportvisionnet/v2/attention_math.py`
- `backend/app/research/airportvisionnet/v2/attention_audit.py`
- `backend/tests/test_attention_math.py`

The math tests cover the autograd identity, a saturated peak, two separated modes, a sub-stride box that overlaps a cell and contains no token center, decoder replay, the receptive-field integers, Nano's 822,407 parameters, and the production detector's three detection heads plus the segmentation head. `pytest` on `test_attention_math.py`, `test_flip.py`, `test_scale.py`, and `test_airportvisionnet_v2.py` finished with exit code 0, 60 tests. The frontend was not changed and was not rerun.

## 12. Next experiment

The prepared comparison is Nano against S2 (`s2-visual-small`). S2 widens the encoder and keeps the Nano decoder, 64 queries, and 8,400 tokens. It starts from random initialization on the same frozen manifest, seed 4101, flip probability 0.5, AdamW 1e-4, betas (0.9, 0.999), weight decay 1e-4, clip 1, and one reset at step 300. The budget is 30 epochs and 7,680 updates, evaluated at epochs 0, 5, 10, 20, and 30. Selection is the highest validation AP50–95, then AP50, then the earlier step. The existing flip run is the Nano control if its provenance stays as verified here. Report the equal-update result and the MAC ratio 5.377e9 / 1.927e9. Do not change the clip in that run. A clip ablation is a separate experiment: the terms are aligned, and mixing it with a wider encoder would confound both.

This comparison was not started.

## 13. Commands

Diagnostics, which skip sections whose JSON already exists:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.attention_audit
```

Run from `backend`. There is no training resume command, because training was not started.

Baseline checkpoint: `backend/data/external/runs/sanity/v2/spatial-equivariance-augmentation/seed-4101-epoch-20.pt`.

Artifacts: `backend/data/external/runs/sanity/v2/attention-localization-redesign/`.

- Gate 2 qualification preserved: GO
- Baseline reproduction: GO
- Localization mathematics verified: GO
- Attention readout limitation: REJECTED
- Encoder spatial representation limitation: CONFIRMED
- Query localization limitation: UNCONFIRMED
- Optimization interference: UNCONFIRMED
- Architectural intervention justified: NO-GO
- Modified architecture smoke tests: NOT RUN
- Controlled localization experiment: NOT RUN
- Independent validation: NOT RUN
- Generalization improvement: INCONCLUSIVE
- Localization transfer: NO-GO
- Small-object recovery: NO-GO
- Screening acceptance: NOT RUN
- Multi-seed robustness: NOT ESTABLISHED
- Encoder capacity scaling eligibility: GO
- Larger-model training: NOT RUN
- Airport context integration: NOT RUN
- Full dataset training eligibility: NO-GO
- Full dataset training: NOT RUN
- Final test split: UNTOUCHED
- Production deployment: NO-GO
