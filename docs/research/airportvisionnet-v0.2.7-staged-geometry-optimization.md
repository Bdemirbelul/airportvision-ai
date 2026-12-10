# AirportVisionNet v0.2.7 — Staged Geometry Optimization and Attention Mass Recovery

Gate 2 remains blocked. The saved 640 px, sigma 0.01, seed 4101 checkpoint reproduces AP50 0.605524. One hundred further steps of the same objective, warm-started with a fresh AdamW because the checkpoint has no optimizer state, raise AP50 to 0.728771. Delayed relative-center and log-size auxiliaries, with weights set from the operating-point gradient, all finish below that continued control. Training-free attention readouts move the three coarse centers onto the attention mode and lower end-to-end AP50. The library forward stays AirportVisionNet v0.2.1: 822,407 parameters, strides 8/16/32, attention-weighted centers, residual width and height. Seeds 4102 and 4103 were not trained. From-scratch curriculum was not run. Sixteen-image training was not started.

## Decision

| Question | Result |
| --- | --- |
| Baseline reproduction | **GO.** AP50 0.605524, gap 0 against the published v0.2.5 checkpoint. |
| Attention mass recovery | **NO-GO.** Distant mass displaces three means. Every prediction-only readout that pulls those means back lowers AP50. |
| Staged geometry optimization | **NO-GO.** No auxiliary beat 100 steps of the unchanged objective. |
| From-scratch curriculum | **NOT RUN.** The predeclared rule required a warm-start gain of 0.02 AP50 over the continued control. |
| Candidate architecture promotion | **NO-GO.** The default loss weights stay 0. Experiment checkpoints are stamped `0.2.7-staged` and do not load as v0.2.1. |
| Gate 2 | **NO-GO.** Best learned AP50 on this seed is 0.729, below 0.90, and below the 0.75 screen that would have started the other seeds. Wide recall moved from 1.00 to 0.93. |
| Sixteen-image training | **NO-GO.** |
| Full dataset training | **NO-GO.** |
| Production deployment | **NO-GO.** The production detector and the YOLO11m weights were not modified. |

## 1. Starting state

The research baseline is the unchanged v0.2.1 decoder. v0.2.5 trained it for 300 steps at the original 640 px source with Gaussian sigma 0.01 and attention weight 1. v0.2.6 reproduced that checkpoint, showed the coordinate path is exact, and showed that relative-center weights 1 and 5 and a log-size replacement, all applied from initialization, drop AP50 to 0.110–0.170. Narrower Gaussians and the stride-2 local head were already negative and were not repeated.

Published control scores on seed 4101: AP50 0.605524, precision 0.589286, recall 0.647059, narrow recall 0.527778, wide recall 1.0, cone AP50 0.257426, 33/23/18 true positives, false positives, and false negatives. Seventeen narrow objects sit under IoU 0.50. All 51 ground-truth objects have a matched query, every matched query decodes, and matched-query class errors are zero.

## 2. Baseline reproduction

The official loader refuses `backend/data/external/runs/sanity/v2/native/four-image-sigma-001-seed-4101.pt`. The message is `airportvisionnet-0.2 0.2.5-baseline` against library version `0.2.1`. The research loader checked the stamp, sigma 0.01, and input 640, then loaded the state into a fresh v0.2.1 module. Parameter count is 822,407. Reproduced AP50 is 0.605524, precision 0.589286, recall 0.647059, mean matched IoU 0.517936, cone AP50 0.257426. The gap against the published number is 0.

## 3. Checkpoint resume capability

The source file contains `architecture`, `version`, `kind`, `sigma`, `window`, `input`, and `state`. It does not contain an optimizer state, a scheduler state, an AMP scaler state, a training step, or a random-number generator state. Exact resume is impossible.

Every warm-start in this sprint uses the same policy: load those weights, then create a new AdamW at learning rate 1e-4 and weight decay 1e-4 with moments at zero. There is no learning-rate schedule. The data order is the fixed four-image batch. Seed 4101 is set before each run. These runs are warm-start fine-tunes. They are not a continuation of the original optimizer trajectory. Checkpoints written here store the optimizer state and the CPU generator state so a later resume of *these* runs is possible. Their version stamp is `0.2.7-staged`.

## 4. Matched-budget continuation control

The v0.2.5 trace was still moving at the end of the original 300 steps. From step 200 to step 299 the loss fell from 5.135 to 4.384 and attention NLL only from 3.454 to 3.228. The extra budget is those same 100 steps. Evaluation is the final checkpoint. Attention NLL is logged every 20 steps. A candidate stops if its attention NLL exceeds the continuation control at the same step by more than 1.0. That rule did not fire.

Control A is the loaded checkpoint with no extra training: AP50 0.605524.

Control B, `E0-continuation`, is 100 steps of the unchanged objective:

| Step | Loss | Attention NLL |
| ---: | ---: | ---: |
| 0 | 4.460 | 3.220 |
| 20 | 4.522 | 3.211 |
| 40 | 4.160 | 3.132 |
| 60 | 4.014 | 3.091 |
| 80 | 3.903 | 3.056 |
| 99 | 3.774 | 3.030 |

Final scores: AP50 0.728771, AP50–95 0.405697, precision 0.727273, recall 0.784314, mean matched IoU 0.684129. Counts are 40/15/11. Per class: aircraft 0.398807, tug 0.554455, worker 1.0, safety-vest 1.0, cone 0.690594. Hungarian narrow recall is 0.75 and wide recall is 0.933. Narrow median center error is 1.36 source px. Wide median center error is 1.52 source px.

The gain over Control A is real and it is the same loss. It is also one seed, a fresh AdamW, and short of the 0.75 screen, so seeds 4102 and 4103 were not started. Tug AP50 fell from 1.0 to 0.554. One tug, image 3 index 0, moved from IoU 0.521 to 0.479. One previously correct narrow aircraft, image 3 index 12, moved from IoU 0.534 to 0.307. Blank-image permutation L1 stays 0.174. Spatial-mean center stays 164 px. Horizontal-flip center error stays 119 px. Visual dependence did not collapse.

Every later candidate is compared with `E0-continuation`, not with 0.606.

## 5. Attention mass decomposition

The decoded center is the attention expectation. For each of the 51 matched queries the full distribution was measured on the loaded control, before any extra training. Median entropy is 3.85 against a uniform value of 9.04. Median distance from the mode to the object is 5.19 px. Median distance from the mean to the object is 2.89 px. Median gap between mode and mean is 6.17 px. Nineteen queries have a mode–mean gap above 8 px, and nine above 15 px. Fourteen of 51 are multimodal by the existing test: a second peak outside a 16 px neighborhood holds at least half the primary peak. Median mass farther than 64 px from the mode is 0.095.

The three coarse failures are not multimodal. Their second peaks are 0.030, 0.018, and 0.038. The displacement survives a 64 px neighborhood, so it is not a nearby secondary mode and it is not a thin tail.

| Object | Entropy | Mode px | Mean px | Gap px | Mass outside 8 px | Mass outside 64 px | Tail shift at 64 px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cone, image 0 index 2 | 3.85 | 5.39 | 45.12 | 47.28 | 0.598 | 0.349 | 45.64 |
| Aircraft, image 0 index 4 | 3.20 | 5.19 | 21.49 | 25.66 | 0.502 | 0.142 | 21.36 |
| Worker, image 0 index 11 | 4.71 | 2.29 | 35.14 | 35.72 | 0.776 | 0.438 | 22.68 |

For the cone, 35% of the probability sits more than 64 px from a mode that is already 5.4 px from the object, and removing that mass would move the mean by 46 px. The aircraft is the same pattern with less distant mass: 14% beyond 64 px accounts for the entire 21 px shift. The worker has 44% of its mass beyond 64 px; cutting at 32 px still leaves a 35 px shift, and cutting at 64 px leaves 23 px, so the pull is spread across a wide background rather than one competing object. Query competition would have produced a second peak of comparable height. None of these three has one.

Heatmaps, drawn on the 80 by 80 binning of the existing 8,400-token lattice:

- `docs/research/airportvisionnet-v0.2.7-attention/image0-target2-query12.jpg`
- `docs/research/airportvisionnet-v0.2.7-attention/image0-target4-query14.jpg`
- `docs/research/airportvisionnet-v0.2.7-attention/image0-target11-query38.jpg`

Removing distant mass is not assumed to help detection. The next section measures that question on the unchanged predictions.

## 6. Training-free readout results

The matrix was written to `docs/research/airportvisionnet-v0.2.7-staged.json` before any readout AP50 was computed. Names, in order: `expectation`, `argmax`, `power-2`, `power-4`, `local-8`, `local-16`. Class logits, sizes, the 0.05 threshold, and NMS are unchanged. Centers are replaced from the existing attention weights. No ground truth enters the readout.

`power-p` is `softmax(p * log w)` on probabilities that already sum to 1. The decoder does not expose pre-softmax logits, and the library forward was not changed to stash them. `local-s` multiplies the weights by a Gaussian of bandwidth `s` pixels centered on the argmax token, renormalizes, and takes the expectation. The argmax index is not differentiable. Gradients, where a later training use would need them, flow through the weights and not through which token was chosen. These readouts were not trained.

| Readout | AP50 | AP50–95 | Precision | Recall | Narrow recall | Wide recall | Narrow median center px | Cone AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Expectation | 0.605524 | 0.193037 | 0.589286 | 0.647059 | 0.527778 | 1.000 | 2.885 | 0.257426 |
| Argmax | 0.440227 | 0.158114 | 0.461538 | 0.470588 | 0.361111 | 0.800 | 5.189 | 0.257426 |
| Power 2 | 0.292722 | 0.141673 | 0.400000 | 0.431373 | 0.333333 | 0.733 | 3.504 | 0.000 |
| Power 4 | 0.407548 | 0.184006 | 0.462963 | 0.490196 | 0.361111 | 0.867 | 3.303 | 0.000 |
| Local 8 px | 0.473598 | 0.197303 | 0.509434 | 0.529412 | 0.444444 | 0.800 | 2.797 | 0.257426 |
| Local 16 px | 0.501302 | 0.226349 | 0.528302 | 0.549020 | 0.472222 | 0.867 | 1.947 | 0.257426 |

The three coarse centers under the same matched objects:

| Readout | Cone px | Aircraft px | Worker px |
| --- | ---: | ---: | ---: |
| Expectation | 45.12 | 21.49 | 35.14 |
| Argmax | 5.39 | 5.19 | 2.29 |
| Power 2 | 5.31 | 0.94 | 18.86 |
| Power 4 | 5.09 | 0.58 | 3.81 |
| Local 8 px | 3.96 | 2.09 | 1.40 |
| Local 16 px | 2.57 | 0.52 | 0.90 |

Local 16 px is the case the protocol asked to report both ways. Narrow median center error falls from 2.89 px to 1.95 px and AP50–95 rises from 0.193 to 0.226. AP50 falls from 0.606 to 0.501, recall falls from 0.647 to 0.549, and wide recall falls from 1.00 to 0.87. The mode is a cell center. Using it, or a window around it, repairs queries whose mean was dragged off the object and quantizes queries whose mean was already the better estimate. Blank permutation L1 rises from 0.130 on the expectation readout to 0.418 on local 16 px. Flip center error rises from 124 px to 238 px. The size head was left unchanged; it is not compatible with this center distribution as an end-to-end detector.

Readout cost on the already computed distribution is 1.6 ms for the expectation and 3.6 ms for local 16 px. Forward latency on the same model varied from 21 ms to 42 ms across these back-to-back calls. That spread is run variance. It is not a speed change.

No readout beat the expectation. A more elaborate robust decoder was not built. Phase G, a trained or inference-time combination with the geometry schedule, was not run.

## 7. Operating-point gradient analysis

Gradients were taken at the loaded control, with each term differentiated separately. The scalar loss is a poor guide: attention NLL is 3.220 of the 4.460 total, while the unweighted relative Huber is 0.435 and the unweighted log-size term is 0.767. On the attention parameters the unweighted relative gradient is already as large as the whole original objective.

| Group | Original norm | Relative norm | Log-size norm | Cosine, relative | Cosine, log-size |
| --- | ---: | ---: | ---: | ---: | ---: |
| Encoder | 42.77 | 59.43 | 16.95 | 0.426 | 0.134 |
| Attention projections | 37.00 | 38.55 | 11.71 | 0.561 | 0.397 |
| Query embeddings | 28.36 | 41.48 | 7.50 | 0.305 | 0.242 |
| Box head | 6.55 | 0.00 | 1.97 | 0.000 | 0.144 |
| Classification head | 0.28 | 0.00 | 0.00 | 0.000 | 0.000 |

The relative-center gradient on the box head is zero because the decoded center is the attention expectation. The box MLP's center outputs are computed and discarded. A center loss can move the encoder, the attention projections, and the queries. It cannot move the size head. The log-size term does reach the box head, and its direction there is only weakly aligned with the existing objective (cosine 0.144).

On the attention parameters the two auxiliaries point the same way as the original loss, not against it. Cosine 0.56 and 0.40 are partial alignment. They are not a reason to expect the auxiliary to be free, and they are not a conflict that would justify discarding the term before measuring it.

Weights were set before training so the auxiliary's attention-parameter gradient is a declared fraction of the original attention-parameter gradient:

- E1 relative-center target = 0.10 * 37.001 / 38.545 = 0.095994
- E2 relative-center target = 0.25 * 37.001 / 38.545 = 0.239986
- E3 log-size target = 0.10 * 37.001 / 11.706 = 0.316087

The failed initialization weights 1 and 5 were not reused. The one-pixel denominator floor and Huber delta of 1 were kept. The ramp is 0 at step 0 and reaches the target at step 40, then holds through step 99. The auxiliary is added to the original loss. Log-size does not replace the absolute size L1.

## 8. Delayed geometry experiments

Five configurations were allowed, including the control. E4 was allowed only if a center run and the size run each beat E0 by more than 0.01 AP50. Neither did, so E4 was not trained. Attention NLL stayed within 0.03 of E0 at every logged step. The stop rule did not fire. No candidate was rejected for instability. The rejection is the detection score.

| Run | Target weight | AP50 | AP50–95 | Precision | Recall | Cone AP50 | Attention NLL at step 99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 continuation | 0 | 0.728771 | 0.405697 | 0.727273 | 0.784314 | 0.690594 | 3.030 |
| E1 relative, fraction 0.10 | 0.095994 | 0.575287 | 0.362913 | 0.692308 | 0.705882 | 0.000 | 3.036 |
| E2 relative, fraction 0.25 | 0.239986 | 0.720837 | 0.378010 | 0.711538 | 0.725490 | 0.504950 | 3.055 |
| E3 log-size, fraction 0.10 | 0.316087 | 0.689591 | 0.391471 | 0.722222 | 0.764706 | 0.128713 | 3.057 |

E1 is the clearest negative. Its mean matched IoU is 0.689, slightly above E0's 0.684, and its cone AP50 is 0. Matched geometry and decoded detection diverged: the Hungarian pairs got a little closer, and the cone detections disappeared. E2 keeps tug AP50 at 1.0 and cone at 0.505, and still finishes 0.008 AP50 below E0. E3 is the best aircraft score in the sprint, 0.538 against E0's 0.399, and it gives back the cone and worker gains that produced E0's average. Aircraft improvement from the size term did not survive as an overall gain.

Peak allocated memory on every run is 579,790,848 bytes. Peak reserved is 694,157,312 bytes. E0 took 58.1 s for 100 steps. E1, E2, and E3 took 60.8, 60.6, and 60.2 s. Eval latency is 33.3 ms on E0, 39.1 ms on E1, 37.2 ms on E2, and 35.6 ms on E3, under the same five-warmup, twenty-forward protocol. The differences sit inside the forward-latency spread already measured on the readout screen. Parameter count is 822,407 on every run.

Checkpoints:

- `backend/data/external/runs/sanity/v2/staged-geometry/E0-continuation.pt`
- `backend/data/external/runs/sanity/v2/staged-geometry/E1-center-10.pt`
- `backend/data/external/runs/sanity/v2/staged-geometry/E2-center-25.pt`
- `backend/data/external/runs/sanity/v2/staged-geometry/E3-log-size.pt`

Overlays are in `docs/research/airportvisionnet-v0.2.7-overlays/`. The machine-readable record is `docs/research/airportvisionnet-v0.2.7-staged.json`.

## 9. From-scratch curriculum

Not run. The rule fixed before these scores existed was that a curriculum starts only when a warm-start candidate beats E0 by at least 0.02 AP50 without tripping the attention stop. The best warm-start is E0 itself. A staged schedule from random initialization would be testing a loss that lost to the control. The 0.729 result has not been repeated from a 400-step scratch run, and it has not been repeated on seeds 4102 or 4103. It is a one-seed warm-start with reset AdamW moments.

## 10. Per-object recovery

The comparison is Control A against E0, because E0 is the best learned checkpoint in the sprint. Of the original 17 misses, nine reach IoU 0.50 after the extra 100 steps and eight do not. Two objects that were correct became incorrect. E0 has 10 objects under IoU 0.50: the eight remaining original misses plus the tug and the aircraft named above.

Recovered by the unchanged objective:

| Image | Index | Class | IoU | Center px | Width ratio |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 1 | cone | 0.139 → 0.836 | 4.20 → 1.07 | 1.10 → 1.09 |
| 0 | 3 | cone | 0.306 → 0.509 | 3.26 → 1.36 | 2.29 → 1.78 |
| 0 | 11 | worker | 0.206 → 0.554 | 35.14 → 12.79 | 0.91 → 0.90 |
| 1 | 0 | aircraft | 0.427 → 0.847 | 0.78 → 0.15 | 1.70 → 1.10 |
| 2 | 2 | aircraft | 0.235 → 0.504 | 0.60 → 0.52 | 1.54 → 0.85 |
| 2 | 9 | safety-vest | 0.215 → 0.603 | 6.58 → 1.89 | 1.79 → 1.15 |
| 2 | 12 | safety-vest | 0.279 → 0.867 | 3.66 → 0.40 | 1.18 → 0.93 |
| 3 | 13 | worker | 0.354 → 0.551 | 6.70 → 2.05 | 1.24 → 0.90 |
| 3 | 15 | worker | 0.017 → 0.544 | 44.76 → 10.43 | 1.21 → 0.82 |

The two tall workers are above IoU 0.50 with center error still at 12.8 px and 10.4 px. Recovery at the detection threshold is not the same as a precise center. The worker that had been lost relative to the 320 px model, image 0 index 11, is back above 0.50. Its mean moved from 35 px to 13 px.

Newly incorrect:

| Image | Index | Class | IoU | Center px | Ground-truth size px |
| ---: | ---: | --- | ---: | ---: | --- |
| 3 | 0 | tug | 0.521 → 0.479 | 9.07 | 41.2 × 26.7 |
| 3 | 12 | aircraft | 0.534 → 0.307 | 3.73 | 8.2 × 9.3 |

## 11. Oracle decomposition

Oracle edits replace boxes on a copy of the E0 predictions. They are not a trained detector. The same evaluator and the same Hungarian matching are used.

| Intervention | AP50 | Precision | Recall |
| --- | ---: | ---: | ---: |
| E0 learned | 0.728771 | 0.727273 | 0.784314 |
| Ground-truth center, predicted size | 0.840585 | 0.777778 | 0.823529 |
| Ground-truth size, predicted center | 0.711341 | 0.745455 | 0.803922 |
| Ground-truth box | 0.965617 | 0.890909 | 0.960784 |
| Ground-truth class scores | 0.679175 | 0.727273 | 0.784314 |

Center replacement is still worth more than size replacement. Full geometry reaches 0.966. Class substitution lowers AP50, as it did on Control A, because the Hungarian query is not always the best box. Under full geometry the per-class AP50 values are aircraft 0.828, tug 1.0, worker 1.0, safety-vest 1.0, and cone 1.0.

The eight original misses that remain, with the component test recomputed on E0:

| Image | Index | Class | Kind on E0 | IoU | Center px | Width ratio | Height ratio | Ground-truth size px |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 0 | 2 | cone | combined | 0.078 | 17.11 | 5.28 | 1.28 | 6.5 × 24.9 |
| 0 | 4 | aircraft | combined | 0.142 | 6.56 | 3.22 | 1.71 | 4.5 × 8.9 |
| 0 | 5 | aircraft | combined | 0.007 | 3.09 | 16.98 | 8.31 | 0.5 × 1.0 |
| 1 | 1 | aircraft | combined | 0.024 | 0.98 | 6.08 | 6.81 | 0.5 × 1.0 |
| 2 | 0 | aircraft | combined | 0.111 | 2.90 | 2.19 | 4.11 | 2.5 × 1.8 |
| 2 | 1 | aircraft | width-height | 0.412 | 0.32 | 2.34 | 0.92 | 1.5 × 8.0 |
| 2 | 3 | aircraft | width-height | 0.356 | 0.44 | 0.96 | 2.76 | 5.0 × 1.8 |
| 3 | 6 | aircraft | center | 0.373 | 3.10 | 1.01 | 1.13 | 7.8 × 8.1 |

Across all 51 E0 pairs the kinds are 41 correct, 3 center, 2 width-height, and 5 combined. The two 0.5 px aircraft are still in the table. Their centers are already within 3.1 px and 1.0 px. Their width ratios fell from 28.8 and 9.7 to 17.0 and 6.1, and IoU is still near zero. A perfect copy of either box has GIoU loss 0, so the loss can represent the box. This sprint did not add a measurement of whether the image contains a usable size signal at that scale. The earlier frozen-feature probe found half-pixel width near chance. That remains a prior result, not a new demonstration, and it is not grounds for dropping either annotation.

The cone at image 0 index 2 moved from a 45 px center error to 17 px and is still a combined miss, with width ratio 5.3. Extra steps of the original loss shrank the distant-mass error and did not finish it. The training-free local readout can put that center near 2.6 px and, on this checkpoint's predictions, costs more AP50 than it returns.

## 12. Hardware

Target device is the NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB. Every configuration in this sprint uses the 822,407-parameter model and the existing 8,400 tokens. Peak allocated memory is 579,790,848 bytes. Peak reserved memory is 694,157,312 bytes. The v0.2.5 training step peaked at 528,094,208 bytes allocated under an earlier protocol that reset the counter inside the step loop; this sprint resets it once per run, so the new figure includes the first-step allocator growth. Both fit in 12 GB. Eval latency on E0 is 33.3 ms. The readout overhead on a cached distribution is 1.6–5.9 ms. Geometry terms run in fp32 after the autocast forward. No inference-speed claim is made from these numbers.

## 13. Regression tests

New tests cover attention-power normalization, a uniform map staying uniform, a peaked map getting sharper, finite gradients through the power readout, mode-local expectation staying near the mode, ramp boundaries at 0, mid-ramp, and after the ramp, auxiliary log-size left at weight 0 so the default total is unchanged, finite gradients when the auxiliary is enabled, and refusal of a `0.2.7-staged` stamp. Existing tests still require version `0.2.1`, 822,407 parameters, and three production detection heads.

The five backend suites `test_airportvisionnet_v2.py`, `test_airportvisionnet.py`, `test_learning_controls.py`, `test_trunk_gradients.py`, and `test_size_parameterization.py` were run together after these changes: 101 tests, exit code 0. The pre-existing warning in `test_size_parameterization.py` about `float()` on a gradient tensor is unchanged. The frontend source was not modified. Its vitest suite passed 41 tests in 12 files.

## 14. Gate decision

E0 at AP50 0.729 is research progress on the optimization budget. The v0.2.5 checkpoint was not a plateau of the current objective. It is not a Gate 2 pass. Gate 2 requires four-image macro AP50, precision, and recall at or above 0.90 on the required seeds, a real small-object gain, and no material wide-object regression, after Gate 1. This sprint has one seed, precision 0.727, recall 0.784, and a wide recall of 0.933. The 0.75 screen that would have started seeds 4102 and 4103 was not reached.

The delayed geometry terms did not add to that budget. The robust readout did not add to it either. Both hypotheses were tested separately. They were not combined.

## 15. Remaining blockers

The matched-budget control is one seed and one fresh optimizer. Until seeds 4102 and 4103 repeat the extra 100 steps, 0.729 is a single draw. The source checkpoint cannot support an exact resume, so a future multi-seed run has to warm-start the same way or train the longer budget from scratch.

Eight of the original misses are still under IoU 0.50, and two new misses appeared. Five of the remaining original misses are combined geometry failures. Two of those are the 0.5 px aircraft, whose centers are already close and whose widths are still several times too large. One cone still has a 17 px center error and a width ratio of 5.3. Full-geometry oracle AP50 of 0.966 says the decoder outputs can represent the boxes. It does not say the current objective will reach them. Adding the relative-center or log-size term at a gradient-bounded weight, after attention had already formed, did not beat continuing the original loss.

Distant attention mass is a measured cause of the coarse centers. Replacing the expectation with a local readout repairs those centers and lowers AP50, because other boxes use the mean. A readout that changes only the queries with a large mode–mean gap would be a new selection rule. It was not part of the predeclared matrix, and this sprint does not add it.

No production file, production weight, dataset split, score threshold, or NMS setting was changed.

## Hypotheses

Hypothesis A is split by the evidence. Applying a large geometry loss from initialization was already known to stop attention from concentrating. Applying a gradient-bounded geometry loss after attention has formed does not do that: attention NLL tracked the control within 0.03. The second claim, that the delayed term improves detection over a matched continuation, is rejected. E1, E2, and E3 all finished below E0.

Hypothesis B is supported as a description and rejected as a detector change. The three coarse means are displaced by distant probability mass, not by a second mode of comparable height. A prediction-only local readout puts those centers within a few pixels. The same readout lowers AP50 on every setting in the predeclared matrix. The best of them, local 16 px, improves AP50–95 and narrow center error and loses the detection average.

Hypothesis C was not tested as a joint loss. The rule required each of center and size to beat E0 on its own before they were added together. Neither did. Continuation of the original loss recovered both center-only and combined misses, which is evidence that those misses were not waiting on a new term. The misses that remain are concentrated on aircraft size, including both 0.5 px aircraft.
