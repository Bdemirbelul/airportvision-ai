# AirportVisionNet v0.2.8 — Convergence Recovery

The unchanged v0.2.1 objective was not finished at the published E0 checkpoint. Resuming its AdamW moments for 50 more steps raises AP50 from 0.728771 to 0.875908. One hundred further steps of that same resume, run as the optimizer-control branch, reach AP50 0.940792. Resetting the moments at that later point is slightly worse, AP50 0.926372. Continuing the original 300-step moments, with no reset, does not reproduce the gain: the same seed at step 400 scores AP50 0.520348. Gate 2 remains blocked. Precision on the strongest checkpoint is 0.884615. The library forward stays AirportVisionNet v0.2.1, 822,407 parameters. Seeds 4102 and 4103 were not trained. Sixteen-image training was not started.

## Decision

| Question | Result |
| --- | --- |
| Baseline reproduction | **GO.** E0 AP50 0.728771. The 300-step checkpoint AP50 0.605524. |
| Full-state checkpointing | **GO.** Schema `research-train-1` saves and restores weights, AdamW, scheduler, scaler, and RNG. The library loader still refuses it. |
| Extended training | **GO.** The resumed objective improved. The primary run stopped at the predeclared screen. The exact-resume branch was still improving at its 100-step cap. |
| Optimizer restart benefit | **CONFIRMED** at the 300-step boundary. A second restart, 50 steps later, did not help. |
| Convergence reached | **NO.** Loss and AP50 were still moving when the branch budget ended. |
| Representation limitation | **UNCONFIRMED.** Both 0.5 px aircraft still miss. Masking their pixels changes the stride-8 feature more than masking a distant patch. |
| From-scratch reproducibility | **NO-GO.** A continuous 450-step run from seed 4101 reproduces step 300 exactly and then misses the reset trajectory. |
| Multi-seed validation | **NOT RUN.** The from-scratch recipe did not meet the screen. |
| Candidate promotion | **NO-GO.** |
| Gate 2 | **NO-GO.** Best AP50 is 0.940792 and precision is 0.884615, on one seed. |
| Sixteen-image training | **NO-GO.** |
| Full dataset training | **NO-GO.** |
| Production deployment | **NO-GO.** The production detector and the YOLO11m weights were not modified. |

## 1. Starting state

The library is AirportVisionNet v0.2.1: 822,407 parameters, 640 px inputs, 8,400 tokens, Gaussian sigma 0.01, attention-weighted centers, residual width and height. No architecture, loss, sigma, or resolution change was made. Historical checkpoints were not overwritten.

The weights under study are `backend/data/external/runs/sanity/v2/staged-geometry/E0-continuation.pt`. That file is the v0.2.7 warm-start: the 300-step native checkpoint plus 100 steps of a fresh AdamW.

## 2. E0 reproduction

The official loader refuses the file: `airportvisionnet-0.2 0.2.7-staged` against library `0.2.1`. The new research loader also refuses it: the schema is missing, so it is not an exact resume. The file contains model weights, an AdamW state, and one CPU torch generator tensor. It has no scheduler, no AMP scaler, and no Python, NumPy, or CUDA generator state.

Loading the weights and the AdamW state reproduces AP50 0.728771, AP50–95 0.405697, precision 0.727273, recall 0.784314, narrow recall 0.75, wide recall 0.933, cone AP50 0.691. The moment buffers are at step 100. Their L2 norms are 0.124 for the first moment and 0.000597 for the second. The learning rate is 1e-4. This load is an optimizer-state resume with incomplete RNG. It is not an exact resume, and it is not a weights-only warm start.

The 300-step native checkpoint, loaded the same way, reproduces AP50 0.605524.

## 3. Historical optimization audit

Both earlier runs stopped because the trainer's step count ended. The native trainer loops 300 times. The E0 trainer loops 100 times. Neither has an early-stopping, plateau, or divergence branch. Every logged loss was finite.

The batch is the same four development images on every step. There is no shuffle and no augmentation. Effective batch size is 4. One optimizer update per step. AdamW uses learning rate 1e-4, betas 0.9 and 0.999, epsilon 1e-8, weight decay 1e-4, and gradient clipping at 1. There is no learning-rate schedule. AMP is autocast fp16 on the forward only. There is no GradScaler.

Original loss, logged every 40 steps:

| Step | Loss | Box L1 | GIoU | Attention NLL |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 20.014 | 1.235 | 1.033 | 9.092 |
| 40 | 9.993 | 0.305 | 1.134 | 5.619 |
| 80 | 7.211 | 0.153 | 0.953 | 4.259 |
| 120 | 6.163 | 0.112 | 0.792 | 3.837 |
| 160 | 5.508 | 0.073 | 0.691 | 3.609 |
| 200 | 5.135 | 0.053 | 0.632 | 3.454 |
| 240 | 4.823 | 0.043 | 0.565 | 3.345 |
| 280 | 4.534 | 0.030 | 0.498 | 3.256 |
| 299 | 4.384 | 0.025 | 0.451 | 3.228 |

AP50 was measured at the end of those 300 steps, 0.605524, and again after the 100-step reset, 0.728771. It was not measured on the intermediate loss logs. The loss was still falling at step 299. That is a fixed budget, not a plateau.

E0 then ran with new moments. Its loss went from 4.460 at its step 0 to 3.774 at its step 99, and attention NLL from 3.220 to 3.030. The moments that produced the original 300 steps were never saved, so that first jump mixes extra training with a reset. Section 7 separates them.

## 4. Full-state checkpoints

`research_checkpoint.py` writes schema `research-train-1`. A file contains the model state, AdamW state, scheduler state when one exists, AMP scaler state when one exists, global step, sample position, data order, Python RNG, NumPy RNG, CPU torch RNG, CUDA RNG, model config, training config, best-metric record, and git provenance. `load_checkpoint` still accepts only version 0.2.1, so these files cannot replace the library baseline.

An exact load restores every one of those states. A weights-only file raises on an exact load and says so. A wrong schema raises. The interrupted-training test, on a CPU linear model, matches an uninterrupted run to 1e-6 on the loss, the weights, the Adam moment, and the learning rate. GPU atomic adds in convolution are not claimed to be bit-exact; the flags were left at the process defaults so the E0 reproduction would use the same kernels as the previous evaluation.

Checkpoints from this sprint are under `backend/data/external/runs/sanity/v2/convergence-recovery/`.

## 5. Unchanged-objective trajectory

The primary run resumes the E0 moments and does not reset them. The stopping rule was written down before the run: stop at the first evaluation where AP50 is at least 0.75, precision and recall are at least 0.70, wide recall is at least 0.90, blank permutation L1 is at least 0.01, the spatial-mean center is at least 80 px, and matched-query class errors are zero. Otherwise continue to 400 steps.

| Extension step | Updates seen | AP50 | AP50–95 | Precision | Recall | Narrow recall | Wide recall | Cone AP50 | Median center px |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 400 | 0.728771 | 0.406 | 0.727 | 0.784 | 0.750 | 0.933 | 0.691 | 1.36 |
| 25 | 425 | 0.721604 | 0.463 | 0.745 | 0.745 | 0.694 | 1.000 | 0.422 | 1.13 |
| 50 | 450 | 0.875908 | 0.490 | 0.882 | 0.882 | 0.889 | 1.000 | 0.752 | 0.98 |

"Updates seen" counts the original 300, the E0 100, and the new steps. The moments themselves only cover the steps since the reset. At step 50 the screen is met: class mismatches are 0, blank L1 is 0.174, spatial-mean center is 160 px, flip center error is 120 px. Counts are 45/6/6. The primary run stops there. Loss is 3.665 and attention NLL is 2.983, both still falling. The curve is `docs/research/airportvisionnet-v0.2.8-trajectory.svg`.

The step-25 dip is real. Tug AP50 returns from 0.554 to 1.0, and cone AP50 falls from 0.691 to 0.422, then both are above their E0 values at step 50. Wide recall is back to 1.0. The tug and the narrow aircraft that E0 had pushed under IoU 0.50 are both correct again at step 50, IoU 0.673 and 0.730.

## 6. Optimizer-reset ablation

The branch point is the step-50 full-state checkpoint. D0 loads weights, moments, and RNG and trains 100 steps. D1 loads the same weights, creates a fresh AdamW at the same 1e-4, and trains 100 steps. The learning rate is constant in both. There is no schedule to restart.

At the branch point the first-moment L2 is 0.103 and the second-moment L2 is 0.000866, at moment step 150. D1 starts both at 0. The first update L2 is 0.0110 with the moments and 0.0900 without them, from the same gradient norm of 41.3. The reset takes an eight-times-larger first step. By step 100 the update norms are 0.0107 and 0.0111.

| Branch | AP50 | AP50–95 | Precision | Recall | Narrow recall | Wide recall | Cone AP50 | Aircraft AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0, moments kept | 0.940792 | 0.668443 | 0.884615 | 0.901961 | 0.917 | 1.000 | 1.000 | 0.704 |
| D1, moments reset | 0.926372 | 0.635808 | 0.865385 | 0.882353 | 0.889 | 1.000 | 1.000 | 0.632 |

Keeping the moments is the better branch. A second reset does not explain the gain from step 50 to this point.

The earlier jump does depend on a reset. A from-scratch run with the same seed and no reset reproduces step 300 exactly: loss 4.38424 and AP50 0.605524. One hundred more steps of those original moments score AP50 0.520348. The E0 reset, from the same weights, scored 0.728771. Resetting at the 300-step checkpoint contributed. Resetting again after the new moments had trained for 50 steps did not.

## 7. Learning rate

Not run. The rule requires a plateau, an AP50 change below 0.01 and a relative loss change below 0.02 across an eval window of at least 50 steps, and then a step-size diagnosis. The primary run stopped on the screen after 50 steps, so that window does not exist.

The diagnosis that was computed anyway: every logged primary step has a pre-clip gradient norm above 1. The median is 47.3, so the clip at 1 is active on every step. Median update L2 is 0.0109. That is a measured clipping fact. It was not used to launch a learning-rate change after the results were known.

## 8. Per-object trajectory

Hungarian IoU and the evaluator's true positives are not the same count. At D0, 48 matched queries have IoU at least 0.50 and the evaluator counts 46 true positives, 6 false positives, and 5 false negatives. The two-count gap is confidence and ranking, not a missing match.

Of the original 17 misses, 15 are at or above IoU 0.50 on D0. The two that remain are the 0.5 by 1.0 aircraft. One object that the step-50 checkpoint had recovered, aircraft image 2 index 2, falls back to IoU 0.455.

| Image | Index | Class | At 300 steps | At E0 | At step 50 | At D0 | D0 center px | D0 width ratio |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | cone | miss, center 45 px | 0.078 | 0.230 | 0.767 | 0.82 | 1.07 |
| 0 | 4 | aircraft | miss | 0.142 | 0.574 | 0.765 | 0.42 | 0.99 |
| 0 | 5 | aircraft, 0.5 px | miss | 0.007 | 0.007 | 0.014 | 2.70 | 12.48 |
| 0 | 11 | worker | miss, center 35 px | 0.554 | 0.788 | 0.822 | 1.40 | 1.09 |
| 1 | 1 | aircraft, 0.5 px | miss | 0.024 | 0.031 | 0.036 | 0.96 | 7.45 |
| 2 | 0 | aircraft | miss | 0.111 | 0.267 | 0.522 | 0.39 | 0.99 |
| 2 | 2 | aircraft | miss | 0.504 | 0.540 | 0.455 | 1.08 | 0.97 |
| 3 | 0 | tug | correct, then 0.479 at E0 | 0.479 | 0.673 | 0.805 | 2.52 | 0.98 |
| 3 | 12 | aircraft | correct, then 0.307 at E0 | 0.307 | 0.730 | 0.687 | 1.25 | 1.08 |
| 3 | 15 | worker | miss, center 45 px | 0.544 | 0.635 | 0.802 | 4.12 | 1.08 |

The coarse cone and the two coarse workers are recovered. Their centers are 0.82, 1.40, and 4.12 px. The E0 regressions on the tug and the image-3 aircraft are recovered. Image 2 index 2 is the new regression: the center is 1.08 px and the width ratio is 0.97, so this is a small localization miss around the 0.50 line, not a coarse failure.

## 9. Subpixel signal

The two 0.5 by 1.0 aircraft stay in the evaluation. A 5 by 5 window on image 0 index 5 has pixel standard deviation 0.304, against 0.046 in a window 32 px away, a ratio of 6.65. Replacing its center 3 by 3 with the surrounding median moves the stride-8 feature at that cell by 0.042. The same mask 32 px away moves that cell by 0.0026. The local pixels are visible to the encoder.

Image 1 index 1 is quieter. Its 5 by 5 standard deviation is 0.107, below the shifted window's 0.174, ratio 0.62. The center mask still moves the stride-8 cell by 0.036, against 0.0078 for the far mask. The feature responds. The predicted widths are 12.5 and 7.4 times the annotation, while the centers are already within 2.7 and 1.0 px. A perfect copy of either box has GIoU loss 0, from the v0.2.6 measurement. This sprint does not show that the width is absent from the image. It shows that the current size head has not reached it.

## 10. Oracle decomposition

Oracles edit a copy of the predictions. They are not a trained detector. On D0, the strongest checkpoint:

| Intervention | AP50 | Precision | Recall |
| --- | ---: | ---: | ---: |
| Learned D0 | 0.940792 | 0.885 | 0.902 |
| Ground-truth center | 0.948232 | 0.904 | 0.922 |
| Ground-truth size | 0.940792 | 0.885 | 0.902 |
| Ground-truth box | 0.974635 | 0.942 | 0.961 |
| Ground-truth class scores | 0.934257 | 0.885 | 0.902 |
| Rank a matched detection first | 0.954455 | 0.885 | 0.902 |
| Drop duplicate overlaps | 0.931735 | 0.882 | 0.882 |
| Drop unmatched decoded boxes | 0.954455 | 1.000 | 0.902 |

E0's oracles were 0.841 for center, 0.711 for size, and 0.966 for the full box. The learned detector has closed most of the center gap and all of the size-only gap on the macro average. Full geometry still adds 0.034 AP50. Aircraft under the full-box oracle is 0.873, because unmatched aircraft predictions remain. Class substitution does not help. Duplicate removal lowers AP50. Removing unmatched boxes raises precision to 1 and AP50 to 0.954, with recall unchanged at 0.902.

The step-50 checkpoint, which is the primary best rather than the branch best, has the same learned AP50, 0.876, after a center-only or a size-only swap. Its four misses were combined. D0 recovers two of them. The two 0.5 px aircraft are still combined.

## 11. From-scratch reproducibility

The predeclared scratch budget is 300 + 100 + the 50 primary steps, with no mid-run reset. Seed 4101, 450 steps:

| Step | Loss | Attention NLL | AP50 |
| ---: | ---: | ---: | ---: |
| 300 | 4.38424 | 3.22844 | 0.605524 |
| 400 | 4.06600 | 3.07492 | 0.520348 |
| 450 | 3.81510 | 3.01654 | 0.635704 |

Step 300 matches the historical checkpoint on the loss, the attention NLL, and AP50. The training recipe is reproducible through the original budget. Extending it without a reset does not reproduce E0, the step-50 screen, or D0. Cone AP50 at step 450 is 0. The screen is not met, so seeds 4102 and 4103 were not trained.

The trajectory that reached 0.941 includes one AdamW reset after 300 updates and then 250 updates with the new moments. That reset recipe was not trained from a fresh initialization in this sprint. It is not yet a from-scratch procedure.

## 12. Multi-seed results

Not run. The from-scratch recipe's best AP50 is 0.635704.

## 13. Hardware

NVIDIA GeForce RTX 5070 Ti Laptop GPU. The model stays at 822,407 parameters and 8,400 tokens. Peak allocated memory during the primary extension is 490,686,464 bytes. Peak reserved is 679,477,248 bytes. A later peak in the same process, including the branches and the scratch run, is 497,257,984 bytes allocated and 685,768,704 bytes reserved.

One profiled step after three warmup steps: forward 59.3 ms, backward 127.8 ms, optimizer 7.1 ms. Eval latency on the twenty-forward protocol is 31.6 ms. The from-scratch run completed 450 steps in 293 s, 1.53 steps per second. These timings are not a speed claim against the v0.2.5 run.

## 14. Regression tests

New tests cover exact restore of weights, AdamW moments, scheduler learning rate, and Python, NumPy, and torch RNG; interrupted training against an uninterrupted run; refusal of a weights-only file and of schema `research-train-0`; a fixed metric-row schema; version `0.2.1`; 822,407 parameters; an unchanged default loss; and three production detection heads.

The backend suites plus `test_research_checkpoint.py` passed 105 tests, exit code 0. The pre-existing warning in `test_size_parameterization.py` is unchanged. The frontend source was not modified. Its vitest suite passed 41 tests in 12 files.

## 15. Gate decision

D0 is the strongest learned checkpoint: AP50 0.940792, AP50–95 0.668443, precision 0.884615, recall 0.901961, narrow recall 0.917, wide recall 1.0, cone AP50 1.0, one seed. Gate 2 requires AP50, precision, and recall at or above 0.90 on the required seeds, after Gate 1. Precision is short of 0.90, and the other seeds were not run. The result clears the 0.75 screen on the warm-start path and does not clear the gate.

The primary run was not continued to 400 steps. The predeclared screen fired at step 50. The branch that kept training was the 100-step optimizer comparison, and it had not flattened. More of the same resume might move precision. That was not started, because the investigation cap for an unplanned extension had been reached and the from-scratch recipe had already failed to match this path.

## 16. Remaining blockers

The blocker is not a single label.

The original 300-step run was under-trained in a specific way: its moments, continued, lose AP50, while a reset at that checkpoint gains it. After the reset, fifty and then one hundred and fifty more steps keep improving. Convergence of the reset trajectory was not reached inside the branch budget. Learning-rate clipping is active on every logged step and was not tested, because the plateau rule did not fire.

Two 0.5 px aircraft remain combined misses. Their centers are close. Their widths are several times too large. The local pixels move the encoder feature. That does not identify the failure as missing information, and it does not say the size head will reach them if training continues.

Fifteen of the original seventeen misses are recovered on D0. One recovered aircraft sits just below 0.50 again. Unmatched predictions still account for the precision gap between 0.885 and the 0.954 oracle that drops them.

No production file, production weight, dataset split, score threshold, or NMS setting was changed.

## Hypotheses

H1 is supported. The E0 checkpoint was not the end of the original objective. Fifty resumed steps reach AP50 0.876, and the exact-resume branch reaches 0.941.

H2 is supported for the historical jump and rejected as a repeated intervention. Continuing the original moments from step 300 to step 400 drops AP50 from 0.606 to 0.520. Resetting them, which is what E0 did, reaches 0.729. Resetting a second time, from the step-50 checkpoint, finishes at 0.926 against 0.941 for the kept moments.

H3 is supported inside the budget that was run. The reset trajectory improves localization without an architecture or loss change. It was still moving at the branch cap, so the limit of that trajectory is not known. The continuous, no-reset trajectory does not follow the same curve.

H4 is not supported as a conclusion. The two subpixel widths are unsolved. The pixel and feature probes show a local signal. A representational limit was not measured.
