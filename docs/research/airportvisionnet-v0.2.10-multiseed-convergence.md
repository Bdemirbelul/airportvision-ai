# AirportVisionNet v0.2.10 — Multi-Seed Convergence

The three step-600 checkpoints continue under the original loss to a common step-1000 endpoint. Every seed then passes four-image AP50, precision, and recall of 0.90. The population standard deviation of AP50 falls from 0.07448 to 0.00565. Seed 4103's three missed cones are recovered. Gate 2 is GO. The library stays AirportVisionNet v0.2.1, 822,407 parameters. Sixteen-image training was not started.

## Decision

| Question | Result |
| --- | --- |
| Checkpoint reproduction | **GO.** All three step-600 checkpoints reload to their published metrics. Each has one reset, AdamW moments, RNG, and the frozen data order. |
| Exact training continuation | **GO.** Seed 4101's next 50 updates reproduce the v0.2.9 step-650 scores: AP50 0.954059, precision 0.94, recall 0.921569. |
| Multi-seed convergence | **GO.** At step 1000 the three AP50 values are 0.962376, 0.961034, and 0.949769. |
| Training stability | **GO.** Every seed passes every milestone from step 800 through step 1000. |
| Learning-rate refinement | **NOT RUN.** No seed fails the frozen endpoint, so the predeclared lower-learning-rate rule does not fire. |
| False-positive suppression | **GO.** Precision is 0.959184, 0.959184, and 0.938776. The remaining false positives are the two subpixel aircraft, scored inside the true-positive range. |
| Common recipe qualification | **GO.** The qualified budget is the original recipe continued to step 1000, one reset, no second reset. |
| Architecture qualification | **GO.** |
| Gate 2 | **GO.** |
| Sixteen-image training eligibility | **GO.** |
| Sixteen-image training execution | **NOT RUN.** |
| Full dataset training | **NO-GO.** |
| Production deployment | **NO-GO.** |

## 1. What was frozen before the new runs

The common endpoint is step 1000 for every seed. That is 400 additional updates from the step-600 full state. Intermediate milestones at 650, 700, 750, 800, 850, 900, and 950 are diagnostic. A seed does not keep its own best checkpoint.

The objective, decoder, sigma 0.01, score threshold 0.05, class-wise NMS 0.5, and the single AdamW reset at step 300 are unchanged. Continuation refuses a second reset. Learning rate stays 1e-4 unless the late-stage rule below fires, and that rule was written before these runs were scored.

A lower learning rate is allowed only when step 1000 fails the gate, late gradients are still clipped, and a failing seed is stalled or oscillating. Stalled means its minimum of AP50, precision, and recall rose by less than 0.02 from step 800 to step 1000. Oscillating means at least three objects fall back through IoU 0.5 across the late milestones. The candidate rate is 1e-5 when the median pre-clip norm is at least 10, and 2e-5 when that median is at least 2. A seed that is still improving does not qualify.

## 2. Step-600 reproduction

Each file loads with schema `research-train-1`, policy `exact`. The official loader still refuses these research checkpoints. Global step is 600. `resetsApplied` is 1. The learning rate is 1e-4. The moment counter is 300, which is the number of updates since the single reset. Python, NumPy, torch, and CUDA generator state are present. The data order matches the four development images.

| Seed | AP50 | Precision | Recall | Cone AP50 | TP / FP / FN | expAvg L2 | expAvgSq L2 |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 4101 | 0.954762 | 0.921569 | 0.921569 | 1.0 | 47 / 4 / 4 | 0.112572 | 0.001620 |
| 4102 | 0.925668 | 0.865385 | 0.882353 | 1.0 | 45 / 7 / 6 | 0.109534 | 0.002013 |
| 4103 | 0.784241 | 0.87234 | 0.803922 | 0.257426 | 41 / 6 / 10 | 0.120695 | 0.002411 |

Every compared field, including AP50–95, narrow and wide recall, and the Hungarian hit count, matches the v0.2.9 record within 1e-4. AdamW was not reinitialized.

## 3. Trajectories

Loss keeps falling. Detection quality does not follow it one-for-one. Seed 4102 drops to AP50 0.812268 at step 650 and is back above 0.90 by step 750. Seed 4103 crosses the gate at step 800 and stays there. The curves are in `docs/research/airportvisionnet-v0.2.10-trajectories.svg`.

| Step | 4101 AP50 / P / R | 4102 AP50 / P / R | 4103 AP50 / P / R |
| ---: | --- | --- | --- |
| 600 | 0.954762 / 0.921569 / 0.921569 | 0.925668 / 0.865385 / 0.882353 | 0.784241 / 0.87234 / 0.803922 |
| 650 | 0.954059 / 0.94 / 0.921569 | 0.812268 / 0.88 / 0.862745 | 0.804563 / 0.895833 / 0.843137 |
| 700 | 0.958812 / 0.959184 / 0.921569 | 0.93696 / 0.918367 / 0.882353 | 0.875512 / 0.918367 / 0.882353 |
| 750 | 0.951782 / 0.938776 / 0.901961 | 0.95908 / 0.959184 / 0.921569 | 0.882609 / 0.938776 / 0.901961 |
| 800 | 0.961021 / 0.959184 / 0.921569 | 0.961584 / 0.959184 / 0.921569 | 0.947146 / 0.938776 / 0.901961 |
| 850 | 0.960594 / 0.959184 / 0.921569 | 0.956955 / 0.959184 / 0.921569 | 0.947261 / 0.938776 / 0.901961 |
| 900 | 0.971782 / 0.979592 / 0.941176 | 0.948837 / 0.938776 / 0.901961 | 0.949161 / 0.938776 / 0.901961 |
| 950 | 0.962376 / 0.959184 / 0.921569 | 0.960044 / 0.959184 / 0.921569 | 0.957096 / 0.959184 / 0.921569 |
| 1000 | 0.962376 / 0.959184 / 0.921569 | 0.961034 / 0.959184 / 0.921569 | 0.949769 / 0.938776 / 0.901961 |

Every logged gradient from step 800 onward is clipped. The median pre-clip norm is 31.7. Parameter-update L2 stays on the order of 0.01. That clipping was already present on the successful seed-4101 trajectory, and the gate still passes, so it is not by itself a reason to change the learning rate.

Wide recall is 1.0 on every seed at step 1000. Matched-query class mismatches are 0. Blank permutation L1 is 0.183164, 0.075045, and 0.095305. Flip-center shift is 103.1, 134.0, and 101.6 px. The checkpoints still depend on the image. This is not a Gate 1 run.

## 4. Step 1000

| Metric | Seed 4101 | Seed 4102 | Seed 4103 |
| --- | ---: | ---: | ---: |
| AP50 | 0.962376 | 0.961034 | 0.949769 |
| AP50–95 | 0.834967 | 0.749492 | 0.82159 |
| Precision | 0.959184 | 0.959184 | 0.938776 |
| Recall | 0.921569 | 0.921569 | 0.901961 |
| Narrow recall | 0.944444 | 0.944444 | 0.916667 |
| Wide recall | 1.0 | 1.0 | 1.0 |
| Aircraft AP50 | 0.811881 | 0.805171 | 0.748845 |
| Tug / worker / safety-vest / cone AP50 | 1.0 | 1.0 | 1.0 |
| TP / FP / FN | 47 / 2 / 4 | 47 / 2 / 4 | 46 / 3 / 5 |
| Hungarian hits at IoU 0.5 | 49 | 49 | 48 |
| Class mismatches | 0 | 0 | 0 |
| Median center error (px) | 0.293126 | 0.293761 | 0.276102 |
| Mean matched IoU | 0.881115 | 0.847279 | 0.87733 |

Precision and recall reconcile with the counts. For seed 4101, 47 / (47 + 2) = 0.959184 and 47 / 51 = 0.921569. Seed 4103 is 46 / (46 + 3) = 0.938776 and 46 / 51 = 0.901961. Hungarian matching recovers two more objects than the confidence-ranked evaluator on each seed. Those two are not removed from the official score.

| Aggregate | Mean | Population std | Sample std | Min | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| AP50 | 0.957726 | 0.005653 | 0.006924 | 0.949769 | 0.962376 |
| Precision | 0.952381 | 0.009620 | 0.011783 | 0.938776 | 0.959184 |
| Recall | 0.915033 | 0.009243 | 0.011321 | 0.901961 | 0.921569 |

The worst seed is 4103. Its AP50 is 0.949769. A mean is not required for the decision, and the mean is not what passes the gate. Each seed passes on its own.

AP50 population standard deviation at step 600 was 0.07448. At step 1000 it is 0.005653. The spread shrinks by 0.06883. The seed gap closes rather than holding or growing.

## 5. Seed 4103 and the cones

At step 300, before this continuation, seed 4103's AP50 was 0.608944 against seed 4101's 0.605524. The gap opened after the reset. At step 600 the cone AP50 is 0.257426, from three cones on image 0:

| Cone index | IoU | Center (px) | Width ratio | Score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.119539 | 5.86 | 1.51 | 0.868 |
| 2 | 0.240688 | 8.43 | 3.25 | 0.867 |
| 3 | 0.307586 | 1.98 | 1.14 | 0.680 |

By step 800 those three are no longer under IoU 0.5, and cone AP50 is 1.0. It is still 1.0 at step 1000. The best query on each cone then has IoU 0.786, 0.882, 0.937, and 0.895. This is delayed localization, not a cone representation that additional training cannot move. The same continuation recovers seed 4102's step-650 cone regressions.

The historical boundary still contains both the AdamW reset and the generator re-seed. This sprint does not separate those two operations. It shows that keeping the moments and training longer removes the cone gap.

## 6. False positives, false negatives, and the two narrow aircraft

At step 1000 the official threshold is still 0.05.

Seeds 4101 and 4102 each have two false positives. Both are the approximately 0.5 px aircraft. The boxes sit on those objects. The class is aircraft. The centers are under 0.6 px. The widths are still too large, so IoU stays under 0.5 and the evaluator counts each box as a false positive and the object as a false negative. Scores are 0.89 to 0.94, against true-positive medians of 0.960 and 0.959. Ranking does not separate them.

Seed 4103 has those two plus one more aircraft on image 2, index 0, at IoU 0.459, center error 0.63 px, score 0.957. That object had reached IoU 0.5 earlier and is back under it at step 1000.

Width ratios on the two subpixel aircraft move in the right direction and do not reach IoU 0.5:

| Seed | Image 0 index 5, step 600 to 1000 | Image 1 index 1, step 600 to 1000 |
| --- | --- | --- |
| 4101 | IoU 0.021 to 0.166, width ratio 10.41 to 3.48, center 0.56 to 0.40 px | IoU 0.109 to 0.114, width ratio 4.07 to 1.43 |
| 4102 | IoU 0.007 to 0.157, width ratio 14.95 to 2.92 | IoU 0.037 to 0.249, width ratio 5.66 to 1.65 |
| 4103 | IoU 0.006 to 0.054, width ratio 19.41 to 6.38 | IoU 0.046 to 0.270, width ratio 6.34 to 2.27 |

Attention mass on a 0.5 px box is outside every token center, so an outside-mass of 1.0 on those two objects is the lattice, not evidence that the query is looking somewhere else. The best-query IoU equals the assigned-query IoU. There is no better query hiding a tighter box.

Overlays: `docs/research/airportvisionnet-v0.2.10-overlays/`.

## 7. Oracle decomposition

These edits are applied to the step-1000 predictions. They are not trained, and they are not an inference path.

| Edit | 4101 AP50 | 4102 AP50 | 4103 AP50 |
| --- | ---: | ---: | ---: |
| Learned detector | 0.962376 | 0.961034 | 0.949769 |
| Ground-truth center | 0.971782 | 0.961034 | 0.959802 |
| Ground-truth size | 0.962376 | 0.961034 | 0.958284 |
| Ground-truth geometry | 0.980198 | 0.980198 | 0.980198 |
| Ground-truth class | 0.948119 | 0.947129 | 0.934257 |
| Rank matched first | 0.962376 | 0.962376 | 0.954455 |
| Drop unmatched | 0.962376, precision 1.0 | 0.962376, precision 1.0 | 0.954455, precision 1.0 |

Replacing size alone does not move seed 4101 or 4102. Replacing the center moves seed 4101 by about 0.01. Replacing the full geometry raises every seed to AP50 0.980198, precision 1.0, and recall 0.960784. Dropping unmatched predictions sets precision to 1.0 and leaves recall where it is, which is the same statement as the false-positive table: the precision gap is those unmatched boxes. Class substitution does not help. The cross-seed gap that remains is geometry on a few aircraft, concentrated on the two subpixel widths.

## 8. Acceptance table

The official point is step 1000. The threshold is 0.05.

| Criterion | Required | Seed 4101 | Seed 4102 | Seed 4103 | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| Macro AP50 | ≥ 0.90 on every seed | 0.962376 | 0.961034 | 0.949769 | **PASS** |
| Precision at IoU 0.5 | ≥ 0.90 on every seed | 0.959184 | 0.959184 | 0.938776 | **PASS** |
| Recall at IoU 0.5 | ≥ 0.90 on every seed | 0.921569 | 0.921569 | 0.901961 | **PASS** |
| Score threshold | 0.05 | 0.05 | 0.05 | 0.05 | unchanged |
| Narrow recall | no written floor | 0.944444 | 0.944444 | 0.916667 | reported |
| Wide recall | no written floor | 1.0 | 1.0 | 1.0 | reported |
| Class mismatches | no written floor | 0 | 0 | 0 | reported |
| Gate 1 one-image protocol | separate | not run | not run | not run | not run |

Steps 800, 850, 900, 950, and 1000 all pass the three numerical rows on all three seeds. Step 1000 is not a single favorable checkpoint. Recall on seed 4101 is higher at step 900 (0.941176) than at step 1000 (0.921569). The selection rule does not move to 900 after seeing that.

Gate 1, the separate one-image cone training protocol, was not run on these weights. The v0.2.2 one-image pass belongs to an earlier recipe. It is not a measurement of this checkpoint.

## 9. Diagnosis

The step-600 failure was insufficient training duration. Seed 4103 matched seed 4101 at the reset and needed about 200 more updates after step 600 to clear the same gate. The cones that looked class-specific at step 600 are recovered, with cone AP50 1.0.

The residual after the passing endpoint is the width of the two approximately 0.5 px aircraft, plus one aircraft on seed 4103 that sits at IoU 0.459. Full-geometry oracle is the edit that moves the score. Center-only and size-only edits do not. That is a geometry limitation on those boxes. It does not fail the written gate.

Clipping remains universal. The late-stage learning-rate rule does not fire, because no seed fails step 1000 and the failing-seed stall test is empty. A lower learning rate was not trained.

## 10. Qualified recipe

`airportvisionnet-v2-restart300-endpoint1000` is the v0.2.9 recipe with a longer common endpoint.

1. Initialize from the seed. AdamW at 1e-4, betas (0.9, 0.999), weight decay 1e-4, clip 1, no scheduler, autocast on the forward only.
2. Train 300 updates.
3. Reset AdamW once. Re-seed torch and CUDA with that same seed. Keep the weights and the learning rate.
4. Continue to 1000 updates without another reset.
5. Score every seed at step 1000. Do not pick a different step per seed.

The accepted weights are:

- `backend/data/external/runs/sanity/v2/multiseed-convergence/primary/seed-4101-step-1000.pt`
- `backend/data/external/runs/sanity/v2/multiseed-convergence/primary/seed-4102-step-1000.pt`
- `backend/data/external/runs/sanity/v2/multiseed-convergence/primary/seed-4103-step-1000.pt`

The step-600 sources under `gate2-qualification/` were not overwritten.

## 11. Sixteen-image protocol for the next sprint

Sixteen-image training is eligible and was not executed.

The next sprint uses this qualified recipe, not a new architecture and not a new loss. It trains from independent random initializations, with the same single reset at step 300 and the same step-1000 score. It does not fine-tune these three checkpoints and call that a new seed. It uses training images only. The frozen test split stays unread. The score threshold stays 0.05.

The image set is the next sixteen ground training representatives after the four already used, chosen by a fixed rule and written down before training. Gate 1's one-image protocol was not repeated here. If that protocol is still required as an entry check, it is a separate run and it is not satisfied by the v0.2.2 result.

No acceptance floor is invented for the sixteen-image score in this note. The four-image floors stay 0.90. The sixteen-image numbers are reported on their own.

## 12. Cost and hardware

1,200 optimizer updates were run: 400 on each seed. The conditional learning-rate budget was not used. Wall clock for that process, including the milestone evaluations, was 1,108 seconds. A startup profile on a throwaway initialization, three warmup steps and one timed step, measured forward 49.7 ms, backward 135.4 ms, and optimizer 6.1 ms. The same twenty-forward eval protocol measured 32.2 ms in that profile and 25.7 ms later on the seed-4101 step-1000 weights. Those are two measurements in one session. They are not a speed claim against the 12.2 ms or 43.8 ms figures from v0.2.9.

GPU: NVIDIA GeForce RTX 5070 Ti Laptop, 12,227 MiB. Parameters: 822,407. The profile's peak allocated memory is 488,879,104 bytes and peak reserved is 677,380,096 bytes.

Git commit `76abe07a8237c307e18c754dea238d77bbb17bae`. The worktree is dirty.

## 13. Files and tests

| Path | Role |
| --- | --- |
| `backend/app/research/airportvisionnet/v2/recipe.py` | Common endpoint, continuation checks, late-learning-rate rule |
| `backend/app/research/airportvisionnet/v2/multiseed.py` | Reproduction and the step-1000 continuation |
| `backend/tests/test_multiseed.py` | Reset refusal, moment preservation, common-endpoint gate |
| `docs/research/airportvisionnet-v0.2.10-convergence.json` | Machine-readable record |
| `docs/research/airportvisionnet-v0.2.10-trajectories.svg` | Three-seed AP50 curves |
| `docs/research/airportvisionnet-v0.2.10-overlays/` | Step-1000 false-positive overlays |
| `backend/data/external/runs/sanity/v2/multiseed-convergence/` | Full-state checkpoints |

The backend modules `test_multiseed.py`, `test_recipe.py`, `test_research_checkpoint.py`, `test_airportvisionnet_v2.py`, `test_airportvisionnet.py`, `test_learning_controls.py`, `test_trunk_gradients.py`, and `test_size_parameterization.py` were run together: 110 tests, exit code 0. The existing warning in `test_size_parameterization.py` remains. Frontend vitest, with frontend source unchanged: 12 files, 41 tests, exit code 0.
