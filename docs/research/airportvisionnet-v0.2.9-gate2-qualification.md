# AirportVisionNet v0.2.9 — Gate 2 Qualification

The historical checkpoint `D0-exact.pt` reproduces, and the versioned recipe `airportvisionnet-v2-restart300-total550` rebuilds those same parameters from seed 4101. At the frozen 600-update checkpoint, seed 4101 passes the four-image gate and seeds 4102 and 4103 do not. Gate 2 is NO-GO. The library stays AirportVisionNet v0.2.1, 822,407 parameters. Sixteen-image training was not started.

## Decision

| Question | Result |
| --- | --- |
| Historical checkpoint reproduction | **GO.** `D0-exact.pt` reloads to AP50 0.940792, precision 0.884615, recall 0.901961, with 46 true positives, 6 false positives, and 5 false negatives. |
| From-scratch reproducibility | **GO.** Seed 4101, trained from a new initialization, matches the historical milestones and matches the D0 parameters. Maximum absolute parameter difference is 0. |
| Training recipe qualification | **NO-GO.** The recipe is fixed and reproducible. It does not meet the gate on every required seed. |
| False-positive suppression | **NO-GO.** The official 0.05 operating point still leaves high-scoring false positives inside the true-positive score range. |
| Multi-seed validation | **NO-GO.** Seeds 4102 and 4103 fail the frozen step. |
| Architecture qualification | **NO-GO.** The architecture is unchanged and is sufficient on seed 4101. It is not qualified until every seed passes. |
| Gate 2 | **NO-GO.** |
| Sixteen-image training eligibility | **NO-GO.** |
| Sixteen-image training execution | **NOT RUN.** |
| Full dataset training | **NO-GO.** |
| Production deployment | **NO-GO.** Production YOLO11m weights and the active pipeline were not modified. |

## 1. Gate that was applied

The written Gate 2 rule, repeated from v0.2.2 through v0.2.8, is four-image macro AP50, precision, and recall each at least 0.90 on every seed 4101, 4102, and 4103. A mean does not replace a seed. The official decoder is unchanged: score threshold 0.05, class-wise NMS at IoU 0.5, maximum 100 detections, ignore policy `match-then-suppress`. No calibration protocol exists in that gate, so threshold sweeps stay diagnostic.

Gate 1 remains the separate one-image cone protocol. It was not trained inside this budget. Blank-image and flip measurements below are diagnostics on the four-image checkpoints. They are not a Gate 1 result.

## 2. Historical checkpoint reproduction

`backend/data/external/runs/sanity/v2/convergence-recovery/D0-exact.pt` loads through schema `research-train-1`, policy `exact`. The library loader refuses it: the file has no `version` field, so the official check reads `airportvisionnet-0.2 None` against library `0.2.1`. The stored role is `branch`. The stored `globalStep` is 100, which is the length of the D0 branch that resumed `extension-step-50.pt` with `resetOptimizer: false`. The scientific total is 550 updates: 300, one AdamW reset, then 250. The file's own step counter was not rewritten.

The reload matches the published checkpoint:

| Metric | Measured |
| --- | ---: |
| AP50 | 0.940792 |
| AP50–95 | 0.668443 |
| Precision | 0.884615 |
| Recall | 0.901961 |
| Narrow recall | 0.916667 |
| Wide recall | 1.0 |
| Aircraft / tug / worker / safety-vest / cone AP50 | 0.70396 / 1.0 / 1.0 / 1.0 / 1.0 |
| Evaluator true positives / false positives / false negatives | 46 / 6 / 5 |
| Hungarian matches at IoU 0.5 | 48 |
| Matched-query class mismatches | 0 |
| Mean matched IoU | 0.80434 |
| Median center error | 0.570702 px |
| Median width / height ratio | 1.02331 / 1.04856 |
| Blank permutation L1 | 0.169929 |
| Horizontal-flip center shift | 121.607 px |
| Spatial-mean center | 156.225 px |

AdamW in the file is learning rate 1e-4, betas (0.9, 0.999), weight decay 1e-4. There is no scheduler and no GradScaler. The stored training block is autocast fp16 on the forward only, Gaussian sigma 0.01, attention weight 1, background norm `matched`, batch 4, no augmentation. The data order is the four development sha256 values in the frozen selection order.

The 48 Hungarian hits and the 46 evaluator true positives are different counts. Two objects are paired by the Hungarian match at IoU 0.5 and are not true positives under confidence-ranked matching. The published suggestion of 46 / 6 / 5 is the evaluator count, and this reload confirms it.

## 3. Recipe

`airportvisionnet-v2-restart300-total550` is implemented in `backend/app/research/airportvisionnet/v2/recipe.py`.

1. Seed the torch and CUDA generators.
2. Initialize `AirportVisionNetV2` and AdamW.
3. Run 300 updates. Learning rate stays 1e-4. Clip is 1. There is no scheduler.
4. At completed step 300, and only then, replace AdamW. Parameters are checked equal before and after. The learning rate stays 1e-4.
5. Immediately before that new AdamW, re-seed the torch and CUDA generators with the same seed. That re-seed is the historical E0 boundary. It is recorded separately from the optimizer reset.
6. Continue with the new moments. A second reset raises.

Resume before step 300 requires zero resets. Resume at step 300 accepts the before-reset file or the after-reset file. Resume after step 300 requires exactly one reset. Full state is schema `research-train-1`: weights, AdamW, RNG, data order, and `resetsApplied`.

The selection rule was written before any v0.2.9 training result. If step 550 meets AP50, precision, and recall of 0.90, the frozen budget is 550. Otherwise the same optimizer continues, without another reset, through 575, 600, 625, and 650. The frozen budget is the earliest of those milestones that meets all three. If none do, it is the milestone with the largest minimum of the three. Seeds 4102 and 4103 train from their own random initializations for that same budget and are scored only at that step.

## 4. From-scratch reproduction, seed 4101

Seed 4101 was constructed with `torch.manual_seed(4101)` and a new `AirportVisionNetV2`. It was not initialized from D0 or from E0.

| Updates | Historical AP50 | Reconstructed AP50 | Gap |
| ---: | ---: | ---: | ---: |
| 300 | 0.605524 | 0.605524 | 0 |
| 400 | 0.728771 | 0.728771 | 0 |
| 450 | 0.875908 | 0.875908 | 0 |
| 550 | 0.940792 | 0.940792 | 0 |

Step 300 also matches the historical logged loss 4.38424 and attention NLL 3.22844. Precision and recall at step 550 are 0.884615 and 0.901961, the same published D0 figures, including 46 / 6 / 5.

The parameters at reconstructed step 550 and the parameters in `D0-exact.pt` were compared on CPU. The maximum absolute difference is 0. That is parameter agreement with the historical checkpoint, measured in this software stack, on the RTX 5070 Ti Laptop. The original process did not keep a complete RNG trace, so this is not a claim that an unlogged generator stream was replayed. The reconstruction repeats the documented initialization and the documented re-seed at step 300, and those steps are sufficient to land on the historical weights here.

Three different statements stay separate:

- Historical checkpoint reproduction loads `D0-exact.pt` and scores it. That succeeded.
- Exact full-state resume is what the recipe checkpoints support. The step-550 file is a full `research-train-1` checkpoint with one reset recorded. It was not used to start the from-scratch run.
- Reconstructed from-scratch training produced the same milestone metrics and the same parameters as D0.

No seed-specific hyperparameter was changed to force that match.

## 5. False positives on D0

The operating point is the official decoder. Counts are 46 true positives, 6 false positives, 5 false negatives. True-positive scores have median 0.87999. False-positive scores have median 0.87452. Five of the six false positives score between 0.730 and 0.923, inside the true-positive range. The score ranking does not separate them.

| Image | Query | Class | Score | No-object | Nearest label | IoU | Center (px) | Attention |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| 0 | 29 | aircraft | 0.87452 | 0.00732 | aircraft | 0.0135 | 2.70 | peaked, mode–expectation 2.43 px |
| 0 | 22 | aircraft | 0.72974 | 0.0806 | aircraft | 0.00059 | 17.4 | diffuse, mode–expectation 209 px |
| 0 | 24 | safety-vest | 0.42164 | 0.282 | aircraft | 0.00108 | 21.8 | mode–expectation 20.9 px |
| 1 | 22 | aircraft | 0.89177 | 0.00922 | aircraft | 0.0364 | 0.964 | peaked, mode–expectation 2.26 px |
| 2 | 29 | aircraft | 0.81189 | 0.0141 | aircraft | 0.455 | 1.08 | peaked, mode–expectation 4.31 px |
| 3 | 14 | aircraft | 0.92334 | 0.00224 | tug | 0 | 77.3 | diffuse, mode–expectation 93.3 px |

Measured categories:

- Queries 29 on image 0 and 22 on image 1 are the two approximately 0.5 px aircraft. The assigned class is correct, the center is within a few pixels, and the box is several times too wide. They are poorly localized objects, and they are also the false negatives for those ground-truth boxes. They are not background.
- Query 29 on image 2 is the same class, center error 1.08 px, IoU 0.455. It misses the 0.5 cutoff. It is a localization miss. By step 600 of the same run its IoU is 0.651 and it is no longer a false positive.
- Query 24 on image 0 is the only false positive below every true-positive score. Same-class IoU with a safety-vest is 0. The nearest labeled box is an aircraft 22 px away. A diagnostic threshold of 0.5 removes this one box and no true positive: precision becomes 0.901961, recall stays 0.901961, and AP50 stays 0.940792. That threshold was not adopted.
- Query 22 on image 0 has IoU 0.0006 with the nearest aircraft and its attention mode is 209 px away from the decoded box. The automatic 32 px rule calls it poorly localized. The attention is not a tight peak on that aircraft.
- Query 14 on image 3 scores 0.923, has IoU 0 with every labeled box, and sits about 77 px from the nearest tug. The decoded box is on foreground structure beside the jet bridge. The attention mode is 93 px from the box. It is an unmatched high-scoring prediction. Annotations were not changed.

A diagnostic sweep from 0.01 through 0.4 leaves the official 46 / 6 / 5 counts unchanged. At 0.5 and 0.6 the vest box drops and precision reaches 0.901961 without a recall change. At 0.7 AP50 falls to 0.841782 and recall falls to 0.862745. The precision deficit at 0.05 is a learned scoring and localization problem. It is not cured by the official threshold. The official evaluator and the 0.05 threshold were left unchanged. Ground-truth matching was not used to suppress inference.

Overlays: `docs/research/airportvisionnet-v0.2.9-overlays/d0-false-positives-image*.jpg`. The diagnostic curve is `docs/research/airportvisionnet-v0.2.9-pr.svg`.

## 6. Extension and the frozen budget

Step 550 has precision 0.884615, so the predeclared extension ran. AdamW was not reset again. Every logged gradient, one every 25 updates, was clipped. Pre-clip norms stay near 30–60. Parameter-update L2 stays near 0.011.

| Updates | AP50 | Precision | Recall | AP50–95 | False positives |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 550 | 0.940792 | 0.884615 | 0.901961 | 0.668443 | 6 |
| 575 | 0.856992 | 0.882353 | 0.882353 | 0.618086 | 6 |
| 600 | 0.954762 | 0.921569 | 0.921569 | 0.694128 | 4 |
| 625 | 0.95802 | 0.921569 | 0.921569 | 0.61933 | 4 |
| 650 | 0.954059 | 0.94 | 0.921569 | 0.623911 | 3 |

Step 600 is the earliest milestone that meets all three gate numbers on seed 4101. It was written down before seeds 4102 and 4103 started. Step 625 has a higher AP50 and a lower AP50–95. The rule does not select on AP50 alone. Wide recall is 1.0 at every one of these milestones. Attention NLL falls from 2.92047 at step 550 to 2.88907 at step 600.

The four false positives at the selected seed-4101 checkpoint are:

| Image | Query | Class | Score | Nearest | IoU | Center (px) | Reading |
| ---: | ---: | --- | ---: | --- | ---: | ---: | --- |
| 0 | 29 | aircraft | 0.84583 | aircraft | 0.0212 | 0.563 | the 0.5 px aircraft, attention peaked |
| 0 | 22 | aircraft | 0.46122 | aircraft | 0.00068 | 25.4 | diffuse, mode–expectation 217 px |
| 1 | 22 | aircraft | 0.80663 | aircraft | 0.109 | 0.881 | the other 0.5 px aircraft, attention peaked |
| 3 | 14 | aircraft | 0.88482 | tug | 0 | 78.3 | unmatched, mode–expectation 94 px |

True-positive median score is 0.87678. False-positive median score is 0.84583. The vest false positive and the image-2 near-miss are gone. The two subpixel aircraft and the high-scoring unmatched aircraft remain. Overlays: `step600-false-positives-image*.jpg` in the same directory.

## 7. Three seeds at the frozen step

Each seed started from its own generator seed, used one reset at step 300, re-seeded at that boundary with its own seed, and stopped at 600 updates. Seed 4101's extra updates through 650 were the pilot extension used to choose the budget. They are not the official score. The official row is step 600 for every seed.

| Metric | Seed 4101 | Seed 4102 | Seed 4103 |
| --- | ---: | ---: | ---: |
| AP50 | 0.954762 | 0.925668 | 0.784241 |
| AP50–95 | 0.694128 | 0.707259 | 0.645718 |
| Precision | 0.921569 | 0.865385 | 0.87234 |
| Recall | 0.921569 | 0.882353 | 0.803922 |
| Narrow recall | 0.944444 | 0.888889 | 0.777778 |
| Wide recall | 1.0 | 1.0 | 1.0 |
| Aircraft AP50 | 0.773811 | 0.628342 | 0.663779 |
| Tug / worker / safety-vest AP50 | 1.0 | 1.0 | 1.0 |
| Cone AP50 | 1.0 | 1.0 | 0.257426 |
| True positives / false positives / false negatives | 47 / 4 / 4 | 45 / 7 / 6 | 41 / 6 / 10 |
| Hungarian hits at IoU 0.5 | 49 | 47 | 43 |
| Matched-query class mismatches | 0 | 0 | 0 |
| Blank permutation L1 | 0.170828 | 0.069385 | 0.085216 |
| Flip center shift (px) | 118.52 | 146.676 | 101.704 |
| Spatial-mean center (px) | 153.812 | 138.53 | 133.288 |
| Resets applied | 1 | 1 | 1 |

| Aggregate at step 600 | Mean | Std | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| AP50 | 0.888224 | 0.07448 | 0.784241 | 0.954762 |
| AP50–95 | 0.682368 | 0.026464 | 0.645718 | 0.707259 |
| Precision | 0.886431 | 0.025008 | 0.865385 | 0.921569 |
| Recall | 0.869281 | 0.048910 | 0.803922 | 0.921569 |
| Narrow recall | 0.870370 | 0.069290 | 0.777778 | 0.944444 |
| Wide recall | 1.0 | 0 | 1.0 | 1.0 |

The worst seed by AP50 is 4103.

Seed 4102 at the non-selected step 575 scores AP50 0.943663, precision 0.901961, and recall 0.901961. Seed 4101 at that same step scores 0.856992, 0.882353, and 0.882353. Seed 4103 at that step scores 0.785734, 0.857143, and 0.823529. No measured milestone is a pass for all three seeds. The budget was not moved after seed 4102 was observed.

Step 300, before the reset, is AP50 0.605524, 0.526921, and 0.608944. Seed 4103 matches seed 4101 at the reset and then falls behind: step 400 is 0.620557 against seed 4101's 0.728771. The seed gap opens in the post-reset phase.

Class mismatches are zero on every seed. Assigned queries carry the right class. The misses are localization and ranking. Wide-object recall is 1.0 on every seed. Blank L1 is above 0.01 and the flip shift is above 100 px on every seed, so the four-image checkpoints still depend on the image. That is a measurement, not a completed Gate 1 run.

## 8. The two subpixel aircraft

Both objects remain in the evaluation. At the official step, every seed assigns them the aircraft class, places the center within about 1.5 px, and predicts a box several times too wide. IoU stays under 0.11.

| Seed | Image 0, index 5 | Image 1, index 1 |
| --- | --- | --- |
| 4101 | IoU 0.0212, center 0.563 px, width ratio 10.41, height ratio 4.53, score 0.846 | IoU 0.109, center 0.881 px, width ratio 4.07, height ratio 1.91, score 0.807 |
| 4102 | IoU 0.00699, center 1.47 px, width ratio 14.95 | IoU 0.0373, center 0.717 px, width ratio 5.66 |
| 4103 | IoU 0.00627, center 1.54 px, width ratio 19.41 | IoU 0.0460, center 1.19 px, width ratio 6.34 |

On seed 4101 the image-2 aircraft that had regressed to IoU 0.455 at step 550 is back to IoU 0.651 at step 600. Seed 4103 still misses three cones, at IoU 0.241, 0.308, and 0.120, and that is the cone AP50 of 0.257426. Those cones were recovered on the other two seeds.

## 9. Acceptance table

Required values are the written 0.90 floors. Rows without a written floor are reported and are not given a new cutoff.

| Criterion | Required | Seed 4101 | Seed 4102 | Seed 4103 | Decision |
| --- | --- | ---: | ---: | ---: | --- |
| Macro AP50 | ≥ 0.90 on every seed | 0.954762 | 0.925668 | 0.784241 | **FAIL** |
| Precision at IoU 0.5 | ≥ 0.90 on every seed | 0.921569 | 0.865385 | 0.87234 | **FAIL** |
| Recall at IoU 0.5 | ≥ 0.90 on every seed | 0.921569 | 0.882353 | 0.803922 | **FAIL** |
| Official score threshold | 0.05 | 0.05 | 0.05 | 0.05 | unchanged |
| Narrow recall | no written floor | 0.944444 | 0.888889 | 0.777778 | reported |
| Wide recall | no written floor | 1.0 | 1.0 | 1.0 | reported |
| Matched-query class error | no written floor | 0 | 0 | 0 | reported |
| Gate 1 one-image protocol | historical, separate | not run | not run | not run | not run |

Gate 2 is GO only when the first three rows pass on all three seeds. They do not.

## 10. What the failure is

The recipe implementation is not the blocker. Seed 4101 reproduces D0 parameter-for-parameter, and the same code then trains the other seeds. The architecture, loss, sigma, decoder, and threshold were not changed.

The blocker is optimization dynamics across initializations. Seed 4103 leaves the shared step-300 region and does not reach any 0.90 gate number by update 600. Seed 4102 reaches all three numbers at update 575 and loses precision and recall by the frozen update 600. Loss at step 600 is still about 3.34–3.37, and every logged gradient is clipped, so this budget is not a demonstrated plateau.

The smallest next experiment is one longer budget of the same objective, the same single reset at step 300, and no second reset. Choose the milestone rule on the pilot seed before the other seeds start, then run all three seeds from scratch against that frozen rule. Do not pick a different step for each seed. Do not add a loss, and do not start a new decoder for the two subpixel aircraft unless a later gate passes and those two boxes are the remaining question. A second AdamW reset already measured worse on this trajectory in v0.2.8.

## 11. Cost, hardware, and files

Seed 4101 used 650 updates. Seeds 4102 and 4103 used 600 each. The total is 1,850 optimizer updates, inside the 1,950 cap. Wall time for that training process was 18.9 minutes.

GPU: NVIDIA GeForce RTX 5070 Ti Laptop, 12,227 MiB. Parameters: 822,407. Peak allocated memory during the recipe: 492,804,096 bytes. Peak reserved: 666,894,336 bytes. A startup profile, taken on a throwaway initialization before the recipe, measured forward 71.8 ms, backward 170.4 ms, optimizer 9.5 ms, and single-image eval 43.8 ms. After training, the same twenty-forward eval protocol on the seed-4101 step-600 weights measured 12.2 ms. Those two latency numbers come from different points in the session. They are not a speed claim against the v0.2.8 figure of 31.6 ms.

Git commit recorded in the D0 file and in this worktree is `76abe07a8237c307e18c754dea238d77bbb17bae`. The worktree was dirty.

| Path | Role |
| --- | --- |
| `backend/app/research/airportvisionnet/v2/recipe.py` | Versioned recipe and gate decision |
| `backend/app/research/airportvisionnet/v2/qualification.py` | Reproduction, training, false-positive export |
| `backend/tests/test_recipe.py` | Reset, resume, selection, and gate tests |
| `docs/research/airportvisionnet-v0.2.9-qualification.json` | Machine-readable record |
| `docs/research/airportvisionnet-v0.2.9-pr.svg` | Diagnostic precision-recall curve |
| `docs/research/airportvisionnet-v0.2.9-overlays/` | D0 and step-600 false-positive overlays |
| `backend/data/external/runs/sanity/v2/gate2-qualification/` | Full-state checkpoints, including step 300 before the reset, step 300 after the reset, and step 600 |

Historical checkpoints under `convergence-recovery/`, `staged-geometry/`, and `native/` were not overwritten.

## 12. Tests

`tests/test_recipe.py` covers one reset, the step-300 boundary, unchanged weights and learning rate, refusal of a second reset, resume before and after the boundary, full-state restore, the earliest-pass budget, the three-seed gate, the fixed 0.05 threshold, identical recipe config, the default 822,407-parameter model, the unchanged loss, and the production detector's three detection heads.

Those seven backend modules were run together: 108 tests, exit code 0. The pre-existing warning in `test_size_parameterization.py` remains. Frontend `vitest` was run with the frontend source unchanged: 12 files, 41 tests, exit code 0.
