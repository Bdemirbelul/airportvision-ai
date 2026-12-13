# AirportVisionNet v1.0 — Campaign B3 results

Campaign B3 finished the authorized budget. One trainer ran 2,000 successful optimizer updates from the Campaign B1 update-2000 weights at resolution 960 and exited 0. Before the first optimizer update, the same weights were scored once at 960. Official validation then ran at updates 1000 and 2000. Early stopping did not fire. The budget was not extended. Campaign B2, extra seeds, and larger models were not started. The test split was not opened.

The best B3 checkpoint by official AP50 is update 2000, AP50 0.025517309830397076. That is above the 960 initialization score of 0.013342477615008959 and below the Campaign B1 640 score of 0.0458207155173772. None of the six provisional decision gates are met. Cone localization did move: more validation cones now have a same-class box at IoU 0.50, and cone AP50 rose from 0.000239 to 0.001847. The aggregate small-object AP50 fell.

## Execution

The 960 initialization score started after a first attempt that finished inference and then failed while opening the prediction file, because the output directory had not been created. That attempt wrote no prediction cache. The directory is now created before the cache write. The successful initialization score is the one below. It did not construct an optimizer and did not change the B1 weights.

The training run started at 21:16 local time (UTC+1) on 12 December 2026 and exited at 00:23 on 13 December. Wall clock was 3 hours 6 minutes (11,175 seconds). The trainer clock at update 2000 was 10,692.2 seconds and already included the validation at update 1000. The final validation added about 380 seconds of inference and scoring.

Output directories:

| Directory | Role |
| --- | --- |
| `backend/runs/airportvisionnet-v1/campaign-b3-init960` | Update 0. Unchanged B1 weights, resolution 960, FP32 |
| `backend/runs/airportvisionnet-v1/campaign-b3-base` | The 2,000-update run |

`metrics.jsonl` has 2,000 applied rows, 0 non-finite losses, and 24 skipped micro-batches. `train.log` has no CUDA error and no traceback. `last.json` points at `update-2000.pt`. Its readiness label `trained-unvalidated` means the checkpoint file does not embed the metric report. The official scores are in `val-2000.json`. `best.json` selects update 2000. `early-stop.json`: patience 5, waits 0, `stopped: false`, checks 2, best update 2000. Two checks cannot exhaust patience 5.

The run header records git commit `af7f5ee21206fa6f957ff914f14c21856485c0be`. The process also contained the working-tree instrumentation that logs zoom decisions, feature-level assignments, and class exposure, and the directory fix for the initialization score. Those source changes are committed with this report. Campaign A and Campaign B1 files were not rewritten. After the run, B1 `update-2000.pt` still hashes to `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a` and is still 172,687,781 bytes.

## Configuration that actually ran

Warm start, not an exact resume. Model weights came from `runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt`. AdamW, the cosine scheduler, the RNG, the sampler, and the update counter were created new. B1 optimizer moments were not loaded. The stored checkpoint resolution is 640. `--allow-resolution-change` permitted the warm start at 960. An exact resume at a different resolution is still rejected.

| Setting | Value |
| --- | --- |
| Profile / stage | Base RGB, stage A, 18 classes, 14,358,116 parameters |
| Resolution | 960 |
| Batch / accumulation | 1 / 8, effective batch 8 |
| Precision / device / workers | BF16 training, FP32 validation / CUDA / 0 |
| Seed | 4101 |
| Optimizer | AdamW, weight decay 0.05, betas 0.9 and 0.999, clip 1.0 |
| Learning rate | 1e-5 peak, warmup 100, minimum ratio 0.1, floor 1e-6 |
| Budget | 2,000 updates, epoch cap 16, early-stop patience 5 |
| Validation | updates 1000 and 2000, plus the update-0 initialization score |
| Major checkpoints | every 500 updates |
| Recovery checkpoint | every 250 updates |
| Background | `hard_negative_per_class`, ratio 3 |
| Class balance / sampler | `inverse_sqrt`, `class_balanced`, repeat cap 4, weight cap 8 |
| Small-object zoom | probability 0.5, target side 48, scale cap 3 |
| Loss coefficients | classification 1, IoU 2, distribution focal 0.5, auxiliary 1 |

Dataset fingerprint `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727`. Class mapping `airportvision-ontology-0.5.0`. The preflight load matched every parameter shape and found every weight finite. The same check was repeated before launch: 14,358,116 trainable parameters, all finite, Base profile, stage A, 18 classes, fingerprint match.

The sampler multiset is the same 6,870 draws recorded for B1: 6,808 images once, 23 twice, and 4 four times. Resolution does not change that exposure. Positive class weights are unchanged, and a single-class micro-batch still cancels its weight. The log now also counts how many images in each window still contain each class after augmentation.

## Learning-rate check

The logged rate at update N is `scheduled_learning_rate(N - 1)`. The floor is `1e-5 * 0.1`.

| Point | Logged rate |
| --- | --- |
| Update 1 | 1.0000000000000001e-07 |
| Update 100 | 1e-05 |
| Update 1000 | 5.879021743976725e-06 |
| Update 2000 | 1.0000061514140843e-06 |

## Training curve

Classification numbers are for the hard-negative objective. They are not comparable to Campaign A. They are comparable in definition to Campaign B1, and they are not comparable in magnitude to B1 because the 960 feature maps and the zoom change the set of supervised cells.

| Update | Epoch | Learning rate | Total | Cls | IoU | DFL | Aux | Grad | Positives | Hard negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1.00e-07 | 2.821 | 0.113 | 0.581 | 3.089 | 0.0013 | 11.26 | 387 | 1,401 |
| 100 | 1 | 1.00e-05 | 1.656 | 0.106 | 0.392 | 1.529 | 0.0007 | 12.73 | 583 | 1,968 |
| 500 | 1 | 9.06e-06 | 1.229 | 0.068 | 0.290 | 1.158 | 0.0028 | 8.34 | 287 | 1,161 |
| 1000 | 2 | 5.88e-06 | 0.951 | 0.048 | 0.210 | 0.966 | 0.0006 | 7.88 | 337 | 1,299 |
| 1500 | 2 | 2.46e-06 | 1.121 | 0.076 | 0.236 | 1.142 | 0.0014 | 7.42 | 280 | 1,140 |
| 2000 | 3 | 1.00e-06 | 1.311 | 0.031 | 0.348 | 1.166 | 0.0001 | 11.64 | 377 | 1,353 |

Loss stayed finite. The distribution term started near 3.1 and settled near 1.2, above the B1 band near 0.6. That jump is the warm start onto a denser grid. Gradient norms stayed finite, mostly between 7 and 13. Hard negatives stayed near three to four times the positive-cell count.

Across 2,000 windows the assigner placed 56,095 cone cells. The four feature levels, all classes, received 225,158 / 189,853 / 166,321 / 151,569 positive cells at strides 4, 8, 16, and 32. Cone remained a supervised class: 2,686 of the image draws in the log still contained a cone after augmentation.

Zoom counters, summed over the 2,000 windows:

| Counter | Count |
| --- | ---: |
| Zoom attempts | 7,989 |
| Zoom accepted | 4,973 |
| Aircraft-center guard refusals | 601 |
| Truncated boxes converted to ignore | 3,438 |

About half of the micro-batches drew the zoom, which is the configured probability 0.5. Of those draws, 4,973 changed the canvas. The guard skipped 601 draws that would have moved every aircraft center off the canvas. 3,438 cropped remnants were written as ignore regions instead of as positives or as verified background.

GPU reserved memory peaked at 4,068,474,880 bytes (3.79 GiB). A sample during training showed 4,277 MiB used and 7,580 MiB free on the 12,227 MiB RTX 5070 Ti Laptop GPU. Allocated memory after each optimizer step stayed near 176 MiB, which is the parameter and AdamW state once the graph is freed. The run did not approach the 12 GB capacity. This is the observed peak of the real run, including the 960 forwards, and it is still one machine and one seed.

## Resolution-only baseline

Update 0 is the B1 update-2000 weights evaluated at 960, FP32, batch size 1, official validation split, no confidence floor. Inference took 505.3 seconds and scoring 272.8 seconds. Predictions were cached before scoring.

| Metric | B1 at 640 | Same weights at 960 |
| --- | ---: | ---: |
| AP50 | 0.045821 | 0.013342 |
| AP50–95 | 0.015540 | 0.002980 |
| Aircraft AP50 | 0.327100 | 0.086800 |
| Worker AP50 | 0.100022 | 0.029884 |
| Safety-vest AP50 | 0.139262 | 0.050293 |
| Cone AP50 | 0.000239 | 0.000320 |
| Small AP50 | 0.026135 | 0.004462 |
| Medium AP50 | 0.035326 | 0.006563 |
| Large AP50 | 0.253272 | 0.053637 |
| Precision at recall 0.50 | 0.246099 | 0.011437 |
| Recall at confidence 0.05 | 0.6201 | 0.5289 |
| Recall at confidence 0.50 | 0.2224 | 0.1271 |
| FP/image at confidence 0.50 | 16.05 | 24.82 |
| Sensitivity AP50 | 0.036415 | 0.013178 |

Changing only the inference canvas dropped AP50 by 0.0325 and aircraft AP50 by 0.240. Cone AP50 moved from 0.000239 to 0.000320. The 960 grid did not, by itself, make the frozen 640 detector a better cone detector in ranked AP. Sources at this initialization: airport-ground-operations 0.013834, diploma-2 0.027791, aircraft-turnaround 0.046643.

## Official validation

Protocol unchanged from Campaign A and B1: official validation split, FP32, batch size 1, evaluation decode with no confidence floor, class-aware NMS, the existing candidate caps, ignore regions, source-image coordinates, and the same source-space size bins. Predictions were saved before scoring. Primary scores use the 1,439 detection-eligible validation images and 7,436 ground-truth boxes. Sensitivity drops the same 18 images. That exclusion is an exact 8×8 hash collision with training. It is not a proof that the remaining images are free of near-duplicates, and the split was not edited.

| Update | AP50 | AP50–95 | Aircraft | Cone | Worker | Safety-vest | Small | Medium | Large | P at recall 0.50 | Sensitivity AP50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.013342 | 0.002980 | 0.086800 | 0.000320 | 0.029884 | 0.050293 | 0.004462 | 0.006563 | 0.053637 | 0.011437 | 0.013178 |
| 1000 | 0.023782 | 0.006023 | 0.192236 | 0.001562 | 0.044008 | 0.081313 | 0.001564 | 0.028117 | 0.073404 | 0.109647 | 0.023617 |
| 2000 | 0.025517 | 0.006529 | 0.220427 | 0.001847 | 0.049403 | 0.080976 | 0.001846 | 0.029020 | 0.084806 | 0.127871 | 0.025394 |

Full-precision update-2000 values: AP50 0.025517309830397076, AP50–95 0.006529452169552458, aircraft 0.2204265966191505, cone 0.0018473141854592572, cone AP50–95 0.000460274968349666, worker 0.04940339407638415, safety-vest 0.08097630829757557, small 0.0018455748574774341, medium 0.029020084432384564, large 0.08480575186755654, ranked FP/image 3792.1528839471857, precision at recall 0.50 is 0.1278712059064807, sensitivity AP50 0.025393646296382764.

Per-source AP50 at update 2000: airport-ground-operations 0.09014482496285382, diploma-2 0.04811221458012974, aircraft-turnaround 0.0412691049078537. The airport-ground-operations score rose from 0.013834 at initialization. Diploma-2 and aircraft-turnaround remain below their B1 640 scores of 0.145653 and 0.058440.

Validation at update 1000 took 297.7 seconds of inference and 52.8 seconds of scoring. Update 2000 took 324.9 and 54.9 seconds.

## Required comparison

Campaign A best is update 8000. B1 final is update 2000 at 640. The 960 column is those same B1 weights before any B3 update. B3 columns are the two official checks.

| Metric | A best | B1 640 | B1 weights at 960 | B3 1000 | B3 2000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| AP50 | 0.038944 | 0.045821 | 0.013342 | 0.023782 | 0.025517 |
| AP50–95 | 0.012601 | 0.015540 | 0.002980 | 0.006023 | 0.006529 |
| Aircraft AP50 | 0.342030 | 0.327100 | 0.086800 | 0.192236 | 0.220427 |
| Worker AP50 | 0.066071 | 0.100022 | 0.029884 | 0.044008 | 0.049403 |
| Safety-vest AP50 | 0.113343 | 0.139262 | 0.050293 | 0.081313 | 0.080976 |
| Cone AP50 | 0.000542 | 0.000239 | 0.000320 | 0.001562 | 0.001847 |
| Small AP50 | 0.010411 | 0.026135 | 0.004462 | 0.001564 | 0.001846 |
| Medium AP50 | 0.022567 | 0.035326 | 0.006563 | 0.028117 | 0.029020 |
| Large AP50 | 0.226983 | 0.253272 | 0.053637 | 0.073404 | 0.084806 |
| Precision at recall 0.50 | 0.293217 | 0.246099 | 0.011437 | 0.109647 | 0.127871 |
| Recall at confidence 0.05 | 0.6577 | 0.6201 | 0.5289 | 0.6920 | 0.6904 |
| Recall at confidence 0.50 | 0.4537 | 0.2224 | 0.1271 | 0.1807 | 0.1954 |
| FP/image at confidence 0.50 | 451.26 | 16.05 | 24.82 | 26.24 | 29.04 |
| Sensitivity AP50 | 0.033614 | 0.036415 | 0.013178 | 0.023617 | 0.025394 |

Three differences, from the table:

1. Resolution-only inference, B1 640 to the same weights at 960: AP50 0.045821 to 0.013342, a drop of 0.0325. Aircraft AP50 fell by 0.240. Small-object AP50 fell by 0.0217. Cone AP50 rose by 0.000081.
2. Subsequent training at 960, update 0 to update 2000: AP50 rose by 0.0122, aircraft AP50 by 0.134, cone AP50 by 0.00153, and precision at recall 0.50 by 0.116. Small-object AP50 fell by 0.00262. Medium and large rose by 0.0225 and 0.0312.
3. Overall, B3 update 2000 against B1 at 640: AP50 is lower by 0.0203, AP50–95 by 0.0090, aircraft by 0.107, small-object AP50 by 0.0243, and precision at recall 0.50 by 0.118. Cone AP50 is higher by 0.00161. Sensitivity AP50 is lower by 0.0110. Recall at confidence 0.05 is higher, 0.690 against 0.620. Recall at confidence 0.50 is lower, 0.195 against 0.222. False positives per image at confidence 0.50 are 29.04 against 16.05.

Zoom and the 960 canvas were both on for every B3 update. The update-0 column isolates the canvas. The gain from update 0 to update 2000 mixes further training with zoom. This campaign cannot assign that gain to zoom alone or to the canvas alone.

## Cone diagnostics

The categories are the same mutually exclusive rules used in the preflight, applied to saved post-NMS boxes. There are 289 validation cones, all from airport-ground-operations. A count of score at least 0.25 or 0.50 is a subset of the IoU-0.50 same-class matches, so those two rows are not added into the 289.

| Category | B1 640 | B3 update 0 | B3 1000 | B3 2000 |
| --- | ---: | ---: | ---: | ---: |
| No same-class candidate at IoU 0.10 | 105 | 125 | 87 | 88 |
| Same-class overlap below IoU 0.50 | 101 | 61 | 50 | 40 |
| IoU at least 0.50, score below 0.05 | 57 | 48 | 1 | 1 |
| IoU at least 0.50, score at least 0.05 | 17 | 43 | 140 | 148 |
| Wrong class at IoU 0.50 while cone is not | 9 | 12 | 11 | 12 |
| IoU at least 0.50 and score at least 0.25 | 0 | 0 | 72 | 76 |
| IoU at least 0.50 and score at least 0.50 | 0 | 0 | 0 | 0 |

Cone AP50–95 is 0.000084 at update 0, 0.000348 at update 1000, and 0.000460 at update 2000. The recomputed cone AP50 matches the official per-class value at each of those three checkpoints.

At update 2000 the 12 cross-class overlaps are connected-pushback-tug 4, tank-hose 2, aircraft 2, worker 2, connected-boarding-bridge 1, and ground-power-unit 1. Worker and safety-vest are not the main confusion. No cone candidate that survives NMS reaches confidence 0.50 at IoU 0.50. Whether a better cone box was removed by the per-level top-k or by class-aware NMS cannot be read from these post-NMS predictions. That mechanism stays unresolved.

The census and the small-object AP point in different directions. More cones have a tight same-class box, and those boxes score higher than they did at B1. The source-space small-object bin, which also contains small workers and other classes, is lower than both the 960 initialization and the B1 640 result. A cone-only gain is not a small-object gain.

## Operating points

These counts reuse the saved decoded predictions. A prediction is a true positive when greedy score order matches it to a same-class ground-truth box at IoU 0.50. An unmatched prediction whose center lies in an ignore region is dropped. Recall uses the 7,436 ground-truth boxes. This is not ranked AP.

| Checkpoint | Gate | TP | FP/image | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| B3 update 0 | 0.05 | 3,933 | 3457.76 | 0.000790 | 0.5289 |
| B3 update 0 | 0.25 | 2,563 | 531.94 | 0.003337 | 0.3447 |
| B3 update 0 | 0.50 | 945 | 24.82 | 0.025777 | 0.1271 |
| B3 update 1000 | 0.05 | 5,146 | 3518.57 | 0.001015 | 0.6920 |
| B3 update 1000 | 0.25 | 4,156 | 1022.40 | 0.002817 | 0.5589 |
| B3 update 1000 | 0.50 | 1,344 | 26.24 | 0.034373 | 0.1807 |
| B3 update 2000 | 0.05 | 5,134 | 3590.59 | 0.000993 | 0.6904 |
| B3 update 2000 | 0.25 | 4,264 | 1135.88 | 0.002602 | 0.5734 |
| B3 update 2000 | 0.50 | 1,453 | 29.04 | 0.033601 | 0.1954 |

B3 did not repeat the B1 pattern in which ranked AP rose while high-confidence true positives collapsed. From update 0 to update 2000, true positives at confidence 0.50 rose from 945 to 1,453, and recall at 0.05 rose from 0.529 to 0.690. False positives at confidence 0.50 also rose, from 24.82 to 29.04 per image. Against B1 at 640, B3 update 2000 has fewer true positives at confidence 0.50 (1,453 against 1,654) and more false positives per image (29.04 against 16.05). Ranked AP is lower as well. The high-confidence false-positive count is still far below Campaign A's 451 per image, and that fact does not make B3 the stronger detector.

## Decision gates

| Gate | Measured at B3 update 2000 | Met |
| --- | --- | --- |
| AP50 above 0.055 | 0.025517 | no |
| Small-object AP50 above 0.04 | 0.001846 | no |
| Cone AP50 above 0.005 | 0.001847 | no |
| Aircraft AP50 at least 0.30 | 0.220427 | no |
| Precision at recall 0.50 above 0.246099 | 0.127871 | no |
| Improvement on the sensitivity subset | 0.025394, below B1's 0.036415 | no |

Sensitivity did rise from the 960 initialization (0.013178 to 0.025394). The gate was an improvement on the unflagged subset relative to the B1 reference, and that comparison is lower.

## Remaining limitations

The Base network is unchanged at 14,358,116 parameters. The 640 weights do not transfer to a 960 canvas without a large ranked-AP loss, and 2,000 updates at 1e-5 did not close that loss.

Cone cells were assigned throughout the run, 56,095 of them, and the validation census shows more IoU-0.50 cone matches. Ranked cone AP remains under 0.002, and no surviving cone box reaches confidence 0.50. Top-k and NMS removal of better cone candidates remains unresolved from post-NMS caches.

Small-object AP50 got worse during the 960 training even while cone overlap improved. The size bins are in source-image coordinates, so this is not a change of the size definition.

Class-balance limits are unchanged. The sampler added 35 extra slots. Positive class weights still cancel on a single-class image. Zoom and resolution remain confounded inside the training segment.

The 18 flagged validation images are still inside the primary score. The sensitivity score excludes only exact 8×8 hash matches. The split was not modified.

Ranked false positives per image stay near 3,800 because the candidate cap was not changed.

## Recommendation

Keep Campaign B1 update 2000 as the stronger research checkpoint. B3 update 2000 is a valid trained model, and it is the best checkpoint of this 960 run, but it is below B1 on AP50, AP50–95, aircraft, worker, safety-vest, small objects, medium objects, large objects, precision at recall 0.50, and sensitivity AP50. The cone census is the part that improved, and it did not reach the cone gate.

Do not extend this budget. Do not start Campaign B2, another seed, or a larger model from this result. Do not replace the production YOLO pipeline. The project owner has the comparison and the checkpoint. The next experiment, if any, needs a separate authorization.
