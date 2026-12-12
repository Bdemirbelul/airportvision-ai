# AirportVisionNet v1.0 — Campaign B1 results

Campaign B1 finished the authorized budget. One trainer ran 2,000 successful optimizer updates from the Campaign A update-8000 weights and exited 0. Official validation ran at updates 500, 1000, 1500, and 2000. Early stopping did not fire. The budget was not extended, and Campaigns B2 and B3 were not started.

The best B1 checkpoint is update 2000. Official AP50 is 0.0458207155173772, above the initialization baseline of 0.038943736925136904. High-confidence false positives fell sharply. Recall at those same confidence gates also fell, and cone detection did not improve.

## Execution

The official run started at 16:15 local time (UTC+1) on 12 December 2026 and exited at 19:43. Wall clock was 3 hours 29 minutes (12,515 seconds). The trainer's own clock at update 2000 was 11,399.6 seconds. That clock includes the four official validations.

An earlier process was stopped during the first minute, before any recovery checkpoint existed, because the update log was not yet writing the positive and hard-negative terms. That partial log was removed. The official run below is a fresh warm start from the same Campaign A checkpoint, with the corrected logger. Campaign A files were not rewritten. After the run, `update-8000.pt` still hashes to `4e0f7cf0bbcc3541fd6d901deacd4d7336c3ff61148c94d56b21a5190aefb23f` and is still 172,687,461 bytes.

The run recorded git commit `75f97ab9d2f79da58b5acec9d3d713de6f61da9a`. Output directory: `backend/runs/airportvisionnet-v1/campaign-b1-base`. `metrics.jsonl` has 2,000 applied rows, 0 non-finite losses, and 24 skipped micro-batches. `train.log` has no CUDA error and no traceback.

| File | Role |
| --- | --- |
| `update-500.pt`, `update-1000.pt`, `update-1500.pt`, `update-2000.pt` | Major checkpoints, kept |
| `recovery.pt` | Rolling recovery, last written at update 2000 |
| `predictions-500.pt` through `predictions-2000.pt` | Decoded official predictions, saved before scoring |
| `val-500.json` through `val-2000.json` | Official reports, including precision-recall curves |

`last.json` points at `update-2000.pt`. Its readiness label `trained-unvalidated` means the checkpoint file does not embed the metric report. The official scores are in `val-2000.json`. `best.json` selects update 2000, AP50 0.0458207155173772. `early-stop.json` after that validation: patience 4, waits 0, `stopped: false`, checks 4, best update 2000.

## Configuration that actually ran

Warm start, not an exact resume. Model weights came from `runs/airportvisionnet-v1/campaign-a-base/update-8000.pt`. AdamW, the cosine scheduler, the RNG, the sampler, and the update counter were created new. The B1 counter started at 0. Campaign A optimizer moments were not loaded.

| Setting | Value |
| --- | --- |
| Profile / stage | Base RGB, stage A, 18 classes, 14,358,116 parameters |
| Resolution | 640 |
| Batch / accumulation | 1 / 8, effective batch 8 |
| Precision / device / workers | BF16 / CUDA / 0 |
| Seed | 4101 |
| Optimizer | AdamW, weight decay 0.05, betas 0.9 and 0.999, clip 1.0 |
| Learning rate | 1e-5 peak, warmup 100, minimum ratio 0.1 |
| Budget | 2,000 updates, epoch cap 16, early-stop patience 4 |
| Validation / major checkpoints | every 500 updates |
| Recovery checkpoint | every 250 updates |
| Background | `hard_negative_per_class`, ratio 3 |
| Class balance / sampler | `inverse_sqrt`, `class_balanced`, repeat cap 4, weight cap 8 |
| Small-object zoom | 0 |
| Loss coefficients | classification 1, IoU 2, distribution focal 0.5, auxiliary 1 |

Dataset fingerprint `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727`, the same fingerprint stored in the Campaign A checkpoint. Class mapping `airportvision-ontology-0.5.0`. The preflight loaded the checkpoint, matched every parameter shape, and found every weight finite.

The balanced sampler was `ClassBalancedSampler`. The training multiset has 6,870 draws over 6,835 images: 6,808 images once, 23 twice, and 4 four times. The reference count is the lower median, fuel-truck at 66 objects, so only classes rarer than fuel-truck are repeated. The sampler therefore added 35 extra slots. Most of the class-balance effect, if it appears, has to come from the loss weights rather than from extra images.

Positive class weights are a weighted mean inside each micro-batch. A micro-batch whose positive cells share one class cancels that weight. The update log sums the eight micro-batches in a window, and all 2,000 windows contained positive cells from at least two classes. That does not prove each image was mixed. A single-class image still cancels its weight before the window is added up, and the log cannot separate those images. The objective was not changed during the run.

Verified-negative and unknown-supervision rules were left as they were: a class enters the negative set only when the source supervises it, and ignore regions and object interiors stay out.

## Learning-rate check

`OptimizerSpec.min_lr_ratio` default remains 0.01, which is the Campaign A floor. This run set the ratio to 0.1, so the cosine floor is `1e-5 * 0.1`. The logged rate at update N is `scheduled_learning_rate(N - 1)`.

| Point | Logged rate | Expected |
| --- | --- | --- |
| Update 1 | 1.0000000000000001e-07 | 1e-7 at the first warmup step |
| Update 100 | 1e-05 | peak at the end of warmup |
| Update 1000 | 5.879021743976725e-06 | about 5.87e-6 (this is step 999; step 1000 is 5.871607054625497e-06) |
| Update 2000 | 1.0000061514140843e-06 | about 1e-6 at the final boundary |

The same four values were checked with `scheduled_learning_rate` before the first optimizer step. The run used the 0.1 floor.

## Training curve

Classification numbers are for the hard-negative objective. They are not comparable to Campaign A's classification loss, which averaged every easy background cell.

| Update | Epoch | Learning rate | Total | Cls | Cls positive | Hard negative | IoU | DFL | Aux | Grad | Positives | Hard negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1.00e-07 | 0.752 | 0.159 | 0.0048 | 0.155 | 0.126 | 0.674 | 0.0035 | 13.62 | 389 | 1,413 |
| 100 | 1 | 1.00e-05 | 0.789 | 0.057 | 0.0275 | 0.0298 | 0.182 | 0.729 | 0.0029 | 11.26 | 547 | 1,881 |
| 500 | 1 | 9.06e-06 | 0.562 | 0.056 | 0.0319 | 0.0244 | 0.103 | 0.590 | 0.0040 | 8.85 | 332 | 1,302 |
| 1000 | 2 | 5.88e-06 | 0.608 | 0.039 | 0.0154 | 0.0239 | 0.124 | 0.638 | 0.0014 | 9.89 | 333 | 1,308 |
| 1500 | 2 | 2.46e-06 | 0.577 | 0.052 | 0.0147 | 0.0377 | 0.106 | 0.626 | 0.0009 | 9.43 | 303 | 1,215 |
| 2000 | 3 | 1.00e-06 | 0.626 | 0.031 | 0.0176 | 0.0136 | 0.141 | 0.620 | 0.0023 | 8.64 | 379 | 1,413 |

Loss stayed finite. The hard-negative count stayed near three to four times the positive-cell count, which is the configured ratio plus the extra negatives kept for classes with no positive cell in that micro-batch. Gradient norms stayed in a band around 7 to 14. GPU allocation stayed near 179 MB. Skipped micro-batches accumulated to 24.

Positive cell assignments across all 2,000 windows:

| Class | Assigned positive cells |
| --- | --- |
| aircraft | 240,743 |
| worker | 272,868 |
| safety-vest | 178,906 |
| cone | 52,840 |
| tug | 9,626 |
| connected-boarding-bridge | 4,570 |
| cargo-loading-equipment | 3,304 |
| connected-pushback-tug | 3,304 |
| connected-catering-truck | 1,760 |
| fuel-truck | 1,776 |
| tank-hose | 1,192 |
| rolling-stairway | 864 |
| jet-bridge | 752 |
| ground-power-unit | 624 |
| baggage-truck | 600 |
| stairway | 520 |
| catering-truck | 512 |
| ramp-loader | 312 |

The run saw about 16,000 micro-batches (2,000 updates times accumulation 8), minus 24 skips. That is about 2.3 passes over the 6,870-draw multiset, which matches the log reaching epoch 3.

## Official validation

Protocol unchanged: official validation split, FP32, batch size 1, evaluation decode with no confidence floor, class-aware matching, ignore regions, 101-point AP, vectorized scorer. Predictions were saved before scoring. Primary scores use the 1,439 detection-eligible validation images. Sensitivity drops the 18 images whose 8×8 hash also appears in training.

| Update | AP50 | AP50–95 | Aircraft | Cone | Worker | Safety-vest | Small | Medium | Large | Ranked FP/image | P at recall 0.50 | Sensitivity AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | 0.043386 | 0.014627 | 0.359061 | 0.000327 | 0.096233 | 0.139871 | 0.019000 | 0.030908 | 0.267420 | 4098.76 | 0.317857 | 0.036869 |
| 1000 | 0.044951 | 0.015311 | 0.333590 | 0.000240 | 0.094835 | 0.138213 | 0.021577 | 0.027630 | 0.228058 | 4008.87 | 0.261500 | 0.036671 |
| 1500 | 0.045116 | 0.015174 | 0.325392 | 0.000304 | 0.101277 | 0.137147 | 0.027311 | 0.036551 | 0.242626 | 4061.86 | 0.235450 | 0.036348 |
| 2000 | 0.045821 | 0.015540 | 0.327100 | 0.000239 | 0.100022 | 0.139262 | 0.026135 | 0.035326 | 0.253272 | 4041.34 | 0.246099 | 0.036415 |

Full-precision update-2000 values: AP50 0.0458207155173772, AP50–95 0.015539766670396544, aircraft 0.3271003442118581, cone 0.0002393343868496169, worker 0.10002227041159772, safety-vest 0.1392617668267061, small 0.02613465043184464, medium 0.035326490759708944, large 0.2532719562806436, ranked FP/image 4041.3391243919386, precision at recall 0.50 is 0.2460991507011653, sensitivity AP50 0.03641462631961737.

Per-source AP50 at update 2000: airport-ground-operations 0.073923967781766, diploma-2 0.1456534673616677, aircraft-turnaround 0.0584395431296096.

Ranked false positives per image stayed near 4,000 because the official candidate cap was not changed. That column is not the operational false-positive count.

## Campaign A comparison

Initialization baseline is Campaign A update 8000. Update 10000 is the completed-budget reference. Missing update-8000 operational counts were measured from the saved predictions with the same matcher used for B1. No update-8000 network pass was repeated.

| Metric | A 8000 | A 10000 | B1 2000 |
| --- | --- | --- | --- |
| AP50 | 0.038944 | 0.038678 | 0.045821 |
| AP50–95 | 0.012601 | 0.011968 | 0.015540 |
| Aircraft AP50 | 0.342030 | 0.331195 | 0.327100 |
| Cone AP50 | 0.000542 | 0.0005 | 0.000239 |
| Worker AP50 | 0.066071 | 0.0592 | 0.100022 |
| Safety-vest AP50 | 0.113343 | 0.110698 | 0.139262 |
| Small AP50 | 0.010411 | 0.010495 | 0.026135 |
| Medium AP50 | 0.022567 | 0.022476 | 0.035326 |
| Large AP50 | 0.226983 | 0.234988 | 0.253272 |
| Ranked FP/image | 3999.52 | 4059.73 | 4041.34 |
| Precision at recall 0.50 | 0.293217 | 0.288194 | 0.246099 |
| Sensitivity AP50 | 0.033614 | 0.033090 | 0.036415 |
| AGO / diploma-2 / turnaround | 0.01595 / 0.13847 / 0.05203 | 0.01765 / 0.14372 / 0.05307 | 0.07392 / 0.14565 / 0.05844 |

Cone AP50 at update 10000 was about 0.0005 in the Campaign A series. The exact update-8000 value is 0.0005417793884530625.

Per-class AP50, update 8000 against B1 update 2000:

| Class | A 8000 | B1 2000 |
| --- | --- | --- |
| aircraft | 0.342030 | 0.327100 |
| tug | 0.000752 | 0.000710 |
| connected-boarding-bridge | 0.000975 | 0.001174 |
| cargo-loading-equipment | 0.002961 | 0.009088 |
| connected-catering-truck | 0.006993 | 0.017518 |
| connected-pushback-tug | 0.007109 | 0.008009 |
| worker | 0.066071 | 0.100022 |
| safety-vest | 0.113343 | 0.139262 |
| cone | 0.000542 | 0.000239 |
| baggage-truck | 0.047408 | 0.053827 |
| catering-truck | 0.001928 | 0.002213 |
| fuel-truck | 0.018740 | 0.011332 |
| ground-power-unit | 0.025311 | 0.039929 |
| jet-bridge | 0.018529 | 0.023334 |
| ramp-loader | 0.000639 | 0.000897 |
| rolling-stairway | 0.022860 | 0.013531 |
| stairway | 0.013363 | 0.010419 |
| tank-hose | 0.011432 | 0.066169 |

The gain in primary AP50 is concentrated in airport-ground-operations (0.0159 to 0.0739), worker, safety-vest, tank-hose, and the small-object bin. Aircraft AP50 at the first B1 check was 0.359061, above the initialization checkpoint, then settled at 0.327100. That is below the update-8000 peak and just below the update-10000 reference of 0.331195. The aircraft representation was not erased. Cone, tug, ramp-loader, and the boarding bridge remain near zero. Fuel-truck, rolling-stairway, and stairway finished below their update-8000 scores.

Sensitivity rose from 0.033614 to 0.036415, so the gain is not only on the 18 flagged images. The primary-minus-sensitivity gap is larger than it was at update 8000, so part of the headline AP50 does sit on those images.

## Operational false positives

These counts reuse saved decoded predictions. A prediction is a true positive when greedy score order matches it to a same-class ground-truth box at IoU 0.50. An unmatched prediction whose center lies in an ignore region is dropped. Precision is TP / (TP + FP). Recall is TP / 7,436 ground-truth boxes on the 1,439 scored images. This is an operating-point count. It is not the ranked AP.

The confidence collapse is already present at update 500. Later checkpoints improve ranked AP while the 0.50 false-positive rate stays near 16 per image.

| Checkpoint | Gate | TP | FP/image | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| A 8000 | 0.05 | 4,891 | 3761.96 | 0.000903 | 0.6577 |
| A 8000 | 0.25 | 4,476 | 2077.65 | 0.001495 | 0.6019 |
| A 8000 | 0.50 | 3,374 | 451.26 | 0.005169 | 0.4537 |
| A 10000 | 0.05 | 4,831 | 3789.49 | 0.000885 | 0.6497 |
| A 10000 | 0.25 | 4,384 | 1980.38 | 0.001536 | 0.5896 |
| A 10000 | 0.50 | 3,288 | 445.90 | 0.005098 | 0.4422 |
| B1 500 | 0.05 | 4,638 | 3029.52 | 0.001063 | 0.6237 |
| B1 500 | 0.25 | 3,067 | 372.61 | 0.005688 | 0.4125 |
| B1 500 | 0.50 | 1,781 | 22.07 | 0.053102 | 0.2395 |
| B1 1000 | 0.05 | 4,603 | 2962.28 | 0.001079 | 0.6190 |
| B1 1000 | 0.25 | 3,042 | 369.88 | 0.005683 | 0.4091 |
| B1 1000 | 0.50 | 1,741 | 22.58 | 0.050863 | 0.2341 |
| B1 1500 | 0.05 | 4,665 | 2923.66 | 0.001108 | 0.6274 |
| B1 1500 | 0.25 | 2,891 | 302.12 | 0.006606 | 0.3888 |
| B1 1500 | 0.50 | 1,640 | 15.97 | 0.066613 | 0.2205 |
| B1 2000 | 0.05 | 4,611 | 2845.92 | 0.001125 | 0.6201 |
| B1 2000 | 0.25 | 2,847 | 285.54 | 0.006881 | 0.3829 |
| B1 2000 | 0.50 | 1,654 | 16.05 | 0.066834 | 0.2224 |

At confidence 0.50, false positives per image fell from 451.26 at the initialization checkpoint to 16.05, and precision rose from 0.00517 to 0.06683. Recall at that gate fell from 0.4537 to 0.2224. True positives above 0.50 fell from 3,374 to 1,654. The false-positive reduction is real as a count, and it is not free: the high-confidence true positives fell with the high-confidence false positives.

At the official operational floor of 0.05, recall moved from 0.6577 to 0.6201 and false positives per image moved from 3761.96 to 2845.92. Ranked true positives stayed in the same range (4,891 at update 8000, 4,881 at B1 update 2000). Ranked AP rose, so the ordering improved even while absolute scores moved down.

Score histograms at B1 update 2000, matched at IoU 0.50:

| Score bin | True positives | False positives |
| --- | --- | --- |
| 0.00–0.05 | 270 | 1,720,209 |
| 0.05–0.25 | 1,764 | 3,684,393 |
| 0.25–0.50 | 1,193 | 387,791 |
| 0.50–0.75 | 1,126 | 22,775 |
| 0.75–1.01 | 528 | 319 |

At Campaign A update 8000 the same bins held 0 / 415 / 1,102 / 1,413 / 1,961 true positives and 341,848 / 2,423,724 / 2,340,374 / 590,961 / 58,406 false positives. B1 moved both true positives and false positives out of the top bin. The top bin is where the false-positive collapse is largest (58,406 false positives down to 319) and where true positives also shrank (1,961 down to 528).

Ranked precision at recall 0.50 moved from 0.293217 to 0.246099. The area under the precision-recall curve rose, and the precision at the specific recall of 0.50 fell. Those are different statements. The curves themselves are stored in `val-2000.json` and `val-8000.json`.

## How this reads against the research targets

- Official AP50 is above 0.038944. The margin is 0.0069, and every official check improved on the previous one.
- AP50–95 improved, from 0.012601 to 0.015540.
- Worker and safety-vest improved. Tank-hose, cargo-loading equipment, and the connected catering truck improved. Cone did not. Tug, ramp-loader, and the boarding bridge stayed near zero.
- High-confidence false positives fell by more than an order of magnitude. Ranked false positives per image did not, because the candidate cap was left unchanged.
- Aircraft detection remains in the same region as Campaign A. It is below the update-8000 peak.
- Precision at a fixed confidence gate improved. Precision at a fixed recall of 0.50 did not. Recall at confidence 0.50 was cut roughly in half.
- Small-object AP50 rose from 0.010411 to 0.026135. It is still low, and cone AP50 is lower than the initialization checkpoint.

The useful distinction is this. Ranked detection quality improved, led by the dominant source and by worker and vest. Confidence scores compressed from the first validation onward, which removes most false positives above 0.50 and also removes many true positives above 0.50. Localization improved enough to lift AP50–95. Cone and the other near-zero classes were not fixed by background mining, class weights, or the mild sampler.

## Remaining limitations

The ranked candidate list still emits about 4,000 false positives per image before any confidence gate. Lowering that count by changing the candidate cap would not be a model improvement.

Single-class images cancel the positive class weight. The balanced sampler repeated only 27 images. Rare-class exposure in the loss is therefore mostly the weighted mean on mixed micro-batches, which this log cannot isolate.

There are still no verified-empty training images. Unknown supervision is still excluded from the negative set, by design. The test split was not opened.

Primary AP50 remains partly supported by the 18 flagged validation images. The unflagged sensitivity gain is smaller than the headline gain.

## Recommendation

Keep `update-2000.pt` as the B1 result. Do not resume this objective for more updates on the same schedule: the learning rate is already on the floor, and the last 500 updates added 0.0007 AP50.

Do not run Campaign B2 next. Aircraft is still the class the model detects, and another aircraft-focused continuation would spend budget on the class that did not fail.

The class that failed is cone, along with the other near-zero small classes. Small-object AP50 improved and is still 0.026. The prepared follow-up for that failure is Campaign B3, at resolution 960 with the small-object zoom that B1 left at probability 0. B3 was not authorized by this run and was not started. It needs its own decision, including a memory check at 960, before any training.
