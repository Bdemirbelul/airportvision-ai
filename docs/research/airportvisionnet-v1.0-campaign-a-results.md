# AirportVisionNet v1.0 — Campaign A results

Campaign A finished the configured budget. The trainer exited 0 after optimizer update 10000 and the official validation at that boundary. No second trainer was started. The budget was not extended.

## What stopped the run

The successful resume started from `update-1000.pt` and ended at 2026-12-12 03:56 local time, about 9.0 hours later, with exit code 0.

`train.log` has no traceback, CUDA error, out-of-memory message, or non-finite loss. `metrics.jsonl` records 0 non-finite updates across the run. The last logged update is 10000, applied, with finite loss 0.507319.

Early stopping did not fire. After the update-10000 validation, `early-stop.json` records patience 5, waits 2, `stopped: false`, best AP50 0.038943736925136904 at update 8000, and 10 checks. The loop stopped because `updates >= max_updates` (10000).

At the recovery audit the GPU was idle and no Python trainer was alive. Disk C: had 229 GB free. Checkpoint writes through update 10000 are present.

## Recovered state

Newest checkpoint: `backend/runs/airportvisionnet-v1/campaign-a-base/update-10000.pt`.

| File | SHA-256 | Bytes |
| --- | --- | --- |
| `update-1000.pt` | `E72669AD3FC94D140FAC77F134CCBC2AC4BB1EEC647084486DF7553F522D12BF` | 172,687,461 |
| `update-10000.pt` | `0AA9B0C46D922BCEB0840DF1A4CC4FFCDFF0C260A1FBF6B9DBF55E5305D1C6A5` | 172,688,657 |

The update-1000 digest matches the previously verified hash. The file was not rewritten.

`update-10000.pt` loads as schema `airportvisionnet-v1-registry-1`, profile `base`, stage `A`, update 10000, epoch 12, 11 epochs completed, boundary `update`. Dataset fingerprint `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727`. Config recorded in the file: resolution 640, AMP `bf16`, name `base`.

Restored state inside that file:

- 297 parameter tensors, all finite.
- AdamW state for 297 parameter slots (`exp_avg`, `exp_avg_sq`, `step`). Learning rate `1.000002706622788e-06`, weight decay `0.05`, betas `(0.9, 0.999)`.
- Scheduler `warmup-cosine`, 10000 steps.
- AMP scaler state is null. BF16 training does not use an FP16 GradScaler, so there is no scaler to restore.
- RNG state for Python, NumPy, PyTorch, and CUDA.
- Sampler seed 4101, epoch 11, cursor 4855.

The checkpoint's early-stop snapshot was written when the update closed, before the final validation: checks 9, waits 1. The sidecar written after validation is the post-validation record above. `last.json` points at `update-10000.pt`. Its readiness label `trained-unvalidated` means the checkpoint file does not embed the metric report. The official scores are in `val-10000.json`.

Major checkpoints `update-1000.pt` through `update-10000.pt` exist, one every 1000 updates, which is the interval this campaign was configured to save (`checkpoint_every: 1000`). A 250-update rolling file was not added. Creating one would require more optimizer updates, and the configured budget is already spent.

Decoded predictions `predictions-1000.pt` through `predictions-10000.pt` were left in place and were not regenerated.

## Configuration that ran

From `run_header.json`, written at the start of the successful resume:

| Setting | Value |
| --- | --- |
| Profile / stage | Base, stage A |
| Seed | 4101 |
| Resolution | 640 |
| Batch / accumulation | 1 / 8 |
| Epoch budget | 16 |
| Update budget | 10000 |
| Learning rate / weight decay / warmup | `1e-4` / `0.05` / 500 |
| Precision | BF16 |
| Device | CUDA, RTX 5070 Ti Laptop |
| Validation / checkpoint | every 1000 updates |
| Early stop | patience 5, min delta 0, metric AP50 |
| Manifest | `airport-unified-v1.0.0` |
| Recorded git commit | `7668f7054079a319eac8ef35900f799ab40a18e3` |
| PyTorch | `2.11.0+cu128`, CUDA 12.8 |

The measured validations used the vectorized scorer in the working tree on top of that commit. Those evaluation changes are uncommitted. They do not change the architecture, the loss, or the ranked-AP protocol. Official validation stayed FP32, batch size 1, class-aware, ignore-aware, 101-point AP, with no confidence floor. The test split was not opened. There is no objectness head; the logged terms are classification, localization (GIoU), and distribution (DFL).

## Official validation

Primary scores use the 1,439 detection-eligible validation images. Ranked AP has no confidence floor. Sensitivity AP50 excludes the 18 flagged validation images and is not the selection metric.

| Update | AP50 | AP50–95 | Aircraft AP50 | Safety-vest AP50 | Small | Medium | Large | FP / image | Sensitivity AP50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 0.009081 | 0.001837 | 0.102009 | 0.037538 | 0.001084 | 0.001913 | 0.042910 | 3717.98 | 0.009140 |
| 2000 | 0.009187 | 0.002032 | 0.057603 | 0.028166 | 0.001373 | 0.002457 | 0.067740 | 3669.45 | 0.009168 |
| 3000 | 0.019906 | 0.006970 | 0.183138 | 0.037444 | 0.002218 | 0.014353 | 0.073391 | 3629.25 | 0.016053 |
| 4000 | 0.021764 | 0.005685 | 0.257374 | 0.045160 | 0.001318 | 0.003622 | 0.100422 | 3578.59 | 0.020940 |
| 5000 | 0.030978 | 0.009618 | 0.285881 | 0.079489 | 0.004059 | 0.007215 | 0.045928 | 3963.02 | 0.027123 |
| 6000 | 0.034052 | 0.010810 | 0.306164 | 0.091453 | 0.004826 | 0.013608 | 0.078510 | 3863.72 | 0.030324 |
| 7000 | 0.038197 | 0.013097 | 0.305931 | 0.134484 | 0.007612 | 0.021334 | 0.144262 | 3980.87 | 0.032849 |
| 8000 | 0.038944 | 0.012601 | 0.342030 | 0.113343 | 0.010411 | 0.022567 | 0.226983 | 3999.52 | 0.033614 |
| 9000 | 0.038473 | 0.011624 | 0.339507 | 0.105550 | 0.009744 | 0.017853 | 0.240057 | 4139.04 | 0.033126 |
| 10000 | 0.038678 | 0.011968 | 0.331195 | 0.110698 | 0.010495 | 0.022476 | 0.234988 | 4059.73 | 0.033090 |

Full precision-recall curves are stored in each `val-{update}.json` under `scores.precision_recall`. Precision at 50% recall was 0.0498 at update 1000, 0.2932 at update 8000, and 0.2882 at update 10000.

Per-source AP50:

| Update | airport-ground-operations | diploma-2 | aircraft-turnaround |
| --- | --- | --- | --- |
| 1000 | 0.003485 | 0.020992 | 0.015623 |
| 10000 | 0.017650 | 0.143717 | 0.053067 |

Per-class AP50, update 1000 to update 10000:

| Class | Update 1000 | Update 10000 | Change |
| --- | --- | --- | --- |
| aircraft | 0.102009 | 0.331195 | +0.229186 |
| tug | 0.000505 | 0.000799 | +0.000294 |
| connected-boarding-bridge | 0.000511 | 0.000934 | +0.000424 |
| cargo-loading-equipment | 0.000200 | 0.004216 | +0.004016 |
| connected-catering-truck | 0.000198 | 0.010862 | +0.010664 |
| connected-pushback-tug | 0.001309 | 0.008712 | +0.007402 |
| worker | 0.004807 | 0.059232 | +0.054425 |
| safety-vest | 0.037538 | 0.110698 | +0.073160 |
| cone | 0.000249 | 0.000483 | +0.000234 |
| baggage-truck | 0.000831 | 0.034328 | +0.033497 |
| catering-truck | 0.002827 | 0.002146 | -0.000681 |
| fuel-truck | 0.001631 | 0.020572 | +0.018942 |
| ground-power-unit | 0.000001 | 0.029082 | +0.029080 |
| jet-bridge | 0.009551 | 0.019748 | +0.010197 |
| ramp-loader | 0.000142 | 0.000555 | +0.000413 |
| rolling-stairway | 0.000273 | 0.023844 | +0.023571 |
| stairway | 0.000880 | 0.009224 | +0.008343 |
| tank-hose | 0.000001 | 0.029569 | +0.029568 |

## Comparison requested for the recovery

| Metric | Update 1000 | Update 10000 | Change |
| --- | --- | --- | --- |
| AP50 | 0.009081 | 0.038678 | +0.029596 |
| AP50–95 | 0.001837 | 0.011968 | +0.010131 |
| Aircraft AP50 | 0.102009 | 0.331195 | +0.229186 |
| Safety-vest AP50 | 0.037538 | 0.110698 | +0.073160 |
| Small-object AP50 | 0.001084 | 0.010495 | +0.009412 |
| Medium-object AP50 | 0.001913 | 0.022476 | +0.020564 |
| Large-object AP50 | 0.042910 | 0.234988 | +0.192078 |
| False positives / image | 3717.98 | 4059.73 | +341.75 |

Best official AP50 is update 8000 at 0.038944, slightly above update 10000. Best AP50–95 is update 7000 at 0.013097. Large-object AP50 peaked at update 9000 (0.240057). Aircraft AP50 peaked at update 8000 (0.342030). Safety-vest AP50 peaked at update 7000 (0.134484).

Update 2000 exists and was already validated. Its AP50, 0.009187, is almost the same as update 1000. Aircraft AP50 fell from 0.102 to 0.058 at that boundary, while large-object AP50 rose from 0.043 to 0.068. The first clear AP50 step is update 3000 (0.019906). Gains then continue through update 8000 and flatten.

## Training trajectory at the same boundaries

Logged values are the optimizer update that closed each window. Gradient norm is the pre-clip total norm. Skipped counts are cumulative micro-batches without detection supervision. Elapsed time is the training clock, which includes the updates through 1000.

| Update | Loss | Classification | Localization | Distribution | Grad norm | Learning rate | Skipped | Elapsed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1000 | 1.1613 | 0.01939 | 0.30900 | 1.0301 | 26.87 | 9.933e-05 | 13 | 7,025 |
| 2000 | 0.9502 | 0.01290 | 0.25426 | 0.8379 | 10.17 | 9.404e-05 | 9 | 15,276 |
| 3000 | 0.9102 | 0.01454 | 0.24049 | 0.8123 | 8.82 | 8.404e-05 | 22 | 19,133 |
| 4000 | 0.8786 | 0.01073 | 0.22202 | 0.8385 | 9.32 | 7.040e-05 | 34 | 21,960 |
| 5000 | 0.7553 | 0.00718 | 0.19175 | 0.7194 | 13.47 | 5.460e-05 | 46 | 24,798 |
| 6000 | 0.6957 | 0.00559 | 0.17016 | 0.6937 | 7.89 | 3.836e-05 | 57 | 27,640 |
| 7000 | 0.5139 | 0.00328 | 0.09362 | 0.6365 | 7.76 | 2.344e-05 | 67 | 30,482 |
| 8000 | 0.6003 | 0.00605 | 0.13114 | 0.6557 | 10.28 | 1.145e-05 | 78 | 33,329 |
| 9000 | 0.6024 | 0.00380 | 0.13801 | 0.6403 | 8.48 | 3.687e-06 | 91 | 36,164 |
| 10000 | 0.5073 | 0.00345 | 0.09604 | 0.6192 | 11.90 | 1.000e-06 | 104 | 38,999 |

The final learning rate is the cosine floor, 1% of `1e-4`. Distribution focal loss is still the largest term at the end. Classification loss is already small. Loss moving down is consistent with the AP rise through update 8000, and it does not by itself describe the plateau after that.

## Operational false positives

These counts reuse `predictions-10000.pt`. No images were decoded again. The official ranked AP above is unchanged.

The cache holds 1,465 validation images and 6,339,828 decoded boxes. Score histogram on that cache:

| Score | Boxes |
| --- | --- |
| 0.00–0.05 | 625,330 |
| 0.05–0.25 | 2,762,881 |
| 0.25–0.50 | 2,287,858 |
| 0.50–1.01 | 663,759 |

Operational false positives use the same IoU-0.50 match and ignore-region rule as ranked AP, after dropping boxes below the gate. The denominator is the 1,439 scored images. The filtered AP50 column is diagnostic. It is not a replacement score.

| Confidence gate | False positives / image | Candidates retained | Diagnostic AP50 |
| --- | --- | --- | --- |
| 0.05 | 3789.49 | 5,714,498 | 0.038678 |
| 0.25 | 1980.38 | 2,951,617 | 0.038592 |
| 0.50 | 445.90 | 663,759 | 0.037878 |

Most retained boxes sit above 0.05, so that gate removes only about 270 false positives per image and leaves AP50 at the same recorded value. A gate of 0.50 removes most of the operational false positives and changes diagnostic AP50 by about 0.0008. That is a property of the saved ranking. It was not written back into the official metric.

The high unfiltered false-positive count is the evaluation decoder keeping up to 300 candidates per class before ignore filtering. It is not a dump of every spatial cell, and it is not a reason to change the ranked-AP protocol.

## Reading

From update 1000 to update 10000, AP50 rose from 0.00908 to 0.03868, about 4.3 times the starting value. Almost all of that gain is in aircraft, safety-vest, worker, and large objects. Small-object AP50 rose from 0.00108 to 0.01050 and is still near the floor. Several equipment classes remain below 0.01. Per-source AP50 improved on all three sources; diploma-2 carries most of the gain (0.021 to 0.144).

False positives per image stayed in the 3,600–4,100 range for the whole campaign. The model became better at ranking some large classes without becoming sparse.

Update 8000 is the best official AP50 checkpoint. Update 10000 is a small step back on AP50 and AP50–95, with two non-improving checks and three remaining before the patience of 5. The run ended on the update limit, not on early stopping.

This completed budget is not evidence for an architecture change, a new seed, or a larger profile. Large and XL were not launched. Control returns to the project owner.
