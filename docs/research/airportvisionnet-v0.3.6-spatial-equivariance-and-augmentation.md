# AirportVisionNet v0.3.6 — Spatial equivariance and horizontal flip

Horizontal flip was the only change from the frozen 1,024-image Nano recipe. It improved query-level flip consistency and did not meet the predeclared validation screening thresholds.

A0 is the completed v0.3.5 run. A1 is a new random initialization with flip probability 0.5. The test split was not opened. No larger model was trained. Production YOLO11m was not modified.

## 1. Starting state

The selected A0 checkpoint is `backend/data/external/runs/sanity/v2/generalization-recovery/seed-4101-epoch-10.pt`, step 2,560, fingerprint `8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843`. The epoch-30 file was not used as the baseline. Nano remains 822,407 parameters. The manifest is the frozen 1,024-image set: 9,119 objects, 62 sequences, max 46 objects, 1,443 quarantined boxes.

## 2. Baseline compatibility

A0 was reused. The epoch-10 file is step 2,560 on that fingerprint. The recipe matches A1 except for the flip: seed 4101, random initialization, batch 4, AdamW 1e-4, betas (0.9, 0.999), weight decay 1e-4, clip 1, one reset after 300 updates, original classification, geometry, and attention losses, sigma 0.01. A1 was not initialized from epoch 10 or epoch 30.

## 3. Augmentation

The flip is applied to the letterboxed 640 px network input, which is the image `I` in `D(T(I))`. Canvas edge `x` moves to `width - x`:

```text
x_min' = W - x_max
x_max' = W - x_min
cx' = 1 - cx
cy' = cy
w' = w
h' = h
```

Boxes, ignore regions, and the mask use that map. Labels are unchanged. None of the 18 detection names is directional. The loss rebuilds the Gaussian attention target from the flipped center. A probability of 0 draws no random number and leaves the tensor unchanged. The draw uses a generator seeded with 4101, stored in the checkpoint, and left alone by the historical optimizer reset. Asymmetric letterbox padding is flipped with the canvas, so the image and the boxes stay in one coordinate frame. On this run, 15,450 of 30,720 image exposures were flipped (0.503), and every one of the 1,024 images was flipped at least once.

## 4. Equivariance before and after

Probes are the 32 training images and 32 validation images with the smallest SHA-256. They were not chosen by score. Query-index correspondence compares the same query. Hungarian correspondence matches `T(D(I))` to `D(T(I))` by center distance and does not require query identity.

| Probe | Model | Query center px | Query IoU | Queries with IoU < 0.5 | Hungarian center px | Attention total variation |
|---|---|---:|---:|---:|---:|---:|
| Validation | A0 epoch 10 | 114.149 | 0.292832 | 0.767578 | 78.8696 | 0.643076 |
| Validation | A1 epoch 20 | 66.2793 | 0.386751 | 0.635254 | 45.7135 | 0.561452 |
| Training | A0 epoch 10 | 99.9879 | 0.198404 | 0.855469 | 82.2201 | 0.614116 |
| Training | A1 epoch 20 | 49.2481 | 0.282230 | 0.739746 | 36.5247 | 0.465306 |

Width and height move less than the center. On A0 validation the query-index width error is 13.856 px and the height error is 9.895 px. On A1 validation those are 10.452 px and 9.048 px. Same-query class agreement stays near 0.86 on A0 and 0.82 on A1. Confidence changes by about 0.03.

Decoded boxes, after score 0.05 and class-wise NMS, do not show the same gain. A0 validation averages 3.625 detections and 0.969 matched to the flipped image. A1 averages 4.875 detections and 0.938 matches. Matched decoded IoU stays near 0.73. Most queries still fail the flip, including queries that already miss the ground truth. On A1 validation the center error is 63.0 px on queries that overlap a ground-truth box and 66.3 px on queries that do not.

## 5. Matched epochs

| Epoch | A0 AP50 | A1 AP50 | A0 AP50–95 | A1 AP50–95 | A0 recall | A1 recall | A0 center px | A1 center px |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 128.049 | 128.049 |
| 5 | 0.003613 | 0.005454 | 0.000804 | 0.001500 | 0.108661 | 0.111350 | 79.141 | 89.773 |
| 10 | 0.009696 | 0.009027 | 0.002040 | 0.002172 | 0.103281 | 0.122378 | 83.268 | 84.604 |
| 20 | 0.009018 | 0.011822 | 0.001716 | 0.002208 | 0.092388 | 0.118478 | 80.916 | 79.871 |
| 30 | 0.007791 | 0.009003 | 0.001593 | 0.001567 | 0.071409 | 0.102878 | 81.426 | 73.601 |

A1 precision is 0.071055, 0.100176, 0.112934, and 0.115472 at epochs 5, 10, 20, and 30. A0 precision at the same epochs was 0.066810, 0.135593, 0.139041, and 0.128292.

## 6. Selected checkpoint

Both runs use the highest validation AP50–95, then AP50, then the earlier step. A0 remains epoch 10. A1 is epoch 20, step 5,120, AP50–95 0.00220839. Path: `backend/data/external/runs/sanity/v2/spatial-equivariance-augmentation/seed-4101-epoch-20.pt`.

## 7. Screening against the A0 epoch-10 baseline

The thresholds were written to `config.json` before A1 training.

| Criterion | Required | Measured | Result |
|---|---:|---:|---|
| AP50–95 gain | 0.005 | 0.000168 | not met |
| AP50 gain | 0.01 | 0.002126 | not met |
| Center-error reduction | 15% | 4.08% (83.268 to 79.871 px) | not met |
| Recall drop | at most 0.02 | recall rose by 0.0152 | met |
| Precision drop | at most 0.02 | precision fell by 0.0227 | not met |

Epoch-20 counts are 881 true positives, 6,920 false positives, and 6,555 false negatives. Class-agnostic recall is 0.139322. Small AP50 is 2.23e-5. Medium AP50 is 0.001085. Large AP50 is 0.022906. Narrow recall is 0.000946. Center p90 is 260.8 px and p95 is 329.4 px. Thirty-four of 63 sequences have AP50 0. Source-masked AP50 is 0.012485. Aircraft AP50 is 0.198990. The other classes remain near zero. Diploma-2 AP50 is 0.037914, turnaround 0.018197, and ground operations 0.003915.

## 8. Training gap

On the 1,024 training images the selected A1 checkpoint has AP50 0.155356, recall 0.470556, median center error 5.898 px, matched-class accuracy 0.960303, and foreign-winner rate 0.037943. A0 epoch 10 had training AP50 0.148828 and center error 7.406 px. Validation center error remains 79.871 px.

## 9. Attention

The center is the attention-weighted mean of token coordinates. On the 32-image validation probe, 134 supervised objects were scored. A0 placed attention mass below 0.05 inside 70 boxes and had a center error above the object scale on 99 boxes. A1 had 64 low-mass boxes and 102 large center errors. Nineteen objects were decoded as detections in both probes. Attention total variation under a flip fell from 0.643 to 0.561. That is a consistency change. It is not a localization fix.

## 10. Features

Stride-8 features, sampled at ground-truth centers on the same probe, are a diagnostic. A0 within-class cosine is 0.415627 and between-class cosine of the class means is 0.666637. A1 is 0.391583 and 0.656818. Examples of one class are less alike than the class means are to each other. Flip correspondence of the stride-8 map rose from 0.835259 to 0.885993. The features move with the flip more coherently after augmentation. They do not separate classes on this probe.

## 11. Small objects

The probe contains 43 objects under 32² pixels. A1 marks 17 of them as encoder-weak by mean cell norm, against 18 for A0. Size regression with a tolerable center is rare: 1 object on A1 and 4 on A0. Score rejection after a correct class and IoU of at least 0.5 is 1 object. The common failures are a center far from the object and attention mass outside the box. Replacing the matched-query box on the 16-image oracle probe raises recall to 0.311111 and AP50 to 0.058117. Replacing only the class raises AP50 to 0.047601. Ranking the matched box first leaves recall at 0.155556. Each replacement leaves the other components predicted. None of them is a detector score. Full-validation small AP50 stays at 2.23e-5.

## 12. Cross-source classification

Validation foreign-winner rate at epoch 20 is 0.381388. Matched-query class accuracy is 0.513179. Source-masked matched-class accuracy is 0.656536. Source-masked AP50 is 0.012485 against unrestricted 0.011822. The mask is not the validation gap. Training foreign-winner rate is 0.037943.

## 13. Hardware

RTX 5070 Ti Laptop. Throwaway profile before the checkpoint load: forward 46.215 ms, backward 146.737 ms, optimizer 10.540 ms, single-image inference 42.317 ms. Peak allocated 575,577,600 bytes. Peak reserved 708,837,376 bytes. The process wall time is 9,509.92 seconds for 7,680 updates, five validation passes, and both equivariance probes. The gradient norm exceeded 1 on every recorded step, so the clip at 1 was always active. That measurement does not by itself show that the clip caused the validation result.

## 14. Files and tests

New code: `backend/app/research/airportvisionnet/v2/flip.py`, `flip_train.py`, and `backend/tests/test_flip.py`. `score_samples` now also reports medium and large AP50, center percentiles, width and height ratios, and narrow recall. Unrestricted matching is unchanged. `ap50_for_area_band` follows the existing small-object omission rule.

CPU pytest of `test_flip.py`, `test_scale.py`, `test_alignment.py`, `test_supervision.py`, `test_airportvisionnet_v2.py`, and `test_airportvisionnet.py` exited 0. Frontend files were not changed.

## 15. Remaining blockers

Validation AP50–95 is 0.002208. Median center error is 79.871 px. Small-object AP50 is about 2e-5. Query flip error on validation is still 66.3 px, and about 64% of Hungarian pairs have IoU below 0.5. Class features on the probe are not separated. Thirty-four sequences have AP50 0. The screening thresholds were not met.

## 16. Next intervention

Branch B, with the attention measurement from Branch D. Flip consistency improved and the detection thresholds were not met, so another geometric augmentation is not the next run. The probe counts point at attention mass and center error more often than at a weak encoder-cell norm. The next experiment should change one attention or query-localization term and keep this frozen manifest, this flip policy, and this budget. A Nano-versus-S2 comparison stays prepared and unlaunched. The class-mean cosine result is the reason it stays on the list. It is not evidence that a wider encoder would raise validation AP. Full-dataset training stays ineligible.

## 17. Commands

From `backend`:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.flip_train
```

A completed checkpoint at step 7,680 resumes into the post-hoc equivariance and training-set score if those files are missing. It does not start a second schedule. The selected weights are `seed-4101-epoch-20.pt`. `seed-4101-latest.pt` is the epoch-30 state.

## Status

- Gate 2 qualification preserved: GO
- Baseline compatibility: GO
- Augmentation correctness: GO
- Spatial equivariance improvement: CONFIRMED
- Horizontal-flip experiment: COMPLETE
- Independent validation: COMPLETE
- Generalization improvement: REJECTED
- Localization transfer: NO-GO
- Small-object recovery: NO-GO
- Transferable representation: NO-GO
- Attention localization limitation: CONFIRMED
- Optimization limitation: UNCONFIRMED
- Encoder capacity limitation: UNCONFIRMED
- Capacity scaling eligibility: NO-GO
- Larger-model training: NOT RUN
- Airport context integration: NOT RUN
- Full dataset training eligibility: NO-GO
- Full dataset training: NOT RUN
- Final test split: UNTOUCHED
- Production deployment: NO-GO
