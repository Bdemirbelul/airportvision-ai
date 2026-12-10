# AirportVisionNet v0.3.5 — Generalization recovery

Nano was trained from random initialization on a frozen 1,024-image training manifest and scored on the existing 1,439-image validation split. The run stopped at epoch 30 under the predeclared plateau rule. The checkpoint selected by validation AP50–95 is epoch 10. That checkpoint does not recover the independent-validation failure.

The test split was not opened. No larger variant was trained. Airport-context features were not added. No verified-negative term was trained. Production YOLO11m was not modified. Gate 2 checkpoints were not overwritten.

## 1. Starting state

The completed 128-image checkpoint is `backend/data/external/runs/sanity/v2/intermediate-scale-learning/seed-4101-step-32000.pt`. Fingerprint `fcf5198c081f8524ce2e8077d21478b6f9885b6212fd7fbb1bc99c54a0351be6`. Step 32,000, one optimizer reset, 822,407 parameters. Git commit recorded by the audit is `76abe07a8237c307e18c754dea238d77bbb17bae`, worktree dirty. The v0.3.4 validation of that checkpoint remains the comparison baseline: unrestricted AP50 0.012257, AP50–95 0.006637, recall 0.016138, median center error 99.618 px.

A proportional 1,024-image draw was built and discarded before any optimizer step. It placed 928 images into three ground sequences. The trainer was stopped and the manifest was rebuilt with sequence round-robin. The frozen manifest is the second draw.

## 2. Baseline reproduction

The same `score_samples` entrypoint reloaded the step-32000 weights and scored the 128 training images.

| Metric | Reproduced | Historical |
|---|---:|---:|
| Unrestricted AP50 | 0.579692 | 0.579692 |
| AP50–95 | 0.491748 | 0.491748 |
| Precision | 0.682519 | 0.682519 |
| Recall | 0.667925 | 0.667925 |
| Source-masked AP50 | 0.991645 | 0.991645 |
| Foreign-winner rate | 0.296855 | 0.296855 |
| Median center error | 0.482143 px | 0.482 px |

Absolute AP50 delta is 0.0. Tolerance was 0.01. Training started only after this check.

## 3. Preprocessing and evaluator audit

`prepare_detection` decodes with OpenCV (BGR), letterboxes to 640, flips the channel axis to RGB, and divides by 255. A 640×640 image has zero pad. `invert_letterbox(apply_letterbox(box))` matches within 1e-4. Class indexes go through `CANONICAL_TO_DETECTION`. Quarantined boxes are ignore regions. Learned decode is the full 19-way softmax, score 0.05, class-wise NMS 0.5, max 100 detections. Match-then-suppress is unchanged.

Synthetic evaluator cases in `tests/test_scale.py` cover a perfect box, a wrong class, a distant box, an empty prediction, a duplicate box, and a quarantined unmatched box. Those tests passed. The exact historical AP50 is the check that the real image path and the evaluator agree.

The 48 validation images with the smallest SHA-256 were scored with the step-32000 weights before training. This probe was not chosen by model score. Ground-truth class AP50 0.011186. Ground-truth center AP50 0.0. Ground-truth size AP50 0.0. Ground-truth geometry AP50 0.017602. Ranking the matched query first gives AP50 0.0. Mean attention entropy on matched queries is 4.52214 against a uniform value of ln(8400) = 9.036. Mean max-token mass is 0.125941. Replacing the class or the box on this probe does not produce detections. The validation failure of the 128-image model is present in the boxes, not only in the class mask.

## 4. Diagnosed mechanisms

Measured on the selected epoch-10 checkpoint, unless noted.

The training subset is only partly fit. Training AP50 is 0.148828, AP50–95 is 0.061410, recall is 0.416054, median center error is 7.40561 px, and matched-query class accuracy is 0.957013. Foreign-winner rate on the training subset is 0.036956. Source-masked training AP50 is 0.171259. This is not the 128-image memorization regime, where unrestricted AP50 was 0.580 and masked AP50 was 0.992.

Validation of the same weights: AP50 0.009696, AP50–95 0.002040, precision 0.135593, recall 0.103281, class-agnostic recall 0.116326, median center error 83.2677 px, p90 277.672 px, p95 377.635 px. Counts are 768 true positives, 4,896 false positives, and 6,668 false negatives, over 7,436 objects.

Turnaround training AP50 is 0.442449 and turnaround validation AP50 is 0.022656. The gap appears inside a source that the training subset already contains. Source masking on the full validation set at epoch 10 gives AP50 0.009752 against unrestricted 0.009696. Annotation-aware AP50 is 0.010031. The source mask does not account for the validation deficit at the selected checkpoint.

On the same 48-image probe, the epoch-10 oracles are: ground-truth class AP50 0.071595 (recall 0.175532), ground-truth center AP50 0.019884 (recall 0.202128), ground-truth size AP50 0.016935 (recall 0.170213), ground-truth geometry AP50 0.031957 (recall 0.281915), matched-query ranked first AP50 0.017052 (recall 0.122340). A Hungarian match is not a detection. Aircraft has 2,349 of 2,490 matched queries labeled aircraft, and aircraft decoded AP50 is still 0.169058.

Blank-image box L1 on eight evenly spaced validation images is 0.128404. Horizontal-flip center shift is 70.6576 px. Predictions move when the image is removed or flipped. Attention entropy on the probe is 4.23615 and mean max-token mass is 0.117304.

Small-object validation AP50 is 8.33e-7. Matched-query small recall is 0.000418. Large matched-query recall is 0.368352. Training small recall is 0.24123 and training large recall is 0.933948.

The remaining bottleneck is several mechanisms together: localization that fits the training images and misses validation objects, small-object geometry, and a training fit that is still incomplete. An evaluation bug is ruled out by the zero AP50 delta. Training-set memorization is ruled out by training AP50 0.149. Source masking is ruled out as the validation cause by the epoch-10 masked score.

## 5. Frozen 1,024-image manifest

Rule `v0.3.5-coverage-1024-v1`. Fingerprint `8b5aeac1df33e7a69df46604c1d2f820474af40746f6d6175f328f932e4e9843`. Seed 4101. Pool of eligible training representatives: 4,126, matching the prior census. Selected: 1,024. The selector takes verified baggage-truck representatives first, then one image from every remaining sequence before any sequence is repeated. Inside a sequence it prefers the rarest current class and size bin. It does not read model scores, the validation split, or the test split.

| Item | Value |
|---|---:|
| Ground images | 638 |
| Turnaround images | 339 |
| Diploma-2 images | 47 |
| Sequences | 62 of 62 in the representative pool |
| Supervised objects | 9,119 |
| Maximum objects in one image | 46 |
| Quarantined boxes, not supervised | 1,443 |
| Overlap with the 128-image subset | 112 images |
| Validation hash overlap | 0 |
| Validation sequence overlap | 0 |
| Baggage-truck images | 6 |
| Small / medium / large image bins | 701 / 176 / 147 |

The size bin is the smallest object in the image. Ground images are 638 of 1,024, and ground objects are 7,101 of 9,119, because those frames are dense. Diploma-2 contributes every one of its 47 representative images and 162 objects. Resolutions: 639 images at 640×640, 379 at 1280×720, and 6 wider stills. Letterbox handles the non-square images. The manifest has `sequence_id` and no camera id.

## 6. Training budget

Batch size 4, 256 optimizer steps per epoch, one exposure per image per epoch, no gradient accumulation. Declared budget: 50 epochs (12,800 updates), with an extension to 100 only if epoch-50 AP50–95 beats epoch 30 by at least 0.01 and is the best score. No stop before epoch 20. Degradation is a drop of more than 0.01 AP50–95 from the best earlier milestone. Plateau, from epoch 30, is a gain of less than 0.005 AP50–95 over the milestone ten epochs earlier.

Actual run: seed 4101, random initialization, AdamW 1e-4, betas (0.9, 0.999), weight decay 1e-4, gradient clip 1, original classification, geometry, and attention losses, sigma 0.01, no class weights. One optimizer reset after 300 completed updates. No second reset. No augmentation.

The run stopped at epoch 30, step 7,680, because AP50–95 was 0.001593 against 0.001716 at epoch 20. That gain is below 0.005. Wall time 9,751 seconds, including image caching and five validation passes. The extension was not reached.

## 7. Trajectory

Validation of the 1,024-image Nano. Primary selection metric is AP50–95.

| Epoch | Step | AP50 | AP50–95 | Precision | Recall | Median center px | Source-masked AP50 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | | 0 | 128.049 | 0 |
| 5 | 1,280 | 0.003613 | 0.000804 | 0.066810 | 0.108661 | 79.141 | 0.005489 |
| 10 | 2,560 | 0.009696 | 0.002040 | 0.135593 | 0.103281 | 83.268 | 0.009752 |
| 20 | 5,120 | 0.009018 | 0.001716 | 0.139041 | 0.092388 | 80.916 | 0.021647 |
| 30 | 7,680 | 0.007791 | 0.001593 | 0.128292 | 0.071409 | 81.426 | 0.009633 |

Batch loss moved from 12.4237 at step 100 to 3.35584 at step 7,680. Validation AP50–95 peaked at epoch 10 and was lower at every later milestone. Epoch 20 is the only milestone where the source-masked diagnostic is clearly above the unrestricted score, and that score is 0.021647.

## 8. Comparison with the 128-image validation baseline

| | Step-32000 on validation | Epoch-10 on validation |
|---|---:|---:|
| AP50 | 0.012257 | 0.009696 |
| AP50–95 | 0.006637 | 0.002040 |
| Precision | 0.229008 | 0.135593 |
| Recall | 0.016138 | 0.103281 |
| True positives | 120 | 768 |
| False positives | 404 | 4,896 |
| False negatives | 7,316 | 6,668 |
| Median center px | 99.618 | 83.268 |
| Foreign-winner rate | 0.535368 | 0.323292 |
| Sequences with AP50 = 0 | 46 of 63 | 35 of 63 |

Recall is higher and the center error is smaller. AP50 and AP50–95 are lower because the extra detections are mostly false positives. The progress references were AP50 0.10, AP50–95 0.05, recall 0.15, and median center error of 50 px. None of them is met. The highest sequence AP50 is 1.0 on `turnaround:still:s7f172_jpg`, a still, and is not a camera-level result.

## 9. Localization

Training median center error 7.40561 px. Validation median 83.2677 px, p90 277.672 px, p95 377.635 px. Class-agnostic validation recall 0.116326. Training large-object recall 0.933948. Validation large-object matched recall 0.368352. Validation small-object matched recall 0.000418.

## 10. Per class and per source at epoch 10

Validation AP50, unrestricted. Aircraft 0.169058 (2,490 objects). Fuel-truck 0.004951. Connected-boarding-bridge 0.000458. Worker 0.000054. The other 14 classes are 0.

| Source | Validation AP50 | Recall | Objects | Training AP50 |
|---|---:|---:|---:|---:|
| Diploma-2 | 0.027478 | 0.136205 | 3,436 | 0.081599 |
| Turnaround | 0.022656 | 0.133819 | 2,197 | 0.442449 |
| Ground operations | 0.002366 | 0.003328 | 1,803 | 0.133876 |

Ground validation is sequence `ground:01`. The training ground frames are the other ground sequences. That sequence's recall is 0.003328.

## 11. Foreign-class winners

Validation foreign-winner rate at epoch 10 is 0.323292. Matched-query class accuracy is 0.502690. Source-masked matched-class accuracy is 0.628967. On the training subset the foreign-winner rate is 0.036956 and class accuracy is 0.957013.

Matched-query winners on validation, top counts: safety-vest queries go to tug 364 times and to safety-vest 84 times. Ramp-loader queries go to worker 147 times. Baggage-truck queries go to worker 116 times. Worker queries go to worker 559 times and to aircraft 163 times. Aircraft queries go to aircraft 2,349 times. These are assigned-query labels. They are not decoded detections. Vest versus tug, worker versus ramp-loader, and baggage-truck versus worker still need a human exclusivity decision. They are not verified negatives.

## 12. Oracle decomposition

The oracles in section 4 are confined to the 48-image probe. On that probe, supplying the ground-truth box raises recall to 0.281915 and AP50 to 0.031957. Supplying the ground-truth class raises AP50 to 0.071595. Ranking the matched query first leaves AP50 at 0.017052. None of these replacements reaches the progress references. The full-validation learned scores stay the detector scores.

## 13. Controlled intervention

Not run. The predeclared condition was a model that memorizes the training images while validation stays poor. Training AP50 of 0.148828 does not meet that description. No augmentation, learning-rate schedule, or second reset was introduced.

## 14. Hardware

Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU. Profile on a throwaway Nano, three warmup steps, then one synchronized step on four random 640 px images: forward 40.349 ms, backward 156.927 ms, optimizer 8.885 ms, single-image inference 39.715 ms. Peak allocated 575,446,528 bytes. Peak reserved 706,740,224 bytes. A step is about 206 ms of measured compute, about 19 images per second at batch 4, before data loading and evaluation. The training process wall time is 9,751 seconds for 7,680 updates plus caching and five full validation passes.

Checkpoint files total 53,494,598 bytes. Epoch checkpoints that contain optimizer state are 10,015,729 bytes each. The selected file is `seed-4101-epoch-10.pt`. `seed-4101-latest.pt` is the epoch-30 weights and is not the selected model.

## 15. Selected checkpoint

Rule: highest validation AP50–95, then AP50, then the earlier step. Winner: epoch 10, step 2,560, AP50–95 0.00204011, AP50 0.00969557, recall 0.103281, median center error 83.2677 px. Path: `backend/data/external/runs/sanity/v2/generalization-recovery/seed-4101-epoch-10.pt`.

## 16. Files and tests

Training and selection live in `backend/app/research/airportvisionnet/v2/scale.py` and `coverage_scale.py`. The post-hoc score is `scale_diagnosis.py`. `summarize_detections` now also returns `truePositive` and `falsePositive`; the matching rule is unchanged. `precision_audit._num` accepts a missing precision so an empty class does not abort the probe.

CPU pytest, `CUDA_VISIBLE_DEVICES` empty: `test_scale.py`, `test_alignment.py`, and `test_supervision.py` (19 tests), then `test_airportvisionnet_v2.py`, `test_learning_controls.py`, and `test_airportvisionnet.py` (85 tests). Exit code 0. Frontend files were not changed and the frontend suite was not re-run.

## 17. Remaining blockers

Validation AP50–95 is 0.002. Median center error on validation is 83 px. Thirty-five of 63 sequences have AP50 0. Small-object AP50 is approximately 0. Ground sequence `ground:01` recall is 0.003. Camera identity is absent, so camera overlap with validation cannot be measured. Ontology 0.4.0 still has no verified-negative relation. The recipe's validation score peaked at epoch 10 and then declined, so training longer with the same settings is not supported by the stopping rule.

## 18. Next scale

Keep Nano for the next comparison. The encoder and decoder already localize large training objects (training large recall 0.934, training center error 7.4 px), and validation attention is not a single-token collapse. That does not identify a width bottleneck. S1, S2, Small, and Medium stay untrained. A larger model is not the next run.

The next controlled comparison, still unlaunched, is one augmentation recipe against this same frozen manifest, same initialization, and the same stopping rule. Horizontal flip is the first candidate: the unaugmented model moves 70.7 px under a flip. Full-dataset training is not eligible until a recipe holds a validation gain on this manifest. Correcting the source mask is not the next lever: at epoch 10 the masked and unrestricted validation AP50 differ by 0.000057.

## 19. Resume and evaluation

From `backend`:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.scale
```

This returns immediately. History already contains epoch 30, and the plateau rule refuses to continue. The selected checkpoint stays `seed-4101-epoch-10.pt`. Repeating the training-set score, the probe oracles, and the validation counts:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.scale_diagnosis
```

The 128-image validation scorer is unchanged:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.generalization
```

## Ontology review, not a trained change

Verified on the frozen manifest: aircraft is a verified foreground in all three sources, and tug is a verified foreground in ground operations and diploma-2. Every other source-class cell in the supervision matrix is unknown. Quarantine stays unsupervised. `known_detection_classes` is the set of names present in an image, not a negative list.

Pairs that still require a human exclusivity decision, and were not used as negatives: safety-vest and tug, safety-vest and ground-power-unit, safety-vest and tank-hose, worker and ramp-loader, baggage-truck and worker, jet-bridge and connected-boarding-bridge, tug and connected-pushback-tug, catering-truck and connected-catering-truck.

## Status

- Gate 2 qualification preserved: GO
- Baseline reproduction: GO
- Preprocessing correctness: GO
- Evaluator correctness: GO
- 1,024-image dataset: GO
- Data leakage audit: INCONCLUSIVE
- Larger-subset Nano training: COMPLETE
- Independent validation: COMPLETE
- Generalization improvement: REJECTED
- Localization transfer: NO-GO
- Cross-source classification consistency: NO-GO
- Verified-negative supervision: NO-GO
- Representation capacity limitation: UNCONFIRMED
- Capacity scaling eligibility: NO-GO
- Larger-model training: NOT RUN
- Airport context integration: NOT RUN
- Full dataset training eligibility: NO-GO
- Full dataset training: NOT RUN
- Final test split: UNTOUCHED
- Production deployment: NO-GO
