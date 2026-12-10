# AirportVisionNet v0.3.4 — Classification alignment and validation

The 128-image Nano run was already complete at step 32,000 when this sprint started. No second trainer was launched. The alignment branches were not trained. Ontology 0.4.0 contains no verified-negative relation, and this sprint did not invent one. The frozen endpoint was then scored on the 1,439-image validation split. The test split was not opened.

## Starting state

`status.json` for the 128-image run records step 32,000, one optimizer reset, remaining budget 0, and fingerprint `fcf5198c081f8524ce2e8077d21478b6f9885b6212fd7fbb1bc99c54a0351be6`. The checkpoint is `backend/data/external/runs/sanity/v2/intermediate-scale-learning/seed-4101-step-32000.pt`. Nano remains 822,407 parameters. Production YOLO11m was not modified. There is no `airportvisionnet-v0.3.2-intermediate-scale-learning.md`; the v0.3.2 recipe and the v0.3.3 endpoint report are the record of that run.

## Training endpoint, already measured

These numbers are memorization on the 128 training images.

| Detector | AP50 | AP50–95 | Precision | Recall |
|---|---:|---:|---:|---:|
| Unrestricted | 0.579692 | 0.491748 | 0.682519 | 0.667925 |
| Source-masked diagnostic | 0.991645 | 0.816128 | 0.971795 | 0.953459 |
| Ground-truth class oracle | 0.990947 | 0.809472 | 0.942786 | 0.953459 |
| Ground-truth geometry oracle | 0.584026 | 0.583641 | 0.704604 | 0.693082 |
| Ground-truth center oracle | 0.579168 | | | |
| Ground-truth size oracle | 0.580844 | | | |

Foreign-winner rate 0.296855. Matched-class accuracy 0.703145. Source-masked matched-class accuracy 1.0. Median center error 0.482 px. All 81 safety-vest queries on that set are won by ground-power-unit or tank-hose.

The masked training loss is `-z[y] + logsumexp(z[S])`, with S the source-supervised classes plus no-object. `_log_probabilities` replaces every other logit with a constant before the log-softmax. An autograd check on that function shows a gradient of exactly zero on the excluded classes. Inference still takes the full 19-way softmax. That is the training-set mechanism. It is not a capacity measurement.

## Why alignment was not trained

The source matrix has two states, `verified-foreground` and `unknown`. Across 3 sources and 18 classes that is 21 foreground cells and 33 unknown cells. Verified-negative relations: 0. `known_detection_classes` is the set of names present in an image's boxes, not a closed-world list. `person_coverage` is `not-annotated` or `unknown`. Quarantined boxes stay unsupervised.

`accepted_negatives` rejects every proposed negative, including ground-power-unit on a safety-vest, the three unproven object-state pairs, and worker versus safety-vest. The candidate softplus term exists for tests. With no negative list, or with weight zero, the total equals the original set loss. A synthetic negative changes only the listed logit and leaves the box gradient unchanged. E0, E1, and E2 were not started. There is no alignment checkpoint.

The smallest annotation that would make the term valid is a reviewed decision, per source, that a class is closed-world or that a specific pair is mutually exclusive on one object. The training-endpoint pairs that need that decision first are safety-vest against ground-power-unit and safety-vest against tank-hose. Until that review exists, those classes stay unknown.

Screening rules were written down and not used, because no candidate ran. A frequent class was defined as at least 30 boxes on the frozen 128-image manifest. On that manifest the frequent classes are aircraft, worker, safety-vest, and connected-boarding-bridge.

## Independent validation

Protocol frozen before the score: full validation split, learned decode at score 0.05 with class-wise NMS 0.5, source masking only as a labeled diagnostic, test split unread. Every validation file hash matches the manifest. 1,439 images, 63 sequences, 7,436 supervised objects, 2,086 quarantined boxes, 0 duplicate hashes, 0 hash overlap and 0 sequence-id overlap with the 128 training images. The manifest has `sequence_id` and no camera id. Sequence separation is not camera independence.

| Score | AP50 | AP50–95 | Precision | Recall | Small AP50 |
|---|---:|---:|---:|---:|---:|
| Unrestricted learned detector | 0.012257 | 0.006637 | 0.229008 | 0.016138 | 0.009241 |
| Annotation-aware diagnostic | 0.013858 | 0.007201 | 0.326975 | 0.016138 | 0.010066 |
| Source-masked diagnostic | 0.018228 | 0.010257 | 0.305857 | 0.018962 | 0.010231 |

Unrestricted counts recovered from those rates: 120 true positives, 404 false positives, 7,316 false negatives. The annotation-aware row drops 165 predictions whose class the source does not annotate. Recall does not change. Learned inference still emits those predictions.

Matched queries on the validation objects: classification accuracy 0.271651, source-masked accuracy 0.452394, foreign-winner rate 0.535368 (3,981 of 7,436). Median center error 99.618 px, 90th percentile 252.724 px, 95th percentile 306.332 px. Median width ratio 1.628, median height ratio 1.726. Narrow-object recall 0.009456 on 2,115 objects. Small-object recall 0.008351 on 2,395 objects. Mean foreground confidence on unmatched queries 0.000819. Blank-image box L1 on eight validation images is 0.068753, and a horizontal flip moves the center by 59.769 px, so the boxes still depend on the picture. They do not land on the objects.

Per-source unrestricted AP50: diploma-2 0.024264 (3,436 objects), ground operations 0.005851 (1,803), turnaround 0.002278 (2,197). Forty-six of 63 sequences have AP50 0. The highest sequence scores are diploma stills with 7 to 21 objects, the top at 0.833 on one image with 7 objects. That is not a held-out camera result.

Safety-vest has validation AP50 0 under both the unrestricted decoder and the source mask. 562 of 563 vest queries are foreign winners. Worker, tug, cone, and cargo-loading-equipment are also AP50 0. The highest unrestricted class AP50 is tank-hose at 0.089109. Aircraft is 0.019286 on 2,490 objects, with 1,201 of 2,490 matched queries labeled aircraft and most of the rest labeled connected-catering-truck or jet-bridge.

The training-set gap was cross-source softmax support. The validation failure is larger than that gap. Masking the source at inference lifts AP50 only from 0.012257 to 0.018228, and the median center error is about 100 px. A negative-alignment term fit on the same 128 images would not supply the missing appearances.

## Hardware

Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU. Profile, taken on a throwaway Nano before the checkpoint load: forward 47.042 ms, backward 179.989 ms, optimizer 8.250 ms, one-image inference 42.714 ms, peak allocated 575,446,528 bytes, peak reserved 706,740,224 bytes. Protocol: three warmup steps, then one synchronized forward, backward, and optimizer step on four random 640 px images. Evaluation peak allocated was 322,954,240 bytes. The validation script took 539.789 seconds, which includes file hashing and the Python metric loops, so 2.666 images per second is the script rate and not the forward rate. Family parameter counts were rechecked: Nano 822,407, S1 2,080,135, S2 3,016,695, Small 2,077,943, Medium 5,301,735. None of the larger variants were trained.

## Capacity and context

A larger model is not eligible. The source-masked diagnostic already fails on validation, and the training-set boxes are accurate, so the held-out center error is not evidence that the Nano encoder is the missing piece. S1, S2, Small, and Medium stay untrained. If a later run on a larger training set still misses boxes after the class support is honest, the informative comparison is Nano against S2, because that error would be in the visual features. That comparison is not authorized by this validation score.

Context features remain unwired. The prepared single-image set now also names relative object size and a predicted equipment-to-aircraft relation. A missing aircraft prediction stays a missing feature. Camera, calibration, tracking, and verified relation labels stay in their own groups. They were not added to the loss or the forward pass.

## Tests and files

`tests/test_alignment.py` covers zero gradient outside the source mask, rejection of invented negatives, overlap protection, a finite softplus with gradient only on the listed class, original-loss equality when alignment is off, unchanged box gradients, and the annotation-aware filter. `tests/test_supervision.py`, `tests/test_family.py`, `tests/test_research_checkpoint.py`, `tests/test_airportvisionnet_v2.py`, `tests/test_airportvisionnet.py`, and `tests/test_learning_controls.py` passed. Frontend vitest: 12 files, 41 tests.

New code: `backend/app/research/airportvisionnet/v2/alignment.py`, `backend/app/research/airportvisionnet/v2/generalization.py`, `backend/tests/test_alignment.py`. `context.py` gained two unwired feature names. Artifacts: `backend/data/external/runs/sanity/v2/global-classification-alignment/validation.json`, `status.json`, and eight safety-vest overlays.

Re-score validation, from `backend`:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.generalization
```

The 128-image trainer reloads the finished checkpoint and returns:

```text
.\.venv\Scripts\python -m app.research.airportvisionnet.v2.intermediate
```

## Next sprint

Keep this validation protocol. Do not fit another loss on the same 128 images. Do not open the test split. The next training run, when it is declared, should be Nano with the current masked loss on a larger predeclared training subset, scored on this validation split. A reviewer still has to decide any exclusive pairs before an alignment term is legal. A larger architecture waits on that data result.

- Gate 2 qualification preserved: GO
- 128-image baseline: COMPLETE
- Cross-source supervision defect: CONFIRMED
- Verified-negative supervision: NO-GO
- Global classification alignment: NOT RUN
- Foreign-class suppression: NO-GO
- Localization preserved: NO-GO
- Independent validation: COMPLETE
- Generalization performance: MEASURED
- Nano capacity limitation: UNCONFIRMED
- Capacity scaling eligibility: NO-GO
- Larger-model training: NOT RUN
- Airport context integration: NOT RUN
- Full dataset training: NOT RUN
- Final test split: UNTOUCHED
- Production deployment: NO-GO
