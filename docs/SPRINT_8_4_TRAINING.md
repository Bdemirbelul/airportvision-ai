# Sprint 8.4 — learning validation

Production remains YOLO11m at 960 px, ByteTrack, AirportVision-Seg v2, and Scene Intelligence 1.1. AirportVisionNet was not given YOLO weights. `ground:02` and the recall benchmark were not used for training or model selection. No frozen test image was evaluated.

## 1. Dataset accounting

`airport-unified-v1.0.0` has 9,764 files. Ground Operations is 6,892 files, 4,054 stems, and 2,838 paired stems. The extra-copy counts 2,705 / 523 / 734 are not sequence sizes. They are every non-representative copy in the whole release:

| Source | Train copies held out of the representative | Validation | Test |
| --- | ---: | ---: | ---: |
| Airport Ground Operations | 2,630 | 29 | 179 |
| diploma-2 | 75 | 494 | 555 |

2,630 + 75 = 2,705, 29 + 494 = 523, and 179 + 555 = 734. Ground sequence file counts stay 3,320, 2,752, and 298 in train, 74 in `ground:01` validation, and 448 in frozen `ground:02` test.

`extra.name` groups a pair. `date_captured` matches on 2,171 pairs and differs by one second on 667. Originals identified: 0. The metric representative is the copy with the smaller SHA-256. Because no stem crosses a split, that choice does not change the extra-copy counts. Machine-readable checks are in `docs/research/dataset-accounting-v1.1.json`.

## 2. Operator decisions still required

The three decisions in `operator-review-airport-unified-v1.1.json` are still null. This sprint does not approve them.

| ID | What the crops support | What is still open |
| --- | --- | --- |
| worker-as-airport-worker | Twelve training crops from sequences 03, 04, and 05 include an unreadable tiny box, a high-visibility torso, a walking figure, and a larger person. Box geometry can be a human instance, including partial and occluded boxes. | Whether every visible person was boxed. Semantic mapping is not approved. |
| diploma-person-coverage | 2,566 boxes, 0 invalid. Sampled stills show people. | The source README does not say the boxes are exhaustive. Regions stay ignored. |
| ground-support-equipment | Sampled crops include a catering truck and other vehicles. | The label is mixed. No subclass and no parent logit. |

Bounding-box validity, semantic mapping, and annotation exhaustiveness are separate. Crops and overlays are under `backend/data/external/reviews/operator-8.4/` and are not in git. Person training stays disabled. The other verified detection classes were not blocked.

## 3. Localization diagnosis

The earlier 40-step micro-run left localization near 0.99 because the step budget ended while GIoU was still descending. The loss itself matches standard generalized IoU: identical boxes score 0 and disjoint boxes score above 1. Positive cells are interiors of supervised boxes, with a nearest-cell fallback inside 1.5 strides only when a box contains no cell. Ignored boxes use the strict interior and do not become objectness negatives. No smooth-L1 term was required.

## 4. Micro-overfitting

Pure GIoU, no augmentation, 320 px, training sequences 03, 04, and 05 only. Cell IoU is the mean IoU of decoded positive cells on those same images. It is not a test score.

| Images | Steps | Stop | Initial cell IoU | Final cell IoU | Final localization |
| --- | ---: | --- | ---: | ---: | ---: |
| 4 | 88 | cell IoU | 0.020 | 0.756 | 0.252 |
| 16 | 353 | cell IoU | 0.020 | 0.764 | 0.242 |
| 32 | 460 | cell IoU | 0.020 | 0.758 | 0.246 |

An overlay at score 0.05 shows many overlapping decoded boxes around the aircraft. Class-wise NMS does not remove boxes of different classes.

## 5. Segmentation imbalance

Across all 6,892 Ground Operations images, aircraft is 271,458,444 / 278,273,047 = 97.551% of supervised pixels. Background pixels are 0. Ignored pixels are 2,544,690,153.

The weight experiment used 16 training images and the next 8 SHA-sorted images from the same training sequences. It is partial-supervision IoU on annotated pixels, not a scene score and not a test score. Counts on those 16 letterboxed masks: aircraft 139,842, worker 3,695, cone 256, tug 59, safety-vest 16. Inverse frequency is capped at 10 and then divided by the mean of the present classes. Capped classes share weight 1.219. Aircraft weight is 0.125.

| Objective | Initial loss | Final loss | Aircraft IoU | Worker IoU |
| --- | ---: | ---: | ---: | ---: |
| Masked cross-entropy | 1.547 | 0.000419 | 0.999 | 0.750 |
| Capped balanced cross-entropy | 0.197 | 0.000021 | 0.999 | 0.833 |
| Balanced cross-entropy plus Dice | 1.013 | 0.000109 | 0.999 | 0.933 |

Tug, safety-vest, and cone had no supervised pixels in the 8-image subset, so their IoU is absent. The aircraft score is memorization of similar frames. Unlabeled apron stays ignore. Ignored pixels are excluded from Dice and create no gradient.

## 6. Background supervision

There is no verified background class. Confident predictions were not written back as background labels. Full segmentation deployment stays off, and the training CLI rejects segmentation and joint runs until background and person coverage are approved.

## 7. Resolution benchmark

The batch search stopped at 16. Every tried batch fit, so 16 is not an out-of-memory ceiling. FP32 ran before AMP. Losses stayed finite. A 16 px box still receives 4 positive cells at stride 8 at 320, 640, and 960. Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12,227 MiB.

| Size | Precision | Forward, batch 16 | Train step | Peak allocated | Peak reserved | Images/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 320 | FP32 | 0.033 s | 2.150 s | 469,483,520 | 587,202,560 | 7.4 |
| 320 | AMP | 0.035 s | 2.291 s | 285,307,392 | 383,778,816 | 7.0 |
| 640 | FP32 | 0.046 s | 2.447 s | 1,841,098,240 | 2,122,317,824 | 6.5 |
| 640 | AMP | 0.086 s | 2.405 s | 1,139,469,312 | 1,405,091,840 | 6.7 |
| 960 | FP32 | 0.029 s | 0.476 s | 4,132,509,696 | 4,970,250,240 | 33.6 |
| 960 | AMP | 0.018 s | 0.438 s | 2,539,346,432 | 3,160,408,064 | 36.5 |

The step time includes assignment, a second forward, and backward. It is dominated by target assignment. The 960 timing was taken after the smaller sizes had warmed the GPU, so it is not evidence that 960 is cheaper. A spot check during 640 training showed about 3.1 GB in use. The profile table is the systematic measurement.

## 8. GPU use

Experiment A used FP32, batch 16, and no gradient accumulation. The 640 profile reserved about 2.0 GB at that batch. The 960 profile reserved about 4.7 GB, so the memory budget would have allowed batch 16. The architecture was not widened.

## 9. Training commands

```powershell
cd backend
.\.venv\Scripts\python -m app.research.unified.accounting
.\.venv\Scripts\python -m app.research.unified.review_package
.\.venv\Scripts\python -m app.research.airportvisionnet.overfit
.\.venv\Scripts\python -m app.research.airportvisionnet.segment_experiment
.\.venv\Scripts\python -m app.research.airportvisionnet.profile
.\.venv\Scripts\python -u -m app.research.airportvisionnet.train --run-id experiment-a-640 --task detection --image-size 640 --epochs 10 --batch-size 16 --seed 4101 --patience 3
```

Segmentation and joint tasks raise `ValueError` until background and person coverage are approved. A run directory that already exists is left untouched unless `--resume` is set. Checkpoints store the model, optimizer, scheduler, scaler, RNG, dataset, ontology, and config.

## 10. Experiment A

Eligible after the memorization result, the ignore-gradient tests, the license notes for the three included sources, and an empty cross-split stem list. Person and ground-support-equipment stayed out of the supervised targets. Training used all 6,825 detection-available training images. Validation used 930 minimum-SHA-256 representatives, including `ground:01`. That 74-image sequence is not a robust estimate of real-world generalization.

One earlier launch was stopped before any checkpoint. Scoring at 0.05 sent every low-score cell through NMS and did not finish. The recorded run keeps at most 1,000 candidates per class before class-wise NMS. The score threshold remains 0.05. Matching is per image. Predictions whose centers fall in a quarantined box are omitted. This is not a complete-scene AP: a prediction on an unannotated object still counts as a false positive.

| Epoch | Train loss | Validation loss | Mean AP50 | Precision | Recall | Mean best IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.706 | 2.839 | 0.0007 | 0.0073 | 0.105 | 0.114 |
| 2 | 0.873 | 4.896 | 0.0014 | 0.0047 | 0.087 | 0.088 |
| 3 | 0.706 | 2.718 | 0.0072 | 0.0064 | 0.118 | 0.111 |
| 4 | 0.619 | 2.815 | 0.0066 | 0.0078 | 0.144 | 0.126 |
| 5 | 0.551 | 3.059 | 0.0051 | 0.0079 | 0.147 | 0.131 |
| 6 | 0.505 | 3.022 | 0.0064 | 0.0082 | 0.152 | 0.136 |

Patience is 3 validation-loss checks. The best validation loss is epoch 3. Epochs 4, 5, and 6 did not improve it, so the run stopped. Training loss kept falling. There are 4,773 verified validation boxes. At epoch 3 the only nonzero class AP50 is aircraft: 1,855 boxes, AP50 0.129, precision 0.090, recall 0.304. The other 17 verified classes with ground truth have AP50 0. Small-object AP50 is 0. Mean AP50 is the unweighted mean over classes that have ground truth, so the 17 zeros pull it to 0.0072.

## 11. Experiment B

Not started. The 960 profile fits batch 16, and the learning result does not. Mean development AP50 stayed under 0.01, validation loss rose after epoch 3, and no class other than aircraft scored above zero.

## 12. Checkpoints

Gitignored weights:

- `backend/data/external/runs/airportvisionnet/experiment-a-640/best.pt`
- `backend/data/external/runs/airportvisionnet/experiment-a-640/latest.pt`

`best.pt` is epoch 3. The log is `docs/research/train-experiment-a-640.json`.

## 13. Class and evaluation limits

Person, worker-as-person, and ground-support-equipment are unresolved, so those regions are ignore rather than negatives. Empty or quarantined-only diploma images are not verified background. There is no YOLO11m comparison: the frozen baseline is a COCO model, person is not approved, and aircraft, tug, cone, vest, and worker are not COCO classes. Ordinary AP was not computed on the frozen test split. Development AP is limited to verified boxes and is not a claim of exhaustive labeling. `ground:01` remains a small development sequence.

## 14. Tests and commits

Geometry, ignore gradients, per-image AP, the candidate cap, resume, and the accounting identities are covered by `backend/tests/test_learning_controls.py` and `backend/tests/test_airportvisionnet.py`. The research panel shows the measured epoch losses, the best-epoch class table, the checkpoint path, and the blockers. AirportVisionNet is not selected as the runtime detector.

## Decisions

| Gate | Decision | Reason |
| --- | --- | --- |
| Detection training | NO-GO | The 640 run finished and early-stopped. Mean development AP50 stayed under 0.01. |
| Person training | NO-GO | Operator decisions are still null. |
| Segmentation training | NO-GO | Partial masked losses fell on 16 images. Verified background pixels are 0, so scene training stays closed. |
| Full multi-task training | NO-GO | Person coverage and background labels are missing. |
| Independent frozen-test evaluation | NO-GO | Not run. `ground:02` stays frozen. |
| Production deployment | NO-GO | Runtime remains YOLO11m. |

AirportVisionNet has not been shown to beat YOLO11m.
