# Detection failure analysis

Experiment A at 640 px finished. Early stopping kept epoch 3. The best validation loss is 2.7177. At that epoch the macro AP50 is 0.00716, the macro AP50:95 is 0.00208, precision at IoU 0.5 is 0.00635, and recall is 0.118. Aircraft is the only class with a nonzero AP50, 0.129, against 1855 verified aircraft. The other 17 classes are 0. Training loss at epoch 6 is 0.505 and validation loss is 3.022. The earlier read-only YOLO11m comparison on the same aircraft boxes, at 640 and confidence 0.05, was aircraft AP50 0.824. This audit does not repeat that comparison and does not replace the production YOLO11m detector.

The checkpoints `backend/data/external/runs/airportvisionnet/experiment-a-640/best.pt` and `latest.pt` were loaded read-only. No full training run was started.

## Root causes

Three mechanisms are enough to explain the measured failure. They are ordered by what the new measurements isolate.

### 1. Decoded boxes are not the assigned cells

On one training representative that contains cones, 160 AdamW steps at 320 px and learning rate 0.001, with augmentation off and with only the cone class supervised:

| Quantity | Value |
| --- | ---: |
| Positive cells | 12 |
| Positive cells that pass objectness and class gates at 0.05 | 12 |
| Mean IoU of those positive-cell boxes against their assigned rectangle | 0.525 |
| Mean objectness on positive cells | 0.999 |
| Mean objectness on negative cells | 0.042 |
| Boxes emitted by decode | 74 |
| Decoded class indexes | 2, 8, 13, 15 |

Compact index 8 is cone. Indexes 2, 13, and 15 are connected-boarding-bridge, jet-bridge, and ramp-loader. Those three classes were not supervised on this image. The assigned cells do learn cone, and their objectness saturates. About 60 additional boxes come from background cells whose objectness sits just above 0.05. Class-wise NMS does not remove them when the boxes are offset. The overlay `backend/data/external/runs/sanity/one-image-cone.jpg` shows that stack of red predictions. Green rectangles are ground truth.

The same image's decoded cone AP50 is 0.356, with cone precision 0.167 and cone recall 0.5. Global precision is 0.048 because the foreign classes add false positives. Classification accuracy on the 12 positive cells is 1.0. Positive-cell accuracy and decoded AP are different questions. The earlier 4/16/32-image runs in `docs/research/localization-overfit.json` measured positive-cell IoU and reached about 0.76. They did not measure decoded AP50. Those runs are compatible with this one: the cell can overlap its target while decode still emits a cloud of other boxes.

A mean-squared pull of unsupervised logits toward -4 was measured at coefficients 1 and 100 on the same image (`docs/research/sanity-decode-gap.json`). Cell IoU rose, into the 0.72–0.78 range. Decoded class indexes changed and did not become cone-only: coefficient 1 emitted classes 1, 8, and 9; coefficient 100 emitted classes 1, 7, and 8. Background objectness stayed near 0.038–0.042. The prior gradient is real, and at these coefficients it does not close the gate. It stays off in the loss default.

### 2. The same mechanism fills the validation cap with two rare classes

On the 930 validation representatives, epoch 3 emits:

| Source | Images | Stairway boxes | Baggage-truck boxes | Aircraft predictions at IoU ≥ 0.5 | Aircraft recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ground Operations | 45 | 51 | 0 | 60 | 0.424 of 92 |
| Diploma-2 | 350 | 18468 | 12833 | 481 | 0.519 of 414 |
| Aircraft Turnaround | 535 | 27089 | 18935 | 618 | 0.229 of 1349 |

Stairway has 13 training boxes. Baggage-truck has 14. Neither is a negative on ground or turnaround images, and those two sources are 6709 of the 6825 training images. Diploma stairway predictions do not overlap the 130 verified stairways at all. They are background detections. The per-source AP table is in `docs/research/checkpoint-probe.json`. Ground cone and safety-vest, with 3394 and 10207 training boxes, have 0 decoded boxes on the 45 ground validation images. Worker has 169 decoded boxes and 0 true positives. Their AP50 of 0 is this competition, not an empty class list.

Every class logit exceeds 0.05 on at least 893 validation images, so raising or lowering the threshold would reshuffle a detector that is already emitting the wrong class. This audit does not change the threshold.

### 3. The development split cannot teach several vehicle classes

The loader is sequence-disjoint: 0 stems cross splits, and 0 hashes cross sources. It is also skewed. Training files are 6370 ground, 126 diploma-2, and 339 turnaround, including 2699 augmentation mates that duplicate ground boxes. Validation representatives are 45 ground, 350 diploma-2, and 535 turnaround. Ramp-loader has 4 training boxes and 163 validation-representative boxes. That class would score near zero under a correct head. Worker would not. The loss gap, 0.50 against 3.02, matches this shift. It is not the reason a ground-trained worker head emits no true positive on 45 other ground images.

Quarantined boxes stay ignore regions: 12473 ground-support-equipment boxes and 2566 diploma person boxes, both with a null class id. They were not converted into worker or into a parent class. A source that claims to supervise a class does treat an unboxed instance of that class as background. Completeness of those claims was not established. A source that does not claim a class does not treat it as background, and that is the path the drifted logits take.

Small objects are a localization limit on top of the decode failure. At 640, every cone and almost every vest is under 32², and the checkpoint misses every small aircraft on the ground and turnaround validation slices. Positive-cell cone IoU of 0.53 after 160 steps shows stride 8 can represent a cone partially. It does not explain 27,089 stairway boxes.

## Memorization, training images only

Augmentation was off. The score threshold stayed 0.05. No Experiment A weight was updated. Overlays are under `backend/data/external/runs/sanity/`. Full rows are in `docs/research/sanity-memorization.json`.

| Case | Steps | Loss | Positive-cell accuracy | AP50 | Precision | Recall | Mean matched IoU |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 image, cone only | 160 | 9.37 → 1.16 | 1.00 on 12 cells | 0.356 | 0.048 | 0.50 | 0.379 |
| 4 images, cone only | 200 | 9.71 → 0.78 | 0.977 on 44 cells | 0.407 | 0.235 | 0.80 | 0.568 |
| 16 ground images, source classes | 200 | 5.90 → 0.60 | 0.976 on 11286 cells | 0.014 | 0.020 | 0.113 | 0.108 |
| 32 images, round-robin across classes present | 200 | 5.88 → 1.69 | 0.745 on 19347 cells | 0.004 | 0.010 | 0.144 | 0.147 |

The 16-image and 32-image accuracy numbers are dominated by aircraft cells. A large aircraft covers hundreds of stride-8 cells, so 97% cell accuracy can coexist with worker AP50 0. On the 16-image run the only nonzero class AP50 is aircraft at 0.070. Worker, vest, tug, and cone are 0. On the 32-image run all 18 classes have ground truth in the subset, and only aircraft is nonzero, at 0.074. None of the four runs reached the 0.75 AP50 stop, so each used its full step budget.

Reproduce:

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.sanity
.\.venv\Scripts\python -m app.research.airportvisionnet.decode_gap
```

## Separate the two problems

| Observation | Domain shift | Implementation |
| --- | --- | --- |
| Validation is mostly turnaround, training is mostly ground | Yes | |
| Ramp-loader has 4 training boxes | Yes, split | |
| Train loss 0.50, val loss 3.02 | Yes | |
| 0 of 4773 boxes lack a positive cell | | Rules out a missing-target bug |
| One training image emits 74 boxes and three unsupervised classes | | Yes |
| Stairway and baggage-truck fill turnaround validation | Made worse by the loader | Yes, the logits were never negatives |
| Worker AP50 is 0 on ground validation after 15432 training boxes | Sequence shift may add some | Yes, decode does not return the worker cells |
| YOLO11m aircraft AP50 0.824 on the same aircraft boxes | The images are learnable for aircraft | AirportVisionNet aircraft AP50 is 0.129 |

## Decisions

| Gate | Decision |
| --- | --- |
| Keep Experiment A checkpoints | Held. Read-only in this audit. |
| Keep the manifest and the frozen test split | Held. No test image was scored. |
| Train on quarantined person or ground-support equipment | NO-GO |
| Replace production YOLO11m | NO-GO |
| Another 640 or 960 run of the Experiment A loss | NO-GO |
| Claim that lowering training loss produced a detector | NO-GO |
| Positive-cell classification on a tiny cone subset | The cells do learn the supervised class. |
| Decoded memorization | NO-GO. AP50 stays below 0.41 on one class and below 0.02 on mixed images. |
| Production readiness | NO-GO |

The next allowed work is a training-only ablation that reduces background objectness and foreign-class emissions on the one-image cone case, scored at the same 0.05 threshold. `docs/research/experiment-b-protocol.md` defines that gate. Full Experiment B training stays stopped until the gate passes.
