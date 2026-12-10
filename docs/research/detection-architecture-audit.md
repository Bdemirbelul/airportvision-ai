# Detection architecture audit

AirportVisionNet 0.1 is a standalone PyTorch network. Experiment A did not load YOLO weights. This note checks the detection path that produced epoch-3 `best.pt`, and it records the unit tests that lock the checks. The checkpoint file was read and not overwritten.

## Network

The stem is two stride-2 convolutions. Three residual stages produce strides 8, 16, and 32. A four-level pyramid sums each lateral map with the nearest upsample of the coarser map, then applies a 3×3. The detection heads sit on strides 8, 16, and 32. The stride-4 map feeds the segmentation head only. Segmentation was disabled in Experiment A, and missing segmentation adds no detection gradient.

Each detection head is a 3×3 Conv-BN-SiLU, then three 1×1 convolutions:

- box distances `exp(clamp(z, -4, 4))`, so each side is between `e^-4` and `e^4` strides
- objectness logit, bias initialized to -4
- 18 class logits, bias initialized to -4

`sigmoid(-4)` is about 0.018. Decode keeps a cell when objectness and the maximum class sigmoid both exceed the score threshold, and the emitted score is the product. The class id is the argmax, not an independent decision per class. Class-wise NMS uses IoU 0.5. At most 1000 candidates per class enter NMS, and at most 100 boxes leave an image. Experiment A scoring used threshold 0.05.

The box decode for a cell center `(x, y)` and distances `(l, t, r, b)` is:

```text
x1 = x - l * stride
y1 = y - t * stride
x2 = x + r * stride
y2 = y + b * stride
```

The assignment target uses the same conversion, so a prediction that matches the target ltrb matches the ground-truth rectangle. Distances are positive because of the exponential, so a decoded box is not inverted. A side longer than `e^4` strides, about 437 px at stride 8 and 1748 px at stride 32, cannot be represented. That saturates the far edges of very large aircraft. It does not remove the positive cell.

## Assignment and loss

A cell center strictly inside a supervised box is positive. A box with no interior cell claims the nearest cell within 1.5 strides. Overlaps keep the smaller box, with the earliest box winning an area tie. A cell inside a quarantined box and outside every supervised box is ignored. Every other cell is an objectness negative. Classification loss is applied only for classes in that source's supervised set. A class the source does not annotate is not a focal negative.

On a positive cell the assigned class target is 1 and the other supervised classes are 0. Focal loss uses γ = 2 and α = 0.25. Objectness is binary cross-entropy. Localization is generalized IoU on the decoded rectangles, summed over positive cells. The three sums are divided by `max(1, N_pos)`. `box_l1` was 0 in Experiment A. Ignored cells and unsupervised classes contribute no focal term and no objectness term.

The optimizer is AdamW at learning rate 0.001 with the library default weight decay 0.01, applied to every parameter including bias and BatchNorm. The schedule is cosine annealing over the configured epoch count, stepped once per epoch, with no warmup. Experiment A asked for 10 epochs, patience 3, and stopped after epoch 6 because validation loss last improved at epoch 3. Gradients are clipped at 1. BatchNorm runs in train mode during training and eval mode during scoring. An earlier mode probe on the epoch-6 checkpoint, 32 images, no save, found that eval mode explains a modest gap on training images and does not explain validation loss near 3.5. That probe was not repeated here.

## Tests that passed

From `backend`, after the audit edits:

```powershell
.\.venv\Scripts\python -m pytest tests/test_learning_controls.py::test_decode_hides_a_class_that_misses_the_probability_gate tests/test_learning_controls.py::test_argmax_suppresses_a_class_that_clears_the_probability_gate tests/test_learning_controls.py::test_a_small_box_receives_a_positive_cell tests/test_learning_controls.py::test_round_robin_visits_each_source_before_repeating_one tests/test_learning_controls.py::test_proposed_fold_keeps_sequences_and_the_frozen_split_apart tests/test_airportvisionnet.py::test_unsupervised_class_prior_is_off_unless_requested tests/test_airportvisionnet.py::test_synthetic_subset_loss_decreases tests/test_airportvisionnet.py::test_ignored_location_and_absent_class_have_no_assignment -q
```

Result: 8 passed.

What they lock:

- A class logit of -4 is not decoded at threshold 0.05, even when objectness is 8. A class logit of 0 is decoded. The gate behaves as written.
- A second class whose sigmoid is about 0.12 is dropped when another class has sigmoid about 0.88. Clearing the threshold is not enough. Argmax decides the label.
- A 12×12 box at stride 8 receives at least one positive cell, and that cell is labeled with compact class 8, which is cone. Small boxes are not silently unlabeled.
- An ignored cell has objectness weight 0. An unsupervised class has classification weight 0.
- With `class_prior=0`, an unsupervised class bias gets gradient 0. With `class_prior=1`, that bias gradient is positive when the bias has been moved from -4 toward 0, so gradient descent pulls it back. The prior mask is false on an ignored cell and false for the supervised class.
- A 12-step synthetic subset still reduces the total loss. The new argument defaults to 0 and does not reverse that check.
- Round-robin with seed 2 emits diploma, ground, turnaround before it repeats ground. The proposed sequence fold excludes the test fixture and does not mix a held-out sequence into train.

## What the epoch-3 checkpoint does

`checkpoint_probe` scores all 930 validation representatives at 640 with threshold 0.05. Reproduce:

```powershell
.\.venv\Scripts\python -m app.research.airportvisionnet.checkpoint_probe
```

Assignment coverage: 4773 verified boxes, 0 uncovered. Zero AP is not caused by boxes that never receive a positive cell.

Maximum class sigmoid on the 930 images, and how many images contain at least one cell above 0.05:

| Class | Max sigmoid | Images above 0.05 |
| --- | ---: | ---: |
| aircraft | 0.927 | 930 |
| tug | 0.103 | 926 |
| connected-boarding-bridge | 0.546 | 930 |
| cargo-loading-equipment | 0.382 | 930 |
| connected-catering-truck | 0.327 | 930 |
| connected-pushback-tug | 0.354 | 930 |
| worker | 0.283 | 930 |
| safety-vest | 0.323 | 930 |
| cone | 0.143 | 919 |
| baggage-truck | 0.204 | 930 |
| catering-truck | 0.568 | 930 |
| fuel-truck | 0.586 | 930 |
| ground-power-unit | 0.098 | 893 |
| jet-bridge | 0.381 | 930 |
| ramp-loader | 0.166 | 930 |
| rolling-stairway | 0.232 | 930 |
| stairway | 0.355 | 930 |
| tank-hose | 0.167 | 926 |

Every class clears the numeric gate somewhere. A class with AP50 0 is not a logit that stayed at its initialization. `prediction_census` then counts the boxes that survive argmax, NMS, and the 100-box cap. Reproduce:

```powershell
.\.venv\Scripts\python -m app.research.airportvisionnet.prediction_census
```

Decoded boxes by source, classes with counts only:

| Class | Ground (45 images) | Diploma-2 (350) | Turnaround (535) |
| --- | ---: | ---: | ---: |
| aircraft | 314 | 1976 | 3959 |
| stairway | 51 | 18468 | 27089 |
| baggage-truck | 0 | 12833 | 18935 |
| worker | 169 | 1588 | 3042 |
| fuel-truck | 0 | 68 | 35 |
| safety-vest | 0 | 38 | 58 |
| connected-catering-truck | 0 | 13 | 12 |
| jet-bridge | 7 | 0 | 0 |

On turnaround, stairway and baggage-truck are not supervised classes and have no verified boxes. The checkpoint still emits 27089 stairway boxes and 18935 baggage-truck boxes there. Both counts are `noOverlap` against same-class ground truth, which is empty for those classes on that source. Diploma stairway has 130 verified boxes and 18468 predictions, with 0 predictions at IoU ≥ 0.5 and 0 predictions that overlap a stairway at all. The predictions are background boxes, not mis-sized stairways.

Ground cone has 174 verified boxes and 0 decoded cone boxes. Ground safety-vest has 344 verified boxes and 0 decoded vest boxes. Ground worker has 491 verified boxes, 169 decoded worker boxes, 0 true positives at IoU 0.5, and 23 boxes that overlap a worker below 0.5. All 174 cones, all 344 vests, and all 376 small workers on those 45 images are misses. Aircraft is the only class with true positives in every source: 60 on ground, 481 on diploma-2, 618 on turnaround. Every small aircraft on turnaround validation (237 of 237) and on ground validation (29 of 29) is missed.

Predictions whose centers fall inside a quarantined box are omitted from those counts: 182 on ground, 15 on diploma-2, 0 on turnaround. Cross-class pairs above IoU 0.5, after that omission, are 4, 28, and 73. Duplicate boxes of different classes are real and are not the bulk of the stairway count. The bulk is many boxes of one drifted class.

## Why 17 classes have AP50 0

The head is trained as independent sigmoids. Decode keeps only the argmax. A class can sit above 0.05 at some cell and still never be emitted, because another class is higher there and the image stops at 100 boxes.

The classes that win that contest on the validation set are stairway and baggage-truck. They have 13 and 14 training boxes. They are focal-negatives only on diploma-2 images. Diploma-2 is 126 of 6825 training images. On ground and turnaround images their classification weight is false, so nothing pushes those logits down, and the shared features still move them. They then occupy the detection budget. Worker, vest, and cone, which have thousands of training boxes, lose the argmax or are localized away from their boxes.

`class_prior` was added so unsupervised logits can be pulled toward the initial bias -4 without being labeled background, and without a gradient on ignored cells. The default is 0, so Experiment A's loss is unchanged. The unit test confirms the gradient direction. A one-image measurement, below, shows that a mean penalty at coefficients 1 and 100 does not stop foreign classes from being decoded. The switch exists. It is not yet a fix.

## Decision

Assignment, class-index mapping, GIoU geometry, and the decode gate are consistent with the tests. GO for those pieces.

The training/decode pair is not yet a detector. Unsupervised logits are free to become the argmax, objectness on background cells sits on the 0.05 threshold, and the 100-box cap then records the drifted classes. NO-GO for treating this checkpoint, or another run of the same loss, as evidence about airport classes.
