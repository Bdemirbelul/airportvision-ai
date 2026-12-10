# Experiment B four-image sanity

The one-image cone configuration was not changed. These runs ask whether that geometry still holds on four ground training images, and whether the quarantine term can sit inside the clipped loss. This is memorization of training images. It is not a validation or test score. The frozen test split was not used. Experiment A checkpoints were not read or written. Production YOLO11m was not modified. The default AirportVisionNet remains the positive-distance head with the quarantine prior off.

Numbers are in `docs/research/four-image-sanity.json`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.four_image_sanity
```

## 1. Experiment setup

| Setting | Value |
| --- | --- |
| Head | Center offset, width, and height |
| Localization | GIoU plus smooth L1 on the four center parameters, coefficient 1 |
| Assignment | Nearest cell, and only at the detection stride closest to the box size |
| Optimizer | AdamW, learning rate 0.001, gradient clip 1.0 |
| Seed | 4101 |
| Steps | 160, all four images in every step |
| Input | 320 px, no augmentation |
| Score threshold | 0.05 |
| NMS | Class-wise, IoU 0.5, 1000 candidates, 100 detections |
| Objectness-tail coefficient | 0 |
| Decode | No quarantine rectangles are passed in |

Each image keeps the ground-operations supervision mask: aircraft, tug, worker, safety-vest, and cone can be negatives. Classes that source does not annotate stay out of the background loss. A positive cell is a one-hot over every detection class, which is the same rule as the passing one-image run. The one-image run had additionally restricted the mask to cone. This run does not, because these files annotate the other four classes.

Two quarantine mechanisms are compared at coefficient 10, against coefficient 0:

- Logit mean-squared error toward -4, evaluated on the objectness convolution with detached features, and applied after the gradient clip. This is the mechanism that passed the one-image gate.
- A probability hinge, `relu(sigmoid(logit) - 0.05)^2`, on the same detached convolution, added to the loss before the clip. The sigmoid derivative bounds the term. This is the in-loss regularizer.

## 2. Selected images

Ground training representatives, SHA-256 order, one file per stem. The first image is the same frame as the one-image gate: it is the first training representative whose canonical class is cone. The other three are the first later matches for a large aircraft outside that sequence, a worker and vest group outside that sequence, and a tug outside that sequence.

| Role | SHA-256 | Sequence | Manifest split | Boxes after 320 px letterbox | Quarantine |
| --- | --- | --- | --- | --- | --- |
| Cone anchor | `006d3771c2cdb7e5cc3ac1e89e34e46063ef95f547ec9bf2ce082447a8f8d123` | ground:05 | train | 4 cone, 4 aircraft, 4 worker, 4 safety-vest. 15 small, 1 large. Mean center (102, 197) | 6 |
| Large aircraft | `00315ca1df88c3815a516373d13d46c8d956b0dfe5a6e226d8d4649080236d79` | ground:03 | train | 3 aircraft, 1 worker, 1 safety-vest. No cone. Max side 224 px. Mean center (183, 196) | 3 |
| Workers and vests | `01e251afe0b2f9fbd207e4e9d51cec570a5fa183034151d2c1420b5ab3ecf6cd` | ground:03 | train | 5 aircraft, 4 worker, 4 safety-vest. 12 small, 1 large. Mean center (97, 169) | 1 |
| Tug | `00517eec2027ecec612c848b4fdd85f95848e7f1d6859373424950c251d56682` | ground:04 | train | 3 tug, 10 aircraft, 3 worker, 1 safety-vest. 15 small, 1 medium, 1 large. Mean center (238, 116) | 3 |

Small means area under 32² px. Large means area at least 96². The worker file's source export path contains a `test` directory. Its manifest split is `train`, and `development_samples` admits it on that field. Sequence `ground:02` was not used.

Together the four images contain 22 aircraft, 12 workers, 10 safety-vests, 4 cones, and 3 tugs. Cones appear on one image only. Ground sequences 03, 04, and 05 are all represented. Object centers sit on the left, the right, and the upper right.

## 3. Baseline versus corrected head

The head under test is the corrected center head. Coefficient 0 is that head without a quarantine term. Coefficient 10 with the logit penalty is the one-image configuration. The one-image reference, for the same cone frame trained as cone only, was cone AP50 0.752, cell IoU 0.760, recall 0.75, and four decoded boxes.

On these four images the center head still fits the cells it is given. Aggregate positive-cell IoU is 0.800, 0.781, and 0.832 across the three runs. Positive-cell classification accuracy is 1.0 in every run. Cone AP50 is 1.0 and cone recall is 1.0 in every run. The geometry that failed under positive-distance targets is not the failure mode here.

## 4. Quarantine prior ablation

Every step of every run had a pre-clip gradient norm above 1. The last-step norms were 13.3, 18.9, and 10.8. Losses stayed finite. Valid-negative objectness stayed at or below 0.045, and no valid negative crossed 0.05.

| | Prior 0 | Logit prior 10, after the clip | Probability hinge 10, inside the clip |
| --- | ---: | ---: | ---: |
| Macro AP50 | 0.736 | 0.769 | 0.799 |
| Precision | 0.143 | 0.881 | 0.153 |
| Recall | 0.745 | 0.725 | 0.784 |
| True positives / false positives / false negatives | 38 / 228 / 13 | 37 / 5 / 14 | 40 / 222 / 11 |
| Mean positive-cell IoU | 0.800 | 0.781 | 0.832 |
| Positive objectness | 0.994 | 0.758 | 0.991 |
| Ignored objectness mean / max | 0.651 / 1.000 | 0.019 / 0.029 | 0.545 / 1.000 |
| Ignored cells above 0.05 | 372 | 0 | 368 |
| Decoded boxes, four images | 68, 100, 63, 35 | 15, 4, 11, 12 | 64, 100, 60, 38 |
| Final loss | 1.035 | 2.996 | 1.151 |

Coefficient 10 as a logit penalty removes the unsupported flood. Precision rises from 0.143 to 0.881. Safety-vest precision rises from 0.050 to 1.0. The cone image no longer emits tug. Ignored-cell objectness matches the one-image result. Recall falls by 0.020, and aircraft recall falls from 0.591 to 0.545. Positive objectness falls from 0.994 to 0.758 because the objectness kernel is shared. Localization stays above the one-image IoU bar in aggregate.

The probability hinge does not do this job. At the same coefficient, inside the clipped step, 368 ignored cells remain above 0.05 and the decoded flood remains. The hinge is the more principled term, and on this evidence it is too weak once the main gradient has already been clipped to unit norm. The suppression that works is still the post-clip logit update. That update is stable on these four images, and it is still an extra step outside the clip.

## 5. Per-image and aggregate metrics

Scores below use decoded boxes directly. A prediction whose center lies in a quarantine rectangle is not removed. The logit prior at coefficient 10 is the configuration carried forward from the one-image gate.

| Image | GT | Decoded | AP50 | Precision | Recall | Cell IoU | Decoded classes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Cone anchor | 16 | 15 | 0.829 | 0.933 | 0.875 | 0.810 | aircraft, cone, safety-vest, worker |
| Large aircraft | 5 | 4 | 0.779 | 0.750 | 0.600 | 0.695 | aircraft, safety-vest, worker |
| Workers and vests | 13 | 11 | 0.604 | 0.727 | 0.615 | 0.687 | aircraft, safety-vest, worker |
| Tug | 17 | 12 | 0.817 | 1.000 | 0.706 | 0.860 | aircraft, safety-vest, tug, worker |

Aggregate for that run: AP50 0.769, precision 0.881, recall 0.725, cell IoU 0.781. The same aggregate scored with quarantine-centered predictions omitted is AP50 0.682. The omission hides boxes rather than improving the match, so the unmasked numbers are the ones used for the gate.

Per class, logit prior 10:

| Class | GT | AP50 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Cone | 4 | 1.000 | 1.000 | 1.000 |
| Safety-vest | 10 | 1.000 | 1.000 | 1.000 |
| Worker | 12 | 0.752 | 1.000 | 0.750 |
| Tug | 3 | 0.663 | 1.000 | 0.667 |
| Aircraft | 22 | 0.428 | 0.706 | 0.545 |

No decoded class is outside the ground supervision set. With the prior off, the cone image and the worker image also emit tug, which neither file contains. The logit prior stops that.

## 6. Prediction overlays

Green is ground truth. Red is the decode at 0.05. Files are under `backend/data/external/runs/sanity/`.

Logit prior 10:

- `four-image-logit-prior-10-0.jpg` — cone anchor. Boxes sit on the fuselage, the cones, and the people at the stand.
- `four-image-logit-prior-10-1.jpg` — large aircraft.
- `four-image-logit-prior-10-2.jpg` — workers and vests.
- `four-image-logit-prior-10-3.jpg` — tug.

Logit prior 0, same order: `four-image-logit-prior-0-0.jpg` through `four-image-logit-prior-0-3.jpg`. The large-aircraft frame is covered by a block of red boxes on the service vehicle beside the nose. That vehicle is quarantined. The probability-hinge overlays are `four-image-probability-prior-10-0.jpg` through `four-image-probability-prior-10-3.jpg` and show the same kind of flood.

## 7. Remaining errors

Nine ground-truth boxes are representable and receive no positive cell, because the nearest cell at the chosen stride already belongs to a smaller box:

| Image | Missed box |
| --- | --- |
| Cone anchor | Worker, 5.8×19.1 px |
| Large aircraft | Aircraft, 0.8×4.0 px |
| Workers and vests | Two workers, 4.5×24.4 and 4.5×26.2 px |
| Tug | One tug, 33.3×38.0 px, and four aircraft fragments from 4.1×4.6 to 32.6×16.7 px |

Those nine boxes cannot be learned by this assignment. They account for part of the 14 false negatives. Aircraft is the weak class: 22 boxes, many of them overlapping fragments of one airplane, AP50 0.428. The large-aircraft image's cell IoU is 0.695 and the worker image's is 0.687, under the aggregate 0.781. One cone-image prediction still sits among the people; it is a supervised class, and the decoder was not told those rectangles are ignored.

## 8. Quality gate

FAIL.

Assignment does not cover every representable box: 42 of 51 boxes receive a cell, and 9 do not. Assigned boxes reconstruct, and the cones that were the one-image failure now have AP50 1.0. Localization does not collapse, but it is not even across images. No class outside the ground label set is decoded when the logit prior is on, and the run does not collapse onto one class. The 9 unassigned boxes are a silent training loss: they never enter the loss, and recall cannot recover them. The probability hinge does not replace the post-clip logit penalty.

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py`: 34 passed, including the probability-hinge test that keeps the term inside the clipped loss and leaves a below-threshold quarantine cell with zero gradient.

## 9. Decision

Sixteen-image training may not begin. The center head and the logit quarantine prior transfer past the single cone image: cone recall stays 1.0, ignored objectness stays near 0.02, and precision rises from 0.143 to 0.881. The same run leaves 9 overlapping boxes without a cell, leaves aircraft AP50 at 0.428, and still depends on a gradient step applied after the clip. The in-loss probability hinge does not suppress those quarantine cells. The 640 px run and full-dataset training stay stopped as well.
