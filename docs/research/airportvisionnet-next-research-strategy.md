# AirportVisionNet next research step

Audit date: 2026-12-14. This note does not authorize training.

## Decision

Keep Campaign B1 `update-2000.pt` as the research accuracy baseline. Do not continue v1.1 by adding width, updates, or another resolution schedule. Do not replace production YOLO.

The one next experiment, when the project owner authorizes it, is a single Base run that changes the classification supervision and leaves the rest of the finished v1.1 Base recipe in place.

## What the run is

| Item | Value |
| --- | --- |
| Model | v1.1 Base, reference frame, 14,358,644 parameters |
| Initialization | Fresh, seed 4101 |
| Updates | 2,000 |
| Schedule | The finished Base schedule: peak 1e-4, warmup 500, cosine length 8,000, floor 1e-5 |
| Batch | 1 × accumulation 8, BF16, matrix decay 0.05 |
| Resolution schedule | `reference-cost`, canvases 640 / 800 / 960, weights 225 / 144 / 100 |
| Change | `background_strategy=hard_negative_per_class`, ratio 3, and `class_balance=inverse_sqrt` |
| Held fixed | Architecture, reference frame, loss coefficients, QFL formula, GIoU, DFL, uniform comparison against a logged control, seed, candidate cap, no test split |
| Control already on disk | `v11-base-scratch`, AP50 0.00754652533257719 at update 2,000 |
| Accuracy bar | Source-space B1 AP50 0.045923793407148646. Beating the Base control is a mechanism result. Beating B1 is a detector result. Report them separately |
| Output | A new directory. Do not overwrite B1, Campaign A, or `v11-base-scratch` |

The sampler stays uniform in this first run. B1 also used a class-balanced sampler. Adding it here would mix two exposure changes into the loss change. Inverse-sqrt weights are part of the classification term B1 actually optimized. A single-class micro-batch cancels a constant weight. The B1 log said every window still contained two classes, and the cancellation inside one image remains a limit.

## Why this one

The saved predictions show aircraft localization surviving and aircraft precision failing. The loss code shows that v1.1 averages the negative quality-focal term over every background cell, and B1 does not. v0.5.1 and Campaign B1 both moved false positives when the negative term was concentrated. The finished Base control is the matched scratch run. One 2,000-update Base job is the smallest training comparison that can test the hypothesis.

Expected scientific value: either the false-positive rate at score 0.50 and the aircraft score–IoU precision move toward B1, or they do not. Both outcomes retire the leading hypothesis.

Implementation complexity: a command-line change. The strategy already exists in `losses.py`. No new module.

Computational cost: about the Base control, 12,963 seconds on the RTX 5070 Ti Laptop, plus one validation. No Large run.

Risks:

- A gain does not identify the reference frame as helpful. It identifies the objective.
- A gain does not match B1’s learning rate or warm start, so equality with B1 is not the success test.
- No gain leaves the learning rate and the scratch IoU target as the next hypothesis. That is a later decision.
- Inverse-sqrt weights can cancel on single-class images. The run must log positive and negative classification terms separately, which the trainer already stores when the loss report includes them.

## What this audit rejects as the next step

- More parameters. Large already lost to B1.
- Extending Large past 8,000 updates. The budget was the experiment. The curve was still rising slowly and was still below Campaign A’s update-8000 canvas-space score.
- Campaign B4, a second seed, or a hyperparameter search.
- Redesigning the backbone, the strides, or the distance bins before the objective test.
- Rebuilding the dataset before the objective test. The dataset is a real limit on equipment classes. It is the same dataset B1 learned aircraft on.
- Promoting v1.1, or B1, into the production detector.

## Success reading, written before any future run

On the source-space 640 protocol, compare the new Base update 2000 with the existing Base update 2000:

- False positives per image at score 0.50.
- Aircraft AUPRC, or aircraft AP50 if a full score is produced.
- Aircraft post-NMS recall, so a precision gain is not mistaken for a deleted detector.
- Cone pre-topk recall, so an objective change is not credited with a localization change it did not make.

Compare the same checkpoint with B1 only after those paired numbers exist. A model that beats the Base control and misses B1 is an incomplete detector and a successful mechanism test.
