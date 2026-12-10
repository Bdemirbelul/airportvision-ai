# AirportVisionNet v0.2 learning audit

The query detector still passes its architecture tests. It does not pass one-image or four-image memorization. This note separates the causes that were measured from the ones that remain open. No v0.3 model was built. The scorer, the 0.05 threshold, the 0.50 IoU, and the v0.1 baseline were left as they are. Sixteen-image training was not started.

The forward profile is unchanged from the architecture note: 822,407 parameters, 34.5 ms and 46 MiB at 320 px, 33.5 ms and 69 MiB at 640 px, on the RTX 5070 Ti Laptop.

## Root cause

Two defects are measured. They are not the same defect.

**The no-object term is averaged over spare queries.** On the trained cone checkpoints the matched queries have a cone probability of about 0.91 under the training softmax, and the background queries do too. All 64 queries pass the 0.05 rule under both the training softmax and the inference softmax. The gradient of the classification loss, measured on the class logits, is 9 to 15 times larger for a matched query than for a background query. The no-object bias stays at about −0.008, against an initial value of 0. A fixed assignment with classification and the background term, and with the box loss turned off, drives the loss to 0.0007 and leaves exactly 4 firing queries. Adding the box loss, still with that fixed assignment, returns the firing count to 64. Hungarian matching is not required for the collapse.

Dividing the summed no-object loss by the number of matched objects, instead of averaging over the spare queries, removes that collapse on the cone image. Firing stays at 4. It does not produce reliable cone overlap, and it does not clear the four-image false positives. Details are in the correction section.

**The box head does not use the picture.** Replacing the cone image with zeros changes the normalized boxes by 0.0006. Flipping the image left-right moves the boxes by 0.00007. The encoder does see the image: at stride 8 the feature delta is 0.53 against a feature magnitude of 0.75, and the 1×1 projection still moves by 0.32, comparable to the sine table magnitude of 0.58. Cross-attention moves as well, with an output norm of 26 and a blank-image delta of 4.8. The class logits move by 0.042 against a standard deviation of 0.77. The box coordinates do not. Query embeddings remain at standard deviation 0.020, the initialization. The learned solution stores boxes in query identity. A frozen encoder, trained for the same 300 steps, still fires 64 cones, reaches mean IoU 0.09, and has AP50 0. A four-image checkpoint moves somewhat when the image is swapped (mean absolute box change 0.039, 0.043, and 0.159 across the other three images, against a within-image box standard deviation of 0.245). Query identity still dominates.

Fixed-assignment box loss, with no classification, reaches mean IoU 0.25 after 300 steps and then oscillates. The final loss is 1.909, which equals `5 × 0.0211 + 2 × 0.902`. The coordinates in the matcher and the loss are the same normalized boxes. The small L1 and the large GIoU are the small-object gap: a few pixels is a small fraction of the 320 px canvas and a large fraction of a cone. That localization plateau is unresolved. The loss-normalization correction does not remove it.

## Supervision

Each query is one of three things.

| Role | Rule |
| --- | --- |
| Supervised positive | Hungarian match to an eligible ground-truth box. The target is that class, plus L1 and GIoU. |
| Verified background | Unmatched, and the predicted center is outside every ignore box. The target is no-object, weight 0.1. |
| Ignored region | Unmatched, and the predicted center lies inside an ignore box. No classification target. |

A matched query is removed before the ignore test. `matchedAlsoBackground` is 0 on every audited checkpoint, including after the correction. A positive query whose center has wandered into an ignore box still receives the positive loss. On the cone checkpoints one of the four matched queries is in that state. The ignore test reads the predicted center, so the background set changes when a box moves. Seed 4102 of the original run exempts 28 queries this way. Seed 4103 of the corrected run exempts 43. Those queries are not given a no-object target. The queries that remain verified background are still enough to explain the original false positives: all 59 of them fire on seed 4101.

Unsupervised class logits are filled with −10,000 before the training softmax, so they get no gradient. Their biases stay at −2. Inference softmaxes all 19 logits. On the cone image the two rules keep the same queries, because the only trained foreground class is cone and both distributions put it above 0.05. The numerical probabilities differ: a unit test records a gap larger than 0.05 on a hand-built logit. An inference whitelist would not have removed the 28 cone false positives. On the four-image run the untrained logits still win a few detections (connected-boarding-bridge, connected-catering-truck, rolling-stairway, jet-bridge, tank-hose). The corrected four-image runs drop those except tank-hose on seed 4103. That is a side effect of fewer confident foreground queries, not a whitelist.

Cone-only class accuracy is not evidence of learning. The training softmax has one legal foreground class, so its argmax is cone even at initialization, where the cone probability is about 0.23 and the no-object probability is about 0.77. The probability is the measurement. Matched queries do rise to about 0.91. Background queries rise with them under the original loss.

## Matching

The cost is detached. The box loss is not. A unit test checks both, and checks that moving every center into an ignore box still leaves the matched query out of the no-object set. The cost and the loss use normalized `cx, cy, w, h` and the same GIoU on normalized corners. The fixed-box identity above is the numerical check.

Assignment is not stable under the original loss. Across 299 steps the four cones change query 163, 192, and 162 times. On seed 4101 the matched cone probability is already 0.87 at step 40, when mean IoU is 0.01. Mean IoU is then 0.35 at step 240, 0.11 at step 280, and 0.46 at step 299. The corrected loss cuts cone-image switches to 26, 16, and 27. Four-image switches on the first image stay high: 570, 627, and 716.

Duplicate decoded cones are spread out rather than stacked. Class-wise NMS at 0.5 leaves 32 of the 64 firing queries on the original cone run. They are distinct boxes, not one box repeated.

## Fixed assignment and features

Seed 4101, 300 steps, the same optimizer. Fixed means queries 0 through 3 are tied to the four cones for the loss. That assignment is diagnostic only.

| Run | Mean IoU | Firing queries | AP50 | Blank-image box change |
| --- | ---: | ---: | ---: | ---: |
| Fixed box only | 0.249 | 0 | 0.000 | 0.0014 |
| Fixed class and background | 0.000 | 4 | 0.000 | 0.012 |
| Fixed joint | 0.262 | 64 | 0.356 | 0.0017 |
| Hungarian, original loss | 0.461 | 64 | 0.150 | 0.0006 |
| Frozen encoder, Hungarian | 0.089 | 64 | 0.000 | 0.0022 |

Fixed classification memorizes the four query identities and suppresses the other sixty. Fixed boxes do not land on the cones. Joint training gives the classification back to every query. Hungarian is a little better on IoU than the fixed joint run and worse on AP50 because the same 64 queries fire. Freezing the encoder does not reveal a working visual readout underneath. It makes overlap worse.

A blank image cannot be used as a training input. Step 0 has a finite loss of 10.277 and non-finite gradients in 19 encoder parameters. Step 1 is non-finite in the logits and the boxes. Group norm of a zero map is the numerical path. The matcher used to spin forever on that non-finite cost. It now raises. The eval-mode blank comparison on a real-image checkpoint does not take that backward and remains the visual measurement.

## Correction

One change, `background_norm="matched"` in `set_criterion`. The no-object term is `0.1 × sum(NLL) / max(N_matched, 1)`. The default remains the original mean, which is the recorded baseline. A unit test checks that a background logit then receives more than five times the gradient it receives under the mean.

Same images, same 300 steps, same seeds, same scorer.

### One image

| Seed | | AP50 | Precision | Recall | TP | FP | FN | Boxes | Mean IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | before | 0.150 | 0.097 | 0.750 | 3 | 28 | 1 | 32 | 0.529 |
| 4101 | after | 0.381 | 0.500 | 0.500 | 2 | 2 | 2 | 4 | 0.462 |
| 4102 | before | 0.053 | 0.105 | 0.500 | 2 | 17 | 2 | 33 | 0.332 |
| 4102 | after | 0.064 | 0.250 | 0.250 | 1 | 3 | 3 | 4 | 0.428 |
| 4103 | before | 0.000 | 0.000 | 0.000 | 0 | 31 | 4 | 32 | 0.254 |
| 4103 | after | 0.000 | 0.000 | 0.000 | 0 | 3 | 4 | 4 | 0.074 |

Every corrected seed decodes only cone, and exactly four boxes. Background NLL on seed 4101 falls from 2.13 to 0.005. Recall falls on 4101 because two of the four boxes miss IoU 0.50. Seed 4103's mean IoU is 0.07, and 43 queries sit inside ignore regions, so they are not trained as background. Blank-image box change stays under 0.01. The false-positive count is fixed. The cones are not reliably localized, and the decoder is still not reading the image.

### Four images

| Seed | | Macro AP50 | Precision | Recall | TP | FP | FN | Boxes | Mean IoU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | before | 0.047 | 0.044 | 0.157 | 8 | 173 | 43 | 200 | 0.242 |
| 4101 | after | 0.051 | 0.097 | 0.137 | 7 | 65 | 44 | 79 | 0.222 |
| 4102 | before | 0.106 | 0.035 | 0.137 | 7 | 191 | 44 | 219 | 0.186 |
| 4102 | after | 0.258 | 0.138 | 0.235 | 12 | 75 | 39 | 110 | 0.296 |
| 4103 | before | 0.053 | 0.056 | 0.216 | 11 | 187 | 40 | 216 | 0.257 |
| 4103 | after | 0.125 | 0.141 | 0.216 | 11 | 67 | 40 | 89 | 0.257 |

Per-class AP50 after the correction:

| Class | GT | 4101 | 4102 | 4103 |
| --- | ---: | ---: | ---: | ---: |
| aircraft | 22 | 0.129 | 0.252 | 0.248 |
| tug | 3 | 0.084 | 1.000 | 0.337 |
| worker | 12 | 0.045 | 0.038 | 0.043 |
| safety-vest | 10 | 0.000 | 0.000 | 0.000 |
| cone | 4 | 0.000 | 0.000 | 0.000 |

False positives fall by about half and stay in the dozens. Safety-vest and cone have no true positives. Tug on seed 4102 is the only focus class at the 0.50 bar, and the other two seeds do not repeat it. Seeds 4101 and 4102 decode only supervised classes. Seed 4103 still decodes tank-hose. Assignment coverage remains 51/51. That coverage is not detection.

## Decisions

| Gate | Decision |
| --- | --- |
| Architecture | PASS, preserved. New tests cover the detached cost, the positive-query mask, the training/inference softmax gap, the matched-object gradient, and rejection of a non-finite cost. |
| One-image learning | FAIL. The corrected run emits four cone boxes on every seed. AP50 is 0.381, 0.064, and 0.000. Precision and recall stay below 0.75. |
| Four-image learning | FAIL. Macro AP50 is 0.051, 0.258, and 0.125. False positives are 65, 75, and 67. Safety-vest and cone are not learned. |
| Visual features | FAIL. Blanking or flipping the cone image leaves the boxes in place. A frozen encoder does not recover them. |
| 16-image | NO-GO. Not started. |
| Full dataset | Not started. |

The open localization problem is that a fixed query can be given the cone as its only target and still finish near IoU 0.25, while the box function ignores the pixels. The open classification problem on four images is that several dozen queries remain above 0.05 after the no-object term is put on a per-object scale. Those are separate from the mean-reduction defect, which this audit isolated and which the matched-object term corrects without meeting the gates.
