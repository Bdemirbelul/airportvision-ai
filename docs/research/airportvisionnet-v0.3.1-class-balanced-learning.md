# AirportVisionNet v0.3.1 — Class-balanced learning

Gate 2 stays qualified. This sprint asked whether a bounded class-balanced classification term, started from the frozen sixteen-image step-4000 checkpoint, can recover the three zero-AP classes without giving up localization or frequent-class detection.

The official Gate 3 label remains **UNDEFINED**. AP50, precision, and recall of 0.90 are a provisional diagnostic reference only. The architecture, localization loss, matcher, score threshold 0.05, and sixteen-image manifest were not changed. Class weights are default-off. `class_weights=None` is the qualified objective.

## Baseline reproduction

Checkpoint: `backend/data/external/runs/sanity/v2/sixteen-image-learning/seed-4101-step-4000.pt`.

Loader: `load_research_checkpoint(..., policy="exact")`. The file is schema `research-train-1`, global step 4000, one AdamW reset, optimizer state present, RNG state present, 822,407 parameters, manifest fingerprint `422e8d46190cdc0aae13b2ee72239e88e7465b85732a19c4b242f328b95ea454`.

Re-evaluation on the frozen sixteen images matched the recorded endpoint with delta 0:

| Metric | Measured |
|---|---:|
| AP50 | 0.777422 |
| AP50–95 | 0.697487 |
| Precision | 0.928144 |
| Recall | 0.906433 |
| TP / FP / FN | 155 / 12 / 16 |
| Matched-query classification accuracy | 0.959064 |
| Median center error | 0.367141 px |
| Median width / height ratio | 0.993552 / 0.990629 |
| Narrow / wide recall | 0.943182 / 1.0 |
| Blank-image L1 | 0.14456 |
| Original four AP50 | 0.955248 |
| Additional twelve AP50 | 0.774850 |

Per-class AP50 is unchanged: aircraft 0.890512, tug 0.858358, worker 0.961959, safety-vest 0.950495, cone 1.0, connected-pushback-tug 1.0, and 1.0 for catering-truck, fuel-truck, ground-power-unit, jet-bridge, rolling-stairway, and tank-hose. Connected-boarding-bridge, cargo-loading-equipment, and baggage-truck remain 0.

## What the classification path actually does

Training log-softmax is taken over the classes the image source annotates, plus the no-object logit. Classes outside that source are filled with a large negative mask before the log-sum-exp, so they are neither positives nor negatives on that image. Foreground NLL is the mean over Hungarian-matched queries. Background NLL uses weight 0.1, is normalized by the matched-object count, and does not receive the class-weight vector.

Inference softmax is the full 19-way distribution. A detection is kept when its best foreground probability is at least 0.05 and at least the no-object probability, then class-wise NMS at IoU 0.5.

Source supervision, from `SOURCE_SUPERVISED_DETECTION`:

- Ground operations: aircraft, tug, worker, safety-vest, cone.
- Diploma-2: aircraft, tug, and the truck, bridge, stair, and hose classes from baggage-truck through tank-hose.
- Turnaround: aircraft, connected-boarding-bridge, cargo-loading-equipment, connected-catering-truck, connected-pushback-tug.

The five failed boxes are localized and then labeled with a class the source does not supervise.

| Image role | Ground truth | Predicted | Correct probability | Predicted probability | Masked correct probability | IoU | Center px |
|---|---|---|---:|---:|---:|---:|---:|
| fuel-truck-diploma | baggage-truck | worker | 0.419205 | 0.577265 | 0.997265 | 0.963725 | 0.081929 |
| bridge-and-loader | cargo-loading-equipment | fuel-truck | 0.221152 | 0.489697 | 0.994905 | 0.942259 | 0.815392 |
| bridge-and-loader | connected-boarding-bridge | ground-power-unit | 0.307420 | 0.473908 | 0.997835 | 0.943985 | 0.115651 |
| bridge-and-loader | connected-boarding-bridge | worker | 0.075888 | 0.849657 | 0.997584 | 0.876095 | 0.110694 |
| bridge-and-loader | connected-boarding-bridge | worker | 0.245492 | 0.634546 | 0.996988 | 0.904731 | 0.203185 |

`predictedOutsideSource` is true for all five. Official confusion on the matched queries: baggage-truck → worker (1), cargo-loading-equipment → fuel-truck (1), connected-boarding-bridge → ground-power-unit (1) and worker (2). The other represented classes match themselves.

A diagnostic that masks unsupervised logits before the official 0.05 decode, without changing boxes, scores AP50 0.981699, precision 0.970060, recall 0.947368. The three zero-AP classes score AP50 1.0 under that mask. This diagnostic is not the detector. It does not read ground-truth classes. It uses the image source, which training already uses inside the loss.

The matched query is already the right object. Assignment covers all 171 boxes. The sprint did not change the matcher.

## Gradient measurement

Per-class row norms below are the class-head gradient of the mean foreground NLL of that class over one pass of the sixteen images. Summed row norms add the ordinary classification term across the four batches, so a frequent class contributes on more queries.

| Class | Objects | Mean-row norm | Summed row norm | Alpha 0.5 summed row |
|---|---:|---:|---:|---:|
| aircraft | 72 | 0.010366 | 0.022333 | 0.022821 |
| worker | 38 | 0.021780 | 0.015081 | 0.014370 |
| connected-boarding-bridge | 3 | 0.026454 | 0.001125 | 0.002158 |
| cargo-loading-equipment | 1 | 0.059456 | 0.001028 | 0.002065 |
| baggage-truck | 1 | 0.032147 | 0.001030 | 0.001252 |

A rare object does not receive a smaller per-example classification gradient than an aircraft. The summed row is smaller because there are fewer rare objects. Alpha 0.5, with epsilon 1, instance-mean normalization, and clip [0.5, 3.0], raises the rare summed rows and leaves the aggregate classification gradient almost unchanged: 0.056342 unweighted, 0.058574 weighted. The no-object row of that same gradient moves from 0.041033 to 0.040463. Box-gradient pass sum 55.695 and attention-gradient pass sum 3.875 do not use the class weights.

H1, read as “rare examples are starved of classification gradient and that starvation causes the zero AP,” is rejected by these measurements. Frequency changes the summed gradient. It does not explain a wrong class that the training softmax is forbidden to penalize.

## Frozen classifier probes

The class head is a linear map on the decoder hidden state. The box center is the attention-weighted token coordinate. Width and height come from a separate box MLP. Freezing every parameter except `decoder.class_head` leaves boxes unchanged. After one class-head step the maximum absolute box change was 0 on both probes.

Each probe is a fresh AdamW at learning rate 1e-4 on the class head only, 200 updates, images cycling through the frozen batch groups. Geometry components stay frozen. These probes memorize the sixteen images. They are not a generalization test and they are not a production detector.

| Probe | AP50 | Precision | Recall | Rare-class AP |
|---|---:|---:|---:|---|
| C1 original objective | 0.773754 | 0.922156 | 0.900585 | 0, 0, 0 |
| C2 alpha 0.5 | 0.773754 | 0.922156 | 0.900585 | 0, 0, 0 |

The two probes match each other to the reported digits. Two hundred class-head updates do not move the official rare-class AP. H2 is supported only inside the source-supervised label set: the masked ranking already puts the correct class first, with probability about 0.995 to 0.998. The existing head does not, in 200 steps, pull the correct logit above a class the loss is not allowed to suppress.

The linear class head has 2,451 parameters. That count is not evidence that the query representation lacks capacity. The masked ranking says the current 128-dimensional query already separates these five objects from the other labels the source teaches.

## Class-balanced continuation

Weights use `(count + 1) ** (-alpha)`, divide by the instance-weighted mean, clip to [0.5, 3], and repeat the normalization and clip. Absent classes stay at weight 1 and are never targets. The no-object slot of the weight vector is 1 and is not applied to the background term. Alpha 0.5 puts aircraft at 0.600 and the singleton classes at the cap 3.0. Alpha 1.0 was computed and not trained, because the alpha 0.5 branch did not beat the control inside the predeclared limits.

Predeclared rejection rule, written before the joint updates: a branch is rejected if any frequent class (aircraft, tug, worker, safety-vest, cone) loses more than 0.02 AP50 against the matched-budget control, the original four lose more than 0.02 AP50, median center error grows by more than 0.5 px, wide recall falls below 0.98, or blank-image L1 falls below 0.05. A branch beats the control only if it also reduces the number of zero-AP classes or gains at least 0.01 macro AP50.

Both branches reload the step-4000 weights, Adam moments, and RNG. There is no second optimizer reset. Budget: 1,000 additional updates, batch size 4. Milestones are additional steps 0, 100, 250, 500, 750, and 1000. Step 0 is the reproduced baseline. The step-250 evaluator initially called the exposure helper on a mid-pass update; that helper only accepts a completed pass. The checkpoint at additional step 100 was kept, the evaluator now records the real update, and E0 was resumed from that checkpoint. E1 then ran from the same step-4000 state.

| Additional step | E0 AP50 | E0 P | E0 R | E1 AP50 | E1 P | E1 R |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.777422 | 0.928144 | 0.906433 | 0.777422 | 0.928144 | 0.906433 |
| 100 | 0.776413 | 0.928144 | 0.906433 | 0.776115 | 0.922156 | 0.900585 |
| 250 | 0.741477 | 0.916667 | 0.900585 | 0.744425 | 0.916667 | 0.900585 |
| 500 | 0.775793 | 0.922619 | 0.906433 | 0.773241 | 0.916168 | 0.894737 |
| 750 | 0.773710 | 0.928144 | 0.906433 | 0.776442 | 0.928571 | 0.912281 |
| 1000 | 0.773293 | 0.927711 | 0.900585 | 0.774625 | 0.922156 | 0.900585 |

Endpoint comparison, additional step 1000:

| Metric | E0 control | E1 alpha 0.5 |
|---|---:|---:|
| AP50 | 0.773293 | 0.774625 |
| AP50–95 | 0.704974 | 0.736891 |
| Precision | 0.927711 | 0.922156 |
| Recall | 0.900585 | 0.900585 |
| TP / FP / FN | 154 / 12 / 17 | 154 / 13 / 17 |
| Classification accuracy | 0.947368 | 0.953216 |
| Median center px | 0.288524 | 0.261301 |
| Width / height ratio | 1.01395 / 1.00909 | 1.00150 / 0.995526 |
| Wide recall | 1.0 | 1.0 |
| Blank-image L1 | 0.137475 | 0.138293 |
| Original four AP50 | 0.935550 | 0.959802 |
| Additional twelve AP50 | 0.773377 | 0.771914 |
| Aircraft AP50 | 0.891234 | 0.866641 |
| Tug AP50 | 0.814356 | 0.817822 |
| Worker AP50 | 0.982912 | 0.984414 |
| Safety-vest AP50 | 0.910891 | 0.950495 |
| Bridge / cargo / baggage AP50 | 0 / 0 / 0 | 0 / 0 / 0 |

E1 does not beat E0. Aircraft AP50 falls by 0.0246, past the 0.02 frequent-class limit. The three rare classes stay at zero. The previously correct singletons stay at AP50 1.0 on both endpoints. E2 was not started. Seeds 4102 and 4103 were not started. The provisional reference is not met.

The five rare boxes at the E1 endpoint are still the same wrong classes. Correct-class probabilities are 0.393, 0.260, 0.239, 0.063, and 0.255, against predicted-class probabilities 0.605, 0.486, 0.579, 0.881, and 0.652. IoU stays between 0.931 and 0.971.

## Oracle on the selected endpoint

The selected checkpoint is E0 at additional step 1000. Oracle edits are not inference.

| Edit | AP50 | Precision | Recall | Rare-class AP |
|---|---:|---:|---:|---|
| Learned E0 | 0.773293 | 0.927711 | 0.900585 | 0 |
| Ground-truth center | 0.773293 | 0.927711 | 0.900585 | 0 |
| Ground-truth size | 0.773983 | 0.928144 | 0.906433 | 0 |
| Ground-truth geometry | 0.784999 | 0.952096 | 0.929825 | 0 |
| Ground-truth class | 0.980787 | 0.976048 | 0.953216 | 1 |
| Rank matched query first | 0.708911 | 0.927711 | 0.900585 | — |
| Drop duplicates | 0.763331 | 0.925926 | 0.877193 | — |
| Drop unmatched | 0.774438 | 0.950617 | 0.900585 | — |

Replacing the class label closes the gap. Replacing the box does not. The classification-oracle gap on this endpoint is 0.980787 − 0.773293 = 0.207494 AP50. The step-4000 masked-decode diagnostic, which is the source-consistent ranking rather than an oracle, already reaches 0.981699.

## Training-split audit

Manifest census, files not opened as images for validation or test: 9,764 manifest rows, 6,825 train detection-available excluding the frozen sequence, 1,439 validation, 1,444 test detection-available including 448 frozen `ground:02`. The development loader still returns no test images.

Counts below are the 4,126 train representatives. Quarantine boxes on those representatives: 6,515. They are not supervised.

| Class | Objects | Images | Camera groups |
|---|---:|---:|---:|
| aircraft | 10447 | 4117 | 54 |
| worker | 9084 | 3429 | 3 |
| safety-vest | 6015 | 2578 | 3 |
| cone | 1975 | 750 | 1 |
| tug | 408 | 120 | 7 |
| connected-boarding-bridge | 242 | 196 | 8 |
| connected-pushback-tug | 179 | 163 | 5 |
| cargo-loading-equipment | 174 | 140 | 7 |
| connected-catering-truck | 93 | 79 | 11 |
| fuel-truck | 27 | 27 | 27 |
| tank-hose | 15 | 14 | 14 |
| jet-bridge | 13 | 12 | 12 |
| rolling-stairway | 13 | 13 | 13 |
| catering-truck | 9 | 9 | 9 |
| ground-power-unit | 9 | 9 | 9 |
| baggage-truck | 6 | 6 | 6 |
| stairway | 5 | 4 | 4 |
| ramp-loader | 2 | 2 | 2 |

There is no singleton class in the representative training split. The sixteen-image zeros for bridge and cargo are a subset-construction effect: those classes have 242 and 174 objects. Baggage-truck is rare in the full training representatives as well, with 6 objects. Cone is frequent in objects and narrow in cameras: 1,975 objects and one camera group. Worker and safety-vest have three camera groups.

The strongest co-occurrence pairs are aircraft with worker (3,428 images), safety-vest with worker (2,578), and aircraft with safety-vest (2,577). Aircraft co-occurs with connected-boarding-bridge on 196 images and with cargo-loading-equipment on 140.

Two untrained coverage manifests were written by round-robin over class names, taking the minimum unused SHA-256 train representative that contains the class. They do not use model scores. The 64-image list uses four rounds. The 128-image list uses eight rounds: 52 ground-operation images, 43 diploma images, 33 turnaround images, and 51 sequences. Baggage-truck appears on all 6 of its representative images. Ramp-loader appears on both of its images. These manifests were not trained.

## Hardware

Device: NVIDIA GeForce RTX 5070 Ti Laptop GPU. Protocol: three warmup updates, then one synchronized forward, backward, and optimizer step on four 640 px images. Eval latency is twenty forwards of one image. This profile is not a claim about the v0.3.0 timing.

| Measurement | Value |
|---|---:|
| Parameters | 822,407 |
| Peak allocated | 553,519,104 bytes |
| Peak reserved | 734,003,200 bytes |
| Forward | 10.944 ms |
| Backward | 32.329 ms |
| Optimizer | 1.871 ms |
| Eval | 6.911 ms |
| Throughput | 88.606 images/s |

The resume process that finished E0 from additional step 100, trained E1 for 1,000 updates, and wrote the oracle took 883.934 seconds. Git commit `76abe07a8237c307e18c754dea238d77bbb17bae`, worktree dirty.

## Tests

`tests/test_class_balance.py` covers uniform weights matching the unweighted objective, a no-object weight that does not change the foreground term, singleton bounds on the frozen manifest, absent-class weight 1, and a class-head step that does not move boxes. `tests/test_family.py` checks the 822,407-parameter default, the production detector’s three detection heads and segmentation head, and the untrained family. `tests/test_sixteen.py` and `tests/test_recipe.py` still pass. The core research modules (`test_airportvisionnet.py`, `test_airportvisionnet_v2.py`, `test_research_checkpoint.py`, `test_learning_controls.py`, `test_multiseed.py`) pass. Frontend vitest: 12 files, 41 tests.

## Decision

Class-balanced learning does not recover the three zero-AP classes and does not beat the matched-budget control inside the predeclared limits. Further weight search on these sixteen images is stopped. The measured failure is a train-time mask that withholds gradients from the class inference later selects. A larger model is not justified by this failure. The next data experiment, if one is run, should be the 128-image coverage manifest from random initialization, with the same Nano recipe, so the question is whether shared features learn to suppress foreign logits. A source-consistent decode remains a separate protocol change and was not adopted.

- Gate 2 qualification preserved: GO
- Baseline reproduction: GO
- Class imbalance: REJECTED
- Feature separability: GO
- Rare-class recovery: NO-GO
- Class-balanced learning: NO-GO
- Localization preserved: GO
- Provisional sixteen-image reference: FAIL
- Multi-seed validation: NOT RUN
- Official Gate 3: UNDEFINED
- Intermediate-scale training eligibility: GO
- Intermediate-scale training execution: NOT RUN
- Capacity scaling training: NOT RUN
- Airport context integration: NOT RUN
- Full dataset training: NOT RUN
- Generalization performance: NOT ESTABLISHED
- Production deployment: NO-GO
