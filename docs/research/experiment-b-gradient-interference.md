# Experiment B.11 — Shared Backbone Gradient Interference

B.10 showed that seed 4103's smallest cone moves because the shared features move, and that the GIoU trunk gradient is much larger than the center gradient. This experiment separates that magnitude imbalance from a directional conflict, between tasks and between cones, and tests the two corrections that follow from those two hypotheses. Neither correction passes seeds 4101, 4102, and 4103 together. The baseline is unchanged.

## Decision

| Gate | Result |
| --- | --- |
| Replay of the `exp_upper` cone runs | PASS. Losses at steps 0, 40, 80, and 120 match B.9 on all three seeds. |
| Magnitude imbalance on the shared trunk | Present. Median GIoU-to-center norm ratio is 28.998, 61.973, and 26.058. |
| Directional conflict between cones | Absent at the failure. Cross-object median cosine is about 0.01. |
| Per-task trunk normalization | FAIL. Seed 4102 passes. Seeds 4101 and 4103 fail. |
| Conflict projection on the trunk | FAIL. Seed 4102 passes. Seeds 4101 and 4103 fail. |
| One-image stability across 4101, 4102, 4103 | FAIL. |
| Four-image detection | NOT RUN. Neither candidate cleared the one-image gate. |
| Assignment capacity | Unchanged. Matching was not modified. B.9 remains 50/51. |
| Sixteen-image or full-dataset training | NO-GO. |
| Default architecture and default loss | Preserved. `task_grad` stays `"none"`. `exp_upper` stays experimental. |

## What was measured

The replay is the B.9 `exp_upper` recipe: AdamW at learning rate 0.001, weight decay 0.01, betas (0.9, 0.999), clip 1.0, 160 steps, 320 px, greedy assignment, batch size 1. Seed 4101 uses the shared initialization. Seeds 4102 and 4103 are fresh seeds. Step-0 losses are 17.749, 16.1142, and 21.0872.

Gradients are taken with respect to the shared trunk: the backbone, the feature pyramid, and the detection stem. Those three groups are 340,336 + 43,520 + 27,840 = 411,696 of the 414,138 parameters. The box, objectness, and class convolutions are 396 + 99 + 1,782 parameters and are not part of this gradient. A per-object term is that cone's own reduced GIoU, smooth-L1 center, smooth-L1 size, or positive objectness. Task gradients are the sums of those cones, plus the negative-objectness and classification terms for the task totals.

## Per-object attribution

At update 142, the step that drops cone 3 from cell IoU 0.648 to 0.232 in the saved eval curve, the trunk norms are:

| Task | Trunk L2 |
| --- | ---: |
| GIoU | 17.417 |
| Center | 0.645 |
| Size | 1.752 |
| Objectness | 1.349 |
| Classification | 0.027 |

The GIoU-to-center ratio there is 27.0. Across every measured step the median ratio is 28.998 on seed 4101, 61.973 on seed 4102, and 26.058 on seed 4103. The maxima are 169.0, 578.5, and 75.1.

Cone 3 supplies most of that GIoU gradient itself. At update 142 its GIoU trunk norm is 17.637, against 3.203, 5.927, and 5.164 for cones 0, 1, and 2. Its own center norm is 0.639. The cosine between its GIoU gradient and its center gradient is +0.969. The loss terms that move this cone are aligned. Projection would leave both of them in place.

The same pattern holds through the jump:

| Update | Train dx | Train IoU | Cone 3 GIoU L2 | Cone 3 center L2 | Cosine | GIoU / center |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131 | -0.377 | 0.000 | 3.425 | 1.081 | +0.671 | 8.83 |
| 134 | 0.208 | 0.272 | 3.827 | 0.277 | +0.749 | 35.94 |
| 141 | -0.088 | 0.000 | 10.136 | 1.359 | +0.919 | 9.17 |
| 142 | 0.041 | 0.256 | 17.637 | 0.639 | +0.969 | 27.02 |
| 146 | 0.450 | 0.088 | 3.572 | 0.271 | +0.510 | 39.45 |

These dx values are the train-mode values that the loss sees. Eval-mode dx at updates 141 and 146 remains the B.10 pair, 0.223 and 0.453. The other three cones stay near their targets while cone 3 moves, and their GIoU gradients are several times smaller than cone 3's at update 142.

Cross-object direction is not the driver. The cosine between one cone's GIoU gradient and another cone's center gradient has median +0.003, +0.018, and +0.013 on the three seeds. The 10th percentile is -0.180, -0.161, and -0.149. A same-object GIoU-versus-center cosine has median +0.399, +0.414, and +0.309.

Among the three localization tasks, the trunk cosine has median +0.280, +0.370, and +0.225. The 10th percentile is -0.144, +0.010, and -0.153. Pairs more negative than -0.2 occur 17, 0, and 12 times. At updates 141 and 142 the GIoU-versus-center task cosine is +0.727 and +0.914.

Steps where one cone's IoU rises by more than 0.05 while another falls by more than 0.05 are uncommon. The largest count is 11 steps, seed 4102, cone 2 rising while cone 3 falls, out of 159 transitions. Cone 3's collapse is not a trade against a simultaneous gain in the other cones.

Final baseline cell IoU, from the same replay:

| Seed | Cone 0 | Cone 1 | Cone 2 | Cone 3 | Gate in B.9 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4101 | 0.768 | 0.876 | 0.900 | 0.864 | PASS, mean 0.852, AP50 1 |
| 4102 | 0.807 | 0.833 | 0.797 | 0.627 | PASS, mean 0.766, AP50 1 |
| 4103 | 0.822 | 0.881 | 0.835 | 0.204 | FAIL, mean 0.685, AP50 0.752, classes [8, 16] |

Every final raw size on this replay is inside (-4, 4). Channels do visit raw < -4 during training (58 curve rows on seed 4101, 61 on seed 4103, 0 on seed 4102), which is the same visit count B.9 recorded, and `exp_upper` still has a nonzero derivative there. No gradient was non-finite. The pre-clip peaks are 366.125, 525.316, and 152.992.

## Architectural diagnosis

The center offset and the box size are four channels of one 1×1 convolution on a shared stem. That stem reads a 32-channel fused map. The pyramid builds the fused map by a 1×1 lateral, a nearest upsample, an add, and a 3×3. The backbone is three stages with one residual block each, channels 32, 64, and 96, after a stem of 16 channels. Every convolution except the detection 1×1 heads is followed by batch norm and SiLU. There are 14 batch-norm layers, momentum 0.1, epsilon 1e-5. Objectness and class biases start at -4. The box bias starts at 0. The optimizer is AdamW as above.

Two properties of that design matter, and neither one is the sign conflict the jump would need.

Batch size is 1, so each train step normalizes by that image's own mean and variance, while the gate reads the running statistics. B.10 already measured the resulting dx gap. Changing batch norm would be a third mechanism. It was not introduced.

The shared box convolution does couple center and size. On the trunk, their cosine at the jump is -0.202 at update 134 and +0.001 at update 142. The dominant pair is GIoU with center, and that pair is aligned. A separate center convolution would change the head the mission keeps. It was not added.

The initialization is the ordinary convolutional initialization plus the two negative biases. No task has its own backbone, and no task scale is learned. The missing piece in the update is not a second initialization. It is that one scalar task, GIoU, contributes about an order of magnitude more trunk gradient than the center residual while pointing the same way.

## Corrections

Both corrections run after the ordinary backward and before the clip. They add the difference between a modified localization sum and the raw localization sum onto the trunk gradient. Objectness, classification, and the three detection heads keep the gradient the loss produced. The loss value is unchanged, so step 0 matches the baseline on every seed. The two modes are not combined.

### Normalization

For GIoU, center, and size, each trunk gradient is rescaled to the mean of the three nonzero norms:

\[
\bar n = \frac{1}{|T_+|}\sum_{t \in T_+} \|g_t\|_2, \qquad \tilde g_t = g_t \frac{\bar n}{\|g_t\|_2}.
\]

A zero task is left at zero. Directions are unchanged. A large task shrinks and a small task grows. The mean center scale over the 160 steps was 15.607, 51.758, and 19.995. The mean GIoU scale was 0.812, 0.541, and 0.512.

| Seed | Gate | Mean cell IoU | AP50 | Classes | Boxes | Pre-clip peak | Final cone IoUs |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| 4101 | FAIL | 0.696161 | 0.690594 | [8] | 4 | 917.157 | 0.727, 0.865, 0.823, 0.370 |
| 4102 | PASS | 0.805547 | 1.0 | [8] | 4 | 229.216 | 0.853, 0.887, 0.880, 0.603 |
| 4103 | FAIL | 0.612523 | 0.564356 | [8] | 7 | 119.621 | 0.238, 0.841, 0.670, 0.701 |

Seed 4103's smallest cone finishes at cell IoU 0.701, with dx 0.200 against target 0.172. Cones 0 and 1 finish at dx -0.500, the tanh limit. The amplified center gradient drives healthy offsets into that wall. Seed 4101's pre-clip peak rises from 366.125 to 917.157. No gradient was non-finite, and no decoded class other than cone appears. Four images were not trained.

### Projection

PCGrad is applied to the same three trunk gradients, in the fixed order GIoU, center, size. If \(g_i \cdot g_j < 0\), the part of \(g_i\) along the original \(g_j\) is removed. A non-negative pair is unchanged. The order is not shuffled, so the three seeds differ only by initialization. Over 160 steps the number of opposing projections was 140, 156, and 289.

| Seed | Gate | Mean cell IoU | AP50 | Classes | Boxes | Pre-clip peak | Final cone IoUs |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- |
| 4101 | FAIL | 0.559579 | 0.422442 | [8] | 4 | 667.171 | 0.497, 0.662, 0.865, 0.214 |
| 4102 | PASS | 0.815741 | 1.0 | [8] | 4 | 525.316 | 0.854, 0.886, 0.775, 0.749 |
| 4103 | FAIL | 0.605005 | 0.336634 | [8, 16] | 6 | 152.992 | 0.428, 0.643, 0.869, 0.480 |

Seed 4103 still decodes class 16, and its mean cell IoU stays below 0.75. Removing the opposing part of the localization gradients does not stop the failure, which matches the measurement that the large pair is aligned. Seed 4101's pre-clip peak rises from 366.125 to 667.171. No gradient was non-finite. Four images were not trained.

## Tests

`tests/test_trunk_gradients.py` checks four facts. Equalizing `[3, 0]`, `[0, 1]`, and `[0, 0]` uses reference norm 2 and sums to `[2, 2]`. Projecting `[1, 0]` against `[-0.5, 0]` removes the opposing axis, and projecting `[1, 0]` against `[0.25, 0]` leaves the sum `[1.25, 0]`. On a real center-encoded head, both rewrites leave the box-convolution gradient unchanged, and normalization changes a backbone gradient. The default recipe still has `task_grad` equal to `"none"`.

## Preserved

The corrected evaluator, the center-offset head, single-slot matching, the quarantine prior, the original images, the historical checkpoints, and the production runtime were left in place. The confidence threshold is still 0.05. The cone gate is still four positive cells, decoded classes only compact class 8, at most eight boxes, AP50 at least 0.75, and mean positive-cell IoU at least 0.75. No 16-image run and no full-dataset run was started. The B.8, B.9, and B.10 records were not rewritten. Measurements for this experiment are in `docs/research/gradient-interference.json`.
