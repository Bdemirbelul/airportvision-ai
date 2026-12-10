# Experiment B.10 — Center-Size Optimization Stability

`exp_upper` removes the size floor. Seeds 4101 and 4102 then pass the one-image cone gate, and seed 4103 still fails: after the smallest cone's width recovers, its center offset jumps. This experiment reproduces that run, measures the jump, and tests two isolated changes. Neither change passes seeds 4101, 4102, and 4103 together. Four-image training was not started.

## Decision

| Gate | Result |
| --- | --- |
| Seed 4103 reproduction | PASS. Maximum absolute dx gap versus the saved B.9 curve is 0.0. |
| Localization targets representable and finite | PASS. All four cone targets. |
| GIoU cap at the detached smooth-L1 magnitude | NO-GO. Seed 4103 passes. Seeds 4101 and 4102 fail. |
| GIoU stopped at the detection stem | NO-GO. All three seeds fail. |
| One-image stability across 4101, 4102, 4103 | FAIL. |
| Four-image macro AP50 and aircraft AP50 | NOT RUN. The cone gate was not cleared. |
| Assignment capacity | Unchanged. This experiment does not modify matching. B.9 remains 50/51. |
| Sixteen-image or full-dataset training | NO-GO. |
| `exp_upper` as the default size map | Remains experimental. |

The default loss is unchanged: GIoU is not capped, and it still trains the shared trunk. Both mechanisms exist as default-off flags so these runs can be repeated.

## Reproduction

Seed 4103, `size = exp(min(raw, 4))`, greedy assignment, AdamW at learning rate 0.001, weight decay 0.01, betas (0.9, 0.999), gradient clip 1.0, 160 steps, 320 px, no augmentation. The loss, matcher, evaluator, score threshold 0.05, and single slot are the B.9 configuration.

The four stride-8 targets are finite, inside the half-cell offset limit, and have log-size at most 4:

| Cone | dx | dy | width | height |
| ---: | ---: | ---: | ---: | ---: |
| 0 | -0.3125 | 0.2225 | 0.3125 | 1.11125 |
| 1 | -0.484375 | -0.194374 | 0.34375 | 1.38875 |
| 2 | -0.453125 | 0.166561 | 0.40625 | 1.55562 |
| 3 | 0.171875 | -0.166874 | 0.21875 | 0.88875 |

Cone 3 is the smallest. Its cell is stride 8, row 25, column 12. Losses match the saved run: step 0 is 21.0872, step 40 is 146.777, step 80 is 45.9248, and step 120 is 15.1493. The maximum pre-clip norm is 152.992. Every recorded gradient is finite. Assignment of this cell stays on that one cell for the whole run.

## Where the center moves

Eval-mode dx of cone 3, which is what the gate sees:

| Update | dx | dy | width | height | cell IoU | raw width | raw height |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | -0.49900 | -0.30603 | 0.03504 | 1.06071 | 0.00000 | -3.35120 | 0.05894 |
| 131 | -0.37798 | -0.08818 | 0.44614 | 0.98366 | 0.00000 | -0.80712 | -0.01648 |
| 133 | 0.03614 | -0.09463 | 0.63924 | 0.77723 | 0.31707 | -0.44748 | -0.25201 |
| 141 | 0.22308 | -0.19558 | 0.31878 | 0.84905 | 0.64753 | -1.14325 | -0.16364 |
| 142 | 0.33269 | -0.21151 | 0.31358 | 0.86283 | 0.23200 | -1.15970 | -0.14753 |
| 146 | 0.45345 | -0.17983 | 0.35715 | 0.80954 | 0.01079 | -1.02960 | -0.21128 |
| 160 | 0.32671 | -0.22198 | 0.26886 | 0.75901 | 0.20404 | -1.31356 | -0.27575 |

Width has already left the old floor by update 131. Raw width at the IoU collapse is -1.16, inside (-4, 4). The collapse from update 141 to 146 is a center displacement: dx goes from 0.223 to 0.453 while width stays near 0.32 and height stays near 0.83. The target dx is 0.171875.

The same weights do not produce that dx in train mode. Batch size is 1, so train-mode batch norm uses that image and eval mode uses the running statistics. Train-mode dx immediately before the optimizer step:

| Update | train dx | eval dx after the step |
| ---: | ---: | ---: |
| 131 | -0.37695 | -0.37798 |
| 132 | -0.27459 | -0.20322 |
| 133 | -0.03103 | 0.03614 |
| 134 | 0.20823 | 0.22926 |
| 135 | 0.30440 | 0.32663 |
| 136 | 0.38208 | 0.37698 |
| 140 | 0.16055 | 0.25735 |
| 141 | -0.08818 | 0.22308 |
| 142 | 0.04130 | 0.33269 |
| 143 | 0.36983 | 0.38430 |

At update 141 the loss is computed at train dx -0.088, and the eval readout of those same weights is dx 0.223. The optimizer then walks the train-mode offset by about 0.2 per step. The eval series from 0.223 to 0.453 is the later part of that walk, read through a different normalization.

The other three cones do not take this walk. At updates 141 and 146 their dx values stay near the targets: cone 0 is -0.268 and -0.322 against -0.3125, cone 1 is -0.491 and -0.493 against -0.484375, and cone 2 is -0.439 and -0.456 against -0.453125.

## Gradient contributions

The center logit is split into the part explained by the box-convolution weights and bias and the part explained by the stem features, using the previous step's activation. Across updates 131–146 the feature term is the large one. At the collapse step, update 142, the feature contribution to the two center channels is [0.26101, -0.06879] and the weight contribution is [0.03688, -0.03645]. The largest feature step in the window is update 143, [0.86693, -0.09396], against a weight step of [0.08651, -0.05563].

AdamW's update of the box bias on the two center channels stays between about 1e-5 and 2e-4. At update 142 it is [0.000200, -0.000224]. Momentum on that bias often points against the current bias gradient. A bias step of that size cannot move dx by tenths. Weight decay at learning rate 0.001 and coefficient 0.01 is negligible beside the feature step.

The clip does not release. In updates 120–150 the pre-clip norm stays between 17.70 and 54.96, so the clip scale stays between 0.0182 and 0.0565. The early peak of 152.992 is the same peak recorded in B.9. Opening the size floor did not remove it, and the center jump happens later, while the clip is still active.

Backbone L2 of each loss term, and the scalar loss after division by the positive count:

| Update | center L2 | size L2 | GIoU L2 | objectness L2 | class L2 | center | size | GIoU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 133 | 0.254 | 0.795 | 1.755 | 0.373 | 0.055 | 0.00703 | 0.03798 | 0.3573 |
| 134 | 0.065 | 0.701 | 3.255 | 0.438 | 0.064 | 0.00195 | 0.03740 | 0.3752 |
| 141 | 0.283 | 0.402 | 2.787 | 0.551 | 0.013 | 0.00934 | 0.01310 | 0.4477 |
| 142 | 0.141 | 0.360 | 3.825 | 0.427 | 0.013 | 0.00250 | 0.01169 | 0.3356 |
| 146 | 0.058 | 0.487 | 2.660 | 0.466 | 0.024 | 0.01001 | 0.02174 | 0.3914 |

GIoU is the largest trunk term through the jump. At update 134 its backbone norm is about 50 times the center term and about 7 times the objectness term. The scalar ratio is the same order: GIoU is about 0.3–0.5 while center plus size is about 0.01–0.08.

On this cell the center-versus-size backbone cosine stays between -0.241 and 0.323. That is too small to explain a 0.2 offset step. The center-versus-GIoU backbone cosine is -0.059 at update 133 and between 0.087 and 0.876 on the other updates from 131 to 146. Those two trunk gradients are aligned on this cell for most of the jump.

The cell's own GIoU derivative tells a sharper story. While the predicted box contains the target in the center coordinate, GIoU is flat in dx, so its raw-dx gradient is 0 at updates 133, 134, 135, 136, and 140. The center logit still moves, by 0.26 to 0.56 from the features. At update 142 the flat region has ended: the cell's GIoU gradient on raw dx is -1.690 and the full loss gradient on that channel is -0.439, so the loss asks for a smaller dx. Eval dx rises anyway, from 0.223 to 0.333, because the feature contribution is +0.261.

Smooth L1 on width and height has zero gradient on the raw center channels. The size loss does not directly step dx.

## Changes that the measurements do not support

Independent rescaling of the center loss and the size loss would multiply two terms whose backbone norms are already the small ones. Dividing the center loss by its detached value would make that small term larger. It would leave the GIoU trunk term, which is the term that moves the features.

Replacing `tanh` on the healthy interval would change every in-range offset. A linear tail past the present asymptote would also let a center leave the half-cell limit that the matcher assumes. The jump happens at dx 0.22 to 0.45, where `0.5 * (1 - tanh^2)` is still nonzero. The dead zone of `tanh` is not the step that breaks seed 4103.

Detaching only the center channels before GIoU would remove the direct head gradient. That gradient is already absent at several of the largest steps, and the feature path would remain.

Adam betas, bias momentum, and a different clip were not changed. The bias step and the clip scale were measured, and neither one releases or jumps at update 141.

## Candidate 1 — cap GIoU at the detached parameter loss

One change. When the summed GIoU is larger than the summed smooth-L1 parameter loss, GIoU is multiplied by `parameter / |GIoU|` with the scale detached. A smaller GIoU is unchanged. The gradient direction of GIoU stays, and its magnitude cannot exceed the parameter term. `exp_upper` stays on. The cap is `balance_giou` and defaults off. At the probe's update 134 the scale would have been about 0.10.

The unit test checks the algebra: an overlap of 2.0 against a parameter loss of 0.1 becomes 0.1, with gradient 0.05, and an overlap of 0.04 is unchanged with gradient 1.

Matched one-image runs, shared initialization for seed 4101 and fresh seeds 4102 and 4103:

| Seed | B.9 `exp_upper` | B.9 IoU | B.9 AP50 | Cap gate | Cap IoU | Cap AP50 | Classes | Boxes | Pre-clip peak | Nonfinite |
| ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 4101 | PASS | 0.852070 | 1.0 | FAIL | 0.664546 | 0.564356 | [8] | 4 | 800.960 | 0 |
| 4102 | PASS | 0.766101 | 1.0 | FAIL | 0.647346 | 0.752475 | [8] | 4 | 264.837 | 0 |
| 4103 | FAIL | 0.685367 | 0.752475 | PASS | 0.791325 | 1.0 | [8] | 4 | 152.992 | 0 |

Seed 4103 no longer decodes a second class, and its smallest cone does not repeat the 0.223-to-0.453 jump. Eval dx of cone 3 is 0.271 at update 141, 0.202 at update 146, and 0.219 at update 160, against target 0.171875. Final cell IoU of that cone is 0.640641. Mean positive-cell IoU is 0.791325. The other three cones finish at 0.823, 0.854, and 0.848.

The same cap drops the two seeds that previously passed. Seed 4101's smallest cone peaks at 0.723 at update 141 and finishes at 0.317. Seed 4102's cone 1 finishes at cell IoU 0.228. Both stay on class 8 with four boxes, so the failure is localization, and the pre-clip peak on seed 4101 rises from 366.125 to 800.960. Gradients stay finite. Four images were not trained.

## Candidate 2 — stop GIoU at the stem

The cap result says the trunk needs some of the overlap gradient: removing its magnitude on every path fixes 4103 and breaks 4101 and 4102. The probe says the jump itself is a feature step, while the box convolution contributes a few hundredths. The second candidate therefore leaves GIoU at full magnitude on the box convolution and stops it at the stem. The head evaluates the same box weights on detached features, and only the overlap term reads that tensor. Smooth L1, objectness, and classification still use the live features. The forward value of the loss is unchanged. A unit test checks that the localization scalar matches, the box-weight gradient matches, and the stride-8 trunk gradient changes.

This flag is `stop_giou_trunk`. It was run alone, with the cap off.

| Seed | Gate | Mean cell IoU | AP50 | Classes | Boxes | Pre-clip peak | Nonfinite | Smallest-cone final IoU |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 4101 | FAIL | 0.685161 | 1.0 | [8] | 4 | 695.615 | 0 | 0.733362 |
| 4102 | FAIL | 0.617458 | 0.752475 | [8] | 4 | 157.118 | 0 | 0.694666 |
| 4103 | FAIL | 0.356962 | 0.336634 | [8] | 4 | 150.028 | 0 | 0.000000 |

Seed 4101 still decodes only cones and scores AP50 1.0, and the mean cell IoU falls below 0.75 because cones 1 and 2 finish at 0.589 and 0.640. Seed 4102's cone 1 finishes at 0.202. Seed 4103's smallest cone sits on the negative tanh wall: dx is -0.500 at update 80 and -0.490 at update 146, and its cell IoU is 0 from update 40 through the end. Step 0 losses match the uncapped run (17.749, 16.114, 21.087), which confirms the forward loss is the same and only the gradient path changed. The seed 4101 pre-clip peak rises from 366.125 to 695.615. Four images were not trained.

## What the two runs say together

The feature path that throws cone 3 is the same path that tightens the boxes on seeds 4101 and 4102. Capping GIoU everywhere removes the throw and also removes the refinement. Stopping GIoU at the stem leaves the box head with an overlap gradient that is too small to refine the healthy seeds, and on seed 4103 the smallest cone never comes off the offset wall. A weaker cap would be a second hyperparameter on the mechanism that already failed the three-seed gate. It was not searched.

## Tests

`tests/test_size_parameterization.py` covers the cap algebra and the stopped-trunk graph. `tests/test_airportvisionnet.py` and `tests/test_learning_controls.py` were run again after the flags were added. The default call of `airportvision_loss` does not cap GIoU and does not read the stopped box.

## Preserved

The corrected evaluator, single-slot global matching, quarantine prior, original images, historical checkpoints, and the production runtime were left in place. `exp_clamp` remains the default size transform. No confidence threshold was lowered. No second slot, scorer change, 16-image run, or full-dataset run was started. The B.8 and B.9 records were not rewritten. The measurements for this experiment are in `docs/research/center-stability.json`.
