# AirportVisionNet v0.2.3 — Box Geometry Recovery

Four-image detection is still blocked. Two controlled changes were trained on the v0.2.2 recipe. Neither reached macro AP50 0.90, and one of them lost the one-image gate. The adopted forward is the v0.2.1 decoder: attention-weighted centers, residual width and height, strides 8/16/32, 822,407 parameters. Checkpoint version remains `0.2.1`. Sixteen-image training was not started.

The v0.2.2 Gaussian attention target is unchanged and still optional (`attention_weight` defaults to 0). The published one-image and four-image checkpoints were not overwritten.

## Decision

| Gate | Result |
| --- | --- |
| Gate 1, local size readout, three seeds | **PASS.** AP50, precision, and recall are 1.0. Minimum IoU is 0.748, 0.772, and 0.628. Blank L1 is 0.064, 0.131, and 0.052. Spatial-mean centers move 86, 91, and 77 px. |
| Gate 2, local size readout, three seeds | **FAIL.** Macro AP50 is 0.442, 0.393, and 0.507. Precision is 0.55, 0.50, and 0.57. Recall is 0.53, 0.47, and 0.55. False positives are 22, 24, and 21. |
| Gate 1, stride-4 tokens, three seeds | **FAIL.** Seeds 4101 and 4103 pass. Seed 4102 is AP50 0.752, with one cone at IoU 0.180 and a center error of 1.32 px. Four-image training was not started. |
| Gate 2 with stride-4 | **Not run.** |
| Gate 3, sixteen images | **NO-GO.** |

## What the oracles say

The three v0.2.2 four-image checkpoints (Gaussian weight 1, sigma 0.02, residual size head) were scored with the assignment frozen. Substituting ground truth into those matched queries is an upper bound, not a model result. Records are in `airportvisionnet-v0.2.3-geometry-audit.json`.

| Substitution | Seed 4101 mean IoU / recall@0.50 / AP50 | 4102 | 4103 |
| --- | --- | --- | --- |
| Predicted boxes | 0.504 / 0.529 / 0.453 | 0.533 / 0.529 / 0.435 | 0.533 / 0.549 / 0.523 |
| Ground-truth width and height, predicted center | 0.543 / 0.549 / 0.452 | 0.558 / 0.588 / 0.529 | 0.558 / 0.588 / 0.545 |
| Ground-truth center, predicted width and height | 0.611 / 0.627 / 0.544 | 0.646 / 0.647 / 0.603 | 0.622 / 0.667 / 0.638 |
| Ground-truth class, predicted geometry | 0.504 / 0.529 / 0.436 | 0.533 / 0.529 / 0.368 | 0.533 / 0.549 / 0.524 |
| Ground-truth geometry, predicted class | 1.000 / 1.000 / 0.976 | 1.000 / 1.000 / 0.979 | 1.000 / 1.000 / 0.980 |

Matched queries have zero class mismatches. Forcing the ground-truth class does not raise detection AP. Forcing the full box on the same queries, and leaving every unmatched query untouched, raises confidence-ranked AP50 to 0.976–0.980. The unmatched false positives are a few points of AP, not the gate failure. The failure is that the matched boxes do not cover the objects.

A partition that uses those per-object oracles, rather than a pixel cutoff:

| Kind | 4101 | 4102 | 4103 | Rule |
| --- | ---: | ---: | ---: | --- |
| Correct, IoU ≥ 0.50 and class matches | 27 | 27 | 28 | |
| Width and height only | 1 | 3 | 2 | Ground-truth size reaches 0.50 and ground-truth center does not |
| Center only | 5 | 6 | 5 | Ground-truth center reaches 0.50 and ground-truth size does not |
| Either component | 0 | 0 | 1 | Each substitution alone reaches 0.50 |
| Combined | 18 | 15 | 15 | Neither substitution alone reaches 0.50 |
| Classification | 0 | 0 | 0 | IoU ≥ 0.50 with the wrong class |

On seed 4101 the 18 combined misses have median ground-truth width 2.88 px, median center error 3.36 px (2.64 times the short side), median width ratio 2.31, and median attention mass inside the ground-truth box of 0. The best query in the whole set, not only the assigned one, reaches mean IoU 0.171 on those objects. Assignment is not hiding a good box. The 27 correct objects have median width 10.3 px, median center error 0.60 px, median width ratio 0.94, and mean IoU 0.80.

Giving the model the true size barely moves the combined misses, because a 3 px center error is already outside a 3 px box. Giving it the true center leaves median IoU 0.32, because the predicted box is still about twice as wide as the object. Both errors have to move. No single oracle component recovers the gate. Full geometry does.

## Resolution

After the 320 px letterbox, the 51 supervised boxes are:

| Width | Count |
| --- | ---: |
| Narrower than 2 px | 6 |
| Narrower than 4 px | 17 |
| Narrower than 8 px | 36 |
| Narrower than 16 px | 39 |

The minimum width is 0.25 px and the minimum height is 0.50 px. The encoder computes stride 4 and does not give it to the decoder. Token centers start at stride 8, which is an 8 px cell. Thirty-six of the fifty-one objects are narrower than that cell. Fourteen objects are shorter than 8 px as well.

A stride-8 cell can still place a sub-cell center: the one-image cones are 2.5–3 px wide and the v0.2.2 model puts them within 0.3 px. The same grid does not, on these four images, put any query on the small objects. Attention standard deviation is 27–35 px on both the correct large objects and the missed small ones, so that standard deviation is not the object extent. Inside a correct box the attention mass is 0.27. Inside a combined-miss box it is 0.

The Gaussian target uses sigma 0.02, which is 6.4 px. A 3 px offset is half a sigma of that target, so the attention loss does not strongly punish the error that drops a 3 px object below IoU 0.50. Sigmoid size logits are not saturated: mean logit −1.69, fraction above 0.98 is 0, fraction below 0.02 is 0.08.

## Width and height do not track layout

On the v0.2.2 four-image seed-4101 checkpoint, mean absolute change in normalized width and height:

| Perturbation | Change | What a measured extent would do |
| --- | ---: | --- |
| Spatially reversed feature maps | 0.010 | a large change |
| Spatial mean of each map | 0.092 | collapse toward one size |
| Blank image | 0.063 | move |
| Horizontal flip | 0.076 | little change in size |
| 2× zoom about the center | median width ratio 1.51 | ratio near 2 |
| 1.5× horizontal stretch | width ratio 1.47, height ratio 1.30 | width near 1.5, height near 1 |
| 16 px horizontal roll | 0.069 | size stays, center moves |

Reversing the feature layout moves predicted size by about 3 px. A 2× zoom grows the median predicted width by 1.51×, not 2×. The head is weakly sensitive to the image and does not read object extent from the spatial arrangement. The one-image checkpoint that passes Gate 1 shows the same shuffle result, 0.011. Its four cone sizes are carried by the query residual. That is enough when four cones are the only targets. It does not produce a 3 px box for each small object in a mixed scene.

Objects at least 8 px wide are the exception. On the later local-size run their mean width ratio is 1.00–1.04 and their mean IoU is 0.78–0.83. The head can emit the right size when the object covers a token and the center is on it.

## Experiment: size from the attention pool

One change from the v0.2.2 recipe. Width and height are `sigmoid(box_head(attention-pooled values))`. The center stays the attention coordinate. The Gaussian target stays at weight 1 and sigma 0.02. Parameter count stays 822,407. Checkpoints from this run are tagged `0.2.3-local-size` and do not load into the restored decoder.

Gate 1 passed on all three seeds, with the visual checks above. One-image training took 33, 31, and 31 seconds.

Gate 2 did not:

| Seed | AP50 | Precision | Recall | TP | FP | FN | Boxes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 0.442 | 0.551 | 0.529 | 27 | 22 | 24 | 50 |
| 4102 | 0.393 | 0.500 | 0.471 | 24 | 24 | 27 | 49 |
| 4103 | 0.507 | 0.571 | 0.549 | 28 | 21 | 23 | 50 |

Per class, ground-truth counts unchanged (aircraft 22, tug 3, worker 12, safety-vest 10, cone 4):

| Class | 4101 AP50 | 4102 | 4103 |
| --- | ---: | ---: | ---: |
| aircraft | 0.192 | 0.175 | 0.215 |
| tug | 1.000 | 0.663 | 1.000 |
| worker | 0.442 | 0.590 | 0.654 |
| safety-vest | 0.578 | 0.281 | 0.666 |
| cone | 0.000 | 0.257 | 0.000 |

The v0.2.2 attention recipe was 0.453, 0.435, and 0.523. Local pooling did not improve it. Split by width on the new checkpoints:

| Seed | Objects narrower than 8 px | Of which IoU < 0.50 | Mean width ratio | Mean center px | Objects at least 8 px wide | Of which IoU < 0.50 | Mean width ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 36 | 21 | 3.88 | 3.99 | 15 | 1 | 1.04 |
| 4102 | 36 | 23 | 3.90 | 2.47 | 15 | 2 | 1.03 |
| 4103 | 36 | 21 | 3.40 | 1.95 | 15 | 1 | 1.00 |

Reading size from the stride-8 pool made the small-object widths worse (ratio about 3.5, against about 2.3 on the residual head) and left the large objects solved. Attention mass inside the narrow boxes is about 0.12. False positives fell from 26/32/24 to 22/24/21. That is not the gate.

Blank L1 stayed 0.11, 0.32, and 0.15. Spatial-mean center error stayed 68, 72, and 63 px. No untrained class was decoded. The threshold stayed 0.05.

## Experiment: stride-4 tokens

Phase C showed that 36 objects are narrower than the token grid, and the pool experiment showed that those tokens do not carry a usable width. The encoder already computes stride 4. The second trial added those tokens and nothing else: residual size head, same Gaussian, same center readout.

The bank grows by one 1×1 projection and one scale embedding. Parameter count is 826,759, which is 4,352 more than 822,407. At 320 px the token count goes from 2,100 to 8,500. One-image step-0 attention loss rose from about 7.65 to 9.10, which is \(\log\) of the larger token count.

| Seed | AP50 | Precision | Recall | Minimum IoU | Center px | Matched attention entropy | Blank L1 | Spatial-mean center px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4101 | 1.000 | 1.000 | 1.000 | 0.740 | 0.220 | 0.24 range on the passing seeds | 0.094 | 90.2 |
| 4102 | 0.752 | 0.750 | 0.750 | 0.180 | 0.482 | 0.407 | 0.173 | 93.6 |
| 4103 | 1.000 | 1.000 | 1.000 | 0.871 | 0.198 | | 0.064 | 90.4 |

Seed 4102 decodes four cones and misses one: center error 1.32 px, size L1 0.0006, IoU 0.180. The v0.2.2 recipe passed this seed with minimum IoU 0.760 and matched entropy about 0.24. The extra tokens raised the entropy of the failed seed to 0.41 and cost the gate. Four-image training was stopped there. The stride-4 checkpoints are version `0.2.3` and do not load into the restored three-scale decoder.

## What was not combined

Local size and stride-4 were not stacked. Each failed its own gate, and the rule is to combine only changes that pass alone. The score threshold and the class-wise NMS at 0.5 were not changed. No new images were added. Quarantine boxes remain ambiguous ground-support equipment and were not trained as negatives or as the tug class. The frozen test split was not read.

## Adopted code

The decoder in the tree is the v0.2.1 forward. Version string `0.2.1`. Parameter count 822,407. Stride-4 stays on the encoder and stays out of the attention bank. Width and height stay on the query residual. The Gaussian attention loss remains available for the one-image recipe that passed in v0.2.2.

Tests cover the oracle partition, the cell-center coordinate formula, the refusal to tokenize stride 4, the Gaussian target, finite gradients, and checkpoint refusal of `0.2.0`. The model suites that were run, all passing: `test_airportvisionnet_v2.py`, `test_airportvisionnet.py`, `test_learning_controls.py`, `test_trunk_gradients.py`, and `test_size_parameterization.py`.

## What the model is learning

On objects that cover at least one stride-8 cell, the four-image model learns center, width, height, and class from the image. Width ratios sit near 1, centers are about a pixel, class mismatches on matched queries are zero, a blank image and a spatial mean both move the boxes, and the query table stays diverse.

On the 36 objects narrower than that cell, it does not. No query overlaps them at IoU 0.50. Their predicted boxes are several times too wide, the attention mass inside the box is near zero, and a center error of a few pixels is larger than the object. The one-image cone result shows that a 3 px object can be learned when it is the only target. It is not learned as one object among large aircraft on these four images.

That is not a post-processing gap. Replacing the matched boxes with ground truth, and keeping every other prediction, is an AP50 of 0.98. The operating threshold is not what hides the small objects.

## Next engineering action

Keep the v0.2.1 decoder and the v0.2.2 one-image attention recipe. Do not add stride-4 tokens back, and do not read width from the stride-8 pool. Do not start a sixteen-image run.

The measured blocker is the 36 supervised boxes narrower than 8 px. Full geometry on the matched queries is worth about 0.98 AP50, and neither the center alone nor the size alone is worth more than about 0.64. The next experiment stays on these four images and has to move both errors on those small boxes without raising the token count that just cost seed 4102.
