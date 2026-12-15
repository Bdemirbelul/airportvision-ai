# AirportVisionNet v1.3 — Phase 2 classification reconstruction

Training stayed locked. No optimizer step ran. No checkpoint was written or replaced. Production YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence were not modified. This phase does not report a new AP50. The factorized head is a candidate architecture. It is not a measured accuracy gain.

## Decisions

| Decision | Result |
| --- | --- |
| Engineering correctness | GO |
| Phase 3 development | GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |

Phase 3 may continue the architecture. It may not train. This phase does not authorize a consolidated training campaign.

## Starting point

The classification path, read from the current modules, is:

1. The backbone and neck produce four fused maps, P2–P5, strides 4, 8, 16, and 32. Large uses 192 fused channels.
2. Those fused maps are the only tensors shared by classification and regression.
3. `DetectionHeads` then runs two separate towers. Each tower is two `ConvNormAct` 3×3 blocks (`conv` without bias, `GroupNorm`, `SiLU`). `cls_tower` feeds the class convolution. `box_tower` feeds the distance and offset convolutions.
4. The class convolution is `Conv2d(width, num_classes, 3, bias=True)`. The historical score is `sigmoid` of that logit.
5. On a positive cell the joint target is the IoU of the decoded box, detached. On a selected negative the target is 0. Quality focal loss is `|t − σ(z)|^2 · BCEWithLogits(z, t)`.
6. Decode has no confidence floor, keeps 300 candidates per class and 300 detections, and applies class-wise NMS at IoU 0.5. `authoritative_score` is the sigmoid. It does not read ground truth.

What that path does and does not do:

| Question | Finding |
| --- | --- |
| Do classification and regression share intermediate features? | They share the fused pyramid maps. They do not share tower weights. |
| Can those shared maps carry conflicting gradients? | Yes, in principle, because both losses differentiate through the same fused tensor. The probe below does not establish that this conflict caused the AP50 gap. |
| How do classification features differ across levels? | The tower weights are shared. Levels differ by resolution, by the stride used at decode, and by the assignment. There is no per-level classification bias. The 528 level biases belong to the distance head. |
| How are logits initialized? | Class weights `N(0, 1e-4)`. Class bias `log(0.01 / 0.99) ≈ −4.595`. A fresh forward sits at probability 0.01. |
| How does localization quality enter supervision? | In the joint head it is the classification target itself. There is no second quality output. |
| Are semantic correctness and localization quality entangled? | In the joint head, yes. A correct class with a poor box is trained toward a low score, and a high score is not separately a statement about class identity. |
| Does score construction differ between training and inference? | The joint score is the sigmoid in both places. The target during training is detached IoU, which inference never sees. |
| Can scores saturate? | A logit whose absolute value exceeds about 8 saturates the sigmoid. Fresh and historical probes on a 64 canvas had a saturated fraction of 0. Saved detections still reach scores above 0.90, so saturation remains possible on real images. |
| Does the classification tower see local spatial context? | Yes. Two 3×3 blocks mix a local neighborhood before the class convolution. That is the spatial path that already exists. Phase 2 does not add another convolution or an attention block on top of it. |

## What was preserved

Every Phase 1 supervision mode still runs, and the joint head is still the default:

| Strategy | Status |
| --- | --- |
| `quality_focal` | Default of `build()` and `v11_config()`. Unchanged reduction. |
| `balanced`, `focal_background`, `hard_negative` | Historical alternatives. Unchanged. |
| `hard_negative_per_class` | Campaign B1 and the v1.2 recovery. Unchanged. |
| `positive_relative` | Opt-in. `k_c = min(A_c, r · max(P_c, 1))`, one budget per image. |
| `class_balanced_hard_negative` | Opt-in. Every class uses `P* = max P_c`. |

`r` remains `hard_negative_ratio` 3. `LEARNING_MODES["v1.3"]` stays `positive_relative` on the joint reference frame. It does not switch the model to the factorized head. `phase2_classification_plan` raises if `winning_supervision_mode` is set. No mode is selected as the winner. None of them has a measured AP50 from this phase.

Documented limitations of the newer budgets, unchanged by the new head:

- `positive_relative` gives an absent class only `r` negatives. That under-covers a large background, and it still supervises a class that is not in the image.
- `class_balanced_hard_negative` copies the busiest class budget onto every class, including absent classes. A rare class can be drowned on an aircraft-heavy image.
- `hard_negative_per_class` repeats `r` on every pyramid level, including empty levels. An empty four-level image therefore draws `4 · classes · r` negatives. That is the historical B1 behavior and is left in place.

The factorized head uses the same negative masks. With no positives, the selected negative counts match the joint head, because the negative target stays 0.

## Factorized candidate

`score_mode` is `"joint"` unless a caller sets `"factorized"`. `quality_exponent` defaults to 1 and must be finite and at least 0. The exponent is score composition. It is not a loss weight and it was not tuned.

Hypothesis, not a result: a single logit trained to detached IoU cannot say separately whether the object is present, whether the class is correct, and whether the box is accurate. The candidate splits those two targets. It does not add a third tower. The existing two 3×3 classification blocks already mix local space, so no attention block and no extra 3×3 were added.

On a positive cell:

```
t_semantic = 1
t_quality  = IoU(decoded box, ground-truth box).detach()
L_semantic = |t_semantic − σ(z)|^2 · BCEWithLogits(z, t_semantic)
L_quality  = BCEWithLogits(u, t_quality)
```

Negatives keep `t_semantic = 0` and the Phase 1 mask. They receive no quality loss. Ignored cells receive neither. An empty image has quality term 0 and uses the Phase 1 empty-image negative budget.

The quality term is `sum(L_quality) / N_positives`, using the unweighted positive count, and it is added inside `L_cls`. `λ_cls` already multiplies that sum. There is no extra coefficient and no focal modulator on quality. The IoU target is detached, so the quality loss does not send a gradient into the box.

Inference, only when `quality_logits` are present:

```
p(c) = σ(z_c)
q    = clamp(σ(u), 1e-6, 1)
s(c) = p(c) · q^α          if α > 0
s(c) = p(c)                if α = 0
```

`u` is one logit per location, shared by classes. A cell is positive for at most one class. Ground-truth IoU is not an input of `composed_detection_score` or of `decode_detections`. `authoritative_score` remains the sigmoid for historical callers.

Initialization of the quality convolution is `N(0, 1e-4)` weights and zero bias, so `σ(u)` starts at 0.5. With the class prior 0.01 and `α = 1`, the composed score starts near 0.005.

Limitations of this candidate:

- Quality is not trained on background. A high semantic false positive is not pulled down by `q` unless `q` happens to be low.
- Quality is class-agnostic. It cannot express a class-specific localization failure.
- The product is the score that NMS ranks. Training never applies that product as a loss, which avoids the v0.5.1 failure mode in which a class logit already trained to IoU was multiplied by a second IoU score.
- No validation image was rescored with this head. AP50 is unchanged.

## Parameter allocation

| Module | Joint Large | Factorized Large |
| --- | ---: | ---: |
| Full detector | 23,450,432 | 23,450,241 |
| Second classification GroupNorm affine | 384 (`2 × 192`) | 0 |
| Quality `Conv2d(192, 1, kernel 1)` | 0 | 193 (`192 + 1`) |
| Net versus the joint detector | 0 | −191 |

The class 3×3, the box tower, the distance head, the offset head, the 528 level biases, the backbone, and the neck are unchanged. The first classification `GroupNorm` stays affine in both modes. The budget ceiling remains 23,450,432. The factorized Large module is under that ceiling. No new profile was added.

## Checkpoint compatibility

`load_research_weights` stays strict.

| Tensor | Joint checkpoint | Factorized module |
| --- | --- | --- |
| Backbone, neck, box tower, `heads.cls.weight`, `heads.cls.bias`, distance, offset, level bias | Present, shapes match | Copyable by shape. A strict load still fails because other keys differ. |
| `heads.cls_tower.1.norm.weight`, `heads.cls_tower.1.norm.bias` | Present | Absent. These 384 values are not loaded. |
| `heads.quality.weight`, `heads.quality.bias` | Absent | Newly initialized. |

`describe_factorized_transfer` reports that split and sets `loads_as_trained_factorized_detector` to false. It does not copy weights and does not write a file. A joint checkpoint loaded into a factorized module raises `ValueError`. The historical files were not rewritten.

Re-read hashes, unchanged:

| File | SHA-256 |
| --- | --- |
| `campaign-b1-base/update-2000.pt` | `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a` |
| `v11-large-reference/update-8000.pt` | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` |
| `v12-large-b1-learning-recovery/update-2000.pt` | `8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81` |

`promote_to_production` still raises. `analysis_jobs.py` still builds the production detector with `build_yolo_detector` and does not reference `score_mode`.

## Gradient probe

`shared_feature_alignment` runs one synthetic forward, then compares the gradient of the total loss with localization weights zeroed against the gradient of the total loss with the classification weight zeroed. The compared tensors are the four fused maps. Cosine is omitted when either gradient is missing or the product of the norms is below `1e-8`. `optimizer_step` is false. The recorded conclusion on every row is `not established from this probe`.

| Probe | Parameters | Defined levels | Mean cosine | Class probability mean | Saturated fraction `\|z\| > 8` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random toy, joint, canvas 64 | 54,468 | 0 of 4 | undefined | 0.010001 | 0 |
| Random toy, factorized, canvas 64 | 54,453 | 1 of 4 | 0.014669 | 0.010002 | 0 |
| Random Large, joint, canvas 64 | 23,450,432 | 0 of 4 | undefined | 0.010001 | 0 |
| `update-8000.pt`, joint, canvas 64 | 23,450,432 | 3 of 4 | 0.161846 | 0.045830 | 0 |

Per-level cosine on the historical checkpoint: undefined, 0.288713, 0.119601, 0.077222. The defined values are positive. They are alignment on this synthetic image, not opposition. The image is 64 pixels on a side, which is not the training canvas. This probe does not identify gradient interference as the cause of the AP50 gap.

Class bias on the fresh models matches `log(0.01/0.99)` to numerical noise. On `update-8000.pt` the class-bias mean is −4.589771, which is 0.005349 above the prior logit. The bias barely moved. On this same synthetic canvas the class-probability mean is 0.045830 and the median is 0.037393, so the elevation above the prior is in the convolutional weights, not in the bias. Quality logits on the fresh factorized toy have mean about 0 and probability about 0.5, with no saturated cells.

## Score-ranking audit

The audit reads the saved post-NMS prediction files. It does not rescore images and it does not write those files. Its one-to-one AP50 matches the published protocol numbers on all three caches:

| Campaign | Audit AP50 | Published AP50 |
| --- | ---: | ---: |
| B1 source space | 0.045923793407148646 | 0.045924 |
| v1.1 Large update 8000 | 0.019735836292842947 | 0.019736 |
| v1.2 Large recovery update 2000 | 0.023082340150016784 | 0.023082 |

That agreement is a check of this matcher against the locked scores. It is not a new evaluation.

Labels on a decoded box are mutually exclusive. A greedy match at IoU 0.50 is a true positive. An unmatched box whose best same-class IoU is at least 0.50 is a duplicate. An unmatched box whose best other-class IoU is at least 0.50 is a wrong class. An unmatched box whose best same-class IoU is in `[0.10, 0.50)` is poor localization. The remainder, excluding ignore-center boxes, is background.

| Campaign | True positive | Duplicate | Wrong class | Poor localization | Background |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 4,859 | 3,093 | 103,101 | 117,349 | 5,780,154 |
| v1.1 Large | 4,384 | 2,880 | 96,508 | 102,077 | 4,464,245 |
| v1.2 recovery | 4,319 | 2,865 | 93,077 | 105,495 | 4,591,148 |

Background is the bulk of the decoded set. Duplicates are a few thousand boxes. Wrong-class and poorly localized boxes are each on the order of 10^5, and their score medians sit well above the background median on the Large cache (wrong-class 0.357, poor localization 0.415, background 0.208, true positive 0.702).

| Campaign | Score vs best same-class IoU, Pearson | Precision at recall 0.10 | Precision at recall 0.50 | FP/image at 0.50 | Recall at 1 FP/image | Recall at 100 FP/image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B1 | 0.140913 | 0.478149 | 0.002778 | 16.080 | 0.117267 | 0.317644 |
| v1.1 Large | 0.154592 | 0.046558 | 0.002672 | 479.302 | 0.005110 | 0.285772 |
| v1.2 recovery | 0.120981 | 0.058945 | 0.001893 | 51.588 | 0.003497 | 0.252421 |

The correlation between confidence and localization overlap is weak on every cache. That is consistent with the entanglement hypothesis. It does not show that the factorized head would raise AP50.

Aircraft, the class with the most headroom inside the saved pool:

| Campaign | Aircraft AP50 | Aircraft max recall of saved boxes | Aircraft oracle AP50 on those boxes | Aircraft FP score median |
| --- | ---: | ---: | ---: | ---: |
| B1 | 0.332119 | 0.807631 | 0.704717 | 0.112863 |
| v1.1 Large | 0.142268 | 0.761847 | 0.659755 | 0.482202 |
| v1.2 recovery | 0.133102 | 0.751004 | 0.652331 | 0.161517 |

Small-object true positives are scored lower than large-object true positives on every cache. On B1 the small true-positive median is 0.141 and the large true-positive median is 0.390. On v1.1 Large those medians are 0.445 and 0.770. Size changes the score level. It does not create a separate error type in this audit.

### Oracle, labelled as analysis

The oracle re-runs the greedy match using best same-class IoU as the score, then computes 101-point AP. `oracle_is_detector_ap50` is false. `uses_ground_truth_for_inference` is false. `oracle_uses_ground_truth` is true. These numbers are not detector performance.

| Campaign | Oracle AP50 on post-NMS boxes |
| --- | ---: |
| B1 | 0.556221 |
| v1.1 Large | 0.488797 |
| v1.2 recovery | 0.477456 |

B1's surviving boxes, reordered with ground-truth overlap, clear 0.50 on this audit. The v1.1 Large and v1.2 recovery pools do not. Perfect ranking of the boxes that already survived top-k and NMS is not enough for those two Large caches to reach the research objective.

The oracle cannot restore a box the decoder dropped. Canvas-frame stage recall, which is not the primary AP:

| Campaign | Overall pre-topk | Post-topk | Post-NMS |
| --- | ---: | ---: | ---: |
| B1 | 0.897660 | 0.747041 | 0.654519 |
| v1.1 Large | 0.886633 | 0.691635 | 0.590371 |
| v1.2 recovery | file absent | file absent | file absent |

Even the pre-topk pool misses objects. Cone post-NMS recall stays 0.256 on B1 and 0.377 on v1.1 Large, and cone oracle AP50 on the saved boxes is 0.246, 0.326, and 0.375. Ranking cannot invent the missing cone boxes.

Box-level AUPRC in the JSON treats a box with best IoU ≥ 0.50 as a positive box. Its recall denominator is the count of such boxes. It is not one-to-one AP50.

## Tests

`tests/test_airportvisionnet_v13_phase2.py`: 16 passed. They cover the historical head tensors, strict loading of `update-8000.pt` into the joint Large module and refusal on the factorized module, factorized map shapes, the 23,450,432 ceiling and the 384/193 split, quality gradients staying out of the box tower, score composition including exponent 0, detached quality targets, the semantic positive target, ignore cells, all Phase 1 budgets, empty images, rare classes, bf16 forward with fp32 backward, finite values at extreme logits, resolutions 640, 800, and 960, decoder equality across two eval forwards, no ground-truth parameter on decode, the synthetic category split, checkpoint hashes, the locked Phase 2 plan, `TrainingNotAuthorized` from `main` without the flag, and production isolation.

Regression after these edits: `test_airportvisionnet_v13_supervision.py`, `test_airportvisionnet_v12.py`, `test_airportvisionnet_v1_learning.py`, and `test_airportvisionnet_v12_large_recovery.py` — 48 passed. No optimizer update was taken in any of these runs.

## Remaining weaknesses

- The joint score is still the only score that has been trained, and it remains far below AP50 0.50.
- The factorized head has no empirical AP. Its quality logit is untrained on background.
- Negative coverage is still the Phase 1 tradeoff. No budget has been shown to be better.
- Shared fused features can carry both gradients. The measured cosines do not establish interference, and they were taken on a 64 canvas.
- Post-NMS pools for both Large checkpoints lack the oracle headroom to reach 0.50. Closing that gap requires boxes the current decoder did not keep, or a different ranking of a richer pool. This phase did not change the decoder.
- Class bias on the historical Large checkpoint barely left the 0.01 prior, while aircraft false-positive scores on the real cache sit near 0.48. The score shift is not a bias-initialization leftover on that checkpoint.
- Equipment classes with a handful of training boxes remain capped by the dataset. That cap is independent of this head.
