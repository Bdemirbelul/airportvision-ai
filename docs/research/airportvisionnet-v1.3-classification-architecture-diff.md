# AirportVisionNet v1.3 classification architecture diff

The historical detector is the joint head. The factorized head is opt-in and under the same parameter ceiling. Neither mode was trained in this phase.

## Shared path

Both modes consume the same fused P2–P5 maps. Both run a classification tower and a box tower as separate stacks. The box tower, distance convolution, offset convolution, and level-distance bias are identical. Pyramid strides stay 4, 8, 16, and 32. Large fused width stays 192.

```
fused features
    ├─ cls_tower: ConvNormAct 3×3, then ConvNormAct 3×3
    │     ├─ cls: Conv2d(width, classes, 3)     both modes
    │     └─ quality: Conv2d(width, 1, 1)       factorized only
    └─ box_tower: ConvNormAct 3×3, then ConvNormAct 3×3
          ├─ dist: Conv2d(width, 4*(reg_max+1), 3) + optional level bias
          └─ offset: Conv2d(width, 2, 3)
```

The quality convolution reads the classification tower, so its parameter gradient does not enter the box tower. Both losses still flow into the fused maps. That sharing is the only place a classification gradient and a regression gradient meet.

## What changed inside the classification tower

`ConvNormAct` gained `affine=True` as the default. Every existing block keeps a learned GroupNorm scale and shift. Only the second classification block sets `affine=False`, and only when `score_mode == "factorized"`.

| Component | Joint | Factorized |
| --- | --- | --- |
| First classification GroupNorm affine | 2 × width | 2 × width |
| Second classification GroupNorm affine | 2 × width | removed |
| Class 3×3 and its bias | unchanged shape | unchanged shape |
| Quality 1×1 and its bias | absent | width + 1 |
| Box tower, distance, offset, level bias | unchanged | unchanged |
| Backbone and neck | unchanged | unchanged |

Large arithmetic: drop `2 × 192 = 384`, add `192 + 1 = 193`, net `−191`.

| Profile | Joint parameters | Factorized parameters | Ceiling |
| --- | ---: | ---: | ---: |
| Large | 23,450,432 | 23,450,241 | 23,450,432 |

`build()` and `v11_config()` do not set `score_mode`, so they construct the joint detector at 23,450,432. `phase2_classification_plan` records the ceiling and refuses to run.

## Score and target

| | Joint | Factorized |
| --- | --- | --- |
| Positive semantic target | detached IoU | 1 |
| Negative semantic target | 0 | 0 |
| Quality target | none | detached IoU, positive cells only |
| Ignored cells | no classification term | no semantic term and no quality term |
| Empty image | Phase 1 negative budget, no positive term | same budget, quality term 0 |
| Training score | the loss never multiplies by a quality probability | same; the product is not a loss |
| Inference score | `s(c) = σ(z_c)` | `s(c) = σ(z_c) · clamp(σ(u), 1e-6, 1)^α` |
| `α` | unused | `quality_exponent`, default 1, must be ≥ 0; `α = 0` returns `σ(z_c)` |
| Ground truth at inference | not read | not read |

Negative selection is the Phase 1 function of the semantic quality-focal values. Because negative targets stay 0, a map with no positives selects the same counts in both modes. The joint reduction is unchanged: positives divided by positive mass, negatives divided by the selected count, localization terms divided by `max(N_positives, 1)`. In factorized mode the quality mean is added inside the classification term before `λ_cls`.

## Initialization

| Tensor | Joint | Factorized |
| --- | --- | --- |
| `heads.cls.weight` | `N(0, 1e-4)` | same |
| `heads.cls.bias` | `log(prior / (1 − prior))`, prior 0.01 | same |
| `heads.quality.weight` | absent | `N(0, 1e-4)` |
| `heads.quality.bias` | absent | 0, so `σ(u)` starts at 0.5 |
| Distance bias peak | one bin at 6.0 | same |

A fresh factorized score with `α = 1` starts near `0.01 × 0.5 = 0.005`.

## Weight transfer

`load_research_weights` is strict. A joint state dict does not load into a factorized module: the second classification norm is unexpected, and `heads.quality.weight` and `heads.quality.bias` are missing. The loader was not loosened, and no checkpoint file was rewritten.

`describe_factorized_transfer` classifies keys and does not copy them:

| Set | Contents | Meaning |
| --- | --- | --- |
| Copied, by shape | Every name present on both sides with the same shape, including `heads.cls.weight` and `heads.cls.bias` | A later, explicit copy could carry these. This function does not perform it. |
| Checkpoint only | `heads.cls_tower.1.norm.weight`, `heads.cls_tower.1.norm.bias` | Dropped with the affine parameters. Left in the historical file. |
| Newly initialized | `heads.quality.weight`, `heads.quality.bias` | No historical value exists. |
| `loads_as_trained_factorized_detector` | false | A shape-matched copy would still be an uninitialized quality head on top of joint weights. |

Historical B1, v1.1 Large, and v1.2 Large files stay byte-identical. Their hashes are in the Phase 2 report.

## What was not added

No attention block. No extra 3×3. No new loss coefficient. No change to NMS, top-k, or the production YOLO path. No XL or XXL profile. No change to the default supervision strategy.
