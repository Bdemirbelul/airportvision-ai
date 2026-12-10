# AirportVisionNet v1.0 — Mathematics

This note records the contracts that the code implements. The weights were not fit on airport images. Loss scales and assignment exponents are the written defaults, not the result of a search.

## Score

For class `c` at a cell, the only candidate score is

```text
s_c = sigmoid(z_c)
```

Training asks `s_c` to match a soft target. Inference reads `s_c`. Nothing else is multiplied in.

## Classification target

Let `b̂` be the decoded box and `b*` the assigned ground-truth box. The target at that cell is

```text
y_c = IoU(b̂, b*).detach()    if c is the assigned class
y_c = 0                       if the cell is a verified negative for class c
```

No target is written on ignored cells: padding, quarantine, unknown regions, and boxes whose class is outside the supervised mask. A positive cell is not a negative for its own class. Other supervised classes at that same cell have target 0, so one object does not license every class.

The IoU used as `y_c` is detached. The box loss still trains the geometry that produced `b̂`. The discrete choice of which cell is positive is also detached: assignment reads probabilities and overlaps under `detach` and returns integer indices.

## Quality focal loss

With `p = sigmoid(z)` and `γ = 2`,

```text
L_QFL(z, y) = |y - p|^γ * BCEWithLogits(z, y)
```

Positive and negative terms are averaged separately. If `N+` is the number of positive class-cells and `N-` is the number of verified negative class-cells,

```text
L_cls = mean_{positives} L_QFL + mean_{negatives} L_QFL
```

If `N+ = 0` and `N- > 0`, the loss is the negative mean. If both are zero, the classification term is a zero that is still multiplied into the class, distance, and offset logits, so a fully ignored batch has a defined backward. Focal modulation keeps an easy negative, where `p` is already near 0, from dominating the mean. The separate mean keeps the count of background cells from rescaling the positive term.

`background_strategy` selects one of four alternatives. They are not added together.

| Strategy | Positive term | Negative term | Negative set |
| --- | --- | --- | --- |
| `quality_focal` (default) | QFL against the detached IoU | QFL against 0 | every verified negative |
| `balanced` | plain BCE | the same plain BCE | every verified negative, as its own mean |
| `hard_negative` | QFL | QFL | the hardest `hard_negative_ratio * max(N+, 1)` cells |
| `focal_background` | plain BCE against the IoU | QFL against 0 | every verified negative |

The default remains quality focal loss. The other three are present for a later controlled comparison. A future trainer must pick one.

## Reference and distribution

A level of stride `s` has cell centers `((j + 1/2) s, (i + 1/2) s)`. The reference is

```text
r = cell_center + δ * s
δ = tanh(o) / 2
```

so each component of `δ` lies in `(-1/2, 1/2)`. From `r`, the four sides in bin units are

```text
d = ((r_x - x1) / s, (r_y - y1) / s, (x2 - r_x) / s, (y2 - r_y) / s)
```

The network predicts logits `u_k` over bins `k = 0 … K` with `K = reg_max = 32`, and

```text
d̂ = sum_{k=0}^{K} k * softmax(u)_k
```

The decoded box is `(r_x - d̂_l s, r_y - d̂_t s, r_x + d̂_r s, r_y + d̂_b s)`.

A target side is legal only when it lies in `[0, K]`. `distribution_focal` raises if a target falls outside that interval. Assignment never clamps a side into the interval; it refuses the cell, and if every cell is refused it records the object as unrepresentable.

On the largest stride, one side can be at most `32 * 32 = 1024` pixels from the reference. A box that still does not fit is reported, not silently shrunk.

The distribution focal loss on a legal target `t` uses the neighboring integers `ℓ = floor(t)` and `r = min(ℓ + 1, K)`:

```text
L_DFL = -((r_weight) log p_r + (ℓ_weight) log p_ℓ)
ℓ_weight = 1 - (t - ℓ),  r_weight = t - ℓ
```

When `t` is an integer, the upper weight is 0 and only bin `t` is supervised.

## Geometry loss and the auxiliary reference term

On positive cells the box loss is the generalized IoU between the decoded box and the ground-truth box, using the predicted distance and the predicted offset. The distance targets were measured from the assigned reference, which uses the assigned offset. Those two references agree when the predicted offset matches the assigned offset. The auxiliary term is that match:

```text
L_aux = mean |δ̂ - δ*|
```

averaged over the two offset components and the positive cells. It is not a quality logit and it is not multiplied into `s_c`.

## Total

```text
L = λ_cls L_cls + λ_IoU L_IoU + λ_DFL L_DFL + λ_aux L_aux
```

with `λ_cls = 1`, `λ_IoU = 2`, `λ_DFL = 0.5`, `λ_aux = 1`. `L_IoU`, `L_DFL`, and `L_aux` are means over positive cells. `L_DFL` is also averaged over the four sides. An image with no positive cell contributes only `L_cls`.

## Assignment score

For a candidate cell `i` and object `j`, when predictions are informative,

```text
A_ij = p_ij^α * IoU(b̂_i, b_j)^β
```

with `α = 1`, `β = 6`, and both factors detached. "Informative" means the best IoU among the geometric candidates is at least 0.1. Below that, including a randomly initialized network, the rank is

```text
1 / (1 + ||cell_center - object_center|| / stride)
```

Ordinary candidates are a scale-aware center sample of at most `candidate_budget` locations, not every cell of the feature map. A half-cell candidate is added only for an object that has no ordinary representable cell. The top 8 cells per object are eligible. Greedy selection gives a cell to the higher score. A rejected claim is a collision, and the losing object is offered its next free cell. If that object still has no cell, the report names the collision. Grid coordinates, expected bins, box construction, IoU, and this score are computed in FP32. A cast from FP16 or BF16 features keeps the gradient.

## Fusion

For maps `F_i` aligned to one resolution and unconstrained parameters `w_i`,

```text
F_out = sum_i softplus(w_i) F_i / (ε + sum_i softplus(w_i))
```

`softplus` keeps every weight positive. The level's projected features are then added, so a zero mix cannot erase them. This mix is not an attention average over coordinates and is not used as a box center.

## Masks

A cell is exactly one of:

| State | Classification target |
| --- | --- |
| Assigned foreground | detached IoU on that class, 0 on other supervised classes |
| Verified negative | 0 on every supervised class |
| Ignore, pad, unknown, or unselected object interior | no term |

Incomplete annotations stay in the third row. They are not written as zeros. A cell inside a supervised box is ignore unless it was selected as a positive, so an unassigned object is not turned into background.

Image-processing, optical-flow, tracking, and zone equations are in `airportvisionnet-v1.0-vision.md`. They are not terms in `L`.
