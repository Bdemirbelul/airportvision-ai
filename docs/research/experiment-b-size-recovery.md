# Experiment B.9 — Stable Box Size Parameterization

The historical size head is `exp(clamp(raw, -4, 4))`. Experiment B.8 showed a raw logit below -4 stays at `exp(-4)` because the clamp derivative is zero there. This experiment removes only that lower clamp.

## Mathematical analysis

Three maps were compared on the same raw logit. The center offset stays `tanh(raw) * 0.5`. The loss, matcher, and decoder still consume stride-unit width and height.

| raw | exp_clamp | grad | exp_upper | grad | softplus | grad | shifted softplus | grad |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -8 | 0.0183156 | 0 | 0.000335463 | 0.000335463 | 0.000335406 | 0.00033535 | 0.000576253 | 0.000576087 |
| -4.1 | 0.0183156 | 0 | 0.0165727 | 0.0165727 | 0.0164368 | 0.0163025 | 0.0280786 | 0.0276881 |
| -4 | 0.0183156 | 0.0183156 | 0.0183156 | 0.0183156 | 0.0181499 | 0.0179862 | 0.0309864 | 0.0305112 |
| -1.5204 | 0.218633 | 0.218633 | 0.218633 | 0.218633 | 0.19773 | 0.179409 | 0.318943 | 0.273083 |
| 0 | 1 | 1 | 1 | 1 | 0.693147 | 0.5 | 1 | 0.632121 |
| 2 | 7.38906 | 7.38906 | 7.38906 | 7.38906 | 2.12693 | 0.880797 | 2.61714 | 0.926989 |
| 4 | 54.5982 | 54.5982 | 54.5982 | 54.5982 | 4.01815 | 0.982014 | 4.55193 | 0.989453 |
| 4.5 | 54.5982 | 0 | 54.5982 | 0 | 4.51105 | 0.989013 | 5.04777 | 0.993576 |

On the closed interval [-4, 4] the maximum absolute difference between `exp_clamp` and `exp_upper` is 0.0. The same comparison against softplus is 50.580000105226425. Softplus at raw 0 is ln(2), so the untouched bias of 0 would no longer decode to one stride unit. A shifted softplus that restores that point still differs at the cone log-width near -1.52. That remaps every healthy box, which is a larger change than the dead zone.

A loss on log size would also change the gradient of boxes that are already inside the interval. The smooth-L1 example at raw -6 with target 0.22 is in the analysis record. `exp_clamp` has raw gradient 0. `exp_upper` has a nonzero gradient equal to the size residual times `exp(raw)`.

The upper clamp stays. A 320 px image cannot contain a stride-8 side above 40, and log(40) = 3.68888, which is below 4. A side above `exp(4)` stride units is still saturated; no selected 320 px target needs it. Float32 `exp_upper` first becomes non-positive at raw -104. Float16 does so at raw -18. Training is float32. The lower clamp is not reintroduced to protect float16, because any finite floor can trap a logit that steps past it.

The correction is `size = exp(min(raw, 4))`, named `exp_upper`. The default config remains `exp_clamp`, so the archived baseline still loads and trains as before. A checkpoint records `sizeTransform`. A missing field means the historical clamp. A bare weight tensor is refused. Initialization tensors for this comparison are loaded explicitly and are not trained heads.

## Implementation

- `decode_size` and `encode_size_logit` are the forward and inverse maps.
- The detection head reads `AirportVisionNetConfig.size_transform` for the width and height channels. Center offsets are unchanged.
- The head returns `box_logit` so a run can log the raw size channels. The loss and the decoder both read the transformed `box`.
- `load_detection_state` rejects a transform mismatch.
- The matcher still requires a side inside `[exp(-4), exp(4)]` before it assigns a cell. That algorithm was not changed. Every side it selects is inside the interval where the two exp maps agree, so the selected target stays representable.

## Derivative and round-trip tests

`backend/tests/test_size_parameterization.py` covers a side below `exp(-4)`, aircraft-scale and image-edge boxes, positive finite decoded sizes, encode/decode round trips, gradients at -4.1 and 4.5, float16 and CUDA autocast, loss agreement inside the interval, a zero size-channel gradient for the old clamp at raw -6, and checkpoint refusal.

## Matched training

Both transforms start from the same weights. Seed 4101 uses the shared cone initialization when it matches a fresh seed 4101 draw. Seeds 4102 and 4103 are fresh draws. The budget is 160 AdamW steps, learning rate 0.001, weight decay 0.01, clip 1.0, 320 px, no augmentation. The cone image uses greedy assignment. The four-image set uses global matching. The score threshold stays 0.05. Component gradients are recorded every 40 steps.

Shared initialization matches a fresh seed 4101: True.

### One cone image

| transform | seed | gate | cell IoU | AP50 | precision | recall | classes | boxes | max pre-clip | pinned | longest raw < -4 | final loss |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| exp_clamp | 4101 | FAIL | 0.748631 | 0.752475 | 0.75 | 0.75 | [8] | 4 | 366.157 | 88 | 88 | 9.39825 |
| exp_clamp | 4102 | FAIL | 0.541534 | 0.564356 | 0.75 | 0.75 | [8] | 4 | 525.316 | 94 | 94 | 9.73263 |
| exp_clamp | 4103 | FAIL | 0.692944 | 0.752475 | 0.75 | 0.75 | [5, 8] | 7 | 152.992 | 66 | 66 | 9.71713 |
| exp_upper | 4101 | PASS | 0.85207 | 1 | 1 | 1 | [8] | 4 | 366.125 | 0 | 58 | 8.68958 |
| exp_upper | 4102 | PASS | 0.766101 | 1 | 1 | 1 | [8] | 4 | 525.316 | 0 | 0 | 9.5386 |
| exp_upper | 4103 | FAIL | 0.685367 | 0.752475 | 0.75 | 0.75 | [8, 16] | 6 | 152.992 | 0 | 61 | 9.8042 |

Per-object curves are in `size-recovery.json` and `size-recovery-cone-iou.png`. A pinned update is a decoded side sitting on `exp(-4)` while its raw logit is below -4. That is the old dead zone. `exp_upper` can visit raw < -4; the visit is not a pin when the decoded side equals `exp(raw)` and the gradient stays nonzero. The pre-clip peaks stay at the same scale as the clamp runs, so opening the lower end does not remove the spike. It restores a size gradient after the spike.

Compact class 5 is connected-pushback-tug and compact class 16 is stairway. Both are outside the cone label.

### Four images

| transform | seed | AP50 | precision | recall | cell IoU | aircraft AP50 | tug | worker | vest | cone | assigned | FP | FN | max pre-clip |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exp_clamp | 4101 | 0.911277 | 0.895833 | 0.843137 | 0.780231 | 0.556385 | 1 | 1 | 1 | 1 | 50/51 | 5 | 8 | 42.6653 |
| exp_clamp | 4102 | 0.921126 | 0.916667 | 0.862745 | 0.761992 | 0.605629 | 1 | 1 | 1 | 1 | 50/51 | 4 | 7 | 29.4085 |
| exp_clamp | 4103 | 0.881292 | 0.857143 | 0.823529 | 0.758886 | 0.406462 | 1 | 1 | 1 | 1 | 50/51 | 7 | 9 | 47.1976 |
| exp_upper | 4101 | 0.8606 | 0.875 | 0.823529 | 0.786022 | 0.550524 | 1 | 1 | 1 | 0.752475 | 50/51 | 6 | 9 | 42.6649 |
| exp_upper | 4102 | 0.913238 | 0.895833 | 0.843137 | 0.74488 | 0.56619 | 1 | 1 | 1 | 1 | 50/51 | 5 | 8 | 29.4097 |
| exp_upper | 4103 | 0.881292 | 0.857143 | 0.823529 | 0.763483 | 0.406462 | 1 | 1 | 1 | 1 | 50/51 | 7 | 9 | 47.2102 |

Archived four-image reference, preserved and not retrained over: AP50 0.911277, aircraft AP50 0.556385, precision 0.895833, recall 0.843137, assigned 50/51.

Gate thresholds are unchanged: four positive cone cells, decoded classes only compact class 8, at most eight decoded boxes, AP50 at least 0.75, and mean positive-cell IoU at least 0.75.

## Gate decisions

- Size parameterization: **PASS**. Pinned updates on the opened cone runs: 0. Nonfinite opened steps: 0. Unreachable selected targets: 0.
- One-image stability: **FAIL**. Cone images whose decoded classes are not only compact class 8: [{'seed': 4103, 'classes': [5, 8], 'transform': 'exp_clamp'}, {'seed': 4103, 'classes': [8, 16], 'transform': 'exp_upper'}].
- Four-image learning: **FAIL**.
- Assignment capacity: **FAIL**.
- Sixteen-image training: **NO-GO**.

Partial success. The lower-clamp dead zone is gone, and every selected target stays representable. Seeds that pass the cone gate show the size channel can leave the old floor and still meet the unchanged thresholds. Seed 4103 fails the original cone gate (cell IoU 0.685367, AP50 0.752475, decoded classes [8, 16]). Its smallest cone is not pinned: the minimum raw size logit is -7.29754, the final raw logit is [-1.31356, -0.275747], and the final decoded side is 0.268862 by 0.759005 against target 0.21875 by 0.88875. The final center offset is 0.326712, -0.221984 against target 0.171875, -0.166874. Positive-cell IoU for that cone peaks at 0.64753 on update 141 and finishes at 0.204039. The remaining miss is a center-offset error after the size logit has re-entered (-4, 4), not a zero size derivative. No second change was stacked, and the default head stays `exp_clamp` until a later protocol adopts the opened map.

Four-image learning fails the matched comparison. Tug, worker, and safety-vest are listed per seed below. Ground-truth counts stay equal across the two transforms, and the unmatched box stays unmatched. Seed 4101: aircraft AP50 0.556385 to 0.550524 (precision 0.736842 to 0.736842, recall 0.636364 to 0.636364); cone AP50 1 to 0.752475 (recall 1 to 0.75); tug 1, worker 1, safety-vest 1; false positives 5 to 6. Seed 4102: aircraft AP50 0.605629 to 0.56619 (precision 0.789474 to 0.736842, recall 0.681818 to 0.636364); cone AP50 1 to 1 (recall 1 to 1); tug 1, worker 1, safety-vest 1; false positives 4 to 5. Seed 4103: aircraft AP50 0.406462 to 0.406462 (precision 0.65 to 0.65, recall 0.590909 to 0.590909); cone AP50 1 to 1 (recall 1 to 1); tug 1, worker 1, safety-vest 1; false positives 7 to 7.

Comparison flags:

```json
{
  "regressions": [
    {
      "seed": 4101,
      "className": "aircraft",
      "baseline": 0.5563853211946582,
      "opened": 0.5505241700640652
    },
    {
      "seed": 4101,
      "className": "cone",
      "baseline": 1.0,
      "opened": 0.7524752475247525
    },
    {
      "seed": 4102,
      "className": "aircraft",
      "baseline": 0.6056293888498162,
      "opened": 0.5661895997292037
    }
  ],
  "foreign": [
    {
      "seed": 4101,
      "precision": [
        0.8958333333333334,
        0.875
      ]
    },
    {
      "seed": 4101,
      "falsePositives": [
        5,
        6
      ]
    },
    {
      "seed": 4102,
      "precision": [
        0.9166666666666666,
        0.8958333333333334
      ]
    },
    {
      "seed": 4102,
      "falsePositives": [
        4,
        5
      ]
    }
  ],
  "hiddenGroundTruth": []
}
```
