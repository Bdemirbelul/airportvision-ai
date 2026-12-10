# Negative-objectness sanity gate

One training representative, cones only, 320 px, 160 AdamW steps, seed 4101, learning rate 0.001, score threshold 0.05. No augmentation. Experiment A checkpoints were not read or written. The penalty is `objectness_tail` in `airportvision_loss`. It defaults to 0. The measured rows are in `docs/research/objectness-gate.json`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.objectness_gate
```

## What the penalty sees

Valid negative cells are outside every supervised box and outside every quarantined box. On this image there are 1,999 of them. After the baseline run their objectness mean is 0.004 and the maximum is 0.010. None exceed 0.05. The same is true at tail coefficients 10 and 100.

The earlier mean of 0.042 mixed those cells with the quarantined cells. This image has 89 ignored cells. Their objectness mean is 0.876 with the penalty off, 0.879 at coefficient 10, and 0.845 at coefficient 100. Decode does not know which cells were ignored. Those cells pass the 0.05 gate, and the class head was not trained there, so the argmax is a class this image does not supervise.

| Tail coefficient | Negative cells above 0.05 | Ignored objectness | Decoded boxes | Inside ignore | Outside ignore | Classes outside ignore | Cone AP50 | Cell IoU |
| ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 0 | 0 | 0.876 | 72 | 30 | 42 | 2, 8, 13, 15 | 0.356 | 0.534 |
| 10 | 0 | 0.879 | 96 | 74 | 22 | 2, 8, 13 | 0.051 | 0.674 |
| 100 | 0 | 0.845 | 72 | 30 | 42 | 1, 2, 8, 13, 15 | 0.051 | 0.694 |

Compact index 8 is cone. Indexes 2, 13, and 15 are connected-boarding-bridge, jet-bridge, and ramp-loader. Positive-cell classification stays at 1.0 for coefficients 0 and 10, and is 0.917 at 100. Positive objectness stays at 0.999. Overlays: `backend/data/external/runs/sanity/cone-objectness-tail-0.jpg`, `cone-objectness-tail-10.jpg`, and `cone-objectness-tail-100.jpg`.

## Why cell IoU stays near 0.53

The box head emits `exp(clamp(z, -4, 4))`. Every decoded box contains its cell center. Ten of the twelve positive cells have centers outside their cone, because the nearest-cell fallback assigned them and the target then clamped the outside distance to 0. That target is not the ground-truth rectangle: the mean IoU of the training target against the cone is 0.573 even before the network predicts anything.

Stride 8 assigns four cells, all outside, and their mean IoU against that target is 0.007. Stride 16 reaches 0.819 and stride 32 is in the same range, with three of four cells still outside. Only two of the four cones contain a cell center at stride 8, 16, or 32. Averaging the impossible stride-8 cells with the others produces the 0.53 mean. Encode and decode round-trip for an interior center; the unit test `test_interior_assignment_reconstructs_the_ground_truth_box` checks that. A center outside the box requires a negative distance, which this head cannot emit. `test_stretch_letterbox_and_stride_round_trip` covers the signed round-trip and the letterbox.

## Gate

FAIL for every coefficient. The threshold was not changed. Ignored cells were not trained as negatives. The four-image run stays stopped.

The smallest next correction is two separate changes, still on this one image. Hold ignored-cell objectness at its initial logit of -4 without labeling the region background. Stop assigning a cell whose center lies outside the box, and report the two cones that then have no positive cell instead of training a clamped target.
