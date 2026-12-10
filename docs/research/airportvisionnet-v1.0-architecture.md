# AirportVisionNet v1.0 — Architecture

v1 is a new research package at `backend/app/research/airportvisionnet/v1/`. It does not replace the production detector, and it does not load v0.5.0 or v0.5.1 weights. Those checkpoints and reports stay where they are.

The design takes the measured v0.5 lessons as constraints. Global attention is not the box center. Stride 4 stays in the detector. A box smaller than a cell still has a reference point. Background is supervised only where the annotation says it is background. The classification probability is the only score, because a second quality head that is multiplied at inference disagreed with the thing the loss had trained.

Training is locked. See `airportvisionnet-v1.0-roadmap.md`. Nothing in this package has been trained, and no validation AP was computed.

## Data flow

```mermaid
flowchart TD
  rgb["RGB NCHW"] --> stem["Stem stride 2"]
  stem --> p2["P2 stride 4"]
  p2 --> p3["P3 stride 8"]
  p3 --> p4["P4 stride 16"]
  p4 --> p5["P5 stride 32"]
  p2 --> fuse["Bidirectional weighted fusion"]
  p3 --> fuse
  p4 --> fuse
  p5 --> fuse
  fuse --> ctx["Depthwise context on P4 and P5 only"]
  ctx --> heads["Shared towers"]
  heads --> cls["Class logits, the only score"]
  heads --> dist["Per-side distance distribution"]
  heads --> off["Half-cell offset"]
```

Every stage emits a detection level. P2 is not dropped and is not passed through a global attention matrix.

## Profiles

One `ModelConfig` describes every profile. Scaling changes stem width, stage width, stage depth, fused width, fusion repeats, and stochastic depth. The strides, the distance distribution, the assignment rule, the loss, and the score stay the same.

| Profile | Stem | Stage channels | Stage depths | Fused channels | Fusion repeats | Drop path | Parameters |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Base | 48 | 96, 192, 320, 448 | 3, 4, 6, 3 | 160 | 1 | 0.05 | 14,358,116 |
| Large | 64 | 128, 256, 384, 512 | 3, 4, 6, 3 | 192 | 2 | 0.10 | 23,449,904 |
| XL | 80 | 160, 320, 480, 640 | 3, 5, 8, 4 | 224 | 2 | 0.15 | 40,880,624 |

The targets were about 15, 25, and 40 million parameters. The counts above are the instantiated models, not a quota that was padded with unused layers. `build("toy")` does not exist. `toy_config()` is a 16-channel network for tests.

Supported canvases are 640, 960, and 1280, each a multiple of 32. Any other multiple of 32 is geometrically valid and is what the unit tests use. A shape that is not a multiple of 32 is rejected. Memory use of the three profiles at those canvases has not been measured.

| Canvas | P2 | P3 | P4 | P5 |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 160×160 | 80×80 | 40×40 | 20×20 |
| 960 | 240×240 | 120×120 | 60×60 | 30×30 |
| 1280 | 320×320 | 160×160 | 80×80 | 40×40 |

Head tensors at a level of spatial size `H×W`, with `C` classes and `reg_max = 32`:

| Tensor | Shape |
| --- | --- |
| `cls_logits` | `(B, C, H, W)` |
| `distance_logits` | `(B, 132, H, W)` |
| `offset_logits` | `(B, 2, H, W)` |

`C` defaults to 18, the current compact detection vocabulary, and is an argument. Aircraft-only is `num_classes=1`. The class count is not hardcoded in the head.

## Backbone

The stem is a stride-2 3×3 convolution and a stride-1 3×3 convolution. It does not stack a second stride-2 pool on top of the stem. Each of the four stages then downsamples once and runs large-kernel residual blocks.

A block expands with a pointwise convolution, applies a depthwise kernel of size 7, recalibrates channels with squeeze-and-excitation, and projects back. The residual adds to the block input. Normalization is GroupNorm, chosen so a later batch of one or two images does not depend on BatchNorm running statistics. Stochastic depth scales the residual branch during training and is an identity at evaluation. Stage checkpointing exists and defaults to off.

## Neck

Each backbone map is projected to the fused width. Fusion repeats a top-down pass and a bottom-up pass. A node holds one unconstrained parameter per input, maps it through softplus so the weight is positive, and mixes

```text
sum_i softplus(w_i) F_i / (eps + sum_i softplus(w_i))
```

with `eps = 1e-4`. The level's own projected map is added back after the mix. Nearest-neighbor resize aligns any spatial mismatch before the sum. After the last repeat, the original projection is added once more.

Context is a depthwise 7×7 convolution and a pointwise mix on P4 and P5 only. There is no `MultiheadAttention` anywhere in the detector, and context is not a coordinate.

## Heads and score

Two shared towers, classification and localization, read every fused level. The classification convolution emits one logit per class. Its sigmoid is the candidate score. There is no quality head. v0.5.1 showed that an extra quality probability did not separate true positives from false positives, and multiplying it by the class probability made training and inference describe different quantities once the class target itself became an IoU.

The localization convolution emits `4 * (reg_max + 1)` logits. The offset convolution emits two logits, passed through `tanh` and scaled by 1/2, so the reference stays inside the cell.

Initialization puts the class bias at `log(0.01 / 0.99)` and a small weight noise (`std 1e-4`), and peaks each side's distance bias on bin 4. An untrained toy network stays under a score of 0.05. That check is a synthetic forward, not a dataset benchmark.

## Assignment and masks

A cell may represent a box in two ways, and neither one clamps a distance into range:

- The cell center lies inside the box and within half a stride of the box center. The reference is the cell center and the offset target is 0.
- The cell is the half-cell neighbor of the box center, including the case where the center falls in no cell. The offset target moves the reference onto the box center, and each component stays in `[-0.5, 0.5]`.

Sides are measured from that reference in stride units. A cell is kept only when every side is inside `[0, reg_max]`. If no cell on any level can do that, the object is counted as unrepresentable and left unmatched. A center outside the canvas is counted as outside and left unmatched. The reasons are stored on `AssignmentReport`.

Among representable cells, the nominal size ranges are `(0, 64]`, `(64, 128]`, `(128, 256]`, and `(256, ∞)` on `max(width, height)`. If the preferred level cannot host the box, another representable level is used and the report still shows where the positives landed.

When predicted boxes are supplied and the best detached IoU is at least 0.1, candidates are ranked by `p^α IoU^β` with `α = 1` and `β = 6`. Otherwise the rank is geometric distance to the center. The predicted tensors are detached before the match. At most 8 cells are kept per object. A cell claimed by two objects counts as a collision and keeps the higher score.

Ignore regions are letterbox pads, quarantine, and any box whose class is not in the supervised mask. Those cells are not negatives. A positive cell is removed from the ignore mask. An empty supervised image is all verified background.

## Decoding

`decode_detections` uses `level_boxes`, the same function as the loss. Scores are `authoritative_score`, the sigmoid of the class logits. Boxes that are non-finite or have a non-positive side are dropped. Optional ignore regions drop boxes whose centers fall inside them. An optional letterbox maps the surviving boxes back to the source image without clipping.

`confidence_threshold` defaults to `None`. Unset, the decoder keeps the top 1000 scores per level and then runs NMS. Setting the threshold is a separate operational filter. Class-aware NMS is the default, IoU 0.5, and at most 300 boxes remain. Class-independent NMS is a flag.

## What the forward does not do

The detector reads one RGB tensor. It does not compute motion, flow, tracks, segments, zones, or a scene description. Those protocols live in `contracts.py` and have no implementations. A stationary aircraft is an ordinary box.

Batch size, gradient accumulation, and activation checkpointing are config fields for a future trainer. They are not a training loop. No VRAM or latency number is claimed.
