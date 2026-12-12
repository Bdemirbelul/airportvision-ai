# AirportVisionNet v1.0 — Campaign B3 preflight

Campaign B3 is prepared and not started. No optimizer update ran. The test split was not opened. Campaign A and Campaign B1 checkpoints were not rewritten.

Recommendation: **GO**, for a later authorization. This package does not authorize training.

The Base detector stays at 14,358,116 parameters. The proposed warm start is Campaign B1 `update-2000.pt`. The two new factors are a 960 canvas and small-object zoom at probability 0.5. Their effects cannot be separated by this one campaign.

## Why cone is still near zero

B1 assigned 52,840 positive cone cells and cone AP50 still fell to 0.000239. Those cells are real. On the 1,283 training images that contain a cone, the assigner places cone cells at every stride:

| Resolution | Stride 4 | Stride 8 | Stride 16 | Stride 32 |
| --- | ---: | ---: | ---: | ---: |
| 640 | 16,507 | 4,937 | 897 | 654 |
| 960 | 15,862 | 6,515 | 2,544 | 1,520 |

At 640 that is 22,995 cone cells for 3,394 cones, mostly on stride 4. Five supervised objects on those images were unmatched at 640, and one at 960. No cone center fell outside the canvas. Collisions on the same images were 12,603 at 640 and 10,213 at 960. Those collisions count every class, not only cones. Assignment is not the failure.

The cached B1 update-2000 predictions, scored again without running the network, cover 289 validation cones. Every one is from airport-ground-operations. Diploma-2 and aircraft-turnaround do not contribute cone ground truth.

| What the saved boxes show | Cones | Share |
| --- | ---: | ---: |
| No candidate overlaps the ground truth at IoU 0.10 | 105 | 0.363 |
| A cone candidate overlaps, but IoU stays below 0.50 | 101 | 0.349 |
| A cone candidate reaches IoU 0.50 with score below 0.05 | 57 | 0.197 |
| A cone candidate reaches IoU 0.50 with score at least 0.05 | 17 | 0.059 |
| A different class overlaps at IoU 0.50 and the cone does not | 9 | 0.031 |

The 17 higher-scoring matches all sit between 0.05 and 0.25. None reached 0.50. The nine cross-class overlaps are worker 3, tank-hose 3, aircraft 1, ground-power-unit 1, and safety-vest 1. Worker and safety-vest are not the main confusion.

Whether a better cone candidate was discarded by the per-level top-k or by class-aware NMS cannot be read from these post-NMS boxes. That mechanism stays unresolved. The official candidate cap was not changed.

Cone boxes are tall and thin. At 640 the median cone is 5.5 pixels wide and 21.3 pixels tall, aspect ratio 0.258 (10th percentile 0.207, 90th percentile 0.351). Median area is 120. The class mapping is the compact index 8, and only airport-ground-operations supervises it. Annotation geometry is consistent enough to assign cells. The detector rarely emits a cone box on the object, and when it does the box is usually loose or scored below 0.05.

## Object size after letterbox

Counts use train and validation annotations only. The manifest file contains test rows; those rows were skipped and no test image was opened. Width is the horizontal side after letterbox.

| Set | Objects | Width under 4 | Under 8 | Under 16 | Under 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All classes, 640 | 55,030 | 0.078 | 0.243 | 0.591 | 0.706 |
| All classes, 960 | 55,030 | 0.052 | 0.124 | 0.386 | 0.667 |
| Cone, 640 | 3,683 | 0.128 | 0.955 | 1.000 | 1.000 |
| Cone, 960 | 3,683 | 0.006 | 0.384 | 0.975 | 1.000 |
| Area under 32², 640 | 35,186 | 0.122 | 0.379 | 0.893 | 0.979 |
| Area under 32², 960 | 26,633 | 0.108 | 0.256 | 0.736 | 0.984 |

960 multiplies letterbox scale by 1.5. Median cone width moves from 5.5 to 8.25 pixels, and median height from 21.3 to 32.0. The share of cones narrower than one stride-4 cell falls from 0.128 to 0.006. Almost every cone is still narrower than 16 pixels, so stride 16 and stride 32 remain a poor fit. The extra cells at 960 are real, and they do not turn a cone into a large object.

## Geometry

The Base network is convolutional. Parameter shapes do not depend on the canvas. A load of `update-2000.pt` into a freshly built Base model matches all 14,358,116 parameters.

Feature maps follow the canvas. A 960 forward produced classification maps of 240×240, 120×120, 60×60, and 30×30, which are strides 4, 8, 16, and 32. `level_centers` gives the same grid sizes at 640 (160, 80, 40, 20) and 960. Distribution-focal bins stay in FP32. Exact resume still rejects a resolution change. A warm start is allowed only when `allow_resolution_change` is set. The loss and the assigner take their height and width from the image tensor, so ignore regions, padding, and class supervision move with the canvas.

Source-coordinate restoration is the existing letterbox inverse. Official scores stay in source-image coordinates, and the small/medium/large bins stay on that source area. A 960 training run must be validated at 960. The stored 640 metrics remain the historical reference and are not a 960 score.

## Small-object zoom

The prepared draw is unchanged: probability 0.5, long side toward 48 pixels, scale capped at 3, center of the chosen small box moved to the canvas center. The flip draw stays first.

On the 6,825 detection-available training images, 4,762 contain a box small enough for that zoom to exceed scale 1.01. Conditional on the zoom firing, the scale runs from 1.010 to 3.0, median 1.714. At probability 0.5, about half of those images are zoomed in a given epoch.

That same conditional pass, before the supervision fix, removed every aircraft box on 52 images and removed some but not all aircraft boxes on 1,440 images. It also kept 3,458 boxes whose visible area was under half of the transformed box. Those slivers would have stayed positives. Only two dropped boxes left a visible remnant under the old one-pixel rule.

The code now does three things, without changing the probability or the scale cap:

- A zoom that would move every aircraft center off the canvas is skipped.
- A cropped box that keeps less than half its area becomes an ignore region, not a positive and not verified background.
- Pixels sampled from outside the source canvas, which the sampler fills with zeros, are ignore rectangles.

Three training images were drawn at 960 with zoom forced on. Kept boxes sit on people, cones, and the aircraft that remain in frame. The black band is the out-of-canvas sample and is an ignore region. The overlays are ground truth only. They are under `backend/runs/airportvisionnet-v1/b3-zoom-overlays/` and are not committed. No model prediction was drawn.

## GPU memory

One synthetic pass on the RTX 5070 Ti Laptop GPU, 12,820,480,000 bytes reported by CUDA. The Base weights were loaded from B1 update 2000. The batch was one 960×960 image, BF16 autocast, four boxes including three small objects, one forward, one backward, then a separate FP32 decode with the official candidate cap. No optimizer step.

| Quantity | Bytes | GiB |
| --- | ---: | ---: |
| Parameters and gradients, each | 57,432,464 | 0.053 |
| AdamW moments, both states | 114,864,928 | 0.107 |
| Free GPU memory before the pass | 11,471,421,440 | 10.68 |
| Peak allocated, forward and backward | 3,639,812,096 | 3.39 |
| Peak reserved, forward and backward | 3,854,565,376 | 3.59 |
| Estimated training peak, allocated plus AdamW | 3,754,677,024 | 3.50 |
| Peak allocated, later eval and decode | 402,122,240 | 0.37 |

Loss and gradients were finite. Classification maps matched the 960 grid. Accumulation is sequential, so eight micro-batches do not stack eight graphs if each backward frees its graph, which is how the trainer works. Validation runs after the window, so its 0.37 GiB is not added to the training peak in this measurement.

This is one synthetic image. It does not measure a fragmented allocator, a worst-case dense scene, or a long run. It does leave several gigabytes free on a 12 GB card. 960 is not blocked. The resolution was not replaced with 800 or 640.

## Class balance, left as it was

B1's sampler added 35 slots to 6,835 training images: 6,808 images once, 23 twice, and 4 four times, for a multiset of 6,870. The reference count is the lower median, fuel-truck at 66, so only rarer classes repeat. Cone is more common than that median, so cone images are not repeated. B3 uses the same `class_balanced` sampler and the same `inverse_sqrt` weights. Resolution does not change those counts.

Positive class weights are a mean inside each micro-batch. A micro-batch whose positive cells share one class cancels the weight. B3 does not add a new loss. The hard-negative ratio stays 3, and the loss coefficients stay classification 1, IoU 2, distribution focal 0.5, auxiliary 1.

## Proposed run

Differences from the previous B3 file, recorded rather than silent:

| Field | Previous file | Proposed |
| --- | --- | --- |
| Initializer | Campaign A `update-8000.pt` | Campaign B1 `update-2000.pt` |
| Validation interval | 500 | 1,000 |
| Recovery interval | absent | 250 |
| Epoch cap | absent | 16 |
| Early-stop patience | absent | 5, the trainer default |
| Zoom supervision | slivers could remain positives; a crop could delete every aircraft | half-area remnants and out-of-canvas pixels are ignore; a zoom that removes every aircraft center is skipped |

Unchanged: Base, stage A, 18 classes, 960, batch 1, accumulation 8, BF16, seed 4101, AdamW reinitialized, learning rate 1e-5, warmup 100, minimum ratio 0.1 so the floor is 1e-6, 2,000 updates, hard-negative ratio 3, `inverse_sqrt`, `class_balanced`, zoom probability 0.5, target side 48, scale cap 3. The output directory is new, so B1 files are not overwritten.

Future training command, not run here:

```text
python -m app.research.airportvisionnet.v1.train --authorize-training --execute --profile base --stage A --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --resolution 960 --batch-size 1 --accumulation 8 --epochs 16 --max-updates 2000 --learning-rate 1e-5 --weight-decay 0.05 --warmup-steps 100 --min-lr-ratio 0.1 --seed 4101 --device cuda --amp bf16 --workers 0 --validate-every 1000 --checkpoint-every 500 --recovery-every 250 --early-stop-patience 5 --init-checkpoint runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt --allow-resolution-change --background-strategy hard_negative_per_class --hard-negative-ratio 3 --class-balance inverse_sqrt --sampler-policy class_balanced --small-object-focus 0.5 --output-dir runs/airportvisionnet-v1/campaign-b3-base
```

Run that from `backend` with `backend\.venv\Scripts\python`. The update budget stops the loop. Epochs 16 are only a ceiling. The class-balanced epoch is 6,870 draws, about 859 updates, so 16 epochs can reach 2,000 updates.

## Validation plan

Official checks at updates 1,000 and 2,000, on the same validation split, in FP32, batch size 1, the same candidate cap, no confidence floor for ranked AP, the same class-aware matcher, the same ignore rules, and source-image box coordinates. Report primary AP and the sensitivity AP that drops the 18 flagged validation images.

Those 18 images are an exact 8×8 average-hash collision with a training image: 17 from diploma-2 and 1 from aircraft-turnaround. The flag file is `docs/research/airportvisionnet-v1.0-flagged-val-sha256.json`. The split is not modified. Sensitivity is not a leakage-free split. Near-duplicates with a nonzero hash distance stay in, and an 8×8 hash collision is not a proof that the pixels are identical.

Before any B3 optimizer step, score the unchanged B1 weights once at 960. That separates the inference resolution from later training. The 640 B1 metrics stay the historical reference. This evaluation was not run.

```text
python -m app.research.airportvisionnet.v1.train --authorize-training --score-init --profile base --stage A --manifest data/external/unified/airport-unified-v1.0.0/manifest.json --resolution 960 --batch-size 1 --workers 0 --device cuda --amp off --init-checkpoint runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt --allow-resolution-change --output-dir runs/airportvisionnet-v1/campaign-b3-init960
```

`--score-init` refuses `--execute`. It writes `val-0.json` and does not construct AdamW. `--amp off` keeps that pass in FP32. The training command above is a separate, later decision.

## Decision targets

These are gates for a future result, not predictions.

- AP50 above 0.055.
- Small-object AP50 above 0.04.
- Cone AP50 above 0.005.
- Aircraft AP50 at least 0.30.
- Precision at recall 0.50 above 0.246099.
- A gain on the unflagged sensitivity set.

B1 update 2000 is the baseline: AP50 0.045821, AP50–95 0.015540, aircraft 0.327100, worker 0.100022, safety-vest 0.139262, cone 0.000239, small 0.026135, sensitivity 0.036415, precision at recall 0.50 is 0.246099. False positives per image at confidence 0.50 were 16.05 and recall at that gate was 0.2224. That false-positive drop was a confidence compression. It is not, by itself, better detection. A checkpoint is not selected because its scores merely fall under an operating threshold.

## Limits

Zoom and the 960 canvas change together. Cone images are not up-weighted by the sampler. Single-class micro-batches still cancel the class weight. Top-k and NMS losses for cone are unresolved. The memory number is one synthetic step plus an AdamW estimate. The test split was not used.

## Tests

`tests/test_airportvisionnet_v1_learning.py` covers the 0.1 learning-rate floor, the zoom ignore rule, the aircraft-center guard, feature-map sizes at 640 and 960, warm-start resolution permission, the refusal of `--score-init` together with `--execute`, and the rule that B3 stays `execute: false` and `training_authorized: false`.
