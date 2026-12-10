# AirportVisionNet v1.0 — Multi-task feature architecture

Training is prohibited. The modules below are implemented and covered by synthetic tests. None of them has been trained, and none of them reports a measured AP or mIoU.

The RGB detector remains `AirportVisionNetV1.forward`. That path is `extract_features`, then `fuse_features`, then `predict_detections`. It does not construct a segmentation decoder, an evidence adapter, or temporal memory. Base, Large, and XL parameter counts are unchanged.

`MultiTaskModel` is an optional wrapper. Detection, segmentation, spatial evidence, and temporal fusion are separate constructor arguments. A caller enables them with `TaskRequest`. The backbone runs once per `forward_tasks` call.

```mermaid
flowchart TD
  image["RGB NCHW"] --> extract["extract_features"]
  extract --> fuse["fuse_features"]
  fuse --> evidence["apply_spatial_evidence"]
  evidence --> temporal["apply_temporal_features"]
  temporal --> detect["predict_detections"]
  temporal --> segment["predict_segmentation"]
```

`apply_spatial_evidence` and `apply_temporal_features` return the fused maps unchanged when that task is off or its module was not constructed.

## Tensor contracts

| Stage | Tensor |
| --- | --- |
| Input | `N, 3, H, W` with `H` and `W` in `{640, 960, 1280}` for a profile, or any multiple of 32 in a toy test |
| Backbone | four maps, strides 4, 8, 16, 32 |
| Fused maps | four maps, each `N, C, H/s, W/s`, `C` is the profile fused width |
| Detection | class logits, distance logits, offset logits on those four maps |
| Segmentation logits | `N, 5, H, W` after the decoder upsamples to the requested output size |
| Boundary logits | `N, 1, H, W` when the boundary head is enabled |
| Auxiliary logits | two intermediate maps, one after each of the two coarser skip stages |

The five segmentation channels are the verified names in `SEGMENTATION_CLASSES`: aircraft, tug, worker, safety-vest, cone. Their compact indices are 0 through 4. Canonical ids stay 0, 5, 23, 24, and 25. Ignore index is 255.

Runway, taxiway, apron, and stand are not segmentation classes. Those surfaces remain configured polygons in the zone module. A learned mask and a hand-drawn zone are different objects and are not substituted for each other.

## Segmentation objective

```text
L_seg = λ_ce L_ce + λ_dice L_dice + λ_boundary L_boundary
```

Defaults are `λ_ce = 1`, `λ_dice = 1`, `λ_boundary = 0.5`.

Cross-entropy is mean `F.cross_entropy` in FP32 with `ignore_index=255`. If every pixel is ignored, the term is a zero that stays connected to the logits.

Dice is a softmax Dice with a Laplace smooth of 1. A class that has no positive valid pixels is omitted from the average. An all-ignore mask returns a connected zero.

The boundary target marks a valid pixel whose 4-neighbor is a different valid class. Supervision is binary cross-entropy with logits on valid pixels only. The boundary convolution is zero at initialization.

Auxiliary heads are built so their parameters stay in the graph. Their current contribution is a connected zero. They are not a second weighted loss until a future trainer assigns one. Deep supervision is therefore present as an interface and is not an active training term.

`supervise=False` returns that same connected zero and does not read the mask as a target. A detection-only image uses this path. A segmentation-only image does not call `detection_loss` and does not invent boxes.

## Multi-task objective

```text
L_total = λ_det L_det + λ_seg L_seg + λ_temp L_temp + λ_aux L_aux
```

`TaskAvailability` says which tasks have real supervision in the sample. `TaskWeights` holds fixed coefficients. Defaults are detection 1, segmentation 1, temporal 0, auxiliary 1. `detector_only_weights()` sets segmentation and temporal to 0.

Rules enforced by `multitask_loss`:

- Detection marked available without outputs, targets, and a config raises. It does not synthesize boxes.
- Segmentation marked available without logits and a mask raises.
- Temporal consistency is added only when the temporal weight is nonzero and the availability flag is set. A single RGB image passes `valid=False` and contributes a connected zero. The previous features are detached.
- Each task loss is already a mean. The sum does not divide by the number of active tasks again.
- If every weight or flag leaves no term, the function still returns a connected zero anchored on whichever tensor was supplied.

`TaskWeights` is the interface a later gradient-balancing method would replace. This package does not search those weights.

Staged configurations, not runs:

1. RGB detection, with `detector_only_weights()`.
2. Segmentation on a frozen or shared pyramid, with detection availability off for mask-only samples.
3. Shared-feature multi-task learning, both flags on, one backbone pass.
4. Temporal feature learning, `detach_memory=False` and a nonzero temporal weight, only on real sequences.

## Spatial evidence

```text
F_enhanced = F_rgb + g × Adapter(E)
```

`E` is a stack of independently enabled channels: gray, edge magnitude, edge orientation, local contrast, texture, motion mask, flow direction, flow magnitude, motion confidence. Each map is resized to the feature map and normalized by a detached per-image mean and standard deviation. The standard deviation is clamped at `1e-3`.

The 1×1 projection and its bias are initialized at 0. The scalar gain `g` is initialized at 1. The product is zero, so the enhanced map equals the RGB map at initialization, and the projection still receives a gradient from non-degenerate evidence. The gain's own gradient stays zero until the projection moves. That delay is not a dead parameter. Disabled channels are not allocated. A missing enabled channel is zeros for that sample. This is an ablation switch, not a claim that classical features improve detection.

## Parameter counts

Counts are `sum` of `numel` after construction. They are not trained models. The complete configuration below is Base, Large, or XL plus a decoder of width 64 and depth 2, an adapter with all nine evidence channels, and one `MultiScaleTemporal` module at the profile's fused width.

| Component | Base | Large | XL |
| --- | ---: | ---: | ---: |
| RGB detector | 14,358,116 | 23,449,904 | 40,880,624 |
| Segmentation decoder, width 64, depth 2 | 338,192 | 346,384 | 354,576 |
| Evidence adapter, all nine channels, angles as sine and cosine | 1,921 | 2,305 | 2,689 |
| Temporal fusion | 256,960 | 369,792 | 503,104 |
| Complete configuration | 14,955,189 | 24,168,385 | 41,740,993 |

The constructor defaults are smaller and are not inside the RGB profiles either. A decoder of width 32 and depth 1 is 58,256 parameters at 160 channels, 62,352 at 192, and 66,448 at 224. The default adapter, gray plus edge magnitude, is 481, 577, and 673 parameters at those widths.

## Boundaries

Production `AirportVisionNet`, production segmentation, and the production analysis job do not import this wrapper. An untrained decoder emits logits only. `VideoRuntime` does not publish those logits as an airport mask.

## Known risks

The auxiliary heads do not yet carry a loss weight, so their gradients are zero until a trainer uses them. Dice skips empty classes, which is correct for a partial mask and means a rare class contributes nothing on samples that do not contain it. Boundary targets treat ignore neighbors as non-edges. The projection starts at zero, so the forward map matches RGB until those weights move. The gain starts at one and does not change the product while the projection is zero. No experiment has measured whether any of these terms helps.
