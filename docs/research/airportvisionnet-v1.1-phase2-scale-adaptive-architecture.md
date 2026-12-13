# AirportVisionNet v1.1 — Phase 2: Scale-Adaptive Detection Architecture

Phase 1 commit `078b955` stands. This phase does not start Campaign B4, does not train, and does not replace Campaign B1 update-2000. v1.0 `build("base"|"large"|"xl")` stays on stride-unit distances with the published parameter counts. The v1.1 research configuration is `v11_config`. An untrained v1.1 head is not a detection result.

## 1. Architectural problems addressed

The frozen B1 head dropped from AP50 0.045821 at 640 to 0.013342 at 960 because box sides are predicted in stride units of the current canvas. The same source object becomes 1.5× larger in canvas pixels at 960, so the target bin index grows by 1.5. A fixed bin index and a fixed center then overlap the enlarged box at IoU 4/9.

That global factor is not the same thing as object scale. A cone and an aircraft in one image differ by their bin indexes. The canvas change scales every object together. The v1.0 head adds those two effects into one integer range, `[0, reg_max]`.

Two further assignment facts sit on top of that. `SIZE_RANGES` are absolute canvas pixels, so the nominal pyramid level of a source object moves when the canvas moves. The geometric score `1 / (1 + distance / stride)` is higher on a coarser stride at the same pixel distance, and the historical preferred-level bonus of 0.01 does not overcome it.

The bidirectional neck already sends P5 semantics down to P2 and adds the native high-resolution map back. The shared detection towers do not know which level they are on except through the features. Classification remains one quality-focal logit. Those parts were kept.

## 2. Mathematical formulation of the selected regression

The selected frame is `reference`. The reference canvas is `R = 640`. For a square canvas `S`,

```
α = S / R
```

The cell reference stays in current canvas pixels. The half-cell offset is not scaled:

```
c_x = (i + 0.5) * stride + tanh(o_x) * 0.5 * stride
```

The distribution focal loss still predicts a bin expectation `E` in `[0, reg_max]`. One bin is one stride on the reference canvas. In the current canvas that side is

```
canvas_side = E * stride * α
```

Assignment stores the inverse, without clamping:

```
E = (edge - c) / (stride * α)
```

At `S = R`, `α = 1` and the boxes, the targets, and the representable sides match the v1.0 stride frame. Object scale remains `E`. Global resolution is only `α`.

The nominal pyramid level uses `max(width, height) / α` against the existing ranges `(0, 64]`, `(64, 128]`, `(128, 256]`, `(256, ∞)`, which are then reference-canvas pixels. On the reference frame the preferred level's geometric score is increased by 1, which is above the maximum of `1 / (1 + distance / stride)`. Representable cells on that level are taken before other levels. The stride frame keeps the historical bonus of 0.01, so v1.0 training assignment is unchanged.

The shared box tower also has a per-level distance bias `b_ℓ` of shape `(4, 4 * (reg_max + 1))`, added to the distance logits and initialized at zero. It does not multiply a box. After training it can move the P2 prior (cones) relative to the P5 prior (aircraft). Untrained, it leaves the shared prior untouched.

Quality focal loss, distribution focal loss, GIoU, and the IoU implementations are the Phase 1 losses. There is still one classification logit. There is no objectness branch.

## 3. Alternative designs considered and rejected

**Post-hoc multiplication of a stride-unit head by `S / R`.** The arithmetic is the same multiply as `α`, and it is implemented as `decode_detections(..., unit_scale=diagnostic_unit_scale(S))`. It assumes the frozen head emits the same bin indexes at every canvas. On four validation images, with historical `align_corners=True` pixels and the B1 update-2000 weights, 9 aircraft boxes scored as follows. This is a control, not a validation-set AP.

| Decode | Aircraft with IoU ≥ 0.50 | Median IoU | Median predicted/truth width |
| --- | --- | --- | --- |
| 640, stride units | 7 of 9 | 0.5647 | 1.2367 |
| 960, stride units | 0 of 9 | 0.3367 | 0.7604 |
| 960, diagnostic `α = 1.5` | 4 of 9 | 0.4582 | 1.1942 |

The width ratio moves back toward the 640 head. The IoU does not. Centers and the feature resampling that Phase 1 measured are still in the residual. Training as if those bins were already reference units would bake that error in. The diagnostic stays an explicit decode argument.

**A learned global scale.** A scalar conditioned on `log α` applies one factor to every object. That is the global term again, with an untrained multiplier. Object scale would still have to live in `E`. The deterministic `α` already removes the global term exactly, once the head is trained in reference units.

**Another fusion pyramid, or spatial context on P2.** Top-down and bottom-up fusion already run, each node keeps a residual of the native map, and P4/P5 already have a depthwise context that is linear in the cell count. A second 3×3 on P2 repeats `FusionNode`. Attention on P2 is quadratic in a 240×240 map and was already excluded. Extra fusion depth is the existing Large/XL width axis, not a Base change.

**A separate objectness logit.** Inference would then multiply two scores, and the second score would need its own target. Quality focal loss already puts localization quality into the class logit.

**A larger `reg_max`.** The representable side would grow, the distance-head width would change, and global resolution would still be mixed into the bin index.

## 4. Feature pyramid modifications

No layer was added to the backbone or the neck. The stem is stride 2, then four stride-2 stages, so P2 through P5 are strides 4, 8, 16, and 32 whenever the canvas is a multiple of 32. GroupNorm does not keep a resolution-dependent batch statistic. The neck projects each stage, runs `fusion_depth` top-down and bottom-up passes, adds the projected skip, and applies spatial context only at P4 and P5.

Measured classification-map shapes for one batch:

| Canvas | Stride 4 | Stride 8 | Stride 16 | Stride 32 |
| --- | --- | --- | --- | --- |
| 640 | 160×160 | 80×80 | 40×40 | 20×20 |
| 800 | 200×200 | 100×100 | 50×50 | 25×25 |
| 960 | 240×240 | 120×120 | 60×60 | 30×30 |

800 is a multiple of 32 and is a diagnostic canvas. It is not in `SUPPORTED_RESOLUTIONS`, which remains `(640, 960, 1280)`.

The pyramid change that does affect training is which level is filled. v1.1 ranks the reference-pixel nominal level first. v1.0 does not.

## 5. Assignment and decoding consistency

Encode, assignment, regression, and decode share `α`.

- Ordinary and fallback sides divide by `stride * α`.
- `level_boxes` multiplies the bin expectation by `stride * α`.
- The sub-cell offset stays in fractions of the current stride.
- Distribution focal loss sees `E`, not canvas pixels. The IoU loss sees the decoded canvas box.
- A positive cell's stored sides, decoded with the same `α`, reconstruct that cell's target box.
- At canvas 640 the candidate side tensors of the two frames match. The selected cells do not, because only the reference frame ranks the nominal level first.
- A source box whose max side is 110 reference pixels prefers stride 8 at 640, 800, and 960 in the reference frame. In the stride frame it prefers stride 8 at 640 and stride 16 at 800 and 960.
- A source box whose half-side is 200 reference pixels still has valid stride-8 candidates in the reference frame at 960 (`E = 25`). The same canvas box has no valid stride-8 candidate in the stride frame (`300 / 8 = 37.5 > 32`). Stride 32 can still represent an in-image box at 960 in the stride frame, because its half-side cap is 1024 canvas pixels. Saturation is per level.
- Identical overlapping boxes record collisions at 640, 800, and 960. One cell keeps one owner. An unsupervised class adds no positives.
- `decode_detections` uses the head's `distance_unit_scale` unless the caller passes `unit_scale`. The pass-through is the diagnostic. `candidate_audit` uses the same resolver, so pre-NMS IoU stays in the decoded frame.

`reg_max = 32`. The largest half-side from a cell center is `32 * stride * α` canvas pixels, which is `32 * stride` reference pixels in the reference frame and `32 * stride * R / S` reference pixels in the stride frame.

| Stride | Reference half-side, any canvas | Stride-frame half-side, canvas pixels | Stride-frame half-side at 960, reference pixels |
| --- | --- | --- | --- |
| 4 | 128 | 128 | 85.33 |
| 8 | 256 | 256 | 170.67 |
| 16 | 512 | 512 | 341.33 |
| 32 | 1024 | 1024 | 682.67 |

At 960 the reference frame's canvas half-sides are 192, 384, 768, and 1536. A full side centered on the cell is twice the half-side. Sides outside the interval are unmatched.

## 6. Parameter and computational cost

The only new parameters are the level bias: `4 * 4 * 33 = 528` at `reg_max = 32`. They do not depend on width or depth. Base v1.1 was counted with `parameter_count`. Large and XL v1.1 are the v1.0 counts plus that 528.

| Profile | v1.0 parameters | v1.1 parameters |
| --- | --- | --- |
| Base | 14,358,116 | 14,358,644 |
| Large | 23,449,904 | 23,450,432 |
| XL | 40,880,624 | 40,881,152 |

One FP32 eval forward, batch 1, `inference_mode`, peak CUDA allocated. These are not training reservations. Campaign B3's training peak remains the historical 4,068,474,880 bytes at 960 in BF16 with backward, and it was not remeasured.

| Model | 640 | 800 | 960 |
| --- | --- | --- | --- |
| Base v1.0 | 174,514,176 | 239,497,216 | 357,065,728 |
| Base v1.1 | 174,516,736 | 239,499,776 | 357,068,288 |
| Large v1.0 | 261,291,008 | — | 467,709,952 |
| XL v1.0 | 366,788,608 | — | 606,208,000 |

The Base v1.1 peak is 2,560 bytes above Base v1.0 at each canvas. Large and XL v1.1 eval peaks were not measured. The Base delta is the bias tensor plus allocator rounding, so their eval peaks should sit a few kilobytes above the v1.0 rows. That sentence is an estimate. Training memory for v1.1 was not measured.

v1.1 Base forwards at 640, 800, and 960 produced finite logits. The emitted unit scales were 1, 1.25, and 1.5.

## 7. Test results

`tests/test_airportvisionnet_v1_phase2.py`: 10 passed.

`tests/test_airportvisionnet_v1.py`, `test_airportvisionnet_v1_systems.py`, `test_airportvisionnet_v1_learning.py`, and `test_airportvisionnet_v1_phase1.py`: 48 passed.

The new tests cover parameter counts, equal targets at canvas 640, stable reference levels at 640/800/960, stride-8 saturation at 960, encode/decode round trip, the shared multiply used by the diagnostic, unsupervised images, collisions, finite toy forwards, level-bias gradients, refusal of a stride checkpoint, and the explicit untrained migration.

## 8. Checkpoint migration strategy

The registry schema string stays `airportvisionnet-v1-registry-1`. The distance frame lives in the checkpoint config. A missing `distance_frame` is stride. It is not read as reference.

`load_research_weights` refuses the copy when the frames differ, including when `allow_zero_level_bias` is set. A missing `heads.level_distance_bias` is zero-filled only if the frames already match and the caller passes `allow_zero_level_bias=True`. Shape mismatches and unexpected tensors raise. `build` and the historical loader stay strict, so a v1.1 module does not accept a B1 file by default.

`migrated_reference_state(..., acknowledge_untrained_reference=True)` returns a new state dict. It clones the shared tensors, zero-fills the level bias, and sets `trained_reference` false. It does not load the module and it does not write a checkpoint. The copied distance head is a 640 stride-unit prior. At canvas 640 the reference targets equal the stride targets. At any other canvas they do not, until training moves the bins. Calling it without the acknowledgement raises.

Campaign B1 update-2000 was loaded for the diagnostic forward and was not written back.

## 9. Remaining risks

- v1.1 at 960 changes both the regression target and which cells are positive. A run that warm-starts B1 through `migrated_reference_state` and then trains only at 960 spends its first updates undoing a 640 prior. That is initialization, not evidence that the architecture detects aircraft.
- The nominal-level priority can starve a neighboring level when the preferred level already fills `assign_topk` (8). A cone that is representable on stride 4 and stride 8 will train on the nominal level first. If that nominal level is wrong for the object's appearance, the other level does not get those eight cells.
- The four-image diagnostic is not an AP. Historical canvas-space size AP and future source-space size AP stay separate series.
- Eval peaks are not training memory. A 960 training step still has to be budgeted from a measured backward, which this phase did not run.
- 800 is legal for the stride-32 grid and is not a supported training resolution.

## 10. Recommendations for Phase 3

Keep B1 update-2000 as the reference detector. Do not score an untrained v1.1 checkpoint as an AP.

When a campaign is separately authorized, train the reference frame rather than decoding B1 with `α`. A schedule that includes the reference canvas and 960 matches the unit that was just defined. Large remains the capacity candidate: v1.1 adds 528 parameters to every profile, and the neck and backbone are unchanged. Do not raise `fusion_depth` or `reg_max` as a substitute for that schedule.

If the campaign warm-starts B1, use `migrated_reference_state` and record `trained_reference: false` until the reference-frame losses have actually been optimized. Leave `load_research_weights` unwilling to do that copy from a stride config.

Before that campaign, one measured 960 training step on Base v1.1, batch 1, is the missing memory number. This phase's eval peaks only bound the forward.
