# AirportVisionNet v1.1 — Phase 1: Mathematical and Architectural Recovery

Campaign B3 failed all six decision gates. This phase did not start Campaign B4, did not extend the training budget, and did not replace Campaign B1 update-2000. The work is a correctness audit of the detector that produced the published scores, plus the defects that audit confirmed, plus regression tests and a reusable pre-NMS diagnostic.

B1 `backend/runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt` is unchanged: SHA-256 `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a`, 172,687,781 bytes. Historical checkpoints, manifests, metrics, and the production YOLO pipeline were left in place. The Base RGB parameter count remains 14,358,116. `reg_max` remains 32.

The published comparison this audit has to explain is the resolution-only drop. The same B1 weights, scored before any 960 optimizer step, fell from AP50 0.0458207155173772 at 640 to AP50 0.013342477615008959 at 960. Aircraft AP50 fell from 0.3271003442118581 to 0.08680021558569868. Large-object AP50 fell from 0.2532719562806436 to 0.05363667949070105. Cone AP50 stayed on the floor (0.0002393343868496169 to 0.0003198509517912675).

## Confirmed root causes

### Stride-unit regression under a larger canvas

The box head emits a distance in stride units. Decode multiplies that distance by the stride, in canvas pixels:

`x1 = ref_x - distance * stride`

`ref` is the cell center `(index + 0.5) * stride`, plus `tanh(offset) * 0.5 * stride`. Ordinary assignment stores offset 0, so the reference is the cell center. Fallback assignment stores the offset that moves the reference to the object center. Decode and assignment use the same rule.

The backbone is fully convolutional (stem stride 2, then four stages of stride 2), uses GroupNorm, and has no absolute position embedding. Parameter shapes do not depend on the canvas. A canvas that is a multiple of 32 produces maps of size `input / stride`. A forward of the B1 checkpoint confirmed that:

| Canvas | Stride 4 | Stride 8 | Stride 16 | Stride 32 |
| --- | --- | --- | --- | --- |
| 640 | 160×160 | 80×80 | 40×40 | 20×20 |
| 960 | 240×240 | 120×120 | 60×60 | 30×30 |

Letterbox scale is `min(canvas / width, canvas / height)`. Growing the canvas from 640 to 960 multiplies that scale by 960/640 = 1.5, so the same source object occupies 1.5× more canvas pixels. If the frozen head emits the same stride-unit distance and the center stays put, the decoded box is the training-resolution box, while the truth is 1.5× larger. The IoU of a box with the copy scaled about its center by 640/960 is exactly 4/9 ≈ 0.4444, which is below the AP50 threshold of 0.50. `centered_scale_iou` locks that identity.

That identity is the special case of an unchanged distance. A bounded forward shows the real head is close to it and is not identical to it. Eight validation images were run at 640 and at 960 with `align_corners=True`, which is the sampler Campaigns A, B1, and B3 actually trained and scored. The images are the first four validation rows that contain an aircraft, then the first four rows that contain a cone and were not already in that set (dataset indexes 0 through 7). There are 15 aircraft boxes. The best post-NMS same-class box was compared in source pixels after the letterbox inverse. Width ratios use the 13 boxes whose best IoU was at least 0.05 at both canvases. The IoU median is over all 15, including the near-misses.

| | 640 | 960 |
| --- | --- | --- |
| Aircraft with IoU ≥ 0.50 | 13 of 15 | 2 of 15 |
| Median best-match IoU | 0.5380 | 0.3937 |
| Median predicted width / truth width | 1.1135 | 0.7526 |

For the 13 aircraft that had a usable match at both resolutions, the median of `(width_960 / width_640)` is 0.7127. The fixed-distance value is 0.6667. Eleven of the thirteen ratios lie between 0.538 and 0.855. Two are 1.034 and 1.073, so those objects did not shrink. Center error relative to truth width also moved, in both directions. The features are resampled: the object covers more cells, and the receptive field covers a smaller fraction of it. The collapse of large-object AP50 is this scale shift. It is visible on the best surviving box, before NMS is asked to explain it.

The maximum side a cell can represent is `reg_max * stride` canvas pixels: 128, 256, 512, and 1024. Sides outside `[0, reg_max]` are unmatched. They are not clamped. Distribution focal loss raises if a target falls outside the bins. At inference the head can still place its probability on the extreme bins, which caps the decoded side at that maximum. A source object whose canvas side grows by 1.5 can leave a level that could represent it at 640. That limit matters for training assignment. The frozen 960 score does not run assignment.

### Cone AP50 and the localization census measure different gates

Ranked AP50 has no confidence floor. A same-class box at IoU ≥ 0.50 with score 0.02 still enters the precision-recall curve. The cone census row "IoU ≥ 0.50 and score ≥ 0.50" is a confidence gate. At B3 update 2000 the 289 validation cones split as 88 with no overlap (IoU < 0.10), 40 with a same-class overlap below 0.50, 1 with IoU ≥ 0.50 and score < 0.05, 148 with IoU ≥ 0.50 and score ≥ 0.05, and 12 whose best overlap was another class. That sums to 289. Zero of those cones had score ≥ 0.50. Cone AP50 0.0018473141854592572 is the ranked score of the low-confidence matches, and it matched a cone-only recomputation from the saved predictions.

The new unit test scores an identical cone pair at confidence 0.02 and requires per-class AP50 above 0.5. The census and the AP are consistent.

### Where the 32 probed cones actually fail

`audit_candidates` records, for each ground-truth box, the best same-class IoU before the per-level top-k, after that top-k, and after class-aware NMS. On the same eight images, 32 cones:

| Reason | 640 | 960 |
| --- | --- | --- |
| No candidate (pre-NMS IoU < 0.10) | 1 | 0 |
| Weak localization (pre-NMS IoU < 0.50) | 9 | 7 |
| Removed by top-k | 8 | 7 |
| Removed by NMS | 3 | 6 |
| Localized, score < 0.05 | 9 | 4 |
| Ranked, score in [0.05, 0.50) | 2 | 8 |

Pre-NMS IoU is often above 0.50 at both canvases. Missed cones on this sample are a mixture of weak localization, the 300-candidate cap, NMS, and low classification score. Top-k removals did not increase with resolution here (8 then 7), so candidate density is not the explanation of the 640→960 AP drop. NMS removals rose from 3 to 6. That sample is too small to treat as a validation rate. It is large enough to show that a single cause does not cover the cones.

Evaluation top-k is 300 candidates per class per feature level, then NMS keeps 300 per class. The cap does not grow with the canvas. Stride-4 cells grow from 25,600 at 640 to 57,600 at 960, so more cells compete for the same 300 slots. On this sample the cap was already binding at 640.

### Letterbox sampling disagreed with the box scale

`apply_letterbox` and `invert_letterbox` scale by `resized / source`. They are exact inverses. Campaigns A, B1, and B3 resampled the image with bilinear `align_corners=True`, whose sample positions follow `(source - 1) / (resized - 1)`. For a 1920-pixel side the two sample grids differ by at most 1.0 source pixel at canvas 640 and 0.5 source pixel at canvas 960. The error is largest at the far edge and is smaller at 960 than at 640, so it cannot produce the AP drop. It is still a real image/box mismatch, and it is largest, relative to the object, on a small cone.

The default is now `align_corners=False`, which samples by `resized / source`. `align_corners=True` remains available and is what a reproduction of the published pixels must pass. The 640-versus-960 probe above used `True`.

### Published size AP is canvas area

Official validation decoded and scored both predictions and truths in the letterboxed canvas. The callback never passed the letterbox frame, so neither side was inverted. AP50 is approximately invariant under a uniform scale, which is why this shared frame does not create the 640→960 AP drop. Size bins are not invariant. They use box area with cuts at 32² and 96². A 1.5× canvas multiplies area by 2.25, so the same source object can change bins. The published small, medium, and large APs are canvas-space. They must stay labeled that way.

`decode_batch` now passes the letterbox through. Predictions, truths, and ignore boxes are inverted with the same frame. A missing frame leaves that image in canvas coordinates, which is the historical behavior and the behavior of tests that do not supply a frame. Future runs that supply the frame report source-image boxes. Those numbers are not comparable, bin by bin, with the published canvas-space size APs. Saved prediction caches do not store the letterbox, so this phase did not rescore history.

## Rejected hypotheses

- A broken feature-pyramid stride. The maps are exactly `input / stride` at both canvases, and the B1 state dict loads into a fresh Base model with 14,358,116 finite parameters.
- A coordinate-frame bug that scored 960 boxes in a 640 frame. Both sides of every published score were in that run's own canvas. The letterbox inverse is an exact round trip. The probe's source-space width ratios still shrink.
- The `align_corners=True` sampler as the cause of the AP drop. Its error is at most one source pixel and is smaller at 960.
- A formula error in quality focal loss, distribution focal loss, GIoU, or the two IoU implementations. Quality focal loss is `|y − σ(logit)|^γ` times binary cross-entropy with logits, `γ = 2`. The positive target is the detached IoU of the decoded box. Distribution focal loss interpolates the two neighboring bins and refuses a target outside `[0, reg_max]`. The softmax expectation of a one-hot bin is that bin index, and `level_boxes` multiplies it by the stride. `box_iou` in `v1/geometry.py` matches the evaluator. Synthetic losses back-propagate finite gradients.
- The cone census as evidence that cone AP50 is computed wrong. The zero count is the score ≥ 0.50 gate. Ranked AP50 has no such gate.
- Assignment size ranges as the cause of the initialization drop. Assignment runs at training time. The 960 initialization score is a frozen forward.

## Unresolved hypotheses

- How close the full validation set is to the eight-image probe. Thirteen of fifteen aircraft falling through IoU 0.50 is consistent with the published large-object drop. It is not a second official score. A full forward was not authorized.
- Why two of the thirteen aircraft grew slightly instead of shrinking. That is feature resampling on top of the stride-unit decode, and eight images cannot separate those objects into a class of failure.
- How often top-k or NMS, rather than the best box's own IoU, removes a validation cone. The B3 prediction caches are post-NMS. The probe covers 32 cones. `audit_candidates` is the tool for a later bounded pass.
- How much of B3's training trajectory is the 0.01 size-range bonus, how much is `reg_max` representability in canvas pixels, and how much is the zoom crop. Those three moved together. This phase did not retrain.
- A source-space rescore of Campaigns A, B1, and B3. The caches do not store letterbox frames. Rebuilding them would be a full validation.

## Mathematical and architectural defects

Confirmed defects:

1. Image resampling and box geometry used different scales (`align_corners=True` versus `resized / source`).
2. The validation callback scored the canvas and the written protocol described source-image coordinates. Size AP inherited that canvas.

Reviewed and left as they are, because the mathematics matches the implementation:

- Classification is quality focal loss on the supervised channels. Other classes at a positive cell are negatives. Ignore regions and unsupervised classes stay out of the negative set. The background strategy used in the campaigns is `hard_negative_per_class` with ratio 3. On each level of each image, a class keeps `3 * max(positives, 1)` hard negatives, so a class with no positive on that level still contributes three.
- Positive classification is a weighted mean. The weight mass is the denominator, so a micro-batch whose positives share one class cancels a constant class weight. That is the weighted-mean identity, and it is why B1's class weights did not rebalance a single-class batch.
- Localization is GIoU, summed over positive cells and divided by the positive-cell count. Distribution focal loss is divided by that count and by 4 (four sides). The auxiliary offset is divided by the count and by 2. Coefficients are `λ_cls = 1`, `λ_IoU = 2`, `λ_DFL = 0.5`, `λ_aux = 1`.
- The positive classification target is the detached IoU. A scale error therefore lowers the classification target until the box catches up. With peak learning rate 1e-5, B3's aircraft AP50 recovered from 0.0868 to 0.2204 and remained below B1's 0.3271. That coupling is GFL, and it tells Phase 2 that confidence will not lead the regression.
- Overlapping objects share a cell only through an explicit contest. The higher-scoring object keeps the cell. The other object increments the collision count and can be left with no cell if every candidate was taken. One cell has one class label.
- `SIZE_RANGES` are absolute canvas pixels, `(0, 64]`, `(64, 128]`, `(128, 256]`, `(256, ∞)`, and they add 0.01 to the geometric score of the preferred level. They do not exclude other levels. The hard limit is representability. A 1.5× canvas moves the preferred range and can push a side past `reg_max` on a finer stride. Inference does not use this. B3 training did.

No loss was added. No width, depth, or `reg_max` was changed.

## Implemented fixes

- `letterbox_image` defaults to `align_corners=False`. Pass `True` to reproduce historical pixels.
- `decode_batch` forwards per-image letterboxes into `decode_detections` and inverts truths and ignore boxes with the same frame.
- `centered_scale_iou` records the 4/9 identity used above.
- `audit_candidates` reports pre-top-k, post-top-k, and post-NMS IoU for each ground-truth box, with the same pad-center drop `decode_detections` uses when a letterbox is supplied. `classify_detection` assigns one mutually exclusive reason.

## Files changed

- `backend/app/research/airportvisionnet/v1/dataset.py`
- `backend/app/research/airportvisionnet/v1/validation.py`
- `backend/app/research/airportvisionnet/v1/geometry.py`
- `backend/app/research/airportvisionnet/v1/candidate_audit.py`
- `backend/tests/test_airportvisionnet_v1_phase1.py`
- `docs/research/airportvisionnet-v1.1-phase1-architecture-audit.md`

The eight-image probe script and its JSON live under `backend/runs/airportvisionnet-v1/` and are not part of the commit. Checkpoints were not rewritten.

## Regression test results

`python -m pytest tests/test_airportvisionnet_v1_phase1.py -q` — 8 passed, exit code 0.

The tests cover:

- `centered_scale_iou(640/960) = 4/9` and that value is below 0.50.
- A letterbox spike whose pixel peak matches the box-mapped center within half a pixel when `align_corners=False`, and a different canvas when `align_corners=True`.
- `decode_batch` inverting predictions and truths together when a letterbox is present, and leaving both in the canvas when the frame is absent.
- An exact source round trip through a non-square letterbox.
- Distribution focal loss: finite gradient, one-hot expectation equal to the bin index, and that index decoded as `center - bin * stride`.
- Quality focal loss: a saturated positive target is below 1e-6, and a soft IoU target has a finite gradient.
- A score of 0.02 on a perfect cone match still yields cone AP50 above 0.5.
- A synthetic map where the true cell is dropped by top-k, and the same map where a kept low score is reported as ranked below 0.50.

## Remaining risks

- A future score of the B1 weights with the new default sampler will not bitwise-match the published metrics. Historical reproduction requires `align_corners=True`.
- Future validation that receives a letterbox reports source-image boxes and drops padding-center candidates before top-k. Published A, B1, and B3 numbers are canvas-space and included those candidates. The AP change from the pad filter is unmeasured. Size AP must not be compared across the two frames.
- The probe is eight images and 32 cones. It supports the scale-shift account of the large-object drop. It does not replace a validation census.
- Component gradients were checked on synthetic logits. This phase did not run a backward through a real airport image.
- Quality focal loss will keep suppressing the classification target while the stride-unit distances are wrong for the canvas. Another short run at 960 with the same head will meet the same coupling.

## Phase 2 recommendations

Keep B1 update-2000 as the reference detector. Do not raise capacity or `reg_max` until a model that is trained at the canvas it is scored on recovers aircraft IoU. The parameter counts stay 14,358,116, 23,449,904, and 40,880,624 until that recovery is demonstrated.

Adapt the distances to the target canvas before joint training. A multi-resolution schedule, or a regression-only adaptation at 960, matches the defect: the head's unit is the stride, and the canvas changed under it. Confidence is tied to detached IoU, so it should not be expected to rise first.

If assignment stays in canvas pixels, scale `SIZE_RANGES` by `canvas / 640`, or express them in stride units. The 0.01 bonus is a weak preference. The representable side `reg_max * stride` is the hard one, and it is also in canvas pixels. Changing either is a training-semantics change and needs its own regression tests. It does not repair the published 960 initialization score, because that score never assigned targets.

Call `audit_candidates` on a small, declared set of validation images before the next campaign, with `align_corners` recorded. Separate weak localization, top-k, NMS, and low score before changing the 300-candidate cap. That cap is an evaluation contract. This phase did not tune it.

Score new runs in source space and label them as such. Leave the published canvas-space tables unchanged. Any comparison of small-object AP across 640 and 960 has to say which frame the area was measured in.
