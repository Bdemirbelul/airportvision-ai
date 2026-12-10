# AirportVisionNet v1.0 — Vision, motion, and temporal contracts

This note covers the modules added beside the RGB detector. The detector's own score, loss, and assignment are in `airportvisionnet-v1.0-mathematics.md`. Nothing here was trained. No airport dataset was loaded to check these routines. The tests use generated tensors.

The RGB network stays usable on its own. `AirportVisionNetV1.forward` does not call image processing, motion, temporal fusion, tracking, or zones. `VisionPipeline.observe` does not call the network. Its `detections` field is `None`.

```text
RGB frame
  -> grayscale, edges, filters
  -> optional motion mask, background, camera fit, optical flow
  -> SpatialEvidence
  -> optional TemporalFusion on feature maps the caller already has
  -> detections only if the caller supplies them
  -> ResearchTracker
  -> configured zones and an activity label
```

## Tensor contracts

| Tensor | Layout | Range and meaning |
| --- | --- | --- |
| RGB frame | `(3, H, W)` or `(B, 3, H, W)`, RGB channel order | Float. Filters treat `[0, 1]` as the documented intensity range |
| Grayscale | `(H, W)` | Same range. A tensor with no length-3 axis is already gray |
| Mask | `(H, W)` boolean or numeric | Foreground is `> 0` |
| Flow | `(B, 2, H, W)` or `(N, 2)` | Pixels, x then y. Content motion from the previous frame to the current frame |
| Feature map | `(B, C, H, W)` | A pyramid level. The temporal module warps one level at a time |
| Boxes | `(N, 4)` xyxy | Canvas pixels unless a letterbox inverse has been applied |
| Zone polygon | `(V, 2)` xy | The coordinate system the caller configured. Not a geodetic airport frame |
| Homography | `(3, 3)` | Applied only when the caller passes one |

Coordinate maps:

- Source xy to letterbox canvas: `scale * xy + (pad_x, pad_y)`, with `scale` taken from the resized size over the source size.
- Canvas xy to a feature cell: `floor(x / stride), floor(y / stride)`.
- Cell `(row, col)` back to the canvas: `((col + 1/2) stride, (row + 1/2) stride)`.
- A dense field is resized with bilinear interpolation and `align_corners=True` when a motion map must match a pyramid level.

`SpatialEvidence` holds RGB, gray, Sobel magnitude, Sobel orientation, local contrast, local standard deviation, and optional motion magnitude, direction, and confidence. `FeatureAdapter` is a 1×1 convolution, zero-initialized. The detector does not concatenate this bundle and does not call the adapter.

## Color and intensity

Default luminance, Rec. 601, RGB order:

```text
Y = 0.299 R + 0.587 G + 0.114 B
```

The coefficients are arguments. Histogram equalization and Otsu use 256 bins on `[0, 1]`. The value 1 falls in the last bin. Local contrast equalizes each tile after clipping bins above `clip_limit` times the mean bin and redistributing the excess. Tile borders are not blended.

Brightness is the mean of `Y`. Contrast is the population standard deviation.

## Filters

The 1-D Gaussian is `exp(-0.5 (x / σ)^2)`, normalized to sum to 1, and applied separably. The default boundary is reflect. The median is the middle order statistic of an odd window. The bilateral weight is

```text
w(p, q) = exp(-||p - q||^2 / (2 σ_s^2)) exp(-(I(p) - I(q))^2 / (2 σ_r^2))
```

Temporal smoothing is causal: `A_t = (1 - α) A_{t-1} + α I_t`.

## Edges

```text
Gx = I * Sx
Gy = I * Sy
magnitude = sqrt(Gx^2 + Gy^2)
orientation = atan2(Gy, Gx)
```

`Sx` is `[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]` and `Sy` is `[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]`. The Laplacian kernel is `[[0, 1, 0], [1, -4, 1], [0, 1, 0]]`.

Canny smooths with the Gaussian, suppresses non-maximum responses along the quantized gradient, and grows strong pixels (`magnitude >= high`) through weak pixels (`magnitude >= low`). The result is an edge map, not an object class.

## Thresholds and morphology

A fixed threshold keeps `Y >= t`. An adaptive threshold keeps a pixel above its local mean by an offset. Otsu maximizes the between-class variance of the histogram. Erosion is a minimum filter and dilation is a maximum filter on a filled square. Opening is erosion then dilation. Closing is dilation then erosion. The morphological gradient is their difference.

Connected components use 4-connectivity. Each component reports area, centroid, and bounding box. A component is a region of a mask. It is not an aircraft.

## Motion

Consecutive frames, causal:

```text
G_t = grayscale(I_t)
D_t = |G_t - G_{t-1}|
M_t = 1[D_t > τ]
```

`τ` may be a constant or `mean(D) + σ std(D)`. An optional opening and closing clean a 2-D mask. The mask stores its timestamp, the previous timestamp, the threshold that was used, and the coordinate system.

Three-frame difference requires `I_{t+1}` and is marked `causal=False`. It is not used by the causal pipeline.

An exponential background updates with step `α` on background pixels and `foreground_alpha` on pixels the caller marks as foreground. The default foreground step is 0, so a parked object is not absorbed. `reset` drops the estimate after a lighting change or a cut. The running-average model holds the same pixels out of the count.

## Camera motion

Correspondences are xy points. The fit is affine, `dst ≈ src @ A^T + t`, solved by least squares and RANSAC. The result carries an inlier ratio. If there are fewer than three points, the fit is singular, or the inlier ratio is below the threshold, `accepted` is false and `uncertain` is true. `register_frame` then returns no warped image. An uncertain fit must not be read as aircraft motion.

A 3×3 homography is a separate operation. It is applied only to a matrix the caller supplies. This package does not estimate a homography and does not invent airport coordinates.

## Optical flow

Inside a window, Lucas-Kanade solves

```text
[ sum Ix^2    sum Ix Iy ] [u]   [ -sum Ix It ]
[ sum Ix Iy   sum Iy^2  ] [v] = [ -sum Iy It ]
```

with `It = I_t - I_{t-1}` and `Ix, Iy` the Sobel responses. Confidence is the smaller eigenvalue of that 2×2 matrix. Pyramidal flow repeats the solve from a coarse Gaussian pyramid to the fine image, doubling the displacement at each finer level. Forward-backward consistency rejects a vector whose reverse solve does not return within 1.5 pixels. Dense flow runs the pyramidal solver on a grid and writes those vectors into a full-resolution field. Pixels that were not sampled stay zero. There is no pretrained neural flow model.

## Temporal fusion

For one feature level,

```text
F_fused = F_current + gate * Residual(warp(F_previous, flow))
gate = sigmoid(W_g F_current + b_g)
```

`warp` samples the previous map at `current_xy - flow`. The residual convolution and the motion projection are initialized at 0. The gate bias is -4, so a fresh module returns `F_current` exactly. A missing previous map, a null flow, `valid=False`, or `CausalTemporal.reset` also returns `F_current` and does not read a future frame.

The module is not part of Base, Large, or XL. Parameter counts, measured by instantiation:

| Fused width | Parameters | Where that width is used |
| ---: | ---: | --- |
| 160 | 256,960 | Base |
| 192 | 369,792 | Large |
| 224 | 503,104 | XL |

The formula is `10 C^2 + 6 C`.

## Tracking

The research tracker is not production ByteTrack.

The Kalman state is `(cx, cy, vx, vy)` in the image plane. Prediction is

```text
cx' = cx + vx dt
cy' = cy + vy dt
```

`vx, vy` are pixels per unit time. They are not a ground speed. `world_velocity` is computed only when the caller passes a homography, as the mapped displacement divided by `dt`. Otherwise it is `None`.

Association minimizes `λ_IoU (1 - IoU) + λ_motion ||center difference||` with the Hungarian algorithm. Pairs with no overlap and a center gap beyond the gate receive a large cost and are left unmatched. A track that misses detections becomes `lost` and is still predicted until `max_missed`. A later match can confirm it again. New tracks start as `tentative`.

## Zones and activity

`point_in_polygon` is the even-odd test. Membership, entry, and exit use the polygons the caller configured. Kinds used by the activity rules are `stand`, `taxiway`, and `runway`.

| State | Required evidence |
| --- | --- |
| unknown | no speed, or a speed between the stationary and moving thresholds |
| stationary | image speed at or below the stationary threshold, no more specific zone |
| parked | a stand polygon and a low image speed |
| taxiing | a taxiway polygon and image speed above the moving threshold |
| moving | image speed above the moving threshold, without a supported landing or takeoff claim |
| potential takeoff | a runway polygon, at least `min_frames` of history, and velocity aligned with a configured axis |
| potential landing | the same, with velocity opposed to that axis |

Motion without a runway, or runway motion with too little history or no axis, stays `moving`. Each estimate carries an uncertainty in `[0, 1]` and a tuple of evidence strings.

## Known limitations

- Local contrast does not blend across tiles.
- Morphology uses a square element, not an arbitrary structuring element.
- Connected components are 4-connected and run on the CPU.
- Dense flow does not interpolate between sample points.
- Camera estimation is affine. A homography must be supplied; it is not fitted.
- Three-frame difference looks one frame ahead and is labeled non-causal.
- The temporal branch is not in the RGB forward and has not been trained. At initialization it cannot change the current features.
- The research tracker does not replace ByteTrack and does not emit a physical speed on its own.
- Zone labels are only as meaningful as the polygons and axis the caller configured.

## Future training

Training stays locked until the project owner authorizes it. The first authorized loop should train the RGB detector with `background_strategy="quality_focal"` and the fixed loss weights. It should not attach `TemporalFusion` until that RGB model exists. Evaluation ranking should use `evaluation_decode_config`, which does not apply the 0.05 operational threshold and does not clip before scoring. No AP50 number in a later report should be computed by running the untrained weights on the airport set.
