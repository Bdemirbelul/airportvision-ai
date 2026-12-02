# AirportVisionNet 0.1

Status: implemented. The production runtime remains YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence 1.1.

The research note proposed initializing the backbone from YOLO11m. This implementation does not import Ultralytics and does not load those weights. The data flow follows the note: a stride pyramid, an FPN-style sum, a detection head, and a semantic head on the shared features. Convolution, residual blocks, FPN addition, focal loss, GIoU, and cross-entropy are established methods. They are not claimed as new mathematics.

The airport-specific rule is the supervision mask. A missing task, a class the source does not annotate, a quarantined box, and an unlabeled pixel contribute nothing.

## Implemented network

Code: `backend/app/research/airportvisionnet/model.py`, class `AirportVisionNet`.

Input `X` has shape `N × 3 × H × W`, with `H` and `W` divisible by 32.

| Tensor | Stride | Operation |
| --- | ---: | --- |
| `C2` | 4 | two stride-2 3×3 convolutions, each followed by batch norm and SiLU |
| `C3` | 8 | stride-2 convolution and one residual block |
| `C4` | 16 | stride-2 convolution and one residual block |
| `C5` | 32 | stride-2 convolution and one residual block |

A residual block is `Y = SiLU(X + BN(Conv(SiLU(BN(Conv(X))))))`.

The small configuration has 414,138 parameters. One 320×320 forward counted 455,904,000 convolution multiply and add operations. Batch-norm and interpolation are not in that count. On an RTX 5070 Ti the 40-step micro run peaked at 69,201,920 bytes of allocated CUDA memory.

Fusion, in `FeaturePyramid`:

`P_i = Conv_1x1(C_i)`

`F_i = Conv_3x3(P_i + Upsample(P_{i+1}))`

`F_5 = Conv_3x3(P_5)`

`Upsample` is nearest-neighbor to the finer map. This is the FPN sum from the research note. Channels in the small configuration are 16 at stride 4, then 32, 64, and 96, fused to 32 channels.

Detection uses `F3`, `F4`, and `F5` (strides 8, 16, and 32). Each head emits

- `B`, shape `N × 4 × H_s × W_s`, distances `(l, t, r, b)` in stride units, constrained by `exp(clamp(z, -4, 4))`
- `O`, shape `N × 1 × H_s × W_s`, objectness logit
- `Q`, shape `N × 18 × H_s × W_s`, independent class logits

The 18 classes are the verified detection classes. Person is not one of them. Worker remains worker. Ground-support-equipment is not one of them.

A cell center is `((j + 1/2) s, (i + 1/2) s)`. The decoded box is

`x1 = cx - l s`, `y1 = cy - t s`, `x2 = cx + r s`, `y2 = cy + b s`.

Segmentation uses `F2` at stride 4:

`S = Conv_1x1(F2)`, shape `N × 5 × H/4 × W/4`.

The five channels are aircraft, tug, worker, safety-vest, and cone. There is no background channel. Instance polygons are rasterized first and then reduced to this semantic map. The head does not emit an instance id.

## Assignment

Code: `assign_level` in `targets.py`.

A location inside a supervised box is positive for that box. If several boxes contain it, the smaller box wins. A box that contains no location is assigned to the nearest location when that location is within `1.5 s`. A location inside a quarantined box, and not inside a supervised box, has weight 0. Every remaining location is a negative for objectness and for the classes that source lists as annotated.

`supervised_c = 1` only when class `c` is in the source label set. Diploma-2 does not supervise worker. Ground Operations does not supervise jet-bridge. A class with `supervised_c = 0` is neither a positive nor a negative.

## Losses

Code: `airportvision_loss` in `loss.py`.

Focal classification, the established form, on supervised class logits:

`FL(q, y) = α_t (1 - p_t)^γ BCE(q, y)`

with `γ = 2` and `α = 0.25`. `L_cls` is the sum of `FL` over locations and classes whose weight is 1.

Localization is generalized IoU on positive locations only:

`L_box = Σ (1 - GIoU(decoded, target))`

Objectness is binary cross-entropy. Ignored locations are multiplied by 0.

`N_pos` is the number of positive locations. If the batch has detection samples,

`L_det = (L_cls + L_box + L_obj) / max(1, N_pos)`

If it has none, `L_det = 0` and the detection parameters receive no loss.

Semantic masks use the ignore index 255. A stride-4 cell is supervised only when all 16 pixels share one class and that class is not ignore. Otherwise the cell is ignore.

`L_seg = Σ_{valid} CE(S, y) / max(1, N_valid)`

If no pixel is valid, `L_seg = 0`.

`L = m_det L_det + m_seg L_seg`

`m_det` is 1 when the batch contains a detection sample. `m_seg` is 1 when at least one segmentation pixel is valid. A missing task adds nothing, including no gradient.

## Inference

`decode_detections` keeps cells whose objectness and class score both exceed a threshold, multiplies those scores, and applies class-wise NMS. NMS is established post-processing. It is not a trained layer.

## What is not in this version

Temporal state, Sobel inputs, texture, optical flow, RANSAC, Theil–Sen, and activity accumulation stay outside the network, as the research note says. No attention block was added.
