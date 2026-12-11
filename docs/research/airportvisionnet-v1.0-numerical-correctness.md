# AirportVisionNet v1.0 — Numerical correctness

No optimizer updated a weight. The checks use the toy network and a one-parameter module.

## Classification

`M(i, c)` comes from the dataset source map. Verified foreground and verified background of a supervised class enter quality focal loss. An unsupervised class is absent from both sums, so its classification-convolution slice receives a zero gradient. Padding and quarantine boxes are ignore regions and are removed from the negative set by assignment. A missing annotation is an all-false `M`, not an empty scene. A verified-empty image keeps `M` for the source classes and contributes background.

`Z+` counts supervised positive class-cells. `Z-` counts supervised negative class-cells. Each sum is divided by its own count. A zero count drops that term. The loss stays in FP32 after the logits are cast with `.float()`, including the geometry, IoU, and distributional terms.

## Accumulation

For accumulation `K`, the backward tensor is `L / K`. Two finite micro-batches of a scalar loss therefore leave a gradient of 1 before the step. A non-finite micro-batch between them discards the open window, so the following pair is a new window. AMP overflow is a scaler whose `step` returns `False`: gradients were unscaled, the optimizer step is not counted, and the scheduler does not move.

## Precision

`amp_plan("off")` uses no autocast and no scaler. `fp16` on CPU raises. `fp16` on CUDA autocasts and scales. `bf16` on a device that supports it autocasts and does not scale. The synthetic suite did not launch a CUDA training step. A CUDA device transfer of one synthetic batch checks that labels stay `long` and the supervision mask stays boolean.

## Coordinates

Canvas boxes return to the source with one `invert_letterbox`. Applying it twice is not part of inference. A segmentation label map is cropped to the content rectangle before the nearest resize, so pad labels do not become source classes. Forward flow is still `current - forward` inside the warp. That is exact for a constant translation and an approximation otherwise. Pixels without a flow are not a temporal penalty.
