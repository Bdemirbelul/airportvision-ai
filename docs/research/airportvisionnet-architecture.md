# AirportVisionNet architecture proposal

Status: proposed. No AirportVisionNet checkpoint exists. No experiment in the matrix has been trained. The production runtime remains YOLO11m plus AirportVision-Seg v2 plus ByteTrack plus Scene Intelligence.

The final system is specified as one network. YOLO11m is the source of the backbone and of the pretrained weights, and it is the controlled baseline. Classical tracking, geometry, and robust estimation stay outside that network unless an ablation shows a differentiable version earns its place.

## What is already observed

These observations are the reason a component is even proposed. None of them is a measured detection AP. The 24-frame set has no approved ground truth, so a miss rate cannot be stated.

- The recall frame list records sampling notes for multiple aircraft, distant aircraft, and occlusion. The notes are not verified boxes.
- Production detection and production segmentation are two networks. The segmentation classes are AeroScapes classes, not runway, taxiway, apron, terminal, or aircraft.
- Activity motion uses Theil–Sen outside the detector. Heading reliability is a diagnostic, not a learned feature.
- AVSS and AeroScapes use names that must not be merged. That is a data problem before it is an architecture problem.

A component below is a hypothesis. The required ablation is the only acceptable evidence that it helps.

## Target network

One module, initialized from YOLO11m:

1. Backbone taken from YOLO11m, with its pretrained weights as the initialization.
2. A multi-scale fusion block on the backbone feature pyramid.
3. A detection head for the airport instance classes that have approved boxes.
4. A segmentation head on the same fused features, for airport surface classes that have approved masks.
5. Optional temporal fusion with an explicit state tensor. The state is reset at the start of a video and is not a hidden global.

ByteTrack, zone assignment, homography, RANSAC, and Theil–Sen remain deterministic scene reasoning around the network. They are not described as layers.

## Proposed contributions

### Multi-scale spatial fusion

Addresses the unquantified small and distant aircraft notes in the recall frame list.

1. Formulation: given pyramid maps `P3, P4, P5`, `F_i = Conv(P_i) + Upsample(Conv(P_{i+1}))` for the two finer maps, then a 1×1 projection. This is a FPN-style sum, not a new detector family.
2. Input and output: feature maps in, feature maps out. No boxes.
3. Dimensions: channels stay at the YOLO11m neck width. Spatial size doubles on upsample. Exact channel counts are taken from the loaded YOLO11m graph at implementation time, not invented here.
4. Integration: between the YOLO11m backbone and both heads.
5. Complexity: a constant number of 1×1 and 3×3 convolutions per scale, linear in the number of pixels at that scale.
6. Differentiable: yes.
7. Place: inside the trainable network.
8. Expected benefit: higher recall on objects that occupy few pixels. Unmeasured.
9. Ablation: Experiment C against Experiment B on the same approved split. Report AP by the small, medium, and large pixel-area buckets. Do not claim a gain from the formula alone.

### Integrated segmentation head

Addresses the current second network, whose classes are not airport surfaces.

1. Formulation: `S = softmax(Conv_1x1(F))` over the segmentation classes, trained with cross-entropy on approved masks. Background is one of those classes, not a detection class.
2. Input and output: fused features in, a class probability per pixel out.
3. Dimensions: output `N × C × H × W`, where `C` is the approved segmentation vocabulary and `H, W` match the finest fused map.
4. Integration: a second head on `F`, sharing the backbone with detection.
5. Complexity: one 1×1 convolution, linear in pixels and classes.
6. Differentiable: yes.
7. Place: inside the trainable network.
8. Expected benefit: one forward pass instead of YOLO11m followed by AirportVision-Seg v2, and a vocabulary that can include runway and apron once those masks exist. Unmeasured.
9. Ablation: Experiment D against Experiment C. Compare detection AP and segmentation mIoU. A drop in detection AP means the shared head is not accepted.

### Optional temporal state

Addresses the fact that identity and motion are currently computed after the detector, with no learned temporal feature.

1. Formulation: `H_t = Conv([F_t, Warp(H_{t-1}, flow_or_identity)])`. `H_0 = 0`. The warp uses a stored flow field or a zero flow. The state is an input, not an implicit buffer.
2. Input and output: current features and the previous state in, the next state and a detection head input out.
3. Dimensions: `H_t` matches `F_t`. The caller stores one state per video, not per track.
4. Integration: after fusion, before the detection head. Disabled when the state is absent, which is the image-benchmark path.
5. Complexity: one convolution plus a warp. The warp is linear in pixels.
6. Differentiable: the convolution is. A frozen optical-flow warp is not a learned layer. If flow is computed by a frozen operator, gradients stop at the warp unless the flow itself is learned.
7. Place: the state update can sit inside the network. Optical flow, if used, stays an external input until its own ablation.
8. Expected benefit: fewer missed aircraft across a short gap. Unmeasured. It can also smear a parked aircraft. That is why it is optional.
9. Ablation: Experiment E against Experiment D, video-grouped so adjacent frames are not split across train and test.

### Sobel and Laplacian edge maps

Addresses the possibility of loose boxes. Boundary error has not been measured, because no approved box exists.

1. Formulation: Sobel `G_x`, `G_y` with the 3×3 kernels, magnitude `sqrt(G_x^2 + G_y^2)`. Laplacian is the 3×3 second-difference kernel.
2. Input and output: one grayscale image in, two edge maps out.
3. Dimensions: `H × W` each, in pixel coordinates of the input frame.
4. Integration: only as an extra input channel if Experiment C is extended. Not part of the first fusion block.
5. Complexity: a few additions per pixel.
6. Differentiable: the convolution is. A hand-tuned threshold on the magnitude is not.
7. Place: if the kernels stay fixed and the network reads the maps, they are a fixed preprocess, not a learned layer. They may instead be the first convolution if the weights are free.
8. Expected benefit: unknown. Edges also fire on painted markings and windows.
9. Ablation: add the maps to Experiment C only after approved boxes exist, and compare AP75. If AP75 does not rise, leave the maps out.

### Local texture

Addresses infrastructure false positives. Those false positives have not been counted.

1. Formulation: mean and variance in a `k × k` window, `variance = E[x^2] - (E[x])^2`.
2. Input and output: grayscale image in, two maps out.
3. Dimensions: `H × W`.
4. Integration: not in the first network. There is no measured false-positive class to attach it to.
5. Complexity: linear in pixels for a box-filter implementation.
6. Differentiable: yes, as a fixed window statistic.
7. Place: outside, unless a later ablation promotes it to an input channel.
8. Expected benefit: not claimed.
9. Ablation: deferred until verified false positives are categorized as infrastructure rather than aircraft.

### Optical flow

1. Formulation: a displacement field `(u, v)` such that `I_t(x, y) ≈ I_{t-1}(x - u, y - v)`.
2. Input and output: two frames in, a two-channel field out.
3. Dimensions: pixel coordinates of the frame.
4. Integration: an input to the temporal warp. Not a detection output.
5. Complexity: depends on the chosen flow algorithm. A learned flow network is a second model and is out of scope.
6. Differentiable: only if the chosen estimator is differentiable. A classical flow method used as a frozen input is not a layer.
7. Place: outside the trainable network.
8. Expected benefit: a motion cue for the temporal state. Unmeasured. Camera motion can dominate object motion.
9. Ablation: Experiment E with flow against Experiment E with zero flow.

### RANSAC and homography

1. Formulation: a plane map `p' ~ H p` estimated by repeated minimal samples, keeping the transform with the most inliers.
2. Input and output: point correspondences in, a 3×3 matrix or a failure out.
3. Dimensions: image pixels to a chosen plane. The current calibration is unset, so there is no measured plane.
4. Integration: scene reasoning after detection, for a zone or a map. Not a head.
5. Complexity: proportional to the number of trials times the number of points.
6. Differentiable: no.
7. Place: outside the network. Already the role of the geometric tools. Not a learned layer.
8. Expected benefit: a stable camera frame for zones. It does not create aircraft boxes.
9. Ablation: none inside AirportVisionNet. A geometry change is judged by projection error on a calibrated camera, which this repository does not have.

### Theil–Sen

1. Formulation: the median of pairwise slopes, already implemented as the production trajectory estimator.
2. Input and output: a track's center positions in, a robust velocity out.
3. Dimensions: image pixels per frame.
4. Integration: after tracking. It reads boxes. It does not change the network.
5. Complexity: quadratic in the number of samples inside the window.
6. Differentiable: no.
7. Place: outside the network. Calling it a layer would be false.
8. Expected benefit: already in production for activity, not for detection AP.
9. Ablation: the existing estimator comparison. It is not part of Experiment C, D, E, or F.

### Temporal evidence accumulation

1. Formulation: a score that adds per-frame evidence and abstains below a threshold. Scene Intelligence already does this with fixed weights.
2. Input and output: track summaries in, an activity label or `UNKNOWN` out.
3. Dimensions: one decision per track interval, not a feature map.
4. Integration: after the network.
5. Complexity: linear in the number of evidence terms.
6. Differentiable: the current weighted sum could be, but the thresholds and the abstention rule are fixed. They are not trained in this sprint.
7. Place: outside the network.
8. Expected benefit: already the activity path. It does not repair a missed detection.
9. Ablation: not an AirportVisionNet ablation. Changing the weights would be a separate activity experiment and is not part of this matrix.

## Training objectives, when data exists

Detection: a standard assignment loss on approved boxes only. Unapproved detector boxes are excluded.

Segmentation: pixel cross-entropy on approved masks. AeroScapes may be used only as a pretraining source with its own class list, then replaced or extended by airport classes. Road is not labeled runway during that step.

Temporal: the image losses, plus the temporal head only on video-grouped clips.

No objective is started in Sprint 8.1.
