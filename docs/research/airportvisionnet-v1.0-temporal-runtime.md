# AirportVisionNet v1.0 — Temporal runtime and camera geometry

Training is prohibited. This document describes the implemented video path. It does not report a measured tracking or detection score.

The RGB detector does not call temporal fusion. With the temporal request off, `forward_tasks` returns the same fused maps the RGB path would decode. At initialization the temporal residual and its motion projection are zero and the gate bias is −4, so a fused step is numerically the current map even when a previous frame exists. A stationary aircraft remains a detection of the current frame.

## Memory

`MultiScaleTemporal` keeps one previous feature tensor per pyramid level per stream id. The store does not grow with video length. `memory_frames` is 0 or 1. `max_streams` evicts the oldest stream when a new id arrives. `reset(stream_id)` drops one stream. `reset()` drops all of them. Streams do not read each other's maps.

Stored tensors are detached when `detach_memory` is true, which is the default. A backward pass then stops at the current frame. A future temporal-training configuration sets `detach_memory=False` to keep a one-step graph from the current frame into the stored previous map. That configuration is not executed here. There is no gradient through an arbitrary history.

A level is warped only when all of the following hold:

- the step is marked valid
- a previous map exists for that level and that stream
- the absolute timestamp gap is at most `max_gap_s`
- the stored shape equals the current shape
- a flow field was supplied for that level
- the optional confidence map has mean at least `min_confidence`

Otherwise the level is returned unchanged and the current map replaces memory. That covers the first frame, a missing flow, a dropped frame that exceeds the gap, a frame-rate change that exceeds the gap, a resolution change, and a scene cut passed as `valid=False`. A caller that skips `step` entirely leaves the previous memory in place. An explicit reset is the way to drop it.

Motion confidence is a mean over the supplied confidence tensor. It gates the fusion call. It is not a learned score.

## Flow convention

Lucas-Kanade in this package returns a forward displacement: where a point moved from the previous frame to the current frame. `warp_features` samples the previous tensor at `current_xy - forward`. Negating a forward field to obtain a backward sample is exact for a pure translation and only a small-motion approximation otherwise. `FlowConvention.BACKWARD_SAMPLE` is the offset that is added to the current coordinate. The code does not treat an arbitrary forward field as an exact backward field.

Resizing a flow from `W × H` to `W' × H'` scales the x component by `W' / W` and the y component by `H' / H`, then resamples the field with `align_corners=True`. Letterbox places the scaled field in the content rectangle. Pad pixels are invalid. The pad offset is not added to the displacement.

`flow_valid_mask` is true where `current - forward` lands inside the image. Samples outside that region are out of bounds. Occlusion is represented by that mask and by a low motion-confidence gate, not by inventing a second flow.

## Camera compensation

An accepted affine maps source pixels to destination pixels, `dst = src @ Aᵀ + t`. `warp_pixels` inverts that matrix and samples with `grid_sample` in pixel coordinates, `align_corners=True`. A singular inverse, a rejected fit, an uncertain fit, or an empty overlap returns no warped frame.

`compensated_difference` uses that warp. The residual is zero outside the overlap, and the motion mask is the residual above the threshold inside the overlap. If the camera is rejected or uncertain, the result is `reliable=False` and `difference is None`. The function does not fall back to a raw frame difference and present it as compensated motion.

`VisionPipeline.observe` follows the same split:

- no camera estimate: raw frame difference, as before
- accepted camera: compensated difference, then the background model is warped into the current frame and invalid overlap pixels are replaced by the current gray before the exponential update
- rejected or empty overlap: the background model is reset, and no raw difference is stored as motion

Transformation confidence and the uncertain flag travel with `CameraMotion`. The pipeline observation exposes `motion_uncertain`.

## Research runtime

`VideoRuntime` is not registered with the production analysis job.

```mermaid
flowchart TD
  frame["Video frame"] --> prep["Preprocessing"]
  prep --> classical["Classical vision and camera compensation"]
  classical --> features["Shared features, only if a research model is attached for a diagnostic"]
  features --> heads["Detection and segmentation heads"]
  heads --> track["External or future tracks"]
  track --> zones["Zone association"]
  zones --> graph["Scene graph"]
  graph --> activity["Activity and occupancy"]
  activity --> events["Event candidates"]
```

Operating modes are `rgb_only`, `classical`, `detection_segmentation`, `temporal_detection`, and `full`.

`step` never treats an untrained network as a validated detector. `validated` stays false. Sources are `classical`, `external`, or `untrained-refused`. Constructing the runtime with `validated_checkpoint=True` raises. `diagnostic_forward` returns shapes for a configured model and labels the result `synthetic-diagnostic`. It is not an analysis.

External detections are accepted so an integration test can drive zones, activity, and occupancy without a checkpoint. They are labelled `external`.

## Known risks

Forward-flow warping is not an exact inverse of a general deformation. Camera compensation depends on a well-conditioned affine; a poor fit resets the background rather than guessing. Temporal memory is one frame, so a long occlusion has no older appearance to recover. Detached memory means a future trainer must opt in before any temporal gradient exists. No latency or VRAM figure has been measured.
