# AirportVisionNet v1.0 — Runtime completion

Training is prohibited. `VideoRuntime` is a research orchestrator. It is not registered with the production analysis job.

```mermaid
flowchart TD
  frame["Frame or external boxes"] --> stream["Per-stream state"]
  stream --> camera["Camera contract"]
  camera --> classical["VisionPipeline"]
  stream --> tracker["ResearchTracker"]
  tracker --> graph["Scene graph"]
  graph --> activity["Activity and stands"]
  activity --> events["Event candidates"]
```

## Streams

Each stream id owns a `VisionPipeline`, a `ResearchTracker`, an `ActivityEngine`, a `StandBook`, and an `EventEngine`. `max_streams` drops the oldest id when a new one arrives. `reset(stream_id)` removes that id and, when temporal memory exists, that stream's features. Other streams keep their previous frame and their tracks.

## Cameras

`stationary` passes an identity affine that is accepted and not uncertain. Identical frames then produce a compensated residual instead of an unregistered difference.

`estimated` uses the supplied `CameraMotion` only when it is accepted and not uncertain. Otherwise the step is uncertain and the pipeline does not store a raw difference as reliable motion.

`unregistered` always passes a rejected motion. A second frame is `motion_uncertain`. The raw-difference path inside `VisionPipeline` remains available for a caller that passes no camera at all; the runtime does not use that path.

## Detections

`external is None` means the detection input is missing. The tracker is not shown an empty list.

`external == []` is a real empty list. The tracker updates, and existing tracks can be marked missed.

A non-empty list is associated by the research Kalman tracker. Scene nodes take the track box and, once the track has two hits, its image-plane velocity. The first hit stores velocity as null. Acceleration is the difference of successive image speeds, or null when either speed is missing. World velocity stays null unless a homography was passed into the tracker. The runtime does not invent metres per second.

Landing and takeoff still require entry or exit plus an acceleration value. Direction on the runway is not enough. Unknown speed stays `unknown`.

## Providers

`InferenceProvider` labels readiness and does not execute the network.

| Readiness | Reported source | Validated |
| --- | --- | --- |
| architecture-only, initialized | untrained-refused | false |
| trained-unvalidated | unvalidated-checkpoint | false |
| evaluated | evaluated-research | false |
| research-approved | research-approved | true, and still not executed here |

Constructing `VideoRuntime(validated_checkpoint=True)` raises. A random model cannot be forced through that flag.

## Results

`RuntimeResult.to_dict` includes boxes, detection input, tracks, relations, activity, occupancy, events, motion uncertainty, coordinate system `image`, and provenance. Events keep `certified_alert` false. Segmentation from an untrained head is not copied into the result.
