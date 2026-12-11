# AirportVisionNet v1.0 — Inference runtime

No airport frame was decoded as an analysis.

## Predictor

`ResearchPredictor.from_checkpoint` reads a registry file. Readiness `architecture-only` or `initialized` returns `detections: null`, does not call the model, and explains that untrained weights are not decoded. The synthetic test loads an initialized toy checkpoint and checks that the forward counter stays at zero.

`predict` on `trained-unvalidated` would run `torch.inference_mode`, decode with the evaluation config so low scores remain available, invert a letterbox when one was supplied, and label every box `unvalidated-checkpoint` with `validated: false`. `evaluated` is labelled `evaluated-research` and is still not production. `research-approved` is the only state with `validated: true`, and this package has no such file. `predict_diagnostic` runs the same decode on a caller-supplied module and labels the result `synthetic-diagnostic`. That path was used on the toy network. The boxes, if any, are not an airport result.

## Runtime

Each stream keeps its own pipeline, tracker, activity engine, stand book, and event engine. Opening a stream past `max_streams` drops the oldest stream and calls `temporal.reset` for that id. A non-finite timestamp raises.

External and checkpoint boxes pass the detection class index from `DETECTION_CLASSES`. An unknown name is `-1`, not aircraft. A later empty detection list marks misses and leaves the stored class index in place. The first hit has null image velocity. Later hits use the Kalman image velocity. Acceleration is the difference of those speeds, or null. Landing and takeoff still need entry or exit plus a numeric acceleration. Runway direction does not select them. Distances stay in pixels.

Camera mode `stationary` uses an identity affine. `estimated` uses a supplied accepted matrix. `unregistered` stays uncertain and does not store a raw difference as reliable motion. Forward flow is sampled as `current - forward`. That is exact for a constant translation and an approximation otherwise. The temporal loss is zero without a flow, and a validity or confidence mask removes those pixels. A stationary aircraft is still a detection of the current frame when temporal fusion is disabled or the residual is at its zero initialization.

The production analysis job is not wired to this runtime.
