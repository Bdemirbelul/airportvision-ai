# AirportVisionNet v1.0 — Implementation

The package is `backend/app/research/airportvisionnet/v1/`. Production code under `backend/app/research/airportvisionnet/model.py` is unchanged. The v0.2 through v0.5.1 modules, checkpoints, and reports are unchanged. Tests live in `backend/tests/test_airportvisionnet_v1.py` and `backend/tests/test_airportvisionnet_v1_systems.py`. They use synthetic tensors only.

## Modules

| File | Responsibility |
| --- | --- |
| `config.py` | Profile fields, strides, size ranges, validation |
| `blocks.py` | GroupNorm convolution, squeeze-and-excitation, large-kernel residual, stochastic depth |
| `backbone.py` | Stem and P2–P5 stages, optional activation checkpointing |
| `attention.py` | Linear depthwise context. Not used as a coordinate |
| `neck.py` | Non-negative normalized bidirectional fusion |
| `heads.py` | Shared class, distance-distribution, and offset convolutions |
| `geometry.py` | Expected bins, half-cell boxes, IoU, GIoU |
| `assignment.py` | Task-aligned match with geometric fallback and explicit failures |
| `supervision.py` | Verified-negative and ignore masks |
| `losses.py` | Quality focal, distribution focal, GIoU, reference alignment |
| `decode.py` | The shared score, retention, NMS, letterbox invert |
| `preprocessing.py` | Letterbox and pad rectangles |
| `imaging/` | Grayscale, histogram, filters, Sobel, Canny, morphology, components |
| `motion/` | Frame difference, background models, affine camera motion, Lucas-Kanade flow |
| `spatial_features.py` | Aligned evidence bundle and coordinate maps. Not concatenated into the detector |
| `temporal.py` | Optional causal gated fusion. Not called by `forward` |
| `tracking/` | Kalman tracker and Hungarian association. Not production ByteTrack |
| `scene/` | Configured polygons, homography application, activity labels |
| `pipeline.py` | Classical chain. `detections` stays `None` |
| `initialization.py` | Foreground prior and distance-bin prior |
| `registry.py` | `build("base" \| "large" \| "xl")` and `toy_config()` |
| `diagnostics.py` | Assignment counts and reasons |
| `contracts.py` | Protocols for motion, flow, tracking, segmentation, zones, and scene description |
| `safety.py` | Training lock |
| `train.py` | Entry that refuses to construct an optimizer |
| `model.py` | `AirportVisionNetV1`, parameter count, save, and load |

`contracts.unavailable` raises `NotInThisPackage`. There is no function that returns a fake motion mask or a fake track.

## Build and save

```python
from app.research.airportvisionnet.v1 import build, parameter_count

model = build("base")                  # 14,358,116 parameters
model = build("large", num_classes=1)  # aircraft-only head
```

`save_detector` writes `schema = "airportvisionnet-v1"`, the config, and the state dict. It does not write an optimizer. `load_detector` rebuilds from that config and loads the weights. The schema is not the historical `research-train-1` stamp, and this path does not call the production checkpoint helper.

## Training lock

```text
python -m app.research.airportvisionnet.v1.train
```

raises `TrainingNotAuthorized` before any model or optimizer is constructed. The message names the two switches: `--authorize-training`, or the environment variable `AIRPORTVISIONNET_V1_AUTHORIZE_TRAINING=AUTHORIZED`. With the flag, the entry prints that authorization was accepted and returns. It still does not construct an optimizer and does not run an update. Do not add a step to that function without a new authorization from the project owner. The roadmap file states the same rule for later agents.

## Tests

From `backend`, with the project virtualenv:

```text
.\.venv\Scripts\python -m pytest tests/test_airportvisionnet_v1.py
```

`tests/test_airportvisionnet_v1.py` checks the detector contracts. `tests/test_airportvisionnet_v1_systems.py` checks vectorized assignment, collisions, FP32 geometry under FP16 inputs, background strategies, letterbox decoding, image processing, motion, flow, temporal fusion, Kalman prediction, association, zones, activity uncertainty, the classical pipeline, and the training lock. Both files use synthetic tensors. Twenty-six tests passed. No optimizer step was run.

Profile forwards in the test use a 64×64 canvas so the check stays a shape and wiring test. They are not a resolution benchmark.

## Implemented and not implemented

Implemented: the three RGB profiles, assignment, the four-term loss, decoding, serialization, the lock, and the classical vision, motion, temporal, tracking, and zone modules described in `airportvisionnet-v1.0-vision.md`.

Not implemented: the optimization loop, mixed-precision measurement, dataset evaluation, and semantic segmentation. `contracts.unavailable` still raises if a caller uses the stub entry. The new modules are real functions; they are not wired into production inference.

The RGB profiles do not contain the temporal module. A `TemporalFusion` at the Base fused width (160) has 256,960 parameters, at the Large width (192) 369,792, and at the XL width (224) 503,104. Those counts are `10 C^2 + 6 C` from the 3×3 residual, the 1×1 gate, and the 1×1 motion projection. They are not added to 14,358,116, 23,449,904, or 40,880,624.

Known limits: a side longer than `reg_max * stride` pixels cannot be represented, and on P5 that limit is 1024 pixels. Such an object is reported unmatched and its interior is ignore. Assignment samples a bounded candidate set and then matches that set in Python. It does not loop over every cell of a 1280-pixel map. Stochastic depth makes train-time forwards nondeterministic when the rate is above zero; evaluation disables it. GroupNorm is the normalization. BatchNorm is not used.
