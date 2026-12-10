# AirportVisionNet v1.0 — Implementation

The package is `backend/app/research/airportvisionnet/v1/`. Production code under `backend/app/research/airportvisionnet/model.py` is unchanged. The v0.2 through v0.5.1 modules, checkpoints, and reports are unchanged. Tests live in `backend/tests/test_airportvisionnet_v1.py` and use synthetic tensors only.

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
| `preprocessing.py` | Letterbox and pad rectangles. No grayscale or frame difference |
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

The file checks configuration rejection, P2–P5 shapes, fusion normalization, distributional round-trip, refusal to clamp an illegal bin, half-cell assignment, task-aligned preference for overlap, partial-label ignore, full-image padding, empty-image negatives, outside-canvas and unrepresentable diagnostics, collision counting, a finite synthetic loss, gradients into the class head, the distance head, and the stem without an optimizer step, activation checkpointing, checkpoint round-trip, score identity with `sigmoid`, separation of the 0.05 filter from unthresholded retention, the training lock, the refusal of a future module, an unchanged production head count, and the three profile parameter counts. Sixteen tests passed in that run.

Profile forwards in the test use a 64×64 canvas so the check stays a shape and wiring test. They are not a resolution benchmark.

## Implemented and not implemented

Implemented: the three profiles, the connected forward, assignment, the four-term loss, decoding, serialization, and the lock.

Not implemented, and not stubbed with invented outputs: the optimization loop, mixed-precision measurement, dataset evaluation, grayscale, frame differencing, morphology, optical flow, temporal fusion, tracking, semantic segmentation, zone polygons, and scene summaries.

Known limits of the implemented geometry: a side longer than `reg_max * stride` pixels cannot be represented, and on P5 that limit is 1024 pixels. Such an object is reported unmatched. Assignment walks candidate cells in Python; that is correct for the synthetic tests and is not a fused kernel. Stochastic depth makes train-time forwards nondeterministic when the rate is above zero; evaluation disables it. GroupNorm is the normalization. BatchNorm is not used.
