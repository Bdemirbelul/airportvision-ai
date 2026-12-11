# AirportVisionNet v1.0 development roadmap

Training is prohibited.

Readiness levels are separate. See `airportvisionnet-v1.0-readiness.md`.

| Level | Status |
| --- | --- |
| Implemented architecture | Done for detection, segmentation, temporal fusion, data contracts, the locked trainer, checkpoints, evaluation math, and the research runtime. |
| Software correctness verified | Synthetic tests only. No airport manifest was loaded for this package. |
| Ready for authorized training | JPEG loading, class supervision, device transfer, stage construction, accumulation, and checkpoint resume are connected. `--execute` was not passed, and AdamW was not constructed. |
| Empirically validated | Not done. No AP, mIoU, latency, or VRAM number was measured for v1. |
| Production approved | Not done. Production inference is unchanged. |

The project owner ended the iterative training phase. No agent may start v1 training, a GPU training loop, an optimizer step, a seed sweep, a validation AP50 run, or a dataset-scale inference benchmark unless the owner explicitly authorizes that work in a later instruction.

Authorization, when it exists, is still a code switch. `python -m app.research.airportvisionnet.v1.train` raises `TrainingNotAuthorized` unless `--authorize-training` is passed or `AIRPORTVISIONNET_V1_AUTHORIZE_TRAINING=AUTHORIZED` is set. Authorization without `--execute` prints the run plan and constructs no optimizer. `--execute` is the path that builds AdamW. It was not passed.

## What is implemented

- Base, Large, and XL RGB profiles, in `backend/app/research/airportvisionnet/v1/`. Their parameter counts are unchanged by the temporal module.
- Strides 4, 8, 16, and 32, bidirectional fusion, distributional boxes, scale-aware center assignment with a half-cell fallback, task-aligned matching, and one classification score.
- FP32 geometry under FP16 or BF16 feature tensors, four mutually exclusive background strategies, and class-aware decoding with a torchvision NMS path and a reference fallback.
- Classical image processing, frame differencing, background models, affine camera-motion estimation, Lucas-Kanade flow, an optional causal temporal branch, a research Kalman tracker, and configured zone geometry. Equations and tensor contracts are in `airportvisionnet-v1.0-vision.md`.
- Shared multi-task execution, a five-class segmentation decoder, residual evidence adapters, camera-compensated differencing, per-stream temporal memory, a scene graph, a stateful activity engine, stand occupancy, and research event candidates. See `airportvisionnet-v1.0-multitask.md`, `airportvisionnet-v1.0-temporal-runtime.md`, and `airportvisionnet-v1.0-airport-intelligence.md`.
- Dataset contracts, synchronized augmentation, task batching, stage freezing, a locked AdamW entry, registry checkpoints, and evaluator math. See `airportvisionnet-v1.0-data-intelligence.md`, `airportvisionnet-v1.0-training-engine.md`, `airportvisionnet-v1.0-checkpoints.md`, and `airportvisionnet-v1.0-evaluation-engine.md`.
- Per-stream runtime, camera contracts, class-preserving tracks, and a checkpoint predictor that withholds initialized weights. See `airportvisionnet-v1.0-inference-runtime.md`.
- A manifest dataset, a mock-tested training loop, and the evaluation protocol. See `airportvisionnet-v1.0-executable-training.md`, `airportvisionnet-v1.0-evaluation-protocol.md`, and `airportvisionnet-v1.0-final-engineering.md`.
- A future-trainer config that refuses before any optimizer exists. See `airportvisionnet-v1.0-training-contracts.md`.
- Synthetic tests, including real-module integration, in `backend/tests/test_airportvisionnet_v1_integration.py` and the earlier v1 test modules. See `airportvisionnet-v1.0-integration-hardening.md` and `airportvisionnet-v1.0-execution-readiness.md`.

## What is not implemented

- A checkpoint produced by an optimizer update. The loop and the AMP plan exist and were not executed.
- A measured VRAM budget or a supported batch size. The memory figure remains analytical.
- A neural optical-flow network. Flow is classical Lucas-Kanade and does not load pretrained weights.
- Replacement of production ByteTrack. The research tracker is a separate module.
- Publishing untrained logits as airport detections or masks. The research runtime withholds them.

The RGB detector does not require motion. A stationary aircraft is still a box. The classical pipeline does not emit neural detections.

## Measured parameter counts

These are instantiations, not trained models.

| Module | Parameters |
| --- | ---: |
| RGB Base | 14,358,116 |
| RGB Large | 23,449,904 |
| RGB XL | 40,880,624 |
| TemporalFusion at 160 channels | 256,960 |
| TemporalFusion at 192 channels | 369,792 |
| TemporalFusion at 224 channels | 503,104 |
| Base plus decoder width 64 depth 2, nine-channel adapter, and temporal fusion | 14,955,189 |
| Large, same complete configuration | 24,168,385 |
| XL, same complete configuration | 41,740,993 |

The added rows are optional modules. They are not inside the RGB profiles. Input resolutions 640, 960, and 1280 are valid contracts. Their VRAM, throughput, and latency have not been measured. Do not invent those numbers.

## Order of later work

1. Wait for an explicit training authorization from the project owner.
2. Add the training loop behind the existing guard, using `FutureTrainerConfig` and `accept_future_trainer`. Use the fixed loss weights already in `ModelConfig` and `TaskWeights`. Do not retune them on the validation set as part of standing the loop up. Start with the RGB detector alone. Leave `TemporalFusion` out of that first loop. Its gate is initialized near zero so a later run can turn it on without erasing the RGB path on the first step.
3. Keep candidate retention separate from the operational confidence threshold. AP must rank the low-score boxes. Use `evaluation_decode_config`, not `operational_decode_config`, for that ranking.
4. Choose one `background_strategy` before a training run. The default is `quality_focal`. Do not add the other three on top of it.
5. Only after a real training run exists, measure memory and decide which profile fits the 12 GB laptop GPU. Do not resize the architecture in advance of that measurement.
6. Do not report a physical aircraft speed unless a calibration or ground-plane homography was supplied with the track. Do not label a landing or a takeoff from motion alone.
