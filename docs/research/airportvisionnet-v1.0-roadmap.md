# AirportVisionNet v1.0 development roadmap

Training is prohibited.

The project owner ended the iterative training phase. AirportVisionNet v1.0 is an implemented architecture, not a trained detector. No agent may start v1 training, a GPU training loop, an optimizer step, a seed sweep, a validation AP50 run, or a dataset-scale inference benchmark unless the owner explicitly authorizes that work in a later instruction.

Authorization, when it exists, is still a code switch. `python -m app.research.airportvisionnet.v1.train` raises `TrainingNotAuthorized` unless `--authorize-training` is passed or `AIRPORTVISIONNET_V1_AUTHORIZE_TRAINING=AUTHORIZED` is set. The current entry constructs no optimizer even after that switch. Adding an optimization loop is future work, and it must keep the guard in front of the first optimizer step.

## What is implemented

- Base, Large, and XL profiles of one detector, in `backend/app/research/airportvisionnet/v1/`.
- Strides 4, 8, 16, and 32, bidirectional fusion, distributional boxes, half-cell references, task-aligned assignment with a geometric fallback, and one quality-aware classification score.
- Synthetic tests in `backend/tests/test_airportvisionnet_v1.py`.

## What is not implemented

- The training loop, mixed-precision measurement, and any checkpoint produced by optimization.
- Grayscale conversion, frame differencing, morphology, optical flow, temporal fusion, tracking, segmentation, airport-zone geometry, and scene intelligence. Those names are protocols in `contracts.py`. Calling `unavailable` raises. The detector does not depend on motion.
- Production deployment. The production detector and the v0.2–v0.5.1 research stacks are unchanged.

## Measured parameter counts

These are instantiations, not trained models.

| Profile | Parameters |
| --- | ---: |
| Base | 14,358,116 |
| Large | 23,449,904 |
| XL | 40,880,624 |

Input resolutions 640, 960, and 1280 are valid contracts. Their VRAM, throughput, and latency have not been measured. Do not invent those numbers.

## Order of later work

1. Wait for an explicit training authorization from the project owner.
2. Add the training loop behind the existing guard. Use the fixed loss weights already in `ModelConfig`. Do not retune them on the validation set as part of standing the loop up.
3. Keep candidate retention separate from the operational confidence threshold. AP must rank the low-score boxes.
4. Only after a real training run exists, measure memory and decide which profile fits the 12 GB laptop GPU. Do not resize the architecture in advance of that measurement.
