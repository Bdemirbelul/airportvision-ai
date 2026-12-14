# AirportVisionNet v1.2 — Training readiness

The project owner later selected Large as the primary research model. The Base campaign in this note is a superseded reference. The selected plan is `v12-large-b1-learning-recovery`, recorded in `airportvisionnet-v1.2-large-campaign-preflight.md`.

Audit date: 2026-12-14. Nothing in this package trains. `proposed_primary_campaign()` returns `executes: false` and `training_authorized: false`. `require_training_authorization(False)` still raises `TrainingNotAuthorized`. The production YOLO11m pipeline, ByteTrack, and AirportVision-Seg are outside this preset.

## Shared learning settings for any future unified run

| Setting | Value | Why it is shared |
| --- | --- | --- |
| Mode | `v1.2` | Reference-frame distances plus the B1 per-class hard-negative rule |
| Background | `hard_negative_per_class`, ratio 3 | The supervision that was on for the strongest source-space checkpoint |
| Class balance | `inverse_sqrt`, cap 8 | Present for B1. A constant weight still cancels inside a one-class micro-batch |
| Sampler | `class_balanced` | Present for B1. Not independently ablated from the miner or the learning rate |
| Zoom | 0 | B3 used 0.5 and finished below B1 |
| Quality-target warmup | off | A target of 1 would make the class logit a stand-in for localization quality |
| Seed | 4101 | Historical seed |
| Micro-batch / accumulation | 1 / 8 | Historical effective batch |
| Weight decay | 0.05, AdamW, matrix groups | Biases and the new level bias stay at zero decay |
| Loss weights | classification 1, IoU 2, DFL 0.5, auxiliary 1 | Unchanged since v1.0 |
| Primary metric | Source-space ranked AP50 at 640 | The locked protocol |
| Comparison value | B1 update 2000, 0.045923793407148646 | The checkpoint to beat |
| Canvas | 640 | The canvas where the reference unit equals the stride unit |

Intentional capacity differences, if a non-primary profile is ever used, are only the axes in `PROFILE_CAPACITY`. No separate learning rate is assigned to Large or XL. No measurement in the register justifies one.

| Profile | Parameters in mode `v1.2` | Role |
| --- | ---: | --- |
| Base | 14,358,644 | Primary campaign |
| Large | 23,450,432 | Defined, not selected |
| XL | 40,881,152 | Defined, not selected. XL has never been trained |

## Primary campaign: `v12-base-reference-b1-objective`

This campaign is specified in `proposed_primary_campaign()`. It is not authorized.

- Profile: Base. v1.1 already compared Base and Large from scratch at update 2,000. Source-space AP50 was 0.00754652533257719 and 0.009844059047536931. The extra width did not approach B1. XL has no empirical result, so its parameter count is not a reason to run it.
- Initialization: B1 `update-2000.pt`, copied with `acknowledge_untrained_reference=True`. Level bias starts at zero. The optimizer is new. Peak learning rate 1e-5, warmup 100, `min_lr_ratio` 0.1, floor 1e-6, 2,000 updates. That is the B1 continuation schedule, on weights that already contain Campaign A's 8,000 updates plus B1's 2,000.
- Preserved from B1: per-class hard negatives, inverse-sqrt weights, class-balanced sampler, 640 canvas, seed 4101, effective batch 8, the single class-probability score, DFL, the half-cell offset.
- Preserved from v1.1: reference-frame distances with reference canvas 640, so a later 960 evaluation does not reinterpret stride bins. The preferred-level bonus of 1.0 comes with that frame. It is an unablated assignment change even at 640. Weight decay uses the matrix groups, so biases and the new level bias stay at zero decay. B1 decayed every parameter.
- Corrected before any future step: the diagnostic fields that `detection_loss` already computed now reach the training log. Stride-to-reference loading stays refused unless the migration helper is called on purpose.
- Comparability: score source-space ranked AP50 at 640 against the locked B1 number. Report the assignment bonus and the zero level bias next to the metric. A gain after 2,000 further updates is a continuation result. It is not a from-scratch architecture result, and it is not evidence about Large or XL.
- Cost: the v1.1 Base run of 2,000 updates took 12,963 seconds. That figure is a historical duration for a different objective, useful as a budget ceiling for a Base continuation. It is not a forecast. The run stops at 2,000 updates. It does not extend to the 8,000-update Large budget, and it does not add a 960 training stage.

## Observability the next run will have

Each logged window can carry, from tensors the loss and assignment already produce:

- mean positive IoU and the same value as the mean quality target
- positive IoU by class
- positives per object
- positives per feature level
- regression saturation (`saturated_sides`)
- mean offset L1 per coordinate
- hard-negative count
- class exposure
- resolution
- classification-tower and box-tower gradient L1 after the real backward

Per-class positive and negative gradient norms beyond those tower totals are not computed today. This package does not add a pass to invent them, and it does not fill historical logs.

## Verification already run

From `backend/`, with the project virtualenv:

- `pytest tests/test_airportvisionnet_v12.py` — 11 passed
- `pytest tests/test_airportvisionnet_v1_multitask.py tests/test_airportvisionnet_v1_learning.py tests/test_airportvisionnet_v1.py` — 33 passed

The new file covers shared behavior on Base, Large, and XL, historical `build` and `v11_config` frames, B1 and v1.1 checkpoint restoration, cross-profile refusal, reference-frame bin identity, letterbox round trips, ignore and partial-label masks, hard-negative selection counts, diagnostic logging, parameter counts, and the locked training gate.

## Remaining unknowns

- Whether B1's miner, class weights, sampler, and learning rate each helped. They moved together between Campaign A and B1.
- Whether the reference-frame assignment bonus helps or hurts at 640.
- The positive-versus-negative gradient ratio on the real v1.1 training distribution. The synthetic check only showed finite gradients and a smaller negative set under the miner.
- Whether a Base continuation under mode `v1.2` can pass B1's source-space AP50. That is the question the primary campaign is for. It has not been run.
- XL behavior under training. Unverified.
