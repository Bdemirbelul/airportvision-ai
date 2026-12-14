# AirportVisionNet v1.2 — Unified learning core

The authoritative preset layer is `backend/app/research/airportvisionnet/v1/learning_core.py`. Base, Large, and XL are `AirportVisionNetV1` with different capacity axes. Geometry, assignment, classification, regression, supervision, decoding, diagnostic keys, and checkpoint rules are the same functions.

## What a profile may change

`PROFILE_CAPACITY` is the only capacity table:

- stem width, stage widths, stage depths
- fused width
- fusion repeats
- stochastic depth

Measured parameter counts are in the parity audit. A future run that needs a different learning rate, batch, or sampler must name that difference in its campaign record. No such capacity-dependent hyperparameter is implied by the module.

## Modes

| Mode | Distance frame | Level bias | Background strategy | Historical owner |
| --- | --- | --- | --- | --- |
| `v1.0` | stride | off | `quality_focal` | `build()`, Campaign A |
| `b1` | stride | off | `hard_negative_per_class` | Campaign B1 |
| `v1.1` | reference, canvas 640 | on | `quality_focal` | `v11_config()` |
| `v1.2` | reference, canvas 640 | on | `hard_negative_per_class` | Opt-in future preset |

`config_for(profile, mode)` is the constructor. Calling it does not train. `build()` and `v11_config()` are unchanged, so a checkpoint written by those constructors still describes the same module.

`v1.2` is a composition of two existing flags. It is not a new distance formula and it does not add parameters beyond the 528 level-bias terms already defined for v1.1. The reference-frame assignment bonus of 1.0 (`assignment.py`) applies, because that bonus follows the distance frame. On the stride frame the bonus remains 0.01.

## Shared contracts

These hold for every profile once the mode flags match:

- Output maps P2–P5 at strides 4, 8, 16, 32.
- Classification is one logit per class. The score is the sigmoid. There is no quality head.
- Regression is 4 × (`reg_max` + 1) distance bins plus a 2-channel offset.
- Positive classification target is the detached IoU of the decoded box. Negative target is 0.
- Ignore and unsupervised classes contribute no classification gradient.
- DFL raises when a target leaves the bins. It does not clamp.
- Letterbox inversion is the source-coordinate restore.
- Loss diagnostics that `detection_loss` already computed are forwarded by `multitask_loss`.

Bounded checks in `tests/test_airportvisionnet_v12.py` construct Base, Large, and XL, run a 64×64 forward and backward, and require finite losses and finite classification-bias gradients. The three profiles are not required to emit the same numbers. They are required to expose the same tensor ranks, the same strides, and a positive assignment for the same synthetic box.

## Compatibility

A v1.0 checkpoint loads into mode `v1.0` or `b1` when the profile matches. A v1.1 checkpoint loads into mode `v1.1` when the profile matches. `load_research_weights` refuses a stride-frame file on a reference-frame module. `migrated_reference_state` can copy stride tensors into a reference-module state dict only when the caller sets `acknowledge_untrained_reference=True`. That copy zeros `heads.level_distance_bias` and does not mark the result as a trained reference-frame detector.

Cross-profile copy is refused. No function-preserving map from Base widths to Large widths is claimed.
