# AirportVisionNet cross-profile parity audit

Audit date: 2026-12-14. The constructed modules are `base_config`, `large_config`, and `xl_config` in `backend/app/research/airportvisionnet/v1/registry.py`. v1.1 is `v11_config(profile)`, which only changes the distance frame, the reference canvas, and the level-bias flag. Loss, assignment, decoding, and the optimizer-group function do not branch on the profile name.

The profile-specific branches in `campaign_plan.py` (`frozen_resume_argv`, `frozen_score_argv`) choose the v1.1 launch command for Base or Large. They do not change the mathematics. XL has no frozen v1.1 launch command. `v11_config("xl")` still builds the reference-frame XL module.

## Capacity that is supposed to differ

| Axis | Base | Large | XL |
| --- | --- | --- | --- |
| Stem | 48 | 64 | 80 |
| Stage channels | 96, 192, 320, 448 | 128, 256, 384, 512 | 160, 320, 480, 640 |
| Stage depths | 3, 4, 6, 3 | 3, 4, 6, 3 | 3, 5, 8, 4 |
| Fused width | 160 | 192 | 224 |
| Fusion repeats | 1 | 2 | 2 |
| Drop path | 0.05 | 0.10 | 0.15 |
| v1.0 parameters | 14,358,116 | 23,449,904 | 40,880,624 |
| v1.1 parameters | 14,358,644 | 23,450,432 | 40,881,152 |

The v1.1 increment is 528 parameters on every profile: 4 levels × 4 sides × 33 bins. `tests/test_airportvisionnet_v12.py::test_parameter_counts_match_the_capacity_table` constructed the six modules and counted them. Large's published v1.1 count, 23,450,432, matches. B1's published count, 14,358,116, matches the stride Base module.

## Mechanism matrix

States: shared and active, shared but disabled, profile-specific, missing, outdated, incompatible, intentionally different, unverified.

| Mechanism | State | Where it lives |
| --- | --- | --- |
| Backbone family, GroupNorm, SiLU, residual blocks | Shared and active | `backbone.py`, `blocks.py` |
| Channel widths, stage depths, fusion repeats, drop path | Intentionally different | `registry.py` |
| Strides 4, 8, 16, 32 | Shared and active | `config.py` `STRIDES` |
| Bidirectional fusion | Shared and active | `neck.py`. Repeat count is the capacity axis above |
| Shared classification and box towers | Shared and active | `heads.py` |
| Classification initialization, prior 0.01 | Shared and active | `initialization.py` |
| Distance-prior initialization, bin bias 6.0 | Shared and active | `initialization.py` |
| Offset initialization at 0 | Shared and active | `initialization.py` |
| Level distance bias | Mode-specific | On for `v1.1` and `v1.2`. Off for `v1.0` and `b1`. Same flag on every profile |
| Quality focal positive target (detached IoU) | Shared and active | `losses.py` |
| Distribution focal regression | Shared and active | `losses.py`. Targets outside the bins raise |
| Reference-frame distances | Mode-specific | `scale.py`. v1.0 and B1 stay on the stride frame |
| Preferred-level assignment bonus | Mode-specific | `assignment.py`: 0.01 on the stride frame, 1.0 on the reference frame. At 640 the distance unit is 1 and this bonus still changes which level is preferred |
| Half-cell offset | Shared and active | `heads.py`, `geometry.py` |
| Per-class hard-negative mining | Shared but disabled in the v1.1 campaign | `losses.py`. B1 and mode `b1` / `v1.2` turn it on. v1.1 Base and v1.1 Large both used `quality_focal` |
| Inverse-sqrt class weights | Shared but disabled in the v1.1 campaign | Applied inside the positive term when the campaign passes weights. A single-class batch cancels a constant weight because the positive denominator is the sum of the weights |
| Class-balanced sampler | Shared but disabled in the v1.1 campaign | Sampler code. v1.1 used the uniform sampler on Base and Large |
| Positive / negative loss normalization | Shared and active | Separate denominators in `detection_loss` |
| Partial-label mask | Shared and active | `supervision.py`. An unsupervised class is ignore, not background |
| Ignore regions | Shared and active | `assignment.py`. A positive cell stays positive |
| Augmentation and zoom | Shared but disabled | B1 zoom 0. B3 zoom 0.5. v1.1 `small_object_focus` 0 |
| Candidate retention and class-wise NMS | Shared and active | `decode.py`. Budget 300, NMS IoU 0.5 |
| Letterbox restoration | Shared and active | `preprocessing.py`. Round trip checked at 640, 960, and 1280 |
| Optimizer groups | Shared code, campaign-specific policy | `uniform` decays every parameter and is the B1 layout. `matrix` decays rank ≥ 2 and leaves biases, norm scales, and `level_distance_bias` at zero decay. v1.1 used matrix |
| Weight decay 0.05, AdamW | Shared and active when training is authorized | `trainer.py` |
| Learning-rate schedule | Campaign-specific | B1 peak 1e-5, warmup 100, floor 1e-6. v1.1 peak 1e-4, warmup 500, floor 1e-5. The schedule function does not fork by profile. The frozen Base command uses 2,000 updates and the frozen Large command uses 8,000, with the same cosine length of 8,000 |
| XL v1.1 launch command | Missing | No `frozen_xl_argv`. The module constructor exists |

## Propagation

The B1 supervision changes were implemented in the shared loss and sampler, then left off for the v1.1 Base control and the v1.1 Large run alike. There is no confirmed case of a Base-only code path that Large or XL skip inside the detector. The confirmed configuration gap is the v1.1 campaign: it did not enable the B1 objective on any profile, and it never built an XL training command.

Loading a Base state dict into Large raises `ValueError` in `load_research_weights`. The shapes and, where fusion depth adds tensors, the names differ. That refusal is the compatible behavior. A silent resize would be the defect.

## B1 compared with v1.1

| Control | B1 | v1.1 Base and Large |
| --- | --- | --- |
| Profile | Base, stride frame, 14,358,116 | Base 14,358,644 or Large 23,450,432, reference frame |
| Initialization | Campaign A update 8000, then 2,000 B1 updates | Fresh |
| Background | `hard_negative_per_class` | `quality_focal` on every supervised background cell |
| Class weights | `inverse_sqrt`, cap 8 | None |
| Sampler | Class-balanced | Uniform |
| Peak learning rate | 1e-5 | 1e-4 |
| Decay policy | Uniform | Matrix |
| Canvas | 640 | 640, 800, 960 |

Preserved in both: the v1 detector family, quality-focal formula, detached IoU on positives, background target 0, DFL, half-cell offset, partial labels, ignore regions, letterbox inversion, class-wise NMS, seed 4101, micro-batch 1 with accumulation 8, loss weights 1 / 2 / 0.5 / 1.

Modified on purpose in v1.1: distance unit, level bias, assignment bonus, decay groups, learning rate, resolution schedule.

Disabled in v1.1, still present in the shared code: per-class hard negatives, class weights, class-balanced sampling, zoom.

The source-space gap (B1 0.045923793407148646, Large update 8000 0.019735836292842947) is a campaign result. It is not a controlled architecture comparison. B1 had already received 8,000 Campaign A updates before its own 2,000. The v1.1 arms started from a new initialization.
