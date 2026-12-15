# AirportVisionNet checkpoint and profile inventory

Audit date: 2026-12-14. Branch `research/v1.0-architecture`. Parameter counts are the published RGB counts unless a row says otherwise. Trainable counts equal total counts for these research models. No checkpoint in this inventory is production-approved.

This audit rehashed three files on 2026-12-14. The digests match the Phase 6 records.

| File | SHA-256 | Bytes |
| --- | --- | --- |
| `backend/runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt` | `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a` | 172,687,781 |
| `backend/runs/airportvisionnet-v1/v11-base-scratch/update-2000.pt` | `1e06b0ddc89d3ef628633b182de80a66fd6d5384b9cb14605979f23bfe6baa0d` | 172,695,677 |
| `backend/runs/airportvisionnet-v1/v11-large-reference/update-8000.pt` | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` | 281,838,357 |

The other v1.1 hashes below are copied from `airportvisionnet-v1.1-phase6-metrics-summary.json`. They were not recomputed in this audit.

## Profiles

| Profile | Parameters | Backbone | Neck | Head | Strides | Regression | Assignment | Training status | Best compatible checkpoint | Validation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Historical Nano | 822,407 | Query / early spatial family, not v1 | Not the v1 FPN | Query decoder | Historical | Center and box, pre-v1 | Historical matching | Trained, v0.3.6 | `backend/data/external/runs/sanity/v2/spatial-equivariance-augmentation/seed-4101-epoch-20.pt` | Full val on the 1,024-image protocol: AP50 0.011822. Not source-space v1 |
| Historical Medium | 5,301,735 | Wider query model | Same family as Nano | Query decoder | Historical | Same family | Same family | Trained 30 epochs, clip 1 | Epoch 30 of that run | Full val AP50 0.028928. Aircraft-only later rescore 0.164 on 128-image training. Protocols differ |
| Spatial v0.5 | 4,709,724 | `SpatialDetector` in `v2/grounded.py` | Dense spatial | Class and quality product in v0.5.1 | Includes stride 4 | Distance from cells, half-cell fallback | Cell assignment, aircraft-only contract | Trained 960 steps on 128 images | v0.5.0 and v0.5.1 experiment directories under the v0.5 branch | Aircraft-only val. Best official row is Medium 0.164, not spatial |
| v1.0 Base RGB | 14,358,116 | Stem 48, stages 96-192-320-448, depths 3-4-6-3, kernel 7, GroupNorm, SiLU | Fusion depth 1, 160 channels | Shared towers, 18-class logits, DFL `reg_max` 32, offset | 4, 8, 16, 32 | Stride-frame distances | `assign_image`, preferred-level bonus 0.01 | Trained. Campaigns A, B1, B3 | B1 `update-2000.pt` | Strongest 18-class source-space result. See below |
| v1.0 Large RGB | 23,449,904 | Stem 64, stages 128-256-384-512, depths 3-4-6-3 | Fusion depth 2, 192 channels | Same head family, no level bias | Same | Stride frame | Same as Base | Not trained | None | Unvalidated |
| v1.0 XL RGB | 40,880,624 | Stem 80, stages 160-320-480-640, depths 3-5-8-4 | Fusion depth 2, 224 channels | Same head family | Same | Stride frame | Same | Not trained | None | Unvalidated |
| v1.1 Base | 14,358,644 | Same as v1.0 Base | Same | Plus 528 level-distance biases | Same | Reference frame, canvas 640 | Preferred-level bonus 1.0 | Trained 2,000 updates from scratch | `v11-base-scratch/update-2000.pt` | Source-space AP50 0.007547 at 640 |
| v1.1 Large | 23,450,432 | Same as v1.0 Large | Same | Plus 528 level-distance biases | Same | Reference frame | Bonus 1.0 | Trained 8,000 updates from scratch | `v11-large-reference/update-8000.pt` | Source-space AP50 0.019736 at 640 |
| v1.1 XL | Not measured this audit | `v11_config("xl")` is implemented | Same pattern | Would add the same 528 biases to 40,880,624 | Same | Reference frame if constructed that way | Bonus 1.0 | Not trained | None | Unvalidated |
| Multi-task complete counts | Base 14,955,189; Large 24,168,385; XL 41,740,993 | RGB backbone plus segmentation parameters | Same | Detection plus segmentation head | Same | Depends on the detection config | Detection assignment only when detection is active | Not trained as a multi-task system | None | Synthetic tests only |

Sources for the three v1.0 RGB counts: `airportvisionnet-v1.1-phase1-architecture-audit.md`. Multi-task counts: `airportvisionnet-v1.0-execution-readiness.md`. Nano and Medium: `airportvisionnet-v0.3.8-medium-training.md`. Spatial: `airportvisionnet-v0.5.0-results.md` on `research/v0.5.1-confidence`.

Optional modules that exist in code and were off for v1.1: `class_balance`, `class_balanced` sampler, `small_object_focus`, `hard_negative_per_class`, segmentation loss, temporal consistency. `hard_negative_ratio` stays at the historical default 3 and is unused while the strategy is `quality_focal`.

## v1 campaign files

All of these live under `backend/runs/airportvisionnet-v1/` and are gitignored.

| Run | Checkpoints | Role |
| --- | --- | --- |
| `campaign-a-base` | `update-1000.pt` through `update-10000.pt` | Stride Base, scratch, 10,000 updates. Best canvas-space AP50 at update 8,000 |
| `campaign-b1-base` | `update-500.pt`, `update-1000.pt`, `update-1500.pt`, `update-2000.pt` | Warm start from A update 8,000. Best historical and best source-space detector |
| `campaign-b3-init960` | Update-0 score only | Unchanged B1 weights at 960 |
| `campaign-b3-base` | Major files every 500 through `update-2000.pt` | B1 weights continued at 960 with zoom |
| `b1-source-space` | No weights. `val-0.json`, `val-0-960.json`, `predictions-0.pt`, `stage-recall.json` | Locked source-space rescore |
| `v11-base-scratch` | `update-1000.pt`, `update-2000.pt`, `recovery.pt` | v1.1 Base control |
| `v11-large-reference` | `update-1000.pt` through `update-8000.pt`, `recovery.pt` | v1.1 Large campaign |

v1.1 checkpoint hashes from the metrics summary, not rehashed here except update 2000 and update 8000:

| Checkpoint | SHA-256 | Bytes |
| --- | --- | --- |
| Base 1000 | `8e09c43d0917e483a2d9b1dfdf8f6e2846ad2775adf9b3d16b669aa22fa65847` | 172,695,613 |
| Base 2000 | `1e06b0ddc89d3ef628633b182de80a66fd6d5384b9cb14605979f23bfe6baa0d` | 172,695,677 |
| Large 1000 | `7121140ed1d4c2e0ccdc934f0b0f76dab7eafc5472cfd405922eb336e3cc16a1` | 281,838,293 |
| Large 2000 | `e2f2c6c8b5bc9572b65af8fdf71fa3cf75957183c12184af506a41b28e336ee4` | 281,838,357 |
| Large 3000 | `a83343c582faa51ab97b0905beeada3c353b719a1305dc385c04d3ab7fddeea6` | 281,838,357 |
| Large 4000 | `ba0a394f295cb692ac9673db11b2e580a8674769f982fd198011b4d8c528ae42` | 281,838,357 |
| Large 5000 | `d7178911f1c5cc2cd17a9a16af276f9760166e5ecb160a2fca008418440641b6` | 281,838,357 |
| Large 6000 | `13754a240242bc3176e77f1e9ae8adf75f21b19528265a39c37d9c5041fc1c27` | 281,838,357 |
| Large 7000 | `49d6e23330ce9b600406673a411826ed78353f4c3db9f0eab7d07fa5d700c457` | 281,838,357 |
| Large 8000 | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` | 281,838,357 |

Campaign A hashes recorded in `airportvisionnet-v1.0-campaign-a-results.md`: update 1000 `E72669AD3FC94D140FAC77F134CCBC2AC4BB1EEC647084486DF7553F522D12BF`, update 10000 `0AA9B0C46D922BCEB0840DF1A4CC4FFCDFF0C260A1FBF6B9DBF55E5305D1C6A5`. The B1 report records A update 8000 as `4e0f7cf0bbcc3541fd6d901deacd4d7336c3ff61148c94d56b21a5190aefb23f`. This audit did not rehash the Campaign A files.

## Strongest custom checkpoint

Under the current fair protocol — source-space ranked AP50, no confidence floor, 300-candidate budget, 1,439 eligible validation images, 18 classes — the strongest checkpoint is Campaign B1 `update-2000.pt`.

Source-space AP50 at 640 is 0.045923793407148646. Aircraft AP50 is 0.3321192345220738. The file was not modified by Phase 6 or by this audit.

v1.1 Large update 8000 is the best v1.1 checkpoint and is weaker on that protocol (0.019735836292842947). Historical Medium and v0.5 numbers use different heads, different training sets, and, for v0.5, an aircraft-only contract. They are not alternatives to B1 on this protocol.

Production detection remains YOLO11m / YOLO11n (`backend/app/services/detection_studio.py`, `backend/app/services/detection_quality.py`). None of these custom checkpoints replace it.

## v1.3 head compatibility

Phase 2 re-read the three research files and left them unchanged:

| File | SHA-256 | Bytes |
| --- | --- | ---: |
| `campaign-b1-base/update-2000.pt` | `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a` | 172,687,781 |
| `v11-large-reference/update-8000.pt` | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` | 281,838,357 |
| `v12-large-b1-learning-recovery/update-2000.pt` | `8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81` | 281,838,357 |

`load_research_weights` is still strict. The joint Large module is 23,450,432 parameters and is the module those files load into. The opt-in factorized Large module is 23,450,241 parameters. A joint file does not load into it: `heads.cls_tower.1.norm.weight` and `heads.cls_tower.1.norm.bias` have no destination, and `heads.quality.weight` and `heads.quality.bias` have no source. `describe_factorized_transfer` reports that split and sets `loads_as_trained_factorized_detector` false. It does not copy weights and does not write a checkpoint. Shape-matched tensors, including `heads.cls.weight`, could be copied by a later explicit step. That copy would not be a trained factorized detector, because the quality convolution would still be newly initialized.

`promote_to_production` still raises. The production path remains YOLO11m.

Phase 3 does not add parameters and does not store an assignment mode in the checkpoint. `assignment_mode` defaults to `legacy`. `assignment_transition` and `assignment_progress` are caller config. Loading `update-8000.pt` into the joint Large module leaves both at their defaults and does not advance a transition. The three hashes above were re-read after Phase 3 and still match.

## v1.4 candidate

v1.4 Large is the factorized module at 23,450,241 parameters. It does not have a checkpoint. A joint file still does not load into it. `assignment_mode`, `assignment_transition`, `background_strategy`, `localization_loss`, and `quality_on_selected_negatives` are caller config. None of them is stored by loading `update-8000.pt`. The v1.4 tests re-read that file when it is present and require the Phase 3 digest. No historical file is rewritten. `promote_to_production` still raises. Production detection remains YOLO11m.

v1.5 uses the same factorized parameter count, 23,450,241. It still has no checkpoint. `load_research_weights` still refuses a joint file. `load_shape_matched_initialization` copies matching tensors only when the caller sets `acknowledge_untrained_factorized=True`, leaves the quality convolution at its random initialization, and reports `loads_as_trained_factorized_detector` false. It does not write a file. The historical checkpoints were not modified.
