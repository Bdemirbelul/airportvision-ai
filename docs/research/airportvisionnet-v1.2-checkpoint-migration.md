# AirportVisionNet v1.2 — Checkpoint migration

Audit date: 2026-12-14. Policies live in `backend/app/research/airportvisionnet/v1/checkpoints.py`. The classification helper is `classify_state_dict` in `learning_core.py`. No new trained checkpoint was written. The original files were not overwritten.

## Policies

| Situation | Policy |
| --- | --- |
| Exact restoration | `load_research_weights` copies tensors when the profile, the distance frame, and every shape match. Missing metadata means the stride frame. |
| Same profile, stride file, reference module | Refused by `load_research_weights`. `migrated_reference_state` may copy the tensors only with `acknowledge_untrained_reference=True`. `heads.level_distance_bias` is created at zero. The result is an initialization. `trained_reference` stays false. At canvas 640 the distance unit matches the stride frame. The preferred-level bonus does not. |
| Same profile, reference file, reference module | Exact restoration, including the 528 bias parameters. |
| Cross profile | Refused. `classify_state_dict` lists shape mismatches and name gaps. No resize, no tiling, and no claim that a Base tensor is a Large tensor. |
| Partial warm start | A report must list every loaded name, every shape mismatch, every skipped source name, and every destination name that stays at its initializer. A zero fill is a newly initialized tensor, and the report says so. |
| Optimizer state | A future continuation builds a new AdamW. Campaign A moments were not part of B1, and they are not part of a v1.2 start. |
| Readiness | `save_research_checkpoint` still refuses to mark a run trained without authorized evidence. Historical files stay in place unless `allow_existing` is set. |

`classify_state_dict` always sets `function_preserving_across_profiles` to false. A matching name list is not a function-preserving map when the widths differ.

## What was loaded in this worktree

`test_recorded_checkpoints_restore_only_inside_their_own_contract` found the three campaign files and restored them with `load_research_weights` on CPU. No image was scored.

| File | Destination | Parameters after load |
| --- | --- | ---: |
| `backend/runs/airportvisionnet-v1/campaign-b1-base/update-2000.pt` | mode `v1.0` Base | 14,358,116 |
| `backend/runs/airportvisionnet-v1/v11-base-scratch/update-2000.pt` | mode `v1.1` Base | 14,358,644 |
| `backend/runs/airportvisionnet-v1/v11-large-reference/update-8000.pt` | mode `v1.1` Large | 23,450,432 |

Loading the v1.1 Base file into v1.1 Large raised `ValueError`. Loading a synthetic stride Base state into a reference Base module raised `ValueError` on the distance frame. `migrated_reference_state` on that synthetic state produced a zero `heads.level_distance_bias` and `classify_state_dict` reported that name as newly initialized.

XL has no trained checkpoint. Its v1.0 count is 40,880,624 and its v1.1 count is 40,881,152. Those are constructor counts.

## Report contents for a future migration

A migration report for the recommended campaign has to name:

- loaded: every B1 tensor whose shape matches the reference Base module
- transformed: none, unless a later mathematically specified map exists
- skipped: none expected for Base-to-Base, because the stride module's names are a subset of the reference module
- newly initialized: `heads.level_distance_bias`, zeros
- source frame: stride
- destination frame: reference
- `trained_reference`: false
- optimizer: fresh

That report is produced at the moment of the copy. This package did not write the migrated state to disk.
