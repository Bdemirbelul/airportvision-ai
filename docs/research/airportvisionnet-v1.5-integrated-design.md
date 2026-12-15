# AirportVisionNet v1.5 Large

`v15_large_config()` is the candidate. `build()`, `v11_config()`, and `v14_large_config()` are unchanged. The trainer builds this module only when `learning_mode` is `v1.5`. The default learning mode stays `historical`.

| Piece | v1.5 | Official metric |
| --- | --- | --- |
| Parameters | 23,450,241 | Ceiling 23,450,432 |
| Score | Factorized | Unchanged |
| Negatives | Hybrid, floor 32, cap 128 | Not a protocol change |
| Quality | IoU on positives, 0 on selected negatives | Unchanged |
| Ranking | Capped pairwise on the composed score | Not a measured gain |
| Assignment | Task-aligned, geometry-dominant, predictions wired | Unchanged |
| Box loss | CIoU | GIoU remains the default |
| Neck | Existing bidirectional fusion | No new fusion |
| Sampler | `sequence_capped` when that policy is selected | Validation is not resampled |
| Decoder used for AP | `evaluation_decode_config` | Locked |
| Diagnostic decoder | `diagnostic_area_reserved_config` | Not AP50 |

The training entry `build_model` calls `v15_large_config()` for this mode, so the factorized head, hybrid budget, pairwise term, CIoU, and task-aligned predictions are the model the future campaign would run. That campaign has not been started.

A joint checkpoint does not strict-load. The only transfer function is `load_shape_matched_initialization`, and it refuses to run unless the caller acknowledges that the result is untrained.
