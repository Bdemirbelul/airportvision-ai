# AirportVisionNet v1.3 — Phase 3 dynamic assignment

Training stayed locked. No optimizer step ran. No checkpoint was written or replaced. Production YOLO11m, ByteTrack, AirportVision-Seg v2, and Scene Intelligence were not modified. Synthetic assignment counts in this note are supervision coverage. They are not detector AP50.

## Decisions

| Decision | Result |
| --- | --- |
| Engineering correctness | GO |
| Phase 4 development | GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |

Phase 4 may continue the architecture. It may not train. This phase does not authorize a consolidated training campaign.

## What the historical assigner does

The path is ground truth in source space, letterbox onto the network canvas, then `assign_image`. The default mode is still `legacy`.

On a reference-frame model the preferred-level bonus is 1.0, which is larger than any geometric score. When the nominal level can fill `assign_topk`, every positive for that object lands there. On the synthetic 640 scenes:

| Scene | Legacy positives by level P2–P5 | Geometry-adaptive positives |
| --- | --- | --- |
| 12-pixel cone | 8, 0, 0, 0 | 2, 0, 0, 0 |
| 40-pixel worker | 8, 0, 0, 0 | 4, 4, 0, 0 |
| 420-pixel aircraft | 0, 0, 0, 8 | 0, 4, 4, 0 |
| Six 10-pixel cones | 39, 3, 4, 2 (48 cells) | 12, 0, 0, 0 |

The cone scene is the concrete failure the new mode is aimed at. Legacy gives each small cone the same budget of 8 as the aircraft. When the center sample cannot fill those 8 cells on P2, the extras land on P3, P4, and P5. The aircraft is forced onto P5 by the bonus even though P3 and P4 can represent it. Geometry-adaptive keeps the cone cells on P2, requests 2 cells for a 12-pixel cone and 8 for the aircraft, and does not apply the bonus. The preferred level is still reported. It is no longer a hard assignment.

A center outside the canvas stays unmatched. A box whose every side exceeds `reg_max` on every stride stays unmatched, with `unrepresentable` set and with no distance target written. Those two outcomes were already the legacy contract. The new modes keep them.

## Opt-in modes

`assignment_mode` defaults to `legacy`. `geometry_adaptive` ignores class scores. `task_aligned` may use them. Both modes call one writer, so a cell still receives one class and one box. Phase 1 supervision modes and both score modes consume that same `LevelTarget`. The supervision reduction was not rewritten.

The task score is

```
A = (1 - w) * G + w * p^α * max(IoU, 1e-6)^β * G
```

`p` is the semantic probability. Factorized quality is not multiplied, because IoU is already the localization term. `α` and `β` are the existing assignment exponents, 1 and 6. If every candidate IoU is below 0.1, `w` is treated as 0, so a zero-IoU initialization keeps the geometric order. The transition names are `geometric` (`w = 0`), `geometry_dominant` (`w = 0.25`), `prediction` (`w = 1` when the IoU gate is open), and `progressive` (`w = assignment_progress`). The trainer does not pass predictions. The transition is a config field, not a checkpoint field, and not an optimizer step.

Conflict order places objects whose reference span is at most 64 ahead of larger objects, then breaks ties by score, object index, level, row, and column. A taken cell is not given a second box. An object that still has a free eligible cell receives one. An object whose cells are all taken is counted in `coverage_lost`.

Joint Large stays **23,450,432** parameters. Factorized Large stays **23,450,241**. No profile was added.

## Synthetic coverage

These scenes use the reference-frame Base geometry, which has the same strides, bins, and assignment contracts as Large. They do not score the validation set.

Every supervised scene above placed its objects under both new modes. The center-outside box placed nothing and was not marked unrepresentable. The oversized box placed nothing and was marked unrepresentable. The empty image produced no positives. Six packed cones all placed, with budget 2, all on P2.

An 80-pixel reference object, scaled with the canvas, kept preferred level 1 and a budget of 8 at 640, 800, and 960. Legacy put all 8 cells on P3 at each canvas. Geometry-adaptive split them across P2 and P3. At 800, one of the eight cells landed on P5. The nominal-level penalty is 0.001, and at that grid alignment a coarse cell center was close enough to enter the budget. That is a remaining weakness of the tie break, not a return of the 960 stride-unit bug: the distance targets reconstruct the box when multiplied by `stride * canvas / 640`.

Task-aligned assignment with the geometric transition matched the geometry-adaptive counts on every synthetic scene. A planted high-IoU cell can move the prediction transition. The same planted cell does not move `geometry_dominant`, and a zero-IoU prediction map does not move the geometric order.

## Candidate pool, separate from assignment

Saved stage-recall files measure decoded boxes at IoU 0.50. They do not measure which ground-truth objects received a training cell. There is no confidence-floor stage. IoU 0.75, per-object maximum IoU, and size-specific decoded recall are not in those files. The v1.2 recovery has no stage-recall file. Post-NMS oracle numbers below are copied from the Phase 2 audit. They are not detector AP50, and they cannot restore a box top-k or NMS already dropped.

| Campaign | Pre-topk recall | Post-topk | Post-NMS | Post-NMS oracle AP50 |
| --- | ---: | ---: | ---: | ---: |
| B1, 640 | 0.897660 | 0.747041 | 0.654519 | 0.556221 |
| v1.1 Large, 640 | 0.886633 | 0.691635 | 0.590371 | 0.488797 |
| v1.2 recovery, 640 | not stored | not stored | not stored | 0.477456 |

Cone pre-topk recall is 0.667820 on B1 and 0.577855 on v1.1 Large. Worker pre-topk recall is 0.784731 and 0.790989. Aircraft pre-topk recall stays above 0.93 on both 640 files. The Large post-NMS pools still do not clear oracle AP50 0.50. Changing assignment cannot invent boxes the saved decoder did not keep, and this phase did not rescore the validation set.

## Checkpoints

Re-read after this phase, unchanged:

| File | SHA-256 |
| --- | --- |
| `campaign-b1-base/update-2000.pt` | `ca768ade6929881e36e019c2d901809f107831b63cace0f5847b49fdacbfc32a` |
| `v11-large-reference/update-8000.pt` | `2e5f50e6a391186cde1e9aecc49b63d5d0429fd8eb9e1cc01d25fbfb344f9ab8` |
| `v12-large-b1-learning-recovery/update-2000.pt` | `8b1500b4e61a0668bb732ad813cfffc1ed316d01ce781a0d96d5bfde14603a81` |

`load_research_weights` still accepts the joint Large file and does not read an assignment mode from it. `promote_to_production` still raises.

## Tests

`tests/test_airportvisionnet_v13_phase3.py`: 10 passed. They cover legacy equality, fine-level small objects, the large-object budget cap, unrepresentable and outside and border and cropped boxes, one box per cell, small-object priority, lost coverage, dense cones, empty images, ignore, unsupervised classes, verified background, the budget formula, 640/800/960 reconstruction, detached task scores, zero-IoU stability, transition states, joint and factorized targets, the four v1.3 supervision modes, checkpoint loading, the parameter ceiling, mixed precision, the training lock, and production isolation.

Regression after these edits: Phase 1, Phase 2, v1.2, and the historical assignment files — 89 passed. No optimizer update was taken.

## Remaining weaknesses

- The new modes have no validation AP50. The synthetic scenes show different supervision, not a better detector.
- Legacy remains the training default. A future run would have to select a mode on purpose.
- The 0.001 nominal penalty does not keep every coarse cell out of the budget. The 800 canvas put one P5 cell on an 80-pixel reference object.
- Task-aligned matching is untrained. The trainer still does not pass predictions.
- Cone and worker pre-topk recall on the saved Large cache is well below aircraft recall. Assignment changes do not restore objects the decoder never emitted.
- The v1.1 Large and v1.2 recovery post-NMS pools remain below oracle AP50 0.50.
- Equipment classes with a handful of training boxes remain capped by the dataset.
