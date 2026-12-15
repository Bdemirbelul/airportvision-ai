# AirportVisionNet v1.3 assignment mathematics

The default assigner is unchanged. This note defines the two opt-in modes. Neither mode has a measured AP50.

## Units

Assignment runs on the network canvas, after letterbox. Four quantities stay distinct:

| Quantity | Unit |
| --- | --- |
| Ground-truth box | Canvas pixels |
| Feature stride | Canvas pixels per cell |
| Distance target | Bins. One bin is `stride * unit_scale` canvas pixels |
| Nominal size | `max(width, height) / unit_scale`, compared with the historical size bins |

`unit_scale` is 1 in the stride frame and `canvas / 640` in the reference frame. A side outside `[0, reg_max]` is not a candidate. It is not clamped.

## Legacy mode

`assignment_mode="legacy"` is the historical function.

Ordinary candidates are up to 64 samples inside a center radius

```
radius = min(max(1.5 * stride, 0.5 * min(width, height)), 0.5 * max(width, height))
```

The cell center must lie inside the box, and the four sides must fit the bins. The score is `1 / (1 + distance / stride)`, plus a preferred-level bonus of 0.01 in the stride frame and 1.0 in the reference frame. Each object keeps at most `assign_topk` cells (8). If no ordinary cell exists, one nearest cell with a half-cell offset is eligible when its sides fit. The trainer does not pass predictions, so the task branch does not run in training.

## Shared candidate geometry

Both new modes use one writer. A selected cell receives one class, one box, and one distance target. Two levels may both supervise the same object. That is two cells, not one cell with two boxes.

A cell is an ordinary candidate on a level when all of the following hold:

- Its center is inside the ground-truth box and on the feature map.
- Every side from that center lies in `[0, reg_max]`.
- The level can represent the object span: `max(width, height) <= 2 * reg_max * stride * unit_scale`.
- If the stride is coarser than 4, `stride <= geometry_coarse_factor * span`, with `geometry_coarse_factor = 0.5`. The object then covers at least two cells of that level. Stride 4 is not removed by this test, so a sub-cell object can still use P2.

The geometric score does not divide by the stride alone, which is what made a coarse cell look better at the same pixel offset:

```
G = 1 / (1 + distance / max(span / 2, stride))
```

A nominal-level penalty of `0.001 * |level - preferred|` breaks ties toward the historical size bin. It cannot overturn a geometric gap of 0.01. Row and column add a smaller penalty so equal scores break in one order.

If an on-canvas object has no ordinary cell, the nearest cell with a half-cell residual is tried from fine stride to coarse, under the same representability and coarse-level rules. If that also fails, the object is counted in `unrepresentable` and no target is written. A center outside the canvas is `outside_canvas` and is not forced onto a border cell.

## Positive budget

For the new modes only:

```
covered = ceil(width / finest_stride) * ceil(height / finest_stride)
k = 0                                          if no valid cell exists
k = min(assign_topk, valid_cells, max(1, covered // 4))
```

`assign_topk` is 8. The divisor 4 stops a large box from requesting every interior cell. The ceiling stops the count from growing when the canvas grows. A 12-pixel cone on the synthetic 640 scene requests 2. A 420-pixel aircraft requests 8. Legacy still requests 8 for both, and that path is untouched.

## Task-aligned score

Geometry-adaptive assignment never reads a class score. Task-aligned assignment may. Predictions are detached before the score is computed, and the selected indices are Python integers, so the match is not in the loss graph.

The implemented score, for mixing weight `w`, is

```
A = (1 - w) * G + w * p^α * max(IoU, 1e-6)^β * G
```

`p` is the semantic class probability. `α` is the existing `assign_alpha` (1). `β` is the existing `assign_beta` (6). `β` is what stops a high probability with a poor box from outranking a moderate probability with a good box. Factorized quality is not a factor in `A`. The composed detection score already contains quality, and IoU is already the localization term. Multiplying quality again would count localization twice.

If the best candidate IoU is below `min_predicted_iou` (0.1), `w` is treated as 0. An uninitialized decoder with zero overlap therefore keeps the geometric order.

| Transition | `w` |
| --- | ---: |
| `geometric` | 0 |
| `geometry_dominant` | 0.25 |
| `prediction` | 1, unless the IoU gate closes |
| `progressive` | `assignment_progress`, a caller-set value in `[0, 1]` |

The trainer passes the model config and does not pass predictions. A task-aligned config in that loop stays on the geometric score. The transition is not stored in a checkpoint. Loading historical weights cannot advance it.

## Conflicts

Candidates are ordered by small-object tier, then score, then object index, level, row, and column. The small tier is every object whose reference-frame span is at most 64, the first historical size bin. A cell keeps the first owner. The later object tries its next eligible cell. After that pass, an object that still has no cell and still has a free eligible cell receives one. If every remaining cell is taken, `coverage_lost` increments and no second box is written into the taken cell.

## What this does not change

The legacy center sample, the preferred-level bonus, top-k, NMS, the backbone, the neck, and both parameter counts stay as they were. Joint Large remains 23,450,432. Factorized Large remains 23,450,241.
