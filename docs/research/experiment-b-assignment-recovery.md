# Experiment B.4 assignment recovery

The four-image run left nine representable boxes without a positive cell. This experiment replaces the closest-stride greedy rule with a minimum-cost maximum-cardinality match across strides 8, 16, and 32, then retrains the same center head. It does not add a stride, a second slot, or training steps. The frozen test split was not used. Experiment A checkpoints were not read or written. Production YOLO11m, AirportVision-Seg v2, and Scene Intelligence 1.1 were not modified. The default AirportVisionNet remains the positive-distance head with the quarantine prior off.

Numbers are in `docs/research/assignment-recovery.json`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.assignment_recovery
```

`audit` prints the collision table and does not train.

## 1. Root cause

The center head can represent a box from the nearest cell when the center offset is at most half a stride and both sides lie in `[e^-4, e^4]` stride units. The previous rule then kept that box only at the single stride closest to its geometric-mean size, and the smaller box won the cell. A box that lost that one cell was dropped even when another stride had a free, representable cell. Those dropped boxes never entered the classification, objectness, or localization losses.

The nine misses are that collision, not a letterbox failure and not an ignore-region exclusion. Quarantine boxes stay out of the detection target. None of the nine is a non-positive or zero-area annotation.

## 2. Matching formulation

For one image, the left nodes are the eligible ground-truth boxes and the right nodes are feature-map cells. A cell at stride `s` is a candidate when the box center satisfies `|dx| <= 0.5` and `|dy| <= 0.5` in stride units, within `1e-4`, and both sides divided by `s` lie in `[e^-4, e^4]`. The edge cost is

```text
|log(sqrt(width * height)) - log(s)| + 0.05 * (|dx| + |dy|) + 1e-4 * s
```

Edges are sorted by box, slot, and cost. Successive shortest paths with Dijkstra potentials compute a minimum-cost matching among the maximum-cardinality matchings. Heap ties break by node id, so the same boxes produce the same matching. Each cell receives at most one box. A box with no selected edge is returned in `unmatched` and is not given a target.

The loss calls this matcher when the head is center-encoded and `center_assignment` is `global`, which is now the default for that encoding. `greedy` keeps the previous closest-stride rule. Positive-distance training ignores the flag, and `geometry_recovery` passes `greedy` so the archived one-image procedure stays on the old rule. The head tensor shapes are unchanged, so an Experiment A checkpoint still loads. A center checkpoint's weights still load; its targets change only where boxes used to share a cell.

## 3. Per-object collision audit

All nine boxes are category A: the width and height are inside the head range at strides 8, 16, and 32, and each has one candidate cell at each stride. None is category B (no candidate), C (non-positive width or height), or D (excluded by the source supervision mask). Letterbox scale is 0.5 on every 640×640 frame, with no pad. The earlier "0.8 × 4" description is the letterboxed aircraft below; the stored annotation is 1.5 × 8 px.

| Image | Index | Class | Original px | Letterboxed px | Area | Greedy winner | Global slot |
| --- | ---: | --- | --- | --- | ---: | --- | --- |
| Cone anchor, ground:05 | 9 | worker | 11.5 × 38.2 | 5.75 × 19.11 | 109.9 | safety-vest 13, stride 8 | stride 16, (13, 5) |
| Large aircraft, ground:03 | 0 | aircraft | 1.5 × 8.0 | 0.75 × 4.0 | 3.0 | aircraft 1, stride 8 | stride 16, (13, 12) |
| Workers, ground:03 | 5 | worker | 9.0 × 48.9 | 4.5 × 24.45 | 110.0 | safety-vest 10, stride 8 | stride 16, (9, 3) |
| Workers, ground:03 | 7 | worker | 9.0 × 52.4 | 4.5 × 26.22 | 118.0 | safety-vest 12, stride 8 | stride 16, (9, 2) |
| Tug, ground:04 | 1 | tug | 66.7 × 76.0 | 33.35 × 38.0 | 1267.3 | tug 2, stride 32 | stride 8, (11, 34) |
| Tug, ground:04 | 7 | aircraft | 42.0 × 26.7 | 20.99 × 13.33 | 279.8 | tug 0, stride 16 | stride 32, (3, 7) |
| Tug, ground:04 | 10 | aircraft | 65.2 × 33.3 | 32.60 × 16.67 | 543.3 | aircraft 5, stride 16 | none |
| Tug, ground:04 | 11 | aircraft | 33.6 × 26.7 | 16.78 × 13.33 | 223.8 | aircraft 5, stride 16 | stride 16, (5, 17) |
| Tug, ground:04 | 12 | aircraft | 8.2 × 9.3 | 4.12 × 4.64 | 19.1 | aircraft 6, stride 8 | stride 8, (10, 36) |

Eight of the nine move to a free cell. Box 10 does not. Its center is (272.98, 83.00). Three other boxes have centers in the same neighborhood and the same three cells, and no others:

| Index | Class | Center | Letterboxed size | Cell it receives |
| ---: | --- | --- | --- | --- |
| 2 | tug | (273.35, 83.33) | 33.35 × 17.33 | stride 32, (2, 8) |
| 5 | aircraft | (277.85, 82.00) | 14.62 × 13.33 | stride 8, (10, 34) |
| 10 | aircraft | (272.98, 83.00) | 32.60 × 16.67 | unmatched |
| 11 | aircraft | (278.93, 82.00) | 16.78 × 13.33 | stride 16, (5, 17) |

Four boxes, three slots. The maximum matching has size 3. The unmatched box is reported. It is not dropped silently.

The 1.5 × 8 aircraft is a stored annotation: class 0, `cx` 0.618359375, `cy` 0.66875, normalized width 0.00234375, normalized height 0.0125. Those fractions are 1.5/640 and 8/640. Letterbox halves them to 0.75 × 4. The box that took its stride-8 cell is also stored: class 0, normalized width 0.00078125, height 0.0015625, which is 0.5 × 1.0 original pixels and 0.25 × 0.5 after letterbox. The smaller area won under the greedy rule. The global match keeps that smaller box on stride 8 and moves the 1.5 × 8 box to stride 16. Neither annotation was removed.

## 4. Architecture

No layer was added. The center-offset head, the shared backbone, and the strides 8, 16, and 32 stay as they are. `tanh` still limits the offset to half a cell, so a candidate outside that radius would be an impossible target and is not created.

Alternative C was measured and not built. The saturated component needs one more slot. A second anchor on the existing cells would add 23 output channels per cell. With a shared 32-channel stem that is 759 parameters per head and 2,277 across the three heads, and it doubles the decoded candidates before NMS. A stride-4 detection head would add an 80×80 map. The four centers span 5.6 px in x and 1.3 px in y, so they land on two stride-4 cells rather than four; those two extra cells, together with the three existing cells, would be enough for this component. Both changes alter the checkpoint. The present head does not.

## 5. Coverage

| Image | Greedy | Global |
| --- | ---: | ---: |
| Cone anchor | 15/16 | 16/16 |
| Large aircraft | 4/5 | 5/5 |
| Workers and vests | 11/13 | 13/13 |
| Tug | 12/17 | 16/17 |
| All four | 42/51 | 50/51 |

Global cells used: 28 at stride 8, 13 at stride 16, and 9 at stride 32. The grids contain 2,100 cells, so the shortage is the local cluster above, not the map size. Assigned boxes reconstruct with a maximum gap under `2e-5`. By class, global assignment covers 21/22 aircraft, 12/12 workers, 10/10 safety-vests, 4/4 cones, and 3/3 tugs.

## 6. Four-image training

Both arms use seed 4101, AdamW at 0.001, clip 1.0, 160 steps, 320 px, the same four training images, threshold 0.05, the same NMS, and logit quarantine prior 10 applied after the clip. Decode does not receive ignore boxes. Every step clipped. Losses stayed finite.

| | Greedy | Global |
| --- | ---: | ---: |
| Macro AP50 | 0.799 | 0.928 |
| Precision | 0.905 | 0.917 |
| Recall | 0.745 | 0.863 |
| True positives | 38 | 44 |
| False positives | 4 | 4 |
| False negatives | 13 | 7 |
| Positive-cell class accuracy | 1.0 | 1.0 |
| Mean positive-cell IoU | 0.770 | 0.803 |
| Positive cells | 42 | 50 |
| Ignored objectness, mean / max | 0.0197 / 0.030 | 0.0197 / 0.027 |
| Ignored cells above 0.05 | 0 | 0 |
| Valid-negative objectness, mean / max | 0.0124 / 0.046 | 0.0130 / 0.036 |
| Valid negatives above 0.05 | 0 | 0 |
| Decoded boxes | 15, 4, 11, 12 | 16, 5, 13, 14 |
| Assigned / unassigned | 42 / 9 | 50 / 1 |
| Final loss | 3.050 | 2.786 |

The true-positive counts are the integers implied by the reported recall and the 51-box denominator. All four global false positives are aircraft, and all seven false negatives are aircraft. One of those seven is the unmatched box. The other six were assigned and still missed IoU 0.5.

Per image, global AP50 is 0.923, 0.779, 0.908, and 0.926. The large-aircraft image remains the weak frame: cell IoU 0.589, aircraft recall 0.333 on three boxes, two of which are the 0.5 × 1 and 1.5 × 8 annotations.

## 7. Per-class metrics

Global assignment, threshold 0.05, quarantine centers kept in the denominator:

| Class | GT | AP50 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Aircraft | 22 | 0.640 | 0.789 | 0.682 |
| Tug | 3 | 1.0 | 1.0 | 1.0 |
| Worker | 12 | 1.0 | 1.0 | 1.0 |
| Safety-vest | 10 | 1.0 | 1.0 | 1.0 |
| Cone | 4 | 1.0 | 1.0 | 1.0 |

Greedy aircraft AP50 on this same rerun was 0.581, tug 0.663, worker 0.752, safety-vest 1.0, and cone 1.0. No decoded class is outside the ground set on either arm. Worker and tug both receive positive cells under the global match, and both reach recall 1.0.

## 8. Prediction overlays

Green is an assigned ground-truth box. Yellow is an unassigned ground-truth box. Red is the decode at 0.05. Small marks are the assigned cell centers. Ignore masks are not passed to the decoder. Files:

- `backend/data/external/runs/sanity/four-image-global-logit-prior-10-0-assignment.jpg`
- `backend/data/external/runs/sanity/four-image-global-logit-prior-10-1-assignment.jpg`
- `backend/data/external/runs/sanity/four-image-global-logit-prior-10-2-assignment.jpg`
- `backend/data/external/runs/sanity/four-image-global-logit-prior-10-3-assignment.jpg`

The tug overlay is the one with a yellow box: the unmatched 32.6 × 16.7 aircraft in the right-hand cluster. The greedy overlays are `four-image-greedy-logit-prior-10-0-assignment.jpg` through `four-image-greedy-logit-prior-10-3-assignment.jpg`. The earlier `four-image-logit-prior-*` files were not overwritten.

## 9. Regression tests

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py`: 43 passed.

The new tests lock two nearby boxes onto two different strides, a single shared cell leaving one box explicitly unmatched, an unrepresentable sliver staying unmatched, a claimed cell leaving a quarantine cell out of the negative loss, corner boxes, a small box and a large box on strides 8 and 32, a partially supervised image still assigning every box, both members of a colliding pair contributing box gradient, and four boxes on three shared cells leaving exactly one unmatched.

The one-image cone regression was repeated with the global matcher, cone-only boxes, prior 10, seed 4101, and 160 steps. The four cones stay on the same stride-8 cells as the greedy rule. Both repeats decode four cones and no other class, with cone AP50 1.0, precision 1.0, and recall 1.0. Mean positive-cell IoU is 0.668 on the run stored beside the four-image result and 0.729 on the immediate repeat. The archived pass was 0.760. Both new runs are below 0.75, so the one-image cell-IoU gate does not pass on this code path even though the cells and the decoded set match the old test.

## 10. Gate decision

The matcher does what it was built to do. Fifty of fifty-one eligible boxes receive one slot each, the fifty-first is named, and no cell has two owners. That fifty-first box is representable. The three strides do not contain a fourth slot for its cluster. Coverage of the boxes that can be assigned is a real improvement: worker, tug, safety-vest, and cone all reach AP50 1.0, precision stays at 0.917, and quarantine objectness stays near 0.02. Aircraft AP50 rises from 0.581 to 0.640 on the matched rerun and is still the weak class. The one-image cell IoU does not clear 0.75.

Assignment gate: FAIL

Four-image learning gate: FAIL

16-image training: NO-GO

Full-dataset training: NO-GO
