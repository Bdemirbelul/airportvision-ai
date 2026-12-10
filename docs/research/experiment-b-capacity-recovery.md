# Experiment B.5 prediction capacity and regression stability

The one-slot global matcher from Experiment B.4 assigns 50 of 51 eligible boxes. The remaining aircraft shares three half-cell slots with three other boxes. This experiment rebuilds that candidate graph, tests a wider representable offset and a second slot on the existing cells, and repeats the archived one-image cone protocol without lowering its gate.

The frozen test split was not used. No 16-image, 32-image, or full-dataset training was run. Experiment A checkpoints were not read or written. Production YOLO11m, AirportVision-Seg v2, and Scene Intelligence 1.1 were not modified. The default AirportVisionNet remains one slot, a half-cell center offset, and the quarantine prior off.

Numbers are in `docs/research/capacity-recovery.json` and `docs/research/capacity-cone-protocol.json`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.capacity_recovery
.\.venv\Scripts\python -m app.research.airportvisionnet.capacity_recovery slots
```

The first command trains the half-cell baseline and the 0.75-offset arm. The second trains only the two-slot arm and merges it into the same JSON. `audit` writes the candidate graph and does not train.

- Assignment gate: PASS
- One-image regression: FAIL
- Four-image learning gate: FAIL
- 16-image experiment: NO-GO

Assignment passes on the two-slot head: all 51 boxes receive distinct slots whose offsets the head can emit. The learning gate stays closed. Coverage alone does not open it. Both capacity changes that reach 51/51 lower aircraft detection on this four-image protocol, and the one-image cone gate does not reproduce.

## 1. Baseline reproduction

There is no saved B.4 checkpoint, so the half-cell arm is a fresh optimization with the same protocol: seed 4101, `torch.manual_seed` only, AdamW at `1e-3`, weight decay `0.01`, gradient clip `1.0`, 160 steps, input 320, logit quarantine prior 10 applied after the clip, score threshold 0.05, global matching, empty ignore at scoring. All four frames are 640×640, letterbox scale 0.5, no pad. The manifest split is train.

The assignment reproduces exactly. Eligible boxes are 16, 5, 13, and 17. The half-cell match assigns 16, 5, 13, and 16. The only unmatched index is tug-image box 10. Stride counts are unchanged: cone anchor 10/4/2, large aircraft 2/1/2, workers 8/4/1, tug 8/4/4. Reconstruction gap stays under `2e-5`.

The fresh training is the same qualitative detector and a slightly different trajectory. Macro AP50 is 0.942, precision 0.938, recall 0.882, true positives / false positives / false negatives 45/3/6, mean positive-cell IoU 0.812, classification accuracy 1.0. B.4 reported 0.928, 0.917, 0.863, 44/4/7, and 0.803. Aircraft AP50 is 0.710 with recall 0.727. Tug, worker, safety-vest, and cone are AP50 1.0 and recall 1.0. The three false positives and six false negatives are aircraft. Ignored-cell objectness mean/max is 0.0190/0.0294, and no ignored or valid-negative cell exceeds 0.05. Decoded classes are only the classes present in each image. Parameters 414,138. Peak GPU allocation 128,706,560 bytes. Mean forward-plus-decode latency on one 320 image is 14.36 ms over 20 calls after one warmup.

## 2. One-image cone regression

The archived gate is unchanged: 4/4 cones assigned, reconstruction gap below `1e-3`, decoded boxes at most 8 and only class 8, cone AP50 at least 0.75, positive-cell IoU at least 0.75. The archived pass was cone AP50 0.752, recall 0.75, precision 1.0, cell IoU 0.760.

The cone centers stay on the same four stride-8 cells under greedy and global matching. Letterboxed boxes are `[56.25, 193.34, 58.75, 202.23]`, `[78.75, 204.89, 81.5, 216.0]`, `[22.75, 207.11, 26.0, 219.55]`, and `[100.5, 199.11, 102.25, 206.22]`. Global claims are stride 8 only: boxes 0–3 at cells `(24, 7)`, `(26, 10)`, `(26, 3)`, and `(25, 12)`.

Three independent repetitions used the original procedure: greedy assignment, prior 10, seed 4101, 160 steps, and the ignore-aware cone measurement. The gate was not lowered.

| Run | Cone AP50 | Cell IoU | Decoded | Classes | Precision | Recall | Ignored objectness | Gate |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Stochastic 1 | 0.337 | 0.669 | 4 | 8 | 0.667 | 0.500 | 0.021 | FAIL |
| Stochastic 2 | 0.505 | 0.715 | 4 | 8 | 0.667 | 0.500 | 0.021 | FAIL |
| Deterministic | 0.505 | 0.749 | 4 | 8 | 0.667 | 0.500 | 0.022 | FAIL |

The deterministic run sets `torch.use_deterministic_algorithms(True)`, cuDNN deterministic, benchmark off, and `cuda.manual_seed_all(4101)`. Precision and recall are identical on all three runs: two of four cones score at IoU 0.50, and one of the four decoded boxes has its center inside a quarantine box, so the ignore-aware scorer counts one false positive. The empty-ignore scorer used by the four-image measurement reports cone AP50 1.0 at a similar cell IoU. That difference is the scorer. The cell IoU itself moves from 0.669 to 0.749 across matched runs and does not reach the archived 0.760. The miss is optimization variance on a fixed assignment, plus the original ignore-aware score. It is not a changed cell, a changed class set, or a relaxed gate.

## 3. Candidate graph

Tug-image indexes 2, 5, 10, and 11 share exactly three half-cells and no others. Centers and letterboxed sizes:

| Index | Class | Center | Size | Half-cell it receives at offset 0.5 |
| ---: | --- | --- | --- | --- |
| 2 | tug | (273.35, 83.33) | 33.35 × 17.33 | stride 32, (2, 8), offset (0.042, 0.104) |
| 5 | aircraft | (277.85, 82.00) | 14.62 × 13.33 | stride 8, (10, 34), offset (0.231, −0.250) |
| 10 | aircraft | (272.98, 83.00) | 32.60 × 16.67 | unmatched |
| 11 | aircraft | (278.93, 82.00) | 16.78 × 13.33 | stride 16, (5, 17), offset (−0.067, −0.375) |

The three shared cells are stride 8 `(10, 34)` at pixel center `(276, 84)`, stride 16 `(5, 17)` at `(280, 88)`, and stride 32 `(2, 8)` at `(272, 80)`. Box 10 can represent itself from each of them:

| Stride | Cell | dx | dy |
| ---: | --- | ---: | ---: |
| 8 | (10, 34) | −0.378 | −0.125 |
| 16 | (5, 17) | −0.439 | −0.313 |
| 32 | (2, 8) | 0.030 | 0.094 |

All three are occupied by the other boxes. The maximum half-cell matching has size 3. The nearest cells outside that radius, for box 10, are:

| Stride | Cell | dx | dy | Inside 0.75 and free after the half-cell match |
| ---: | --- | ---: | ---: | --- |
| 8 | (10, 33) | 0.622 | −0.125 | yes |
| 16 | (4, 16) | 0.561 | 0.687 | yes |
| 16 | (4, 17) | −0.439 | 0.687 | yes |
| 16 | (5, 16) | 0.561 | −0.313 | yes |

`tanh` scaled by 0.5 cannot emit 0.561. `tanh` scaled by 0.75 can: `atanh(0.561 / 0.75)` is finite, and a unit test drives channel 0 to 0.62 and decodes that center. The geometric-mean side of box 10 is about 23.3 px. The minimum-cost free cell at radius 0.75 is stride 16 `(5, 16)`, cost about 0.422, against about 1.11 for stride 8 `(10, 33)`.

The wider matcher solves the half-cell problem first and only then offers a free wider cell to a box that still has no slot. Occupied half-cell slots stay put. A full re-match at 0.75 moves boxes that were already assigned, including the cone image, and was rejected. With the two-stage rule the other three images keep their half-cell stride counts, and the tug image goes from 16/17 to 17/17 by adding one stride-16 positive. Every encoded offset is at most 0.75, and at least one assigned offset is above 0.5, so the target is representable only because the head limit is 0.75.

A stride-4 map was not added. The four centers span 5.6 px in x and 1.3 px in y, so they fall on two stride-4 cells. That would be a new detection stride.

## 4. Capacity extensions

Three arms use the same four images, seed, optimizer, clip, 160 steps, threshold 0.05, and post-clip logit prior.

|  | A. One slot, offset 0.5 | B. One slot, offset 0.75 | C. Two slots, offset 0.5 |
| --- | ---: | ---: | ---: |
| Assigned | 50/51 | 51/51 | 51/51 |
| Macro AP50 | 0.942 | 0.867 | 0.919 |
| Precision | 0.938 | 0.878 | 0.796 |
| Recall | 0.882 | 0.843 | 0.843 |
| TP / FP / FN | 45 / 3 / 6 | 43 / 6 / 8 | 43 / 11 / 8 |
| Aircraft AP50 | 0.710 | 0.642 | 0.594 |
| Aircraft recall | 0.727 | 0.682 | 0.636 |
| Tug AP50 / recall | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| Worker AP50 / recall | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 1.0 |
| Vest AP50 / precision / recall | 1.0 / 1.0 / 1.0 | 1.0 / 1.0 / 1.0 | 1.0 / 0.909 / 1.0 |
| Cone AP50 / precision / recall | 1.0 / 1.0 / 1.0 | 0.691 / 0.750 / 0.750 | 1.0 / 0.667 / 1.0 |
| Positive-cell IoU | 0.812 | 0.755 | 0.720 |
| Class accuracy | 1.0 | 1.0 | 1.0 |
| Ignored objectness mean / max | 0.0190 / 0.0294 | 0.0188 / 0.0276 | 0.0226 / 0.1243 |
| Parameters | 414,138 | 414,138 | 416,415 |
| Peak GPU bytes | 128,706,560 | 128,706,560 | 136,157,184 |
| Latency | 14.36 ms | 14.63 ms | 19.82 ms |
| Final loss | 2.743 | 2.936 | 5.796 |
| Clip hits | 160 | 160 | 160 |

Arm B keeps every previous assignment and places box 10 at stride 16 `(5, 16)`. Cone targets do not move, and cone AP50 still falls from 1.0 to 0.691 because every cell is scaled by `tanh * 0.75`. Aircraft AP50 falls from 0.710 to 0.642. Worker, tug, and vest stay at AP50 1.0 and recall 1.0. No foreign class appears. The internal four-image check passes on coverage and cell IoU. The learning gate does not: cone and aircraft both regress.

Arm C leaves the offset limit at 0.5. Slot 0 is the one-slot matching. Box 10 is then placed on a second slot of a cell it can already represent. Its cheapest half-cell is stride 32 `(2, 8)`, offsets 0.030 and 0.094, which slot 0 already gives to the tug. The extra slot uses that same cell. The tug image therefore has five stride-32 positives and 17/17 assigned. The other three images stay 16/16, 5/5, and 13/13, with no extra claims. Reconstruction gap stays under `2e-5`. Classification accuracy on the positive cells is 1.0.

The head change is one extra box, objectness, and class group on each existing detection stride. Default `prediction_slots` is 1, and that path still emits rank-4 tensors `(N, 4, H, W)`, `(N, 1, H, W)`, and `(N, 18, H, W)`. With two slots the box is `(N, 2, 4, H, W)` and the logits are `(N, 2, 18, H, W)`. The added parameters are 759 per head and 2,277 across three heads: 32×4+4 box, 32+1 objectness, and 32×18+18 logits. Objectness and class biases stay at −4. The decoder walks every slot, keeps a prediction when objectness and the max class are both above 0.05, and then runs the same class-wise NMS. Decode does not read an ignore mask. The loss rejects extra slots unless assignment is global, so a second slot cannot fall back to the greedy rule and overwrite a cell.

The first two-slot training read the grid as `box.shape[2]` and `box.shape[3]`. On a five-dimensional box those axes are the channel count and the height, so the loss matched a 4-row map. That run reached AP50 0.267, cell IoU 0.278, and decoded catering-truck and connected-boarding-bridge. It was discarded after the grid read was corrected to the last two spatial axes. The table is the corrected run. A unit test now requires the two-slot loss to supervise all four cluster boxes on a 320 input.

On the corrected run, aircraft AP50 falls from 0.710 to 0.594 and aircraft recall from 0.727 to 0.636. Cone recall stays 1.0 and cone precision falls to 0.667, which is two extra cones. Vest precision falls to 0.909. False positives rise from 3 to 11. Positive-cell IoU falls from 0.812 to 0.720. One ignored cell reaches objectness 0.124, above the 0.05 threshold; the baseline maximum was 0.029. Decoded classes stay inside each image's annotated set. Peak memory rises by about 7.5 MB and latency from 14.36 ms to 19.82 ms. The higher final loss is the second slot's negative objectness summed over the same 2,100 cells before division by the positive count.

Per image, the corrected two-slot arm decodes 18, 6, 14, and 16 boxes, against 16, 5, 13, and 14 for the baseline. Cell IoU by image is 0.716, 0.560, 0.645, and 0.829. The large-aircraft image was already at 0.573 on the baseline.

Overlays, green ground truth, yellow unmatched ground truth, red predictions, and orange assigned-cell centers:

- `backend/data/external/runs/sanity/four-image-global-offset-0.5-logit-prior-10-{0,1,2,3}.jpg`
- `backend/data/external/runs/sanity/four-image-global-offset-0.75-logit-prior-10-{0,1,2,3}.jpg`
- `backend/data/external/runs/sanity/four-image-global-offset-0.5-slots-2-logit-prior-10-{0,1,2,3}.jpg`

Each has a matching `*-assignment.jpg`.

## 5. Regression tests

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py` pass, 46 tests. The new coverage test checks that slot 0 on the four-box cluster equals the one-slot match, that the leftover box lands on the extra slot with offset at most 0.5, that a two-slot head emits `(1, 2, 4, H, W)` while a 320 forward is 40×40 at stride 8, that decode still returns six columns, and that the loss supervises four positives. The half-cell head test still requires offsets inside 0.5. The four-box one-slot test still expects one unmatched box. The wider-offset test still requires a representable target above 0.5 and at most 0.75, without moving the occupied half-cell slots.

## 6. Gate decisions

Assignment gate: PASS. The two-slot match gives all 51 eligible boxes a distinct slot. Every selected offset is inside the head range, including box 10 at 0.030 and 0.094. Slot 0 is unchanged. No annotation was removed, and quarantine boxes stay out of the detection target.

One-image regression: FAIL. Three original-protocol runs, including a deterministic run, stay below cone AP50 0.75. The best cell IoU is 0.749. The 0.75 gates were not relaxed.

Four-image learning gate: FAIL. The two-slot head covers every box and keeps tug and worker at AP50 1.0 and recall 1.0, and cone and vest at AP50 1.0 and recall 1.0. Aircraft AP50 falls from 0.710 to 0.594, false positives rise from 3 to 11, cone precision falls to 0.667, and positive-cell IoU falls from 0.812 to 0.720. The 0.75-offset head also covers every box and regresses cone AP50 to 0.691 and aircraft AP50 to 0.642. Either change is a detection regression, so the learning gate stays closed.

16-image experiment: NO-GO. The one-image cone gate and the four-image learning gate are both closed. These four-image numbers are training-set measurements on four images. They are not a validation result.
