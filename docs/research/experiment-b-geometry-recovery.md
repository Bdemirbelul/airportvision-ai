# Experiment B geometry and ignore-region recovery

One ground-operations training representative, cones only, 320 px, 160 AdamW steps, learning rate 0.001, seed 4101, score threshold 0.05. No augmentation. The objectness-tail penalty stays at coefficient 0. Experiment A checkpoints were not read or written. The frozen test split was not used.

The archived one-image result is `docs/research/cone-one-image-baseline.json` (a copy of the objectness-tail comparison). The new measurements are `docs/research/geometry-recovery.json`.

```powershell
cd backend
.\.venv\Scripts\python -m app.research.airportvisionnet.geometry_recovery
```

Optional arguments replace the default prior coefficients 0 and 10. A rerun replaces the rows whose ignore prior is applied after the gradient clip. GPU noise can move AP50 by a few thousandths; the numbers below are the file on disk.

## 1. Verified root cause

Valid negative cells were already suppressed in the archived run: 1,999 cells, mean objectness 0.004, maximum 0.010, and zero of them above 0.05. The objectness-tail penalty had nothing left to penalize. It stays off.

The decoded foreign boxes came from quarantined cells. Those cells are excluded from classification and objectness loss. Their mean objectness in the archive is 0.876. Decode has no access to the quarantine rectangles, so those cells pass the 0.05 gate and the untrained class argmax is a class this image does not supervise. Compact indexes 2, 13, and 15 are connected-boarding-bridge, jet-bridge, and ramp-loader.

The box head emitted only positive distances from a cell center to the four edges, so every decoded box contained its cell center. Ten of the twelve positive cells had centers outside the cone. The clamped training target itself had mean IoU 0.573 against the cone, and the four stride-8 cells had mean IoU 0.007. Strict interior coverage on this image is 0 of 4 cones at stride 8, 1 of 4 at stride 16, and 1 of 4 at stride 32. At least two of the four cones have no interior cell on the detection grid. A positive-distance target cannot represent those cones.

## 2. Model changes

The detection head still has four box channels. `box_encoding` defaults to `ltrb`, so existing checkpoints keep the positive-distance head. The corrective runs use `center`.

Center channels are `tanh(raw) * 0.5` for the cell offset and `exp(clamp(raw, -4, 4))` for width and height in stride units. Decode is `center = grid + offset * stride` and `box = center ± size * stride / 2`. Production decode still takes no ignore mask.

Assignment:

- `ltrb` uses a cell only when its center lies strictly inside the box. The old 1.5-stride nearest-cell fallback is gone. A cone with no interior cell is counted in `unassigned`.
- `center` uses the nearest cell when both offsets are at most half a stride. Each box is then kept only at the detection stride closest to its geometric-mean size, among 8, 16, and 32. Ties go to the finer stride. Other levels report that object as unassigned.

Localization for `center` keeps GIoU and adds smooth L1 on `(dx, dy, width, height)` with coefficient 1. GIoU's offset gradient was measured at 0 on the two cones that already sat inside the initial cell box, so the parameter loss is what moves the center.

On a positive cell every class logit is a one-hot negative except the assigned class. Background cells still train only the classes that source annotates. Ignored cells stay out of classification, objectness BCE, and the class prior.

The quarantine term is mean squared error of the objectness logit toward -4, on cells inside a quarantine box and outside a supervised box. It is not a background label: the BCE weight on those cells stays 0. The objectness convolution is evaluated on detached features, so the penalty updates that kernel and does not flow into the stem. In the training loop the detection loss is clipped to global norm 1 first, and the quarantine term is applied after the clip. Coefficient 10 applied before the clip scaled the localization step down and dropped cell IoU to 0.290.

## 3. Mathematical representation

A positive-distance box is `cell ± positive * stride`. The cell center has to lie inside the ground-truth rectangle. Widths of these cones are 1.75, 2.50, 2.75, and 3.25 px. A stride-8 cell is 8 px wide, so most of them contain no cell center. Clamping an outside distance to 0 builds a different rectangle. That is why mean cell IoU sat near 0.53 while the network classified the positive cells perfectly.

A center-offset box can place its center anywhere inside the open half-cell neighborhood of the nearest grid point. Width and height stay positive. On this image the four stride-8 targets are:

| Offset x | Offset y | Width (stride) | Height (stride) |
| ---: | ---: | ---: | ---: |
| -0.3125 | 0.2225 | 0.3125 | 1.111 |
| 0.1719 | -0.1669 | 0.2188 | 0.889 |
| -0.4531 | 0.1666 | 0.4063 | 1.556 |
| -0.4844 | -0.1944 | 0.3438 | 1.389 |

The largest absolute offset is 0.484 stride. `tanh * 0.5` can reach it. A center that landed exactly on a cell boundary would only be approachable, because `tanh` never equals 1. Reconstructing the assigned targets back to pixels leaves a maximum gap of 2.1e-6.

Stride 4, which is the finest backbone map and is used for segmentation, still has an interior center in only 2 of the 4 cones. The other two cones are the ones that sit on stride 16 and stride 32. Adding a stride-4 detection head would not cover all four, and a new stride-2 level is a larger architecture than this image requires. Center offset at stride 8 covers all four.

Training every representable stride at once gives the coarse heads a weak GIoU gradient: a 32 px cell that already contains a 2 px cone barely changes IoU when it shrinks. Closest-stride assignment puts all four cones on stride 8 and lists them as unassigned at 16 and 32. They remain in the precision and recall denominator.

## 4. Assignment coverage by stride

Interior cell centers, positive-distance rule:

| Stride | Cones with an interior center |
| ---: | ---: |
| 4 | 2 of 4 |
| 8 | 0 of 4 |
| 16 | 1 of 4 |
| 32 | 1 of 4 |

Center encoding, before stride selection: 4 positives and 0 unassigned at strides 8, 16, and 32. All four cones are reconstructed.

Center encoding, closest stride, which is what the corrected runs train:

| Stride | Positives | Unassigned | Cones supervised from this level |
| ---: | ---: | ---: | ---: |
| 8 | 4 | 0 | 4 of 4 |
| 16 | 0 | 4 | 0 |
| 32 | 0 | 4 | 0 |

Union across levels: 4 of 4 cones have a positive cell. That coverage figure is separate from the 0.75 recall below. The missed cone is still in the evaluation.

## 5. Before and after

Same image, same budget, threshold 0.05. "Inside ignore" counts decoded boxes whose center falls in a quarantine rectangle. It is a diagnostic. Those rectangles are not passed to decode.

| Run | Cell IoU | Cone AP50 | Precision | Recall | Decoded | Classes | Ignored objectness | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Archived ltrb with fallback | 0.534 | 0.356 | 0.167 | 0.500 | 72 | 2, 8, 13, 15 | 0.876 | FAIL |
| Center, every stride, GIoU only | 0.413 | 0.252 | 0.200 | 0.500 | 88 | 2, 8, 13, 15 | 0.884 | FAIL |
| Center, closest stride, GIoU only | 0.002 | 0.000 | 0.000 | 0.000 | 37 | 2, 8 | 1.000 | FAIL |
| Center, closest stride, parameter L1, prior 0 | 0.796 | 0.376 | 0.250 | 0.750 | 65 | 2, 3, 8, 13 | 0.917 | FAIL |
| Center, closest stride, parameter L1, prior 10 after the clip | 0.760 | 0.752 | 1.000 | 0.750 | 4 | 8 | 0.021 | PASS |

On the passing run, positive-cell classification accuracy is 1.0 and mean positive objectness is 0.818. Valid-negative objectness mean is 0.013 and the maximum is 0.019, with zero cells above 0.05. Ignored-cell objectness mean is 0.021 and the maximum is 0.039, with zero ignored cells above 0.05. Duplicate pairs above IoU 0.5: 0. One of the four decoded cone boxes has its center inside a quarantine rectangle because that cone stands next to ignored people. Loss moved from 17.75 to 9.15. With the prior off, loss moved from 16.88 to 2.03 and cell IoU reached 0.796, while 91 ignored cells stayed above 0.05 and produced the foreign classes.

Single-image forward plus decode, mean of 20 iterations after one warmup: 12.8 ms with the prior off and 34.2 ms with the prior on, at 320 px. The graph is the same size. The spread is device time across the two runs.

## 6. Prediction overlays

Green is ground truth. Red is the decoded box at confidence 0.05.

- Archive: `backend/data/external/runs/sanity/cone-objectness-tail-0.jpg`
- Parameter L1, quarantine prior off: `backend/data/external/runs/sanity/cone-center-l1-split-prior-0.jpg`
- Passing run: `backend/data/external/runs/sanity/cone-center-l1-split-prior-10.jpg`

The prior-off overlay is covered in red boxes over the wing, the bridge, and the stand. The passing overlay draws four red cone boxes on the stand, three of them on the green cones. The fourth prediction is a cone-class box that does not reach IoU 0.5, which is the recall of 0.75.

## 7. Sanity gate

PASS for the corrected configuration. FAIL for the archived positive-distance run and for center encoding without the quarantine term.

| Requirement | Passing run |
| --- | --- |
| All four cones receive valid supervision | 4 of 4 at stride 8, reported unassigned at 16 and 32 |
| All four are geometrically representable | Reconstruction gap 2.1e-6, offsets at most 0.484 stride |
| No foreign-class detection | Decoded classes are compact index 8 only |
| Cone AP50 at least 0.75 | 0.752 |
| Mean positive-cell IoU at least 0.75 | 0.760 |
| No excessive duplicates | 0 pairs above IoU 0.5, 4 decoded boxes for 4 objects |
| Decode does not read the ignore mask | `decode_detections` is called with the threshold and the candidate cap only |
| Threshold fixed | 0.05 |

Recall is 0.75. The unmatched cone is a miss in the metric, not an object removed from the denominator. Assignment coverage (4 of 4) is the supervision result. Precision and recall are the decode result.

Limitations of the passing run: the quarantine penalty is a training loss. It teaches the objectness kernel to stay near logit -4 on the feature patterns inside this image's ignored regions. A later image can still fire there, because inference will not be given an ignore mask. The shared objectness kernel also pulled positive objectness down from 0.995 to 0.818. AP50 clears the gate by 0.002.

## 8. Tests

`tests/test_learning_controls.py` and `tests/test_airportvisionnet.py`: 33 passed.

Covered here: center encode/decode on a box narrower than the stride, strict `ltrb` leaving that box unassigned, closest-stride assignment, half-cell bounds on the center head, a nonzero offset gradient when the prediction already contains the target, quarantine prior gradient without a background label, quarantine prior stopped at the objectness kernel, ignore and background masks, candidate-capped NMS, and a synthetic batch whose loss decreases.

## 9. Recommendation

The 4-image cone experiment may begin with this configuration: center encoding, closest-stride assignment, parameter L1 coefficient 1, quarantine prior coefficient 10 applied after the clip, objectness-tail coefficient 0, threshold 0.05, seed 4101. It should keep reporting assignment coverage separately from recall.

The 16-image run, the 640 px run, and full-dataset training stay stopped. The positive-distance head is the wrong representation for these cones, and the one-image margin is thin enough that a drop of cone AP50 below 0.75 on the four images should stop that run as well.
