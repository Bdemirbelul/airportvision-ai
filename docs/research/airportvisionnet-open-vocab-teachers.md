# Open-vocabulary teachers

YOLO-World and YOLOE ran as pretrained teachers. Neither was fine-tuned. No Silver box was written from this run unless the audit gate and an unlabeled same-source pool both allowed it.

- YOLO-World images in the diploma audit pool: 116
- Additional images processed by YOLO-World: 4642
- YOLOE visual-prompt target images: 205
- Accepted Silver boxes: 0
- New Gold boxes: 0
- Successor manifest: not-created
- Training: locked
- Optimizer updates: 0

## YOLO-World

Text prompts are the official class phrases. The threshold is chosen on the even-hash fit split and scored on the odd-hash audit split. Diploma is the only source that supervises these equipment classes.

| Class | Fit images policy | Predictions | References | Precision | Wilson lower | Recall | Median IoU | Admitted |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baggage-truck | full-frame | 0 | 6 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| catering-truck | full-frame | 0 | 13 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| fuel-truck | full-frame | 8 | 35 | 0.875 | 0.529 | 0.200 | 0.831 | False |
| ground-power-unit | full-frame | 0 | 8 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| jet-bridge | tiled-2x2 | 38 | 16 | 0.079 | 0.027 | 0.188 | 0.586 | False |
| ramp-loader | full-frame | 0 | 3 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| rolling-stairway | full-frame | 0 | 15 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| stairway | full-frame | 0 | 7 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| tank-hose | full-frame | 0 | 17 | 0.000 | 0.000 | 0.000 | 0.000 | False |

Tug was scored only on ground-operations training images that already contain a Gold tug. Audit precision 0.000, recall 0.000, median IoU 0.000, predictions 0, references 341. That precision does not measure false positives on images with no tug.

## YOLOE

The sequence containing the largest Gold box is the visual exemplar and is excluded from the score. Other sequences supply the fit and audit images.

| Class | Status | Predictions | References | Precision | Wilson lower | Recall | Median IoU | Admitted |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baggage-truck | separated | 0 | 3 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| catering-truck | separated | 7 | 12 | 0.143 | 0.026 | 0.083 | 0.591 | False |
| fuel-truck | separated | 9 | 34 | 0.444 | 0.189 | 0.118 | 0.678 | False |
| ground-power-unit | separated | 0 | 8 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| jet-bridge | separated | 1 | 15 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| ramp-loader | separated | 0 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| rolling-stairway | separated | 3 | 13 | 1.000 | 0.438 | 0.231 | 0.738 | False |
| stairway | separated | 0 | 6 | 0.000 | 0.000 | 0.000 | 0.000 | False |
| tank-hose | separated | 0 | 16 | 0.000 | 0.000 | 0.000 | 0.000 | False |

## Classes without a verified reference

- connected-boarding-bridge: historical aircraft-turnaround boxes stay unverified. They were not visual prompts and were not text-audit references. Connection was not inferred from proximity.
- cargo-loading-equipment: historical aircraft-turnaround boxes stay unverified. They were not visual prompts and were not text-audit references. Connection was not inferred from proximity.
- connected-catering-truck: historical aircraft-turnaround boxes stay unverified. They were not visual prompts and were not text-audit references. Connection was not inferred from proximity.
- connected-pushback-tug: historical aircraft-turnaround boxes stay unverified. They were not visual prompts and were not text-audit references. Connection was not inferred from proximity.

## Comparison with the earlier teachers

Grounding DINO and Florence-2 were not rerun. These are the stored diploma audit numbers. YOLO11m aircraft is included only as context: precision 0.987 on that class is not evidence that an open-vocabulary teacher can name equipment.

| Teacher | Class | Predictions | Precision | Recall |
|---|---|---:|---:|---:|
| yolo11m | aircraft | 78 | 0.987 | 0.438 |
| grounding-dino-tiny | aircraft | 3 | 1.000 | 0.041 |
| grounding-dino-tiny | baggage-truck | 8 | 0.000 | 0.000 |
| grounding-dino-tiny | catering-truck | 17 | 0.235 | 0.308 |
| grounding-dino-tiny | fuel-truck | 9 | 0.667 | 0.171 |
| grounding-dino-tiny | ground-power-unit | 16 | 0.000 | 0.000 |
| grounding-dino-tiny | jet-bridge | 20 | 0.300 | 0.375 |
| grounding-dino-tiny | ramp-loader | 0 | 0.000 | 0.000 |
| grounding-dino-tiny | rolling-stairway | 5 | 0.000 | 0.000 |
| grounding-dino-tiny | stairway | 9 | 0.111 | 0.143 |
| grounding-dino-tiny | tank-hose | 0 | 0.000 | 0.000 |
| florence-2-base | aircraft | 0 | 0.000 | 0.000 |
| florence-2-base | baggage-truck | 62 | 0.000 | 0.000 |
| florence-2-base | catering-truck | 0 | 0.000 | 0.000 |
| florence-2-base | fuel-truck | 0 | 0.000 | 0.000 |
| florence-2-base | ground-power-unit | 0 | 0.000 | 0.000 |
| florence-2-base | jet-bridge | 0 | 0.000 | 0.000 |
| florence-2-base | ramp-loader | 0 | 0.000 | 0.000 |
| florence-2-base | rolling-stairway | 0 | 0.000 | 0.000 |
| florence-2-base | stairway | 0 | 0.000 | 0.000 |
| florence-2-base | tank-hose | 0 | 0.000 | 0.000 |

## Human reference gap

Thirty audit references are required before a class can be admitted. New boxes would themselves be split between fit and audit, so the suggested count is twice the missing audit references. A zero in the last column means the audit split already has 30 references. Fuel-truck is in that position and its teacher precision is still below the gate.

The four historical classes have zero verified Gold boxes. Their recorded counts are unverified aircraft-turnaround boxes and were not used as calibration references.

| Class | Recorded boxes | Audit references | Additional audit references | Suggested new verified boxes |
|---|---:|---:|---:|---:|
| connected-boarding-bridge | 242 | 0 | 30 | 60 |
| cargo-loading-equipment | 174 | 0 | 30 | 60 |
| connected-catering-truck | 93 | 0 | 30 | 60 |
| connected-pushback-tug | 179 | 0 | 30 | 60 |
| baggage-truck | 14 | 6 | 24 | 48 |
| catering-truck | 21 | 13 | 17 | 34 |
| fuel-truck | 66 | 35 | 0 | 0 |
| ground-power-unit | 19 | 8 | 22 | 44 |
| jet-bridge | 29 | 16 | 14 | 28 |
| ramp-loader | 4 | 3 | 27 | 54 |
| rolling-stairway | 33 | 15 | 15 | 30 |
| stairway | 13 | 7 | 23 | 46 |
| tank-hose | 36 | 17 | 13 | 26 |

## Scale proposals

These counts are teacher outputs on the 982 unique ground-vehicle stems, the proposal queue, and quarantined training images. They are not accepted Silver. Jet-bridge is the largest count and its audit precision is below 0.10. Fuel-truck is the only text class whose audit precision exceeded 0.50, at 0.875 on 8 predictions, with a Wilson lower bound of 0.529.

- baggage-truck: 534
- catering-truck: 63
- fuel-truck: 1298
- ground-power-unit: 0
- jet-bridge: 3440
- ramp-loader: 63
- rolling-stairway: 20
- stairway: 2
- tank-hose: 0

## Decisions

- architecture: FROZEN
- parameters: 23450241
- yolo_teacher_integration: READY
- automatic_silver_admission: NOT READY
- gold_dataset_quality: GO
- silver_dataset_quality: NO-GO
- dataset_v2: NOT CREATED
- training_readiness: NO-GO
- training_authorization: LOCKED
- production_promotion: NO-GO
- ap50_at_least_0_50: NOT YET VALIDATED

## Limitation

YOLO-World and YOLOE did not clear the Silver gate on any underrepresented equipment class. The previous YOLO11m aircraft audit remains a single-class ground-operations result, not evidence that these teachers can label specialist equipment. Further generic detectors were not added. The next useful labels are new verified boxes, starting with the classes whose Gold count is farthest below 30 audit references.

SAM 2 was not applied. No measured class both cleared the precision gate and missed the localization gate, so a mask would not have established the class.
