# Gold–Silver teacher calibration

AirportVisionNet v1.5 Large stayed frozen at 23,450,241 parameters. No optimizer step ran. Accepted training boxes did not change. `airport-unified-v2.0.0` was not created.

## Provenance

Eligible training images remain 6,825, with 47,594 accepted boxes.

| Tier | Boxes | Rule |
|---|---:|---|
| Gold | 45,738 | `verification = verified` on `airport-ground-operations` or `diploma-2`. Those mappings are the publisher labels in the ontology. |
| Historical, not Gold | 1,856 | `aircraft-turnaround` boxes. Their verification is unset, so they stay accepted history and are not Gold. |
| Silver | 0 | No new box passed into a training manifest. |

Gold is not a new label pass. It is the existing verified publisher subset.

## Teachers

`backend/data/models/yolo11m.pt` is the COCO checkpoint already used in production. Its only official-class mapping is COCO `airplane` to `aircraft`. `person` is not `worker`. `truck` is not a fuel truck, baggage truck, tug, or loader. YOLO-World was not added. A second open-vocabulary model would not create calibration labels the repository does not have. Grounding DINO and Florence-2 were reused.

SAM 2 was not run again. It does not assign class identity.

## Aircraft audit

YOLO11m ran at 640 pixels, batch 1, on 160 `airport-ground-operations` training images that already have Gold aircraft boxes. Eighty images selected the threshold. Eighty were the audit. Validation and test images were not used.

| Split | Predictions | References | Precision | Lower bound | Recall | Median IoU |
|---|---:|---:|---:|---:|---:|---:|
| Fit, threshold 0.50 | 84 | 222 | 0.952 | 0.884 | 0.360 | 0.956 |
| Audit | 78 | 176 | 0.987 | 0.931 | 0.438 | 0.967 |

The audit clears the gate: at least 50 predictions, at least 30 references, precision at least 0.95, Wilson lower bound at least 0.90, and median IoU at least 0.80. Recall stays near 0.44, so the teacher misses most Gold aircraft at this threshold. The one unmatched audit prediction is the residual error.

Those images are already Gold-labeled. An unmatched prediction on them is a false positive, not a new object. There is no unlabeled `airport-ground-operations` pool left to receive Silver aircraft boxes. Accepted Silver boxes: 0.

## Diploma open-vocabulary audit

Grounding DINO and Florence-2 ran on the diploma training images. The audit half is below the sample floor for every class, and the measured precision is below 0.95 wherever predictions exist. None were admitted.

Florence-2 proposed 62 `baggage-truck` boxes against 6 Gold references and matched none. Grounding DINO `fuel-truck` precision on the audit half was 0.667 from 9 predictions. `ramp-loader` produced no predictions against 3 references. These counts are too small, and the precision is too low, for automatic admission.

## What was not admitted

Commons photographs, quarantine-only labels, Airport Ground Vehicles publisher names, NASA pseudo-labels, Nagano, and the rejected 9,740-image Turnaround export were not turned into Silver. The 1,555 provisional proposals stay quarantine.

## Future comparison, not started

`airportvisionnet-gold-silver-plan.json` keeps training locked. A later authorized run can compare Gold-only supervision with Gold plus Silver at a Silver loss weight of 0.35. That weight is unused while Silver boxes are zero.

## Decisions

| Decision | Result |
|---|---|
| AirportVisionNet architecture | FROZEN |
| Parameter count | 23,450,241 |
| YOLO teacher integration | PARTIAL |
| Automatic Silver admission | PARTIAL |
| Gold dataset quality | GO |
| Silver dataset quality | NO-GO |
| Dataset expansion | 6,825 images, 47,594 accepted boxes, 0 Silver |
| Dataset v2.0.0 | NOT CREATED |
| Consolidated training readiness | NO-GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |

YOLO is PARTIAL because aircraft on ground-operations images cleared the audit and the other 17 classes are outside the COCO inventory. Silver admission is PARTIAL for the same reason: the gate passed for that one class and source, and it wrote no boxes. Silver quality is NO-GO because the accepted Silver count is zero.
