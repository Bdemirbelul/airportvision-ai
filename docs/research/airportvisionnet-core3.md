# Three-class core dataset

AirportVisionNet v1.5 Large remains the frozen 18-class detector. The three-class config changes the classification outputs only. Three-class AP50 is a separate protocol from the locked 18-class AP50. Reaching 0.50 on three classes would not be an 18-class AP50. Neither number has been measured in this run.

- Images: 26612
- Training images: 25650 (target 25,000–30,000)
- Splits: train 25650, val 942, test 20
- Domains: airport 6464, general 20148
- Frozen 18-class parameters: 23,450,241
- Three-class parameters: 23,424,306
- Silver boxes: 0
- Loader: 26612 records interpreted, 0 failures
- Training: locked, 0 optimizer updates

## Boxes

Gold boxes are publisher labels. Airport Gold is verified aircraft only. COCO Gold is the publisher box on an allowed license. Worker boxes were not copied to person. Specialist airport vehicles were not copied to truck.

| Class | Gold, all splits | Gold, train | Silver | Train images containing the class |
|---|---:|---:|---:|---:|
| aircraft | 17520 | 17440 | 0 | 7460 |
| person | 72036 | 69309 | 0 | 16512 |
| truck | 3018 | 2892 | 0 | 1761 |

Aircraft supervision is present on every record. Person and truck supervision is present on the 20,148 COCO images and absent on the 6,464 airport images. An unsupervised class is not a negative.

Train box scale, shortest side in source pixels:

| Class | Under 2 px | 2–32 px | 32–96 px | 96 px and larger |
|---|---:|---:|---:|---:|
| aircraft | 2385 | 5755 | 2143 | 7157 |
| person | 0 | 29067 | 22284 | 17958 |
| truck | 0 | 853 | 1073 | 966 |

The 2,385 aircraft boxes under 2 source pixels come from the existing airport labels. They are not usable small-object evidence.

Train images with at least five boxes of that class: aircraft 912, person 5007, truck 60. Verified COCO backgrounds with no aircraft, person, or truck: 1,500 train and 200 val. No airport record in this manifest is a verified-empty background; every airport record has at least one aircraft box.

## Scene diversity

| Domain | Train images | Val images | Test images | Train sequences | Val sequences | Test sequences |
|---|---:|---:|---:|---:|---:|---:|
| airport | 6434 | 10 | 20 | 30 | 4 | 8 |
| general (COCO 2017) | 19216 | 932 | 0 | 19216 | 932 | 0 |

Airport frames stay with their sequence. Thirty training sequences account for 6,434 airport images, so the surveillance image count is not 6,434 independent scenes. COCO images are separate photographs, one sequence each. General-domain images are the majority of the training set. They supplement the airport aircraft labels. They do not replace airport surveillance, and they are the only person and truck supervision in this version.

The sequence split puts whole airport sequences in one split. The resulting airport evaluation set is 10 val images and 20 test images. That is too small for an airport AP50. Person and truck AP on the airport split is undefined because those classes are unsupervised there.

## License ceiling for trucks

Every license-allowed COCO train truck box was downloaded. The allowed names are Attribution, Attribution-ShareAlike, no known copyright restrictions, and United States Government Work. NonCommercial and NoDerivs images were refused.

COCO train2017 truck boxes by license:

| License | Truck boxes | Used |
|---|---:|---|
| Attribution | 1710 | yes |
| Attribution-ShareAlike | 1120 | yes |
| No known copyright restrictions | 62 | yes |
| Attribution-NoDerivs | 483 | no |
| Attribution-NonCommercial | 1312 | no |
| Attribution-NonCommercial-NoDerivs | 2522 | no |
| Attribution-NonCommercial-ShareAlike | 2764 | no |

The allowed train total is 2,892, which matches the train Gold count. COCO train2017 does not contain 10,000 truck boxes under these licenses. The preferred 10,000-box target is missed by 6,982 Gold boxes across all splits, and by 7,108 on the training split.

## Teacher audit

YOLO11m ran on the GPU at 640 pixels, confidence floor 0.15, batch 1. The operating point is the fit-split threshold with precision at least 0.95 and at least 20 predictions, choosing the highest recall. The audit split was not used to choose it. Admission still requires at least 50 audit predictions, 30 references, precision at least 0.95, a Wilson lower bound of at least 0.90, and median IoU of at least 0.80. No class cleared that bar, so Silver boxes stay at 0. There is also no unlabeled pool from the same source: COCO images are already labeled, and the airport aircraft images are already labeled.

| Class | Source | Threshold | Audit predictions | References | Precision | Wilson lower | Recall | Median IoU | Admitted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| aircraft | airport-ground-operations | 0.65 | 41 | 104 | 1.000 | 0.914 | 0.394 | 0.968 | no |
| person | coco-2017 | 0.50 | 89 | 160 | 0.944 | 0.875 | 0.525 | 0.890 | no |
| truck | coco-2017 | 0.65 | 37 | 111 | 0.946 | 0.823 | 0.315 | 0.914 | no |
| aircraft | coco-2017 | 0.35 | 76 | 84 | 0.882 | 0.790 | 0.798 | 0.943 | no |

Airport aircraft localization is strong and the audit precision is 1.000, on 41 predictions. The admission count requires 50. Recall on that surveillance sample is 0.394, so the teacher misses most Gold aircraft there. COCO aircraft recall is 0.798 at a lower threshold, with audit precision 0.882. That COCO threshold is not transferred onto airport images. Person and truck miss the precision and Wilson gates. Truck also has only 37 audit predictions.

## Deficits

- Training images: 0 short of 25,000. The training split has 25,650 images.
- Aircraft Gold: 0 short of 10,000.
- Person Gold: 0 short of 10,000.
- Truck Gold: 6,982 short of 10,000.
- Independent airport scenes: 30 training sequences.
- Airport evaluation images: 30 across val and test.
- Airport person and truck supervision: absent.
- Verified airport backgrounds: absent from this manifest.
- Silver: 0.

## Future training configuration

This configuration is stored and not executed.

- Name: core3-v1
- Executes: false
- Training authorized: false
- Optimizer updates: 0
- Classes: aircraft, person, truck
- Parameters: 23,424,306
- Effective batch size: 8
- Learning rate: 1e-5
- Warmup steps: 500
- Weight decay: 0.05
- Resolution: 640
- Precision: bf16
- Seed: 4101
- Train images: 25,650
- Updates per epoch: 3,207
- Prepared epochs: 8
- Prepared update budget: 25,656
- Silver boxes: 0
- Silver weight: 0
- Evaluation protocol: three-class sequence-separated AP50
- Historical protocol: locked 18-class AP50
- Protocols are distinct: true
- Checkpoint writes: false
- Three-class AP50 target: 0.50
- Three-class AP50 validated: false

## Decisions

- 18-class architecture: FROZEN
- Three-class parameters: 23,424,306
- YOLO teacher: READY
- Automatic Silver: NOT READY
- Dataset: PARTIAL
- Training readiness: NO-GO
- Training authorization: LOCKED
- Production promotion: NO-GO
- Three-class AP50: NOT YET VALIDATED
- 18-class AP50: UNCHANGED AND NOT CLAIMED
