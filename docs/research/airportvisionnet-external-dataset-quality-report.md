# External dataset quality

Recorded 2026-12-15. The Roboflow SDK 1.7.5 download used the `roboflow-data` environment. The API key was read from the user environment and was not printed. Locked validation and test files were not modified. `airport-unified-v2.0.0` was not created.

## Nagano real1 — QUARANTINE

Version 2 downloaded through the Roboflow SDK. 1,446 images decoded, split 1,012 / 288 / 146, matching the paper. The export is YOLOv8 polygons, not five-field boxes: 9,110 polygon instances, 0 box lines, and 0 points outside the frame. Instance counts match the paper, including Aerobridge 1,446, Tow tug 999, Belt loader 805, Fuel tanker 798, Fuel line 522, Baggage container 428, and Fuel tube 347. Unique filename stems: 537. The same stem appears in train, validation, and test for 95 stems. SHA-256 overlap with the locked validation and test manifests: 0. Exact file-hash extras: 0.

The `data.yaml` lists CC BY 4.0. The frames are one fixed webcam stand with burned-in timestamps. The webcam reuse grant was not retrieved. Opened polygons: the Aerobridge outline follows the jet-bridge cab and also spills onto the terminal; the Belt loader, Fuel line, and Fuel tanker examples are partial or cut by the frame edge. Baggage containers stay incompatible with baggage trucks. Belt-loader roofs and windows stay incompatible. No mapping was marked verified. Accepted boxes: 0.

## AIT Apron — BLOCKED

Registration is complete and download approval is still pending. The GitHub repository contains the licence and taxonomy scripts, not the images. `datasets.py` blob `0a7776cd9e085aa40dfcd1aef87ab33b2c5083ac` lists 43 ApronFine names. Images: 0. The licence is non-commercial. Access was not bypassed, and the Roboflow downloads were not held for this approval.

## Airport ground vehicles — QUARANTINE

Version 2 downloaded through the Roboflow SDK. 2,946 images, all in the train folder. The export README says three augmented versions were made of each source image. Unique filename stems: 982, with 1,964 extra copies. Unique SHA-256 values: 2,946. SHA-256 overlap with train, validation, and test: 0. The file mixes 5,290 box lines and 8,542 polygon lines. The `data.yaml` lists MIT.

Opened examples are close-up apron photographs, not the fixed-stand camera. The GPU outline follows a real ground-power unit. The belt-loader outline follows a belt loader, which is not the official ramp-loader class. The catering-truck polygon is on a distant box while a tug fills the foreground. The fuel-tanker example does not outline a fuel tanker. Fleet numbers, plates, and airline names stay incompatible. Augmented copies are not independent samples. Accepted boxes: 0.

## Airplane turnaround 9,740-image family — REJECTED

The canonical download is `airplaneturnarounddetection/airplane-turnaround-object-detection-dataset-final` version 1. 9,740 images decoded, split 8,192 / 1,050 / 498. 56,478 five-field boxes, 0 invalid lines, 0 boxes outside the frame. Unique SHA-256 values: 9,740. SHA-256 overlap with the locked train, validation, and test manifests: 0. Unique filename stems: 4,473, with 5,267 extra copies, including stems that occur in more than one of their own splits. 2,762 filenames contain an augmentation token and 4,636 contain `mp4`, despite the export README saying no augmentation was applied. The `data.yaml` lists CC BY 4.0. The published mAP was not used.

An 8×8 average-hash comparison with the 1,002 existing aircraft-turnaround images flags 5,531 of 9,740 files at Hamming distance 6 or less. In a fixed sample of 240 files, 18 have distance 0, 80 have distance 2 or less, and the median minimum distance is 6. Overlapping source imagery cannot be separated from the rest, so the family stays out of training.

Opened boxes disagree with the official classes often enough to miss the 98% review bar. `ramp_loader` was a belt loader or a clipped edge. `ground_power` sat on the fuselage. `rolling_stairway` did not enclose the mobile stair. `baggage_truck` enclosed a tractor cab. `stairway` sometimes enclosed a mobile stair, which is the other official class. `fueling` marked the nozzle rather than a tank hose. `fuel_truck`, `catering_truck`, and `pushback_tractor` had plausible single examples, which does not certify the unreviewed remainder. Accepted boxes: 0.

## NASA AEROCONF — QUARANTINE

The Hugging Face dataset is public, CC BY-NC 4.0, dataset git SHA `e849b31c15bc5fb86ef1500a1a4abf6ce9c05dba`. The local tree, excluding the Hugging Face cache, hashes to SHA-256 `bea1a6a051d04b639c3ee5ee5f29234b1d88c79342849046522deb7390829470`. `data.yaml` says the 23 names are ApronCoarse pseudo-labels and that `val` repeats `train`.

The dataset card and `metadata.csv` separate two label groups. Both were counted from the files, and neither was admitted.

| Group | Images | Boxes | Labels | Metadata value |
|---|---:|---:|---|---|
| `images/train` | 2,466 | 3,826 | automatic, 23 ApronCoarse classes | `pseudo, 23 classes` |
| `test_3class` | 254 | 263 | by hand, 3 classes | `human, 3 classes` |

The hand-labeled test boxes are 55 aircraft, 41 person, and 167 ground_vehicle, across 34 filename video groups. Train class totals match the dataset card, including Tank Truck 19, Passenger Stairway 102, and Person 447. An earlier combined histogram mapped the 3-class test indexes through the 23 training names and is withdrawn.

Every image decoded. 2,720 of 2,720 opened, 0 unreadable, 0 EXIF orientations other than identity, 0 invalid YOLO boxes, 0 repairs. Exact file-hash extras: 0. Unique filenames: 2,720. Filename clip groups: 442. Sorted 8×8 average-hash pairs at Hamming distance 6 or less: 1,793. That pair count is not a consecutive-frame count.

SHA-256 comparison against every locked validation and test image: 0 overlaps. No NASA file was copied into the training manifest.

224 training label files and 181 test label files are empty. Those empty files are not verified-empty images for the 18-class ontology.

Six frames were opened with their boxes drawn. `test_3class/images/1036_0_s0_00001.jpg` is a forward runway view; the aircraft box is a few pixels on the horizon. `test_3class/images/1262_0_s7_00029.jpg` is a night frame; the person box is a blurred figure and is not a worker or a vest. `test_3class/images/2414_0_s0_00109.jpg` puts ground_vehicle on a distant object by the buildings, which is not one of the eight rare equipment classes. On `images/train/1039_1_s0_00033.jpg` the automatic Passenger Stairway box sits on the airliner fuselage, while gray masks cover other regions. The Tank Truck and Person frames from the same video are distant forward-taxi views. Those automatic boxes are not verified ground truth, and the hand labels use classes that do not match the official equipment definitions.

Accepted boxes: 0. All 3,826 automatic boxes and all 263 hand boxes stay rejected. The local tree is gitignored.

## Activity turnaround set — EXCLUDED

`apron-activities/aircraft-turnaround-dataset` was not requested. Activity regions are not converted into object boxes.

## Existing quarantine

The 3,721 training images still hold only `ground support equipment` and `person`, both ambiguous. Reviewed and reassigned by an operator in this pass: 0. The research editor can export a review file without changing the manifest. Import reviewed writes a successor manifest only after a human-verified official box on a training image. Validation and test rows are refused. No such box was imported.

## Acceptance

No external box reached `VERIFIED_EQUIVALENT` after a visual check of that source's boxes. Accepted new training boxes: 0. Provisional pseudo-labels admitted: 0.
