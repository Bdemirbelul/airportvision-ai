# External dataset quality

Recorded 2026-12-15. No Roboflow API key was present. No account was created. Locked validation and test files were not modified. `airport-unified-v2.0.0` was not created.

## Nagano real1 — BLOCKED

Publisher page: `airport-turnaroundmy-own/airport_turnaround_nagano_real1`, version 2, dated 2025-05-28. The version page shows 1,446 images, a 1,012 / 288 / 146 split, stretch to 640, and no augmentations. That split matches the paper's 70:20:10 image-level split. The paper's Table 2 instance counts were read and not re-counted, because the archive was not downloaded.

The COCO export link opens a login dialog. `GET https://api.roboflow.com/airport-turnaroundmy-own/airport_turnaround_nagano_real1/2` returned 401. Archive SHA-256: none. Raw images obtained: 0.

The Roboflow page lists CC BY 4.0, and the paper is CC BY 4.0. The frames come from a webcamtaxi.com feed of Shinshu Matsumoto Airport. That site's reuse terms were not retrieved. A platform license listing is not treated as the webcam grant. Eight source videos would not be thousands of independent scenes even after a download. Belt-loader roofs, windows, and baggage containers are incompatible with the official equipment classes. No mapping was marked verified.

## AIT Apron — BLOCKED

`https://wilddash.cc/aprondataset` returns the dataset description and says only registered, approved users may download it. The GitHub repository contains the licence and taxonomy scripts, not the images. `datasets.py` blob `0a7776cd9e085aa40dfcd1aef87ab33b2c5083ac` lists 43 ApronFine names. Those names were copied into the taxonomy registry. Images: 0. The licence is non-commercial. Registration URL: `https://wilddash.cc/accounts/login`. Access was not bypassed.

## Airport ground vehicles — BLOCKED

`GET https://api.roboflow.com/airport-gse/airport-ground-vehicles/2` returned 401. Images: 0. Augmented copies were not counted. Logos, plates, and fleet numbers stay incompatible.

## Airplane turnaround 9,740-image family — BLOCKED

Both the original project API and the airport-gse republication API returned 401. No image-level comparison with the locked turnaround split was possible. The published 97.8% mAP50 was not used as a quality measurement. The three same-name publications stay one unverified family.

## NASA AEROCONF — QUARANTINE

The Hugging Face dataset is public, CC BY-NC 4.0, dataset git SHA `e849b31c15bc5fb86ef1500a1a4abf6ce9c05dba`. The local tree, excluding the Hugging Face cache, hashes to SHA-256 `bea1a6a051d04b639c3ee5ee5f29234b1d88c79342849046522deb7390829470`. `data.yaml` says the 23 names are ApronCoarse pseudo-labels and that `val` repeats `train`.

Every image decoded. 2,720 of 2,720 opened, 0 unreadable, 0 EXIF orientations other than identity, 0 invalid YOLO boxes, 0 repairs. `images/` holds 2,466 images and 3,826 boxes, matching the published training counts. `test_3class/` holds 254 images and 263 boxes. Combined boxes: 4,089. Exact file-hash extras: 0. Unique filenames: 2,720. Filename clip groups, from the stem before the last underscore: 442. Sorted 8×8 average-hash pairs at Hamming distance 6 or less: 1,793. That pair count is not a consecutive-frame count.

SHA-256 comparison against every locked validation and test image: 0 overlaps. No NASA file was copied into the training manifest.

224 training label files and 181 `test_3class` label files are empty. Those empty files are not verified-empty images for the 18-class ontology. One opened frame, `3360_0_s0_00001.jpg`, is a forward taxi view with gray masks over unconfirmed regions. It is not a fixed-camera turnaround stand.

No 60-image class-correctness sample was completed, and no independent reference boxes exist, so wrong-class rate, missing-object rate, and median IoU are unmeasured. Accepted boxes: 0. All 4,089 pseudo-label boxes stay rejected. The local tree is gitignored.

## Activity turnaround set — EXCLUDED

`apron-activities/aircraft-turnaround-dataset` was not requested. Activity regions are not converted into object boxes.

## Existing quarantine

The 3,721 training images still hold only `ground support equipment` and `person`, both ambiguous. Reviewed and reassigned by an operator in this pass: 0. The research editor can open those training frames and export a review file. It does not write the unified manifest.

## Acceptance

No external box reached `VERIFIED_EQUIVALENT` after a visual check of that source's boxes. Accepted new training boxes: 0. Provisional pseudo-labels admitted: 0.
