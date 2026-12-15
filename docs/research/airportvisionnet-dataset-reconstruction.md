# Dataset reconstruction

Architecture stays the frozen v1.5 Large model at 23,450,241 parameters. This pass opened the live `airport-unified-v1.0.0` images, left the manifest byte-for-byte, and did not train.

`airport-unified-v2.0.0` was not built. No newly verified box was added. The machine-readable deficit is `airportvisionnet-annotation-backlog.json`.

## What the pixels showed

| Check | Result |
| --- | --- |
| Images opened | 9,764 of 9,764 |
| Unreadable files | 0 |
| Width or height disagreeing with the file | 0 |
| SHA-256 disagreeing with the manifest | 0 |
| Extra files sharing a SHA-256 | 3 |
| Boxes outside the frame | 0 |
| Boxes under 2 pixels on a side | 2,800 (train 2,593, val 23, test 184). Aircraft 2,549, worker 156, tug 74, safety-vest 17, cone 4 |
| Consecutive near-duplicate pairs (average-hash distance ≤ 6) | 8,455 |
| Verified-empty images | 0 |
| Quarantine boxes promoted | 0 |

Contact sheets for the eight rare classes, the sub-2-pixel examples, and unverified quarantine frames are under `docs/research/airportvisionnet-dataset-contacts/`. A sheet is a visual sample. It is not a completeness review.

Raw manifest rows are train 6,835, val 1,465, test 1,464. Eligible rows, those with detection supervision available, are train 6,825, val 1,439, test 1,444. The gap is 56 `absent` rows (train 10, val 26, test 20), all diploma-2, not verified-empty images. The loader's historical eligible counts match the available rows.

## Eighteen classes

Train boxes below 40, and the images are almost one box per image:

| Class | Train boxes | Train images | Train sequences |
| --- | ---: | ---: | ---: |
| ramp-loader | 4 | 4 | 2 |
| stairway | 13 | 10 | 4 |
| baggage-truck | 14 | 14 | 6 |
| ground-power-unit | 19 | 19 | 9 |
| catering-truck | 21 | 21 | 9 |
| jet-bridge | 29 | 28 | 12 |
| rolling-stairway | 33 | 33 | 13 |
| tank-hose | 36 | 33 | 14 |

The limit is both the object count and the number of independent sequences. Cone has 3,394 training boxes on 1,283 images and one training sequence. Worker has 15,432 boxes on 5,837 images and three sequences. Safety-vest follows the same ground sequences. Those counts are not 100 independent scenes, and diploma and turnaround do not supervise worker, vest, or cone. Validation for those three classes is the 74 ground frames.

Detection boxes marked `verified`: 62,767. The other 4,439 are the turnaround import, and the verification string on those boxes is blank. They remain the existing turnaround supervision. They were not re-certified in this pass, and they were not removed.

## Quarantine

Training quarantine is 11,123 boxes on 3,721 images: `ground support equipment` 11,028 and `person` 95. Across all splits the names are `ground support equipment` 12,473 and `person` 2,566, every one `ambiguous`. Person is omitted from the detector on purpose. Ground support equipment is the parent that was split into the equipment classes. Mapping either name onto ramp-loader, baggage-truck, or stairway would invent a class. Recoverable verified boxes: 0. Newly verified boxes: 0.

No other local source directory contained a fourth detection dataset. `airport-unified-v1.1.0` is a summary and preview package built from v1.0.0, not a new labeled release. AeroScapes is a segmentation source already in the tree, not an 18-class detection set. Validation and test images were not moved into training.

## Acquisition that was not imported

These pages were read. The files were not downloaded, so none of them are in the training set and none have a leakage check against the locked splits.

| Source | What was visible | Why it was not imported |
| --- | --- | --- |
| Roboflow Airplane turnaround Detection, public-domain label on the project page, about 6.6k images, classes including Belt Loader, Electric Baggage Tug, GPU, Passenger Boarding Stairs, rolling stairway, Tank Hose | License text on the page says Public Domain. Class names do not match the 18 official names one-to-one. | No download in this pass. Overlap with the locked val and test sets was not measured. A public-domain label on a Roboflow page is not a completed import. |
| Roboflow airport-ground-vehicles, MIT on the project page, 982 images, belt loader and baggage tractors among 45 classes | License text on the page says MIT. | Not downloaded. Taxonomy is a different inventory, including airline names and license plates. |
| Roboflow Airport GSE model page, about 9.7k images, baggage_truck and ramp_loader in the class list | No license was shown on the page that was read. | Not downloaded. |
| apronVision389 | The repository describes a paid download link and a 17-name taxonomy that is not ours. | Not a reusable import. |

## Sampling

`source_balanced` keeps the sequence cap, then draws a diploma or turnaround frame that contains a class with fewer than 200 training boxes four times. Ground frames that survive the cap are drawn once. On the live training split that schedule keeps 1,522 unique images and 66 sequences: ground 1,057, turnaround 339, diploma 126. The epoch length is 2,569 draws. The 1,047 extra draws are repeats. Unique images do not increase. Measured against the raw 6,835 training rows, 5,313 frames are omitted as near-redundant video interior, not as a new domain.

This does not close a 486-box baggage-truck deficit.

## Annotation studio

The aircraft studio still saves class 0 YOLO boxes. A research queue in that screen lists the 18 official names and the eight rare classes, and it states that a detector suggestion or a quarantine proposal is not ground truth. Export rules in `frontend/src/lib/unifiedReview.ts` reject an unverified suggestion, reject a non-official name, and require an annotator id. Sequence order visits a new sequence before a second frame of the same clip.

## Training specification, not executed

Frozen v1.5 Large, 23,450,241 parameters, factorized scores, task-aligned assignment, hybrid negatives floor 32 cap 128, pairwise ranking, CIoU. Initialization is a scratch factorized module, or an explicit shape-matched copy that is not a trained detector. Learning rate 1e-5, warmup 500, AdamW decay 0.05 excluding bias and norm, batch 1, accumulation 8, effective batch 8, bf16, clip 1, 12,000 updates, resolution 640, seed 4101, EMA off. Sampler `source_balanced`. Validate and checkpoint every 1,000 steps into a new directory. Stop on a non-finite loss or gradient, or on logits above 8 for two validations. Official metric remains the locked 18-class decoder at IoU 0.50, with AP50–95 reported beside it. Ranking and candidate-coverage diagnostics stay off the official number.

Hardware assumption: RTX 5070 Ti Laptop, 12 GB, 32 GB RAM. The v1.5 forward/backward at 640 and batch 1 peaked at 2.45 GiB without an optimizer step. No optimizer was constructed in this pass.

Decode uses `tanh(offset_logits) * 0.5` and the cell center. Inference does not read a ground-truth box. The auxiliary L1 trains that same decoded offset.

## Decisions

| Decision | Status |
| --- | --- |
| Architecture | FROZEN |
| Dataset engineering correctness | GO |
| Annotation adequacy | NO-GO |
| Rare-class coverage | NO-GO |
| Domain coverage | NO-GO |
| Consolidated training readiness | NO-GO |
| Training authorization | LOCKED |
| Production promotion | NO-GO |
| AP50 ≥ 0.50 | NOT YET VALIDATED |

Dataset engineering is GO because the audit, the untouched splits, the refused quarantine promotion, and the sampler measurement match the files. Training readiness is NO-GO because the eight rare classes still have 4 to 36 training boxes. A loader that can read v1.0.0 is not a dataset that can teach those classes.
