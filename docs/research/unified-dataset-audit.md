# Unified dataset audit

Counted in Sprint 8.2 from the files on disk. Source images and LabelMe JSON were not modified. No archive was downloaded.

## AVSS sequences

The local folders are `001`, `002`, `003`, `004`, and `006` under the operator's desktop. There is no folder `005`. There is no directory named `S1` through `S6`.

The archived AVSS download page names sequences `S1`–`S20` and shows a sample filename for each. The local filename prefix matches five of those samples:

| Download-page name | Sample prefix | Local folder | Frames | Image size |
| --- | --- | --- | ---: | --- |
| S1 | 179 | 001 | 755 | 1920×1080 |
| S2 | 002 | 002 | 735 | 1920×1080 |
| S3 | 004 | 003 | 199 | 1440×1080 |
| S4 | 013 | 004 | 239 | 1440×1080 |
| S5 | 057 | absent | 0 | |
| S6 | 063 | 006 | 668 | 1920×1080 |

That match is the sample filename on the archived page. It is not a camera serial number, and it was not written back into the source folders.

| Check | Result |
| --- | ---: |
| JPEG files | 2,596 |
| LabelMe JSON files | 2,596 |
| Pairs | 2,596 |
| Unreadable JSON | 0 |
| Polygons | 73,294 |
| Polygons with fewer than 3 points | 0 |
| Non-polygon shapes | 0 |
| Exact duplicate JPEG hashes inside AVSS | 0 |

OpenCV's path opener fails on this non-ASCII directory. Decoding the same bytes succeeds, and every checked file starts with a JPEG marker. The files are not being treated as corrupt.

Polygon frequencies, counted by the label string as written:

| Label | Polygons |
| --- | ---: |
| plane | 16,873 |
| lawn / Lawn | 6,437 / 5,145 |
| landmark / Landmark | 4,694 / 4,410 |
| car | 4,141 |
| pole / Pole | 3,573 / 4,410 |
| person | 2,926 |
| signs | 2,871 |
| background | 2,596 |
| Airport terminal / airport terminal | 2,205 / 239 |
| apron / Apron | 1,861 / 735 |
| sky | 1,841 |
| runway / Runway | 1,831 / 735 |
| liaison road / Liaison road | 1,193 / 735 |
| boarding bridge | 956 |
| tractor | 832 |
| boarding bridge car / Boarding bridge car | 735 / 221 |
| security post | 398 |
| other car / Other Car | 376 / 105 |
| container | 199 |
| bus | 21 |

Case spellings are formatting duplicates. They are not semantic approvals. `car`, `other car`, and `boarding bridge car` stay separate. `boarding bridge` stays separate from `boarding bridge car`.

The earlier export `avss-seg-0.1.0` still has `trainingUse: unresolved`, `trainingBlocked: true`, and `mappingVerified: false`. This audit did not change those flags. License and redistribution remain unresolved, so the images stay out of git.

## Other local sets

| Set | Images | Approved detection boxes | Notes |
| --- | ---: | ---: | --- |
| airport-recall-eval | 24 | 0 | 18 validation, 6 held out. All 24 are detector prelabels. |
| aircraft-v1 | 21 | 0 | Split unassigned. One frame has `reviewState: verified-empty` and no `evaluationApproved` value, so it is not approved ground truth. |
| AeroScapes | 3,269 JPEG and 3,269 masks | not detection boxes | 3,267 distinct JPEG hashes, so two files repeat a hash. CC BY-SA. Classes are the existing 12 aerial classes. |

## Leakage

Exact SHA-256 overlap among AVSS, AeroScapes, the recall frames, and aircraft-v1 is zero.

Every one of the 24 recall frames has a nearest frame in AVSS folder `004` whose 32×32 grayscale mean absolute error is below 1. The closest pair found while searching was `013_0002.jpg` and recall `f0000.jpg` at about 1.5, and the per-frame nearest neighbors in folder `004` are all below 1. The bytes differ, so this is a recompressed or re-extracted copy of the same scene, not an independent camera.

Folder `004` is reserved with the recall benchmark. It is not a training sequence. The six held-out recall frames are inside that same scene, so they are not an independent test of S4 either. Holding them out of a training run that still contains the other S4 frames would leak.

aircraft-v1 against the recall frames has a minimum 8×8 average-hash distance of 28. Those two sets are not the same scene.

AeroScapes does not share an exact hash with AVSS or the recall frames. Its classes are not airport-surface classes.

## What this does not establish

Five sequence folders are not five confirmed cameras. S5 and S7–S20 from the download page are not on disk. No detection box has been approved. No semantic mapping has been approved. Experiment B, C, and D stay blocked.
