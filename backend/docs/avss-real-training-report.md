# BLOCKED: AirportVision-Seg real AVSS training was not started

Academic use is not authorized. No checkpoint, loss, or segmentation score was produced.

## Unmet prerequisite

The training gate needs an explicit permission sentence, retrieved from the official source or from a file shipped with the download, that permits students or academic researchers to use AVSS.

That sentence was not in the pages retrieved on 2026-11-23. A separate `LICENSE.txt` is not what is missing. The missing text is the permission itself.

Commercial use and redistribution were not inferred and remain unresolved. Those two gaps are recorded separately. They are not a substitute for the academic-use sentence, and they were not treated as found.

## Operator statement, kept separate

The operator states that the dataset was downloaded from http://www.agvs-caac.com/avss/avss.html and that the source explicitly permits students to use it for academic research, for a noncommercial university Image Processing assignment.

That statement is a lead. It was not copied into `licenseText` and it did not set `academicTrainingUse`.

## Retrieved evidence

HTTP GET on 2026-11-23. Archived copies and SHA-256 values are in `backend/docs/avss-source-evidence/2026-11-23/`. The determination record is `backend/docs/avss-academic-use-determination.json`.

| Page | HTTP | SHA-256 | Permission sentence |
| --- | --- | --- | --- |
| http://www.agvs-caac.com/avss/avss.html | 200 | `55ae31b8b47d7ee36b4ad40eb76994085bffe3f296b980306b00cf3e81ecb1e3` | none |
| http://www.agvs-caac.com/avss/pages/Download.html | 200 | `69eb09ed3ef3e94ee36b6b58c2544549a624c34505830d55221d49793fdcaca8` | none |
| http://www.agvs-caac.com/avss/pages/Links.html | 200 | `4b5bee43ca9b5742fcf363ede8d23ed80924e55306c2d981f7246549a20d7e42` | none |
| http://www.agvs-caac.com/avss/pages/Organizers.html | 200 | `246a11844bf8ef5b0288e8ba02e9fe332aa15f8046dd52c50615e071432526db` | none |
| http://www.agvs-caac.com/ | 200 | `f4804a18a886edc0fd2be39357ba1b9d655d4540aed46a593b6b0fe30feab703` | none |
| Sister pages AGVS-S, AGVS-VSS, ASS, AFTD | 200 | see the determination file | none |
| Wayback CDX for `www.agvs-caac.com/avss/*` | 200 | empty result `[]` | no stored AVSS snapshot |

Exact sentences from `avss.html`:

> AVSS serves both as a research resource for airport semantic segmentation and a robustness evaluation tool for segmentation algorithms in practical applications.

> A total of twenty-one students participated in the work of ground truth generation, which took several months.

The first sentence states the authors' purpose. It does not permit a student to use the data. The second sentence describes the annotators. `Links.html` says "Please contact us for full dataset." The download page publishes sequence zip links and no terms paragraph. The organizers page has no body text.

The five local sequence folders have no AVSS license or readme. A FFmpeg GPL file under folder `002` is a software license and was not applied.

`academicUseAuthorized` is false. `academicTrainingUse` is `unresolved`. `commercialUse` is `unresolved`. `redistribution` is `unresolved`. `mappingVerified`, `officialAvssClassIds`, and `groupsConfirmed` stay false. No polygon approval was invented. The training gate was not opened.

## Read-only dataset measurements

`avss-seg-0.1.0` and the LabelMe JSON were not modified. Counts are from the existing masks and `samples.jsonl`.

- 2,596 written masks. 0 excluded. 0 unreadable. 0 image/mask size mismatches. 0 class ids outside 0–19 and 255.
- 270 invalid polygons across 210 frames were left unpainted by the existing rasterizer. They were not repaired and no ground truth was filled in.
- 3,668 out-of-bounds polygons were already counted by that export. This pass did not repaint them.
- 0 unmapped polygons. 73,024 polygons were painted by the existing export.
- Ignore index 255: 10,817,202 pixels out of 5,156,006,400 (about 0.210%).

Painted class coverage by source folder, using research ids from `semantic-classes-0.1.2.json`:

| Folder | Frames | Ignore pixels | Painted classes absent |
| --- | ---: | ---: | --- |
| 001 | 755 | 3,085,832 | airport terminal, boarding bridge, boarding bridge car, bus, container, other car, runway, security post, signs, sky |
| 002 | 735 | 1,114,960 | boarding bridge, boarding bridge car, bus, container, other car, person, security post, signs, tractor |
| 003 | 199 | 269,149 | airport terminal, boarding bridge, tractor |
| 004 | 239 | 2,238,454 | boarding bridge car, bus, car, container, person, security post, signs |
| 006 | 668 | 4,108,807 | airport terminal, boarding bridge, bus, container, landmark, liaison road, other car, runway, security post |

`bus`, `container`, and `security post` are painted only in folder `003`. `boarding bridge` is painted only in folder `004`.

## Split that would be used after authorization

Both candidate assignments keep each source folder in one split, so neither has source-sequence overlap. Folder names are not confirmed cameras. Camera independence is not claimed.

The stronger assignment, ranked by painted classes shared between train and test, is:

- train: `001`, `004`, `006` (1,662 frames)
- val: `002` (735 frames)
- test: `003` (199 frames)

It shares 14 painted classes between train and test, and 11 between train and val. The exported seed-4101 assignment (train `001`+`002`+`003`, val `006`, test `004`) shares 12 painted classes between train and test. The new assignment was not written into a dataset directory.

Classes that a later supervised macro must exclude, with this assignment:

- No painted training pixels, present only in test: `bus`, `container`, `security post`.
- No painted pixels in the test split: `airport terminal`, `boarding bridge`, `tractor`.

## What did not run

Real training, evaluation, prediction images, and checkpoints were not produced. `best.pt` and `last.pt` were not written. Synthetic smoke tests were not used as a substitute.

The existing trainer still refuses `avss-seg-0.1.0` because `trainingUse` is `unresolved` and `trainingBlocked` is true.
