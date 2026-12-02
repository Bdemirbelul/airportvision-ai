# Local dataset inventory

Counted in Sprint 8.1 from files already on disk. Nothing was downloaded. Training authorization flags were not changed.

## Detection datasets

### airport-recall-eval

| Field | Value |
| --- | --- |
| Images | 24 |
| Split | 18 validation, 6 held out from frame index 180 |
| Label origin | 24 `detector-prelabel` |
| Approved for scoring | 0 |
| Remaining | 24 |
| Training use | not applicable |

The boxes in this set are YOLO suggestions. They are not ground truth. Four frames have sampling notes from an earlier visual look (`multiple-aircraft`, `distant-aircraft`, `occlusion`). Those notes are not verified boxes and were not scored.

Calibration and final evaluation stay apart: validation frames may be used after approval to choose a configuration, and held-out frames are not used for that choice. Neither split has an approved label today.

### aircraft-v1

| Field | Value |
| --- | --- |
| Images | 21 |
| Split | 21 unassigned |
| Labels | 20 unlabeled, 1 negative, 0 approved |
| License | GODL-India, from the Commons page recorded on the dataset |
| Training use | unset |

Unassigned frames cannot leak into a train/test split because they are not assigned. They are also not an evaluation set.

## AeroScapes

| Field | Value |
| --- | --- |
| JPEG images | 3,269 in `JPEGImages` |
| Segmentation masks | 3,269 in `SegmentationClass` |
| Task | semantic segmentation |
| Classes | background, person, bike, car, drone, boat, animal, obstacle, construction, vegetation, road, sky |

Training-pixel shares already recorded in `backend/docs/aeroscapes-v2/diagnosis.json`, not recomputed here: background 0.2215, person 0.0045, bike 0.0007, car 0.0037, drone 0.0003, boat 0.0002, animal 0.0007, obstacle 0.0060, construction 0.0389, vegetation 0.3625, road 0.3382, sky 0.0229. The same file records 2,411 training images for the background class count. Those shares are pixel frequencies, not detection boxes.

Road, vegetation, sky, construction, drone, boat, bike, and animal are not mapped onto airport detection classes. See `docs/research/airport-ontology.md`.

## AVSS export `avss-seg-0.1.0`

| Field | Value |
| --- | --- |
| Frames | 2,596 paired |
| Recorded split | train 1,689, val 668, test 239 |
| Training use | unresolved |
| Training blocked | true |
| Scoring blocked | true |
| Measured accuracy | none in the export statement |

The export says it prepares masks and manifests. It is not a trained model and it is not a benchmark result.

Annotation-name frequencies from `inventory.json`. The inventory itself says these counts are not detector accuracy, and the names are proposed:

| Normalized name | Count | Status |
| --- | ---: | --- |
| lawn | 11,582 | proposed |
| plane | 16,873 | proposed |
| landmark | 9,104 | proposed |
| pole | 7,983 | proposed |
| car | 4,141 | proposed |
| person | 2,926 | proposed |
| signs | 2,871 | proposed |
| apron | 2,596 | proposed |
| background | 2,596 | proposed |
| runway | 2,566 | proposed |
| airport terminal | 2,444 | proposed |
| liaison road | 1,928 | proposed |
| sky | 1,841 | proposed |
| boarding bridge | 956 | proposed |
| boarding bridge car | 956 | proposed |
| tractor | 832 | proposed |
| other car | 481 | proposed |
| security post | 398 | proposed |
| container | 199 | proposed |
| bus | 21 | proposed |

Unresolved synonym groups, not merged: `car` / `other car`, `car` / `boarding bridge car`, and `boarding bridge` / `boarding bridge car`.

`groupIdPresent` is 0 in that inventory, so a camera-grouped split cannot be checked from a group id that is not stored. The export split must not be treated as a leakage-proof split until group ids exist.

## Leakage check

`find_split_leaks` flags the same SHA-256, camera group, or video id in two assigned splits. Unassigned samples are ignored. `GET /api/research/splits/{dataset_id}` runs that check. The recall set uses `recall-validation` for the validation frames and `recall-held-out` for the test frames, so those two groups do not share a camera key.
