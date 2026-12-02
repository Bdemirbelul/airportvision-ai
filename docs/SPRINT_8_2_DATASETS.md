# Sprint 8.2 — Unified dataset engineering

Sprint 8.2 audits the local airport data and builds the conversion, split, and loader contracts. It does not train AirportVisionNet. It does not change the production runtime. It does not approve a class or a frame.

## Inventory

| Source | Files | Distinct hashes | Approved detection | Eligible airport segmentation |
| --- | ---: | ---: | ---: | ---: |
| AVSS folders 001, 002, 003, 004, 006 | 2,596 JPEG, 2,596 LabelMe JSON, 73,294 polygons | 2,596 | 0 | 0 |
| airport-recall-eval | 24 | 24 | 0 | 0 |
| aircraft-v1 | 21 | 21 | 0 | 0 |
| AeroScapes | 3,269 JPEG and 3,269 masks | 3,267 | not a detection set | its own 12 aerial classes |

Folder 005 is absent. S5 on the archived download page is absent. S7–S20 are absent. The local filename prefixes match the archived page samples for S1 (`179`), S2 (`002`), S3 (`004`), S4 (`013`), and S6 (`063`). A folder name is not a confirmed camera. Source files were not modified.

Exact SHA-256 overlap among the four sources is zero. Every recall frame has a nearest frame in AVSS folder `004` with 32×32 grayscale mean absolute error below 1. That sequence is reserved with the benchmark. The bytes differ, so the copies are recompressed or re-extracted.

The machine inventory is `docs/research/unified-inventory.json`. The narrative audit is `docs/research/unified-dataset-audit.md`.

## Ontology

Registry `airportvision-ontology-0.2.0`. Background is segmentation class 18 and is never a detection box. Unresolved segmentation pixels use ignore index 255, which is not background.

Twenty semantic AVSS decisions remain pending, including `car`, `other car`, `boarding bridge car`, `boarding bridge`, `plane`, and `background`. Case spellings are formatting only. None of those decisions are detection-eligible or segmentation-eligible. Dataset Studio shows the list, the frequencies, and an example crop. There is no approve button in this sprint.

Eligible detection images: 0. Eligible airport segmentation images: 0. Eligible multi-task images: 0.

## Splits and the baseline

`docs/research/splits/airportvision-unified-0.1.0.json` assigns nothing. Train, validation, and test counts for training are 0, 0, and 0. The recall set stays 18 validation frames and 6 held-out frames, all unapproved. The six held-out frames were not used to choose a configuration.

`yolo11m-960-v1` was not scored. Approved validation annotations are 0, so metrics stay null.

## Loader

The unified loader reads detection-only, segmentation-only, and mixed samples. Absent supervision is a zero task weight, not a negative. A horizontal flip moves the image, the mask, and the box center together. Invalid samples raise `UnifiedDataError`. Synthetic fixtures stay in the tests.

A `2×3×960×960` CUDA allocation on the RTX 5070 Ti Laptop GPU peaked at 23,068,672 bytes. No training step was run.

## Tests

Backend: 248 passing. Frontend: 41 passing. The production settings default remains `yolo11m.pt` at 960 px.

## Experiments

| Experiment | Status |
| --- | --- |
| B, airport fine-tuned detector | Blocked. No approved detection labels, mappings pending, sequence folders are not confirmed cameras, and AVSS folder 004 is reserved with the recall set. |
| C, spatial feature fusion | Blocked. Experiment B is blocked, and the fusion block is not implemented. |
| D, integrated detection and segmentation | Blocked. No image has both approved detection and approved airport-surface segmentation. The integrated head is not implemented. |

## Operator actions

Open Dataset Studio. The AVSS class review list is at the top of that page. Twenty semantic decisions are waiting. Approving a name does not by itself make a polygon an instance box.

Review the 18 recall validation frames without treating the detector prelabels as ground truth. Review the six held-out frames separately, and do not use them to pick a configuration. Review the 21 aircraft-v1 frames. Frame `mig29k-vikrant-r11-f000000` has review state verified-empty and is not `evaluationApproved`.

Do not set AVSS training use to allowed. Do not download S5 or S7–S20 until a license is recorded.

## Sprint 8.3

Experiment B can start only after approved instance labels exist, AVSS folder `004` and the recall frames stay out of training, and the remaining sequences have a grouping that is actually a camera or a video rather than a folder name. Production stays on YOLO11m until a later experiment has a real checkpoint and a held-out score.
