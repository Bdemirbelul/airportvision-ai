# AirportVisionNet v1.0 — Dataset readiness

The audit read local manifests and file metadata. It did not download a replacement dataset, delete an artifact, open a test image, or run the detector.

The training release is `airport-unified-v1.0.0`.

| Item | Value |
| --- | --- |
| Manifest | `backend/data/external/unified/airport-unified-v1.0.0/manifest.json` |
| Class mapping | `airportvision-ontology-0.5.0` |
| Content fingerprint | `1a6a1ee4c7a3df6f7f0316dbaf13c149a75ad35b1de2739288618f1ab1784727` |
| Files in the manifest | 9,764 |
| Train / val / test rows | 6,835 / 1,465 / 1,464 |
| Detection-eligible train / val / test | 6,825 / 1,439 / 1,444 |
| Image suffix | `.jpg` on all 9,764 rows |
| Train and val files checked | 8,300 |
| Missing train or val files | 0 |
| Test images opened | 0 |

The historical detection counts 6,825 / 1,439 / 1,444 match the rows whose `detection_supervision` is `available` and that contain detection boxes. The extra 56 rows are `detection_supervision: absent`: 10 train, 26 val, and 20 test. The v1.1 summary attributes all 56 to diploma-2, as 48 images with no annotation and 8 images whose only boxes are quarantined people. Verified-empty images: 0.

## Other local releases

`airport-unified-v1.1.0` is present as `summary.json` and previews. It has no `manifest.json`. Its summary says it was built from v1.0.0, repeats the same file and split counts, and sets `avssIncluded` to false. Those summary fields were read. The painted-pixel totals in that summary were not re-derived from mask files, because this directory does not contain a loadable mask manifest.

`airportvision-unified-0.2.0` has its own manifest. Its summary identifies an older aircraft-turnaround release on ontology `airportvision-ontology-0.3.0`. It is not the v1 training release.

## Fingerprint

`content_fingerprint` is the SHA-256 of a canonical JSON object: class-mapping version, and one record per sample with id, split, source, the recorded `sha256`, detection and segmentation supervision, sorted class ids, sequence id, camera id, frame index, and timestamp. A changed box list or split at the same path changes the digest.

The digest does not read image bytes. It trusts the hash already stored in the manifest. A pixel change that left the recorded hash untouched would keep the same fingerprint. Recorded hashes and metadata were inspected. Complete image-content verification was not performed.

## What the rows contain

Sources, all splits:

| Source | Train | Val | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| airport-ground-operations | 6,370 | 74 | 448 | 6,892 |
| diploma-2 | 126 | 856 | 888 | 1,870 |
| aircraft-turnaround | 339 | 535 | 128 | 1,002 |

Detection box counts by class name, all splits: aircraft 22,745; worker 18,644; safety-vest 12,296; cone 4,497; tug 1,542; ramp-loader 1,190; fuel-truck 773; baggage-truck 763; stairway 757; jet-bridge 646; connected-boarding-bridge 640; ground-power-unit 584; rolling-stairway 530; connected-pushback-tug 481; cargo-loading-equipment 332; catering-truck 291; tank-hose 255; connected-catering-truck 240. Total boxes 67,206.

Of those boxes, 27,449 have a longer side below 32 pixels. Median box area is 560 px². The 90th percentile is 146,258 px².

Quarantined boxes, counted on every row rather than only on quarantined-only images: 15,039 boxes on 5,047 images. Names: ground support equipment 12,473; person 2,566. Eight images are quarantined-only. The loader maps `quarantined_boxes` to ignore regions. They are not trained as classes.

`segmentation_supervision` is `absent` on all 9,764 rows, and no row has a mask path. `instance_supervision` is `available` on the 6,892 ground-operations rows, which carry instance polygons. Those polygons are not the categorical masks the v1 loader trains on. `person_coverage` is `not-annotated` on 7,894 rows and `unknown` on 1,870. Verification is `publisher-definition` on every row.

Most common recorded resolutions: 640×640 (6,910), 1280×720 (2,382), 1920×1080 (369), then a long tail of smaller and a few near-1500-pixel frames. Three portrait 720×1280 rows are in that tail.

## Sequences, cameras, duplicates, leakage

Every row has a `sequence_id`. There are 202 distinct ids. None of those ids appear in two splits. The ground-operations sequences are the split itself:

| Sequence | Split | Files |
| --- | --- | ---: |
| ground:01 | val | 74 |
| ground:02 | test | 448 |
| ground:03 | train | 3,320 |
| ground:04 | train | 298 |
| ground:05 | train | 2,752 |

`ground:02` remains the frozen test sequence. `frame_index`, `timestamp`, and `camera_id` are absent on every row. A sequence id without an order is not a temporal pair. Filenames are Roboflow content hashes, so filename order is not frame order.

Exact `sha256` duplicates: 3 groups, all inside train, 3 extra files. No exact hash crosses a split. The v1.1 summary's `uniqueHashes` of 9,761 matches that extra-file count, and its `stemsCrossingSplits` is empty. `average_hash` and `photometric_group` are absent, so the Hamming near-duplicate check had nothing to compare. That check was not run. The v1.1 summary also records `evaluationPairMatesHeldOutOfMetrics` as train 2,705, val 523, test 734. Those figures were copied from the summary. They were not recomputed from pixels.

## Real loader check

Thirty-two train and val images were passed through `AirportVisionDataset` at 640, with evaluation purpose so augmentation stayed off, then through letterbox and collate. The selection was a hash-ordered round robin across the three sources: 19 train and 13 val; 11 ground-operations, 11 aircraft-turnaround, and 10 diploma-2.

All 32 produced a `3×640×640` tensor in `[0, 1]`. Box counts ranged from 0 to 17. Class-supervision vectors were present. Letterbox padding was non-zero on 21 images. Detection availability was true. Segmentation and temporal availability were false on every sample. The largest canvas-to-source x error on the first box was `6.1e-5`. No sample failed the shape or range check.

Four ground-truth overlays, with no model prediction, were written under `backend/data/external/preflight-overlays/`. That directory is gitignored. The drawings are train and val ground-operations and one val diploma-2 frame.

## Stage eligibility

| Stage | Required supervision | Available | Eligible samples | Executable data path |
| --- | --- | --- | --- | --- |
| A RGB detection | Detection boxes or verified-empty images | 6,825 train and 1,439 val detection-eligible images | Those counts | Yes. The factory builds the RGB detector, applies the flip policy on train, and shuffles by epoch. |
| B Segmentation | Categorical masks with segmentation available | 0 masks. Polygons exist on 6,892 images and are not loader masks. | 0 | No. |
| C Shared multi-task | Detection and segmentation together | Detection yes, segmentation no | 0 fully supervised | The factory can attach both heads. The segmentation term has no masks. |
| D Evidence adapter | Detection supervision. Evidence is computed from the image. | Same detection rows as stage A | 6,825 train | The factory can attach the adapter. This is not the first campaign. |
| E Temporal | Ordered frames with timestamps, plus flow on the batch | 202 sequence ids, 0 timestamps, 0 frame indexes | 0 ordered pairs | The sequence sampler can group ids. It still yields single frames and does not attach flow. A micro-batch without `temporal_flows` is not a temporal update. |
| F End-to-end fine-tune | Detection, segmentation, and temporal supervision for the full objective | Detection only | Detection rows only | The factory can build the heads. Missing tasks are not supervised, so this is not a complete fine-tune. |

A micro-batch with no supervision for the active stage is skipped before the forward and does not fill an accumulation slot. That skip leaves gradients from earlier valid micro-batches in place. A non-finite loss still clears the window. The 10 train rows with absent detection supervision take the skip path during stage A.

Preflight on this manifest, stage A, CUDA, BF16, opened 2 train images and did not open the test split. It reported the train split compatible, stage A available, the device plan compatible, the output directory writable, and `training_authorized: false`.
