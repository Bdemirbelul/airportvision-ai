# AirportVisionNet v1.0 — Dataset integrity

The original manifest was not modified. Test image pixels were not opened. Rows were not deleted.

The screen covered `airport-unified-v1.0.0`: 6,835 train images and 1,465 val images. Every one of those files was opened, oriented, and reduced to an 8×8 average hash. Missing files: 0. Test images opened: 0.

Hashes are in `docs/research/airportvisionnet-v1.0-perceptual-hashes.jsonl`. The summary counts are in `docs/research/airportvisionnet-v1.0-integrity.json`. An 8×8 hash is a screen. It is not a proof that two files are the same photograph, and it is not a proof that they are different.

## Cross-split screen

Pairs with Hamming distance at most 4:

| Distance | Train/val pairs |
| ---: | ---: |
| 0 | 53 |
| 1 | 66 |
| 2 | 284 |
| 3 | 586 |
| 4 | 1,197 |
| Total | 2,186 |

Those pairs touch 457 of 6,835 train images and 172 of 1,465 val images.

The 53 distance-0 pairs come from 12 train images and 18 val images. Source pairs:

| Train source | Val source | Pairs |
| --- | --- | ---: |
| diploma-2 | diploma-2 | 51 |
| diploma-2 | aircraft-turnaround | 1 |
| aircraft-turnaround | diploma-2 | 1 |

The 51 diploma-2 pairs are the suspicious group. The same source appears on both sides of an identical 8×8 hash. The two cross-source distance-0 pairs are more consistent with a hash collision than with one file copied across datasets. Distance 3 and 4 pairs are often a ground-operations frame against a turnaround frame. Those are lookalikes at 8×8, and they were left in the manifest.

## What did not leak

Exact recorded SHA-256 values do not cross splits. Sequence ids do not cross splits. `ground:02` remains entirely in test. All three sources appear in train, val, and test because the release assigned different sequences of the same source to different splits. That is not, by itself, leakage.

## Within a split

760 train groups and 189 val groups share an identical 8×8 hash inside one split. The largest group has 207 images. Fixed-camera sequences collapse under an 8×8 hash, so these groups are repeated views, not evidence that the split file was duplicated. The earlier exact-SHA screen still stands: three SHA-256 groups, all inside train.

## Consequence for Campaign A

Validation AP50 will see 18 val images that have an identical 8×8 hash in train: 17 diploma-2 and 1 aircraft-turnaround. That is 18 of 1,465 val images. The metric is still usable, and it is not a fully untouched view of those images. The pairs were reported and left in place. The SHA-256 list is `airportvisionnet-v1.0-flagged-val-sha256.json`.
