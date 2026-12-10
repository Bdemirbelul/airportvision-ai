# AirportVisionNet v1.0 — Data intelligence

Training is prohibited. This contract describes records that already exist. It does not open `manifest.json`, decode images, or scan the corpus.

The verified release remains `airport-unified-v1.0.0` with ontology `airportvision-ontology-0.5.0`. Sources and the classes each source may supervise are `SOURCE_SUPERVISED_DETECTION` in `vocabulary.py`. Segmentation names stay the five verified classes. A detection box does not create a segmentation mask.

## Sample contract

`from_unified_record` maps one in-memory manifest row to `SampleContract`:

| Field | Source |
| --- | --- |
| Image reference, width, height | `image`, `width`, `height` |
| Source, sequence, split, license | the row's own fields |
| Camera | `camera_id` when the row has one |
| Frame index and timestamp | only when the row has them |
| Hash | `sha256` |
| Boxes and quarantine | `detection_boxes`, `quarantined_boxes` |
| Mask reference | `mask` when present |
| Average hash and photometric group | only when the row already stores them |

Supervision states:

- `available` — the row says detection supervision is available and lists boxes.
- `verified-empty` — supervision is available and the box list is empty. That is a real negative.
- `missing` — the supervision flag is absent or not available, and there is no quarantine list to describe. Missing is not converted into a negative.
- `quarantined-only` — the only boxes are quarantined. They are ignore regions, not negatives and not training targets.
- Segmentation `missing` unless the row says segmentation is available and names a mask. `partial` means the flag is available and the mask reference is empty.

Temporal availability is `sequence` only when a frame index and a sequence id are both present. A still image stays `missing`.

`python -m app.research.airportvisionnet.v1.data_cli` prints the registry and sets `scanned` to false. `--scan` raises before any file is opened.

## Split isolation

`validate_groups` checks the records it is given:

- the same `sha256` in two splits is an exact duplicate
- the same `sequence_id` in two splits is a sequence leak
- the same `camera_id` in two splits is a camera leak
- the same `photometric_group` in two splits is a photometric copy
- average hashes within 4 bits, in different splits, are a near-duplicate when that metadata exists

`assign_split` refuses to move a sample whose split is `test`, and it refuses `ground:02`. The test split stays immutable. Development loaders in `records.py` already refuse the test split. This package does not call them.

## Augmentation

`AugmentConfig` is shared by an image, its boxes, its categorical mask, its forward flow, and its ignore and validity masks. A sequence applies that same config to every related frame.

Horizontal flip mirrors x and negates the flow's x component. Scale and translation move boxes about the image center and sample the image with the inverse map. Masks use nearest-neighbor sampling so class ids stay integers. Flow uses bilinear sampling and its components are multiplied by the scale. Boxes with area at most one pixel are dropped. Brightness, contrast, color scale, blur, and noise touch only RGB, and blur, noise, and perspective stay off unless the caller sets them. No airport run was used to choose these defaults.
