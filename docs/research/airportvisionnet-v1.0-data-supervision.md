# AirportVisionNet v1.0 — Data and supervision

The unified airport manifest was not opened.

## Files

`load_image` reads JPEG, JPG, PNG, PPM, and a trusted `.pt` tensor. Pillow applies EXIF orientation before the tensor is built. The dataset then requires `height, width` in the manifest to equal the oriented array. Annotations are in that oriented grid. A mask is a palette or grayscale PNG, or a long tensor. An RGB PNG is refused, because class ids would be lost. Values are not divided by 255.

## Boxes

The unified records use normalized `cx, cy, width, height` and need no `box_format`. `box_format: xyxy-absolute` and `box_format: polygon` are converted only when that field is present. Any other layout raises. Quarantine boxes are ignore regions. Letterbox padding is added to the same ignore list.

## Coverage

`class_supervision_vector(source, state)` is false for every class when detection is missing or quarantined-only. `available` and `verified-empty` set true only for classes in `SOURCE_SUPERVISED_DETECTION`. Collation stacks that vector. `move_batch` moves it with the image and leaves camera, sequence, timestamp, and letterbox metadata on the host. `validate_batch` checks rank, dtype, and device.

Augmentation uses one `AugmentConfig` for the image, the detection boxes, the mask, and the ignore boxes.

## Preflight

`python -m app.research.airportvisionnet.v1.train --preflight --manifest <path>` reads that JSON, checks suffixes, opens at most two existing images, and reports split isolation, stage support, and the AMP plan. It does not authorize training and it refuses `--execute`. The default entry still raises `TrainingNotAuthorized` before any of this when no flag is passed.
