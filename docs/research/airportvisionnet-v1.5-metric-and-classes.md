# Official AP50 and the live class inventory

The locked metric is `detection_scores` in `evaluation.py`.

- Eighteen detection classes, listed by `DETECTION_CLASSES`.
- 101-point interpolated AP at IoU 0.50, then the unweighted mean.
- A class with no ground-truth boxes returns no AP and is left out of the mean.
- The live validation split has boxes for all 18 classes, so the current denominator is 18.
- There is no confidence floor. The decoder is `evaluation_decode_config`: 300 candidates per class per level, 300 detections after class-wise NMS, NMS IoU 0.50.
- The five ground-source classes (aircraft, tug, worker, safety-vest, cone) are the classes that source is allowed to supervise. They are not the AP denominator.

The live manifest `airport-unified-v1.0.0` has 9,764 rows. Pixels were not opened. Splits were not edited.

| Source | Train images | Val images | Test images | Train boxes | Val boxes |
| --- | ---: | ---: | ---: | ---: | ---: |
| airport-ground-operations | 6,370 | 74 | 448 | 45,351 | 1,803 |
| diploma-2 | 126 | 856 | 888 | 387 | 3,436 |
| aircraft-turnaround | 339 | 535 | 128 | 1,856 | 2,197 |

Ground is 93.2% of training images and 95.3% of training boxes. It is 5.1% of validation images and 24.2% of validation boxes. Diploma plus turnaround are 94.9% of validation images. No sequence id appears in more than one split. No image stem appears in more than one split.

Supervision flags on the live file are `available` or `absent`. Absent images: train 10, val 26, test 20. They are not verified-empty. Quarantine boxes, which the loader treats as ignore regions, sit on 3,721 training images, 647 validation images, and 679 test images. Invalid boxes found by the width and height check: 0.

Training boxes below 40, against a validation count that is larger:

| Class | Train | Val | Test |
| --- | ---: | ---: | ---: |
| baggage-truck | 14 | 198 | 551 |
| catering-truck | 21 | 165 | 105 |
| ground-power-unit | 19 | 329 | 236 |
| jet-bridge | 29 | 183 | 434 |
| ramp-loader | 4 | 369 | 817 |
| rolling-stairway | 33 | 244 | 253 |
| stairway | 13 | 285 | 459 |
| tank-hose | 36 | 124 | 95 |

Cone, worker, and safety-vest are small-object classes and are almost entirely the ground source. Cone boxes in the audit are all small. Worker validation images are 74, the entire ground validation slice. Cone training sequences: 1.

If the eight scarce classes score 0, the other ten classes must average 0.90 before the 18-class mean is 0.50. Sampling cannot create the missing diploma and equipment labels. The acquisition requirement is more real training images from diploma and turnaround, and real boxes for the scarce equipment classes. Labels were not manufactured.

`sequence_capped` keeps every short sequence, keeps frames that contain a class with fewer than 200 training objects, and keeps every eighth remaining frame of a sequence longer than 400. Omitted frames stay in the manifest. Validation is not passed through this sampler.
